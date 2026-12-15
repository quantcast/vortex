// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.io;

import java.io.Closeable;
import java.io.EOFException;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.nio.ByteBuffer;
import java.nio.channels.ClosedByInterruptException;
import java.nio.file.AccessDeniedException;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Queue;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.locks.ReentrantReadWriteLock;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

/**
 * A {@link NativeReadable} that serves each of Vortex's concurrent reads from its own stream.
 *
 * <p>Streams are opened on demand and reused until this readable is closed, which waits for in-flight reads. Subclasses
 * supply {@link #openStream()}, and may observe successful reads through {@link #onBytesRead(long)}.
 *
 * <p>A read that fails on I/O is retried on a fresh stream after each of {@link #RETRY_BACKOFF_MILLIS}: a read fills
 * one range of the source into the caller's buffer, so it can be repeated. A missing or short source, a denied one, and
 * an interrupt aren't retried.
 */
public abstract class PooledReadable implements NativeReadable {
    private static final Logger LOG = LoggerFactory.getLogger(PooledReadable.class);

    /**
     * The pause before each retry of a read that failed on I/O. Object stores' clients retry a request themselves for a
     * few seconds; these outlast a longer blip, such as S3 failing to respond for several seconds.
     */
    static final long[] RETRY_BACKOFF_MILLIS = {1_000, 4_000, 16_000};

    /** Largest scratch array retained for reuse on a pooled stream; bigger reads get a one-shot array. */
    private static final int SCRATCH_RETAIN_LIMIT = 1 << 20;

    private final String name;
    private final long length;
    private final Queue<PooledStream> pool = new ConcurrentLinkedQueue<>();
    private final ReentrantReadWriteLock lifecycle = new ReentrantReadWriteLock();
    private volatile boolean closed = false;
    /** Counted down by close(), to wake a read pausing before a retry. */
    private final CountDownLatch closing = new CountDownLatch(1);

    private final long[] retryBackoffMillis;

    /**
     * @param name stable unique name for this source, as required by {@link NativeReadable#name()}
     * @param length total size of the source in bytes
     */
    protected PooledReadable(String name, long length) {
        this(name, length, RETRY_BACKOFF_MILLIS);
    }

    PooledReadable(String name, long length, long[] retryBackoffMillis) {
        if (name == null || name.isEmpty()) {
            throw new IllegalArgumentException("name is required");
        }
        if (length < 0) {
            throw new IllegalArgumentException(String.format("length must not be negative: %s", length));
        }
        this.name = name;
        this.length = length;
        this.retryBackoffMillis = retryBackoffMillis.clone();
    }

    /** Opens one more handle on this source. Called whenever a read finds no free stream in the pool. */
    protected abstract PositionalStream openStream() throws IOException;

    /** Called on the reading thread after each read that filled its buffer, with the number of bytes read. */
    protected void onBytesRead(long bytes) {}

    @Override
    public final String name() {
        return name;
    }

    @Override
    public final long length() {
        return length;
    }

    @Override
    public final void readFully(long position, ByteBuffer buffer) throws IOException {
        lifecycle.readLock().lock();
        try {
            readFullyOpen(position, buffer);
        } finally {
            lifecycle.readLock().unlock();
        }
    }

    private void readFullyOpen(long position, ByteBuffer buffer) throws IOException {
        if (closed) {
            throw new IllegalStateException(String.format("Cannot read %s: already closed", name));
        }
        int requested = buffer.remaining();
        if (position < 0 || position + requested > length) {
            throw new EOFException(String.format(
                    Locale.ROOT,
                    "Cannot read %d bytes at position %d: %s is %d bytes long",
                    requested,
                    position,
                    name,
                    length));
        }

        int start = buffer.position();
        PooledStream pooled = pool.poll();
        List<IOException> failures = new ArrayList<>();
        for (int retry = 0; ; retry++) {
            try {
                if (pooled == null) {
                    pooled = new PooledStream(openStream());
                }
                pooled.stream.readFully(position, buffer, pooled);
                break;
            } catch (IOException | RuntimeException e) {
                if (pooled != null) {
                    try {
                        pooled.close();
                    } catch (IOException suppressed) {
                        e.addSuppressed(suppressed);
                    }
                    pooled = null;
                }
                if (!(e instanceof IOException io) || !retryable(io) || retry == retryBackoffMillis.length) {
                    failures.forEach(e::addSuppressed);
                    throw e;
                }
                failures.add(io);
                LOG.warn(
                        "Read of {} bytes at position {} in {} failed, so it's read again on a new stream in {} ms"
                                + " (retry {} of {})",
                        requested,
                        position,
                        name,
                        retryBackoffMillis[retry],
                        retry + 1,
                        retryBackoffMillis.length,
                        e);
                pause(retryBackoffMillis[retry], e);
                buffer.position(start);
            }
        }

        if (buffer.hasRemaining()) {
            EOFException failure = new EOFException(String.format(
                    Locale.ROOT,
                    "Read of %d bytes at position %d in %s left %d bytes unfilled",
                    requested,
                    position,
                    name,
                    buffer.remaining()));
            try {
                pooled.close();
            } catch (IOException e) {
                failure.addSuppressed(e);
            }
            throw failure;
        }

        onBytesRead(requested);
        pool.add(pooled);
        if (closed) {
            // Racing with close(): make sure nothing this read returned to the pool leaks. The read
            // itself succeeded, so a failure to close an idle stream must not fail it retroactively.
            try {
                closeAllPooled();
            } catch (IOException ignored) {
                // Best-effort: the streams were drained from the pool and close was attempted on each.
            }
        }
    }

    /** Whether a read that failed with {@code failure} may succeed if it's tried again. */
    static boolean retryable(IOException failure) {
        for (Throwable cause = failure; cause != null; cause = cause.getCause()) {
            if (cause instanceof EOFException
                    || cause instanceof FileNotFoundException
                    || cause instanceof AccessDeniedException
                    || cause instanceof InterruptedIOException
                    || cause instanceof ClosedByInterruptException) {
                return false;
            }
        }
        return true;
    }

    /** Waits {@code millis} before a retry, unless this readable is closed or the thread interrupted meanwhile. */
    private void pause(long millis, Exception failure) throws IOException {
        try {
            closing.await(millis, TimeUnit.MILLISECONDS);
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            InterruptedIOException interrupted =
                    new InterruptedIOException("Interrupted before retrying a read of " + name);
            interrupted.addSuppressed(failure);
            throw interrupted;
        }
        if (closed) {
            throw new IOException("Closed before retrying a read of " + name, failure);
        }
    }

    @Override
    public void close() throws IOException {
        closed = true;
        closing.countDown();
        try {
            // Task cancellation must not wait uninterruptibly behind a stalled storage request, but an
            // interrupted thread with nothing in flight should still close cleanly.
            if (!lifecycle.writeLock().tryLock()) {
                lifecycle.writeLock().lockInterruptibly();
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            InterruptedIOException failure = new InterruptedIOException("Interrupted closing " + name);
            failure.initCause(e);
            try {
                closeAllPooled();
            } catch (IOException closeFailure) {
                failure.addSuppressed(closeFailure);
            }
            throw failure;
        }
        try {
            closeAllPooled();
        } finally {
            lifecycle.writeLock().unlock();
        }
    }

    private void closeAllPooled() throws IOException {
        List<PooledStream> drained = new ArrayList<>();
        PooledStream pooled;
        while ((pooled = pool.poll()) != null) {
            drained.add(pooled);
        }
        Closeables.closeAll(drained);
    }

    /** One handle on the source, used by at most one read at a time. */
    public interface PositionalStream extends Closeable {
        /**
         * Fills {@code buffer} completely from absolute {@code position}, in as few requests to storage as possible:
         * Vortex has already coalesced neighbouring reads into this one.
         *
         * <p>Implementations limited to {@code byte[]} APIs should stage through {@code scratch} rather than allocate.
         */
        void readFully(long position, ByteBuffer buffer, ScratchBytes scratch) throws IOException;
    }

    /** A staging array, reused across the reads served by one stream. */
    public interface ScratchBytes {
        /** Returns an array of at least {@code length} bytes, whose contents are undefined. */
        byte[] bytes(int length);
    }

    private static final class PooledStream implements ScratchBytes, Closeable {
        private final PositionalStream stream;
        private byte[] scratch = new byte[0];

        private PooledStream(PositionalStream stream) {
            this.stream = stream;
        }

        @Override
        public byte[] bytes(int length) {
            if (scratch.length >= length) {
                return scratch;
            } else if (length > SCRATCH_RETAIN_LIMIT) {
                return new byte[length];
            }

            scratch = new byte[length];
            return scratch;
        }

        @Override
        public void close() throws IOException {
            stream.close();
        }
    }
}
