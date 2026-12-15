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
import java.nio.file.NoSuchFileException;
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
 * <p>A read that fails on I/O is retried on a fresh stream after 1, 4 and 16 s, unless {@link #retryable} says it would
 * fail again: a read fills one range of the source into the caller's buffer, so it can be repeated.
 */
public abstract class PooledReadable implements NativeReadable {
    private static final Logger LOG = LoggerFactory.getLogger(PooledReadable.class);

    /**
     * The pause before each retry of a read that failed on I/O. Object stores' clients retry a request themselves for a
     * few seconds; these outlast a longer blip, such as S3 failing to respond for several seconds.
     */
    private static final long[] RETRY_BACKOFF_MILLIS = {1_000, 4_000, 16_000};

    /** Largest scratch array retained for reuse on a pooled stream; bigger reads get a one-shot array. */
    private static final int SCRATCH_RETAIN_LIMIT = 1 << 20;

    private final String name;
    private final long length;
    private final Queue<PooledStream> pool = new ConcurrentLinkedQueue<>();
    private final ReentrantReadWriteLock lifecycle = new ReentrantReadWriteLock();
    /** Counted down by close(); also wakes a read pausing before a retry. */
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
        this.retryBackoffMillis = retryBackoffMillis;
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
        if (isClosed()) {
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
        Exception earlier = null;
        for (int retry = 0; ; retry++) {
            try {
                pooled = readOnce(pooled, position, buffer);
                break;
            } catch (IOException | RuntimeException e) {
                if (earlier != null && earlier != e) {
                    e.addSuppressed(earlier);
                }
                if (retry == retryBackoffMillis.length || !retryable(e)) {
                    throw e;
                }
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
                earlier = e;
                pause(retryBackoffMillis[retry], e);
                buffer.position(start);
                pooled = null;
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
        if (isClosed()) {
            // Racing with close(): make sure nothing this read returned to the pool leaks. The read
            // itself succeeded, so a failure to close an idle stream must not fail it retroactively.
            try {
                closeAllPooled();
            } catch (IOException ignored) {
                // Best-effort: the streams were drained from the pool and close was attempted on each.
            }
        }
    }

    /** Reads the range on {@code pooled}, or on a new stream if it's null; closes the stream if the read fails. */
    private PooledStream readOnce(PooledStream pooled, long position, ByteBuffer buffer) throws IOException {
        PooledStream stream = pooled != null ? pooled : new PooledStream(openStream());
        try {
            stream.stream.readFully(position, buffer, stream);
            return stream;
        } catch (IOException | RuntimeException e) {
            try {
                stream.close();
            } catch (IOException suppressed) {
                e.addSuppressed(suppressed);
            }
            throw e;
        }
    }

    /**
     * Whether a read that failed with {@code failure} may succeed if it's tried again: one with a
     * {@link #transientFailure} cause, unless a cause is an interrupt or {@link #permanentFailure}.
     */
    public final boolean retryable(Throwable failure) {
        boolean transientCause = false;
        for (Throwable cause = failure; cause != null; cause = cause.getCause()) {
            // SocketTimeoutException and its subclasses are InterruptedIOExceptions too, but are timeouts.
            boolean interrupt =
                    cause.getClass() == InterruptedIOException.class || cause instanceof ClosedByInterruptException;
            if (interrupt || permanentFailure(cause)) {
                return false;
            }
            transientCause |= transientFailure(cause);
        }
        return transientCause;
    }

    /** Whether {@code cause} means the read would fail the same way again: a missing, short or denied source. */
    protected boolean permanentFailure(Throwable cause) {
        return cause instanceof EOFException
                || cause instanceof FileNotFoundException
                || cause instanceof NoSuchFileException
                || cause instanceof AccessDeniedException;
    }

    /** Whether {@code cause} is a failure a later read may not have, such as I/O. */
    protected boolean transientFailure(Throwable cause) {
        return cause instanceof IOException;
    }

    private boolean isClosed() {
        return closing.getCount() == 0;
    }

    /** Waits {@code millis} before a retry, unless this readable is closed or the thread interrupted meanwhile. */
    private void pause(long millis, Exception failure) throws IOException {
        try {
            if (closing.await(millis, TimeUnit.MILLISECONDS)) {
                throw new IOException("Closed before retrying a read of " + name, failure);
            }
        } catch (InterruptedException e) {
            Thread.currentThread().interrupt();
            InterruptedIOException interrupted =
                    new InterruptedIOException("Interrupted before retrying a read of " + name);
            interrupted.addSuppressed(failure);
            throw interrupted;
        }
    }

    @Override
    public void close() throws IOException {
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
