// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.io;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.EOFException;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InterruptedIOException;
import java.io.UncheckedIOException;
import java.nio.ByteBuffer;
import java.nio.file.AccessDeniedException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;

final class PooledReadableTest {
    private static final byte[] SOURCE = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    private static final long[] NO_PAUSE = {0, 0, 0};

    /** A source whose reads throw the next of {@code failures} until they run out, then read SOURCE. */
    private static final class Flaky extends PooledReadable {
        final List<Exception> failures;
        final List<Stream> opened = new ArrayList<>();
        Runnable onFailure = () -> {};

        Flaky(long[] backoff, Exception... failures) {
            super("flaky", SOURCE.length, backoff);
            this.failures = new ArrayList<>(List.of(failures));
        }

        @Override
        protected PositionalStream openStream() {
            Stream stream = new Stream();
            opened.add(stream);
            return stream;
        }

        final class Stream implements PositionalStream {
            boolean closed;

            @Override
            public void readFully(long position, ByteBuffer buffer, ScratchBytes scratch) throws IOException {
                // Part of the range arrives before a failure, as it can from a dropped connection.
                buffer.put(SOURCE[(int) position]);
                if (!failures.isEmpty()) {
                    onFailure.run();
                    Exception failure = failures.remove(0);
                    if (failure instanceof IOException io) {
                        throw io;
                    }
                    throw (RuntimeException) failure;
                }
                buffer.put(SOURCE, (int) position + 1, buffer.remaining());
            }

            @Override
            public void close() {
                closed = true;
            }
        }
    }

    private static IOException dropped() {
        return new IOException("Stream is closed!");
    }

    private static byte[] read(PooledReadable readable, long position, int length) throws IOException {
        ByteBuffer buffer = ByteBuffer.allocate(length);
        readable.readFully(position, buffer);
        assertFalse(buffer.hasRemaining());
        return buffer.array();
    }

    @Test
    void aFailedReadIsReadAgainOnANewStream() throws IOException {
        Flaky flaky = new Flaky(NO_PAUSE, dropped(), new UncheckedIOException(dropped()));

        assertArrayEquals(new byte[] {3, 4, 5, 6}, read(flaky, 3, 4));

        assertEquals(3, flaky.opened.size());
        assertTrue(flaky.opened.get(0).closed);
        assertTrue(flaky.opened.get(1).closed);
        assertFalse(flaky.opened.get(2).closed, "the stream that read is pooled for the next read");
    }

    @Test
    void aReadThatKeepsFailingThrowsItsLastFailureWithTheEarlierOnes() {
        IOException last = dropped();
        Flaky flaky = new Flaky(NO_PAUSE, dropped(), dropped(), dropped(), last);

        IOException thrown = assertThrows(IOException.class, () -> read(flaky, 3, 4));

        assertSame(last, thrown);
        int earlier = 0;
        for (Throwable t = thrown; t.getSuppressed().length > 0; t = t.getSuppressed()[0]) {
            earlier++;
        }
        assertEquals(3, earlier);
        assertEquals(4, flaky.opened.size());
    }

    @Test
    void aFailureThatWouldRecurIsntReadAgain() {
        IOException missing = new FileNotFoundException("gone");
        Flaky flaky = new Flaky(NO_PAUSE, missing);

        assertSame(missing, assertThrows(IOException.class, () -> read(flaky, 3, 4)));
        assertEquals(1, flaky.opened.size());
    }

    @Test
    void failuresOfAMissingShortOrDeniedSourceOrAnInterruptArentRetryable() {
        Flaky flaky = new Flaky(NO_PAUSE);

        assertTrue(flaky.retryable(dropped()));
        assertTrue(flaky.retryable(new UncheckedIOException(dropped())));
        assertFalse(flaky.retryable(new IllegalStateException("a bug")));
        assertFalse(flaky.retryable(new IOException(new FileNotFoundException())));
        assertFalse(flaky.retryable(new AccessDeniedException("denied")));
        assertFalse(flaky.retryable(new EOFException("short")));
        assertFalse(flaky.retryable(new UncheckedIOException(new InterruptedIOException())));
        assertFalse(flaky.retryable(new java.nio.file.NoSuchFileException("gone")));
        assertTrue(flaky.retryable(new java.net.SocketTimeoutException("Read timed out")));
    }

    @Test
    void aReadIsntRetriedOnceTheReadableIsClosed() throws Exception {
        Flaky flaky = new Flaky(new long[] {60_000}, dropped());
        CompletableFuture<Void> closed = new CompletableFuture<>();
        // close() marks the readable closed at once, then waits for this read to end.
        flaky.onFailure = () -> new Thread(() -> {
                    try {
                        flaky.close();
                        closed.complete(null);
                    } catch (Throwable t) {
                        closed.completeExceptionally(t);
                    }
                })
                .start();

        IOException thrown = assertThrows(IOException.class, () -> read(flaky, 0, 4));

        assertTrue(thrown.getMessage().startsWith("Closed before retrying"), thrown.getMessage());
        closed.get(10, TimeUnit.SECONDS);
    }
}
