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
import org.junit.jupiter.api.Test;

final class PooledReadableTest {
    private static final byte[] SOURCE = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    private static final long[] NO_PAUSE = {0, 0, 0};

    /** A source whose streams' reads throw the next of {@code failures} until they run out, then read SOURCE. */
    private static final class Flaky extends PooledReadable {
        final List<IOException> failures;
        final List<Stream> opened = new ArrayList<>();

        Flaky(List<IOException> failures) {
            super("flaky", SOURCE.length, NO_PAUSE);
            this.failures = new ArrayList<>(failures);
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
                    throw failures.remove(0);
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
        Flaky flaky = new Flaky(List.of(dropped(), dropped()));

        assertArrayEquals(new byte[] {3, 4, 5, 6}, read(flaky, 3, 4));

        assertEquals(3, flaky.opened.size());
        assertTrue(flaky.opened.get(0).closed);
        assertTrue(flaky.opened.get(1).closed);
        assertFalse(flaky.opened.get(2).closed, "the stream that read is pooled for the next read");
        read(flaky, 0, 2);
        assertEquals(3, flaky.opened.size());
    }

    @Test
    void aReadThatKeepsFailingThrowsItsLastFailureWithTheEarlierOnes() {
        List<IOException> failures = List.of(dropped(), dropped(), dropped(), dropped());
        Flaky flaky = new Flaky(failures);

        IOException thrown = assertThrows(IOException.class, () -> read(flaky, 3, 4));

        assertSame(failures.get(3), thrown);
        assertEquals(3, thrown.getSuppressed().length);
        assertEquals(4, flaky.opened.size());
    }

    @Test
    void aMissingOrDeniedSourceIsntReadAgain() {
        for (IOException failure : List.of(
                new FileNotFoundException("gone"), new AccessDeniedException("denied"), new EOFException("short"))) {
            Flaky flaky = new Flaky(List.of(failure));

            assertSame(failure, assertThrows(IOException.class, () -> read(flaky, 3, 4)));
            assertEquals(1, flaky.opened.size());
        }
    }

    @Test
    void onlyIoFailuresAreRetryable() {
        assertTrue(PooledReadable.retryable(dropped()));
        assertTrue(PooledReadable.retryable(new IOException(new UncheckedIOException(dropped()))));
        assertFalse(PooledReadable.retryable(new InterruptedIOException()));
        assertFalse(PooledReadable.retryable(new IOException(new FileNotFoundException())));
    }

    @Test
    void aReadIsntRetriedOnceTheReadableIsClosed() {
        PooledReadable closing = new PooledReadable("closing", SOURCE.length, new long[] {5_000}) {
            @Override
            protected PositionalStream openStream() {
                PooledReadable self = this;
                return new PositionalStream() {
                    @Override
                    public void readFully(long position, ByteBuffer buffer, ScratchBytes scratch) throws IOException {
                        // close() marks the readable closed at once, then waits for this read to end.
                        new Thread(() -> {
                                    try {
                                        self.close();
                                    } catch (IOException e) {
                                        throw new UncheckedIOException(e);
                                    }
                                })
                                .start();
                        throw dropped();
                    }

                    @Override
                    public void close() {}
                };
            }
        };

        IOException thrown = assertThrows(IOException.class, () -> read(closing, 0, 4));

        assertTrue(thrown.getMessage().startsWith("Closed before retrying"), thrown.getMessage());
    }
}
