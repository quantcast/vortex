// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

package dev.vortex.api;

/** The count of open expressions, which {@link Expression} keeps to its package. */
public final class OpenExpressions {
    private OpenExpressions() {}

    public static long count() {
        return Expression.openCount();
    }

    /** The count once expressions that earlier tests dropped are released, so that they don't change it later. */
    public static long settledCount() throws InterruptedException {
        long count = count();
        for (int unchanged = 0; unchanged < 3; ) {
            System.gc();
            Thread.sleep(50);
            long now = count();
            unchanged = now == count ? unchanged + 1 : 0;
            count = now;
        }
        return count;
    }
}
