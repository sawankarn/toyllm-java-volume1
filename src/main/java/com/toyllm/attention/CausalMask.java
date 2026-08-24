package com.toyllm.attention;

import com.toyllm.tensor.Matrix;

/**
 * Builds the additive mask that stops a GPT-style model from looking at
 * future tokens: 0 where a position is allowed to attend, negative
 * infinity where it isn't. Adding this onto scaled attention scores
 * before softmax drives the forbidden positions' probability to exactly
 * 0 -- {@code exp(-infinity) == 0} -- without changing anything about how
 * softmax itself works.
 */
public final class CausalMask {

    private CausalMask() {
    }

    /** A seqLen x seqLen mask where position j is visible from position i only if j &lt;= i. */
    public static Matrix create(int seqLen) {
        Matrix mask = new Matrix(seqLen, seqLen);
        for (int i = 0; i < seqLen; i++) {
            for (int j = 0; j < seqLen; j++) {
                mask.set(i, j, j <= i ? 0.0 : Double.NEGATIVE_INFINITY);
            }
        }
        return mask;
    }
}
