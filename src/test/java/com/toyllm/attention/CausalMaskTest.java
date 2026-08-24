package com.toyllm.attention;

import com.toyllm.tensor.Matrix;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CausalMaskTest {

    @Test
    void allowsOnlyCurrentAndEarlierPositions() {
        Matrix mask = CausalMask.create(3);

        // row 0 ("I"): only position 0 is visible
        assertEquals(0.0, mask.get(0, 0));
        assertEquals(Double.NEGATIVE_INFINITY, mask.get(0, 1));
        assertEquals(Double.NEGATIVE_INFINITY, mask.get(0, 2));

        // row 1 ("love"): positions 0 and 1 are visible
        assertEquals(0.0, mask.get(1, 0));
        assertEquals(0.0, mask.get(1, 1));
        assertEquals(Double.NEGATIVE_INFINITY, mask.get(1, 2));

        // row 2 ("Java"): every position is visible
        assertEquals(0.0, mask.get(2, 0));
        assertEquals(0.0, mask.get(2, 1));
        assertEquals(0.0, mask.get(2, 2));
    }

    @Test
    void appliedToSelfAttentionZerosOutFutureAttentionWeights() {
        Matrix input = new Matrix(new double[][]{
                {1, 0, 1, 0},
                {0, 1, 0, 1},
                {1, 1, 0, 0}
        });
        Matrix wq = new Matrix(new double[][]{{1, 0}, {0, 1}, {1, 1}, {0, 0}});
        Matrix wk = new Matrix(new double[][]{{0, 1}, {1, 0}, {0, 1}, {1, 0}});
        Matrix wv = new Matrix(new double[][]{{1, 1}, {0, 1}, {1, 0}, {0, 0}});

        SelfAttention attention = new SelfAttention(wq, wk, wv);
        Matrix mask = CausalMask.create(3);

        Matrix output = attention.forward(input, mask);

        // Verified independently in Python: with the causal mask, the
        // first token's output must exactly equal its own Value row --
        // it can only attend to itself.
        assertEquals(2.0, output.get(0, 0), 1e-9);
        assertEquals(1.0, output.get(0, 1), 1e-9);

        // The last token can see everyone, so it must match the unmasked result.
        Matrix unmasked = attention.forward(input);
        assertEquals(unmasked.get(2, 0), output.get(2, 0), 1e-9);
        assertEquals(unmasked.get(2, 1), output.get(2, 1), 1e-9);
    }
}
