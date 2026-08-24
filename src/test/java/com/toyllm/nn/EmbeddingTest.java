package com.toyllm.nn;

import com.toyllm.training.Adam;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotEquals;

class EmbeddingTest {

    @Test
    void lookupReturnsAVectorOfTheConfiguredDimension() {
        Embedding embedding = new Embedding(10, 4, new Random(1));

        double[] vector = embedding.lookup(3);

        assertEquals(4, vector.length);
    }

    @Test
    void differentTokenIdsHaveDifferentInitialVectors() {
        Embedding embedding = new Embedding(10, 4, new Random(1));

        double[] vectorA = embedding.lookup(0);
        double[] vectorB = embedding.lookup(1);

        assertNotEquals(vectorA[0], vectorB[0]);
    }

    @Test
    void applyGradientOnlyChangesTheLookedUpRow() {
        Embedding embedding = new Embedding(5, 3, new Random(1));
        double[] beforeToken0 = embedding.lookup(0);
        double[] beforeToken1 = embedding.lookup(1);
        double[] beforeToken2 = embedding.lookup(2);

        embedding.applyGradient(1, new double[]{1.0, 1.0, 1.0}, 0.1);

        assertArrayEquals(beforeToken0, embedding.lookup(0), 1e-12,
                "token 0's row must be untouched by an update to token 1");
        assertArrayEquals(beforeToken2, embedding.lookup(2), 1e-12,
                "token 2's row must be untouched by an update to token 1");
        assertNotEquals(beforeToken1[0], embedding.lookup(1)[0],
                "token 1's row must actually change");
    }

    @Test
    void applyGradientMovesTheRowAgainstTheGradient() {
        Embedding embedding = new Embedding(3, 2, new Random(1));
        double[] before = embedding.lookup(0);

        embedding.applyGradient(0, new double[]{0.5, -0.5}, 0.1);
        double[] after = embedding.lookup(0);

        assertEquals(before[0] - 0.1 * 0.5, after[0], 1e-9);
        assertEquals(before[1] - 0.1 * -0.5, after[1], 1e-9);
    }

    @Test
    void accumulateGradientSumsRepeatedLookupsOfTheSameToken() {
        Embedding embedding = new Embedding(5, 3, new Random(1));

        embedding.accumulateGradient(2, new double[]{1.0, 0.0, -1.0});
        embedding.accumulateGradient(2, new double[]{0.5, 0.5, 0.5});

        assertArrayEquals(new double[]{1.5, 0.5, -0.5}, embedding.gradientFor(2), 1e-12);
        assertArrayEquals(new double[]{0.0, 0.0, 0.0}, embedding.gradientFor(0), 1e-12,
                "a token never touched this step must report a zero gradient");
    }

    @Test
    void applyAccumulatedGradientsOnlyUpdatesTokensActuallyTouchedThisStep() {
        Embedding embedding = new Embedding(5, 2, new Random(1));
        double[] beforeToken0 = embedding.lookup(0);
        double[] beforeToken3 = embedding.lookup(3);

        embedding.accumulateGradient(3, new double[]{2.0, -2.0});
        embedding.applyAccumulatedGradients(new Adam(0.1), 1, 1);

        assertArrayEquals(beforeToken0, embedding.lookup(0), 1e-12,
                "token 0 was never looked up this step, so it must be completely untouched");
        assertNotEquals(beforeToken3[0], embedding.lookup(3)[0],
                "token 3 was touched this step, so its row must actually move");
    }

    @Test
    void zeroGradientsClearsEveryAccumulatedRow() {
        Embedding embedding = new Embedding(3, 2, new Random(1));
        embedding.accumulateGradient(1, new double[]{5.0, 5.0});

        embedding.zeroGradients();

        assertArrayEquals(new double[]{0.0, 0.0}, embedding.gradientFor(1), 1e-12);
    }
}
