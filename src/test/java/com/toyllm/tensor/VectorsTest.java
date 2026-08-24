package com.toyllm.tensor;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class VectorsTest {

    @Test
    void dotProductOfTwoKnownVectorsMatchesHandCalculation() {
        double[] a = {1, 2, 3};
        double[] b = {4, 5, 6};

        // 1*4 + 2*5 + 3*6 = 4 + 10 + 18 = 32
        assertEquals(32.0, Vectors.dotProduct(a, b), 1e-9);
    }

    @Test
    void dotProductOfPerpendicularVectorsIsZero() {
        double[] a = {1, 0};
        double[] b = {0, 1};

        assertEquals(0.0, Vectors.dotProduct(a, b), 1e-9);
    }

    @Test
    void magnitudeOfAKnown345TriangleVectorIsFive() {
        double[] v = {3, 4};

        assertEquals(5.0, Vectors.magnitude(v), 1e-9);
    }

    @Test
    void cosineSimilarityOfIdenticalDirectionVectorsIsOne() {
        double[] a = {2, 0};
        double[] b = {5, 0};

        assertEquals(1.0, Vectors.cosineSimilarity(a, b), 1e-9);
    }

    @Test
    void cosineSimilarityOfOppositeVectorsIsNegativeOne() {
        double[] a = {1, 1};
        double[] b = {-1, -1};

        assertEquals(-1.0, Vectors.cosineSimilarity(a, b), 1e-9);
    }

    @Test
    void rejectsVectorsOfDifferentLengths() {
        assertThrows(IllegalArgumentException.class,
                () -> Vectors.dotProduct(new double[]{1, 2}, new double[]{1, 2, 3}));
    }
}
