package com.toyllm.ch27;

import com.toyllm.tensor.Matrix;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class QueryKeyValueDemoTest {

    // Three tokens, each a 4-dimensional embedding.
    private static final Matrix X = new Matrix(new double[][]{
            {1, 0, 1, 0},
            {0, 1, 0, 1},
            {1, 1, 0, 0}
    });

    private static final Matrix WQ = new Matrix(new double[][]{
            {1, 0}, {0, 1}, {1, 1}, {0, 0}
    });
    private static final Matrix WK = new Matrix(new double[][]{
            {0, 1}, {1, 0}, {0, 1}, {1, 0}
    });
    private static final Matrix WV = new Matrix(new double[][]{
            {1, 1}, {0, 1}, {1, 0}, {0, 0}
    });

    @Test
    void computesQueriesMatchingTheHandCalculation() {
        Matrix q = QueryKeyValueDemo.computeQueries(X, WQ);

        assertEquals(2.0, q.get(0, 0));
        assertEquals(1.0, q.get(0, 1));
        assertEquals(0.0, q.get(1, 0));
        assertEquals(1.0, q.get(1, 1));
        assertEquals(1.0, q.get(2, 0));
        assertEquals(1.0, q.get(2, 1));
    }

    @Test
    void computesKeysMatchingTheHandCalculation() {
        Matrix k = QueryKeyValueDemo.computeKeys(X, WK);

        assertEquals(0.0, k.get(0, 0));
        assertEquals(2.0, k.get(0, 1));
        assertEquals(2.0, k.get(1, 0));
        assertEquals(0.0, k.get(1, 1));
        assertEquals(1.0, k.get(2, 0));
        assertEquals(1.0, k.get(2, 1));
    }

    @Test
    void computesValuesMatchingTheHandCalculation() {
        Matrix v = QueryKeyValueDemo.computeValues(X, WV);

        assertEquals(2.0, v.get(0, 0));
        assertEquals(1.0, v.get(0, 1));
        assertEquals(0.0, v.get(1, 0));
        assertEquals(1.0, v.get(1, 1));
        assertEquals(1.0, v.get(2, 0));
        assertEquals(2.0, v.get(2, 1));
    }
}
