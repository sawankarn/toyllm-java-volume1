package com.toyllm.tensor;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class MatrixTest {

    @Test
    void storesValuesPassedToItsConstructor() {
        Matrix m = new Matrix(new double[][]{
                {1, 2, 3},
                {4, 5, 6}
        });

        assertEquals(2, m.rows());
        assertEquals(3, m.cols());
        assertEquals(5.0, m.get(1, 1));
    }

    @Test
    void setUpdatesASingleEntryWithoutAffectingOthers() {
        Matrix m = new Matrix(2, 2);
        m.set(0, 1, 9.0);

        assertEquals(9.0, m.get(0, 1));
        assertEquals(0.0, m.get(0, 0));
    }

    @Test
    void rejectsRowsOfDifferentLengths() {
        assertThrows(IllegalArgumentException.class, () -> new Matrix(new double[][]{
                {1, 2},
                {3}
        }));
    }

    @Test
    void multiplyingA2x3ByA3x2ProducesA2x2Result() {
        Matrix a = new Matrix(new double[][]{
                {1, 2, 3},
                {4, 5, 6}
        });
        Matrix b = new Matrix(new double[][]{
                {7, 8},
                {9, 10},
                {11, 12}
        });

        Matrix product = a.multiply(b);

        assertEquals(2, product.rows());
        assertEquals(2, product.cols());
        assertEquals(58.0, product.get(0, 0));
        assertEquals(64.0, product.get(0, 1));
        assertEquals(139.0, product.get(1, 0));
        assertEquals(154.0, product.get(1, 1));
    }

    @Test
    void rejectsMultiplicationWhenInnerDimensionsDoNotMatch() {
        Matrix a = new Matrix(2, 3);
        Matrix b = new Matrix(2, 2);

        assertThrows(IllegalArgumentException.class, () -> a.multiply(b));
    }

    @Test
    void transposeSwapsRowsAndColumns() {
        Matrix m = new Matrix(new double[][]{
                {1, 2, 3},
                {4, 5, 6}
        });

        Matrix transposed = m.transpose();

        assertEquals(3, transposed.rows());
        assertEquals(2, transposed.cols());
        assertEquals(1.0, transposed.get(0, 0));
        assertEquals(4.0, transposed.get(0, 1));
        assertEquals(2.0, transposed.get(1, 0));
        assertEquals(6.0, transposed.get(2, 1));
    }

    @Test
    void addSumsMatchingEntriesElementWise() {
        Matrix a = new Matrix(new double[][]{{1, 2}, {3, 4}});
        Matrix b = new Matrix(new double[][]{{10, 20}, {30, 40}});

        Matrix sum = a.add(b);

        assertEquals(11.0, sum.get(0, 0));
        assertEquals(22.0, sum.get(0, 1));
        assertEquals(33.0, sum.get(1, 0));
        assertEquals(44.0, sum.get(1, 1));
    }

    @Test
    void addWithNegativeInfinityProducesNegativeInfinity() {
        Matrix a = new Matrix(new double[][]{{5.0}});
        Matrix b = new Matrix(new double[][]{{Double.NEGATIVE_INFINITY}});

        assertEquals(Double.NEGATIVE_INFINITY, a.add(b).get(0, 0));
    }

    @Test
    void rejectsAdditionOfMismatchedShapes() {
        Matrix a = new Matrix(2, 3);
        Matrix b = new Matrix(3, 2);

        assertThrows(IllegalArgumentException.class, () -> a.add(b));
    }
}
