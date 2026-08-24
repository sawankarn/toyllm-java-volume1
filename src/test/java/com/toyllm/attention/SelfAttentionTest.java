package com.toyllm.attention;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class SelfAttentionTest {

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
    void forwardMatchesTheHandCalculatedAttentionOutput() {
        SelfAttention attention = new SelfAttention(WQ, WK, WV);

        Matrix output = attention.forward(X);

        // Verified independently in Python: see Chapter 28's HTML for the full trace.
        assertEquals(0.5640539, output.get(0, 0), 1e-6);
        assertEquals(1.28399541, output.get(0, 1), 1e-6);
        assertEquals(1.4359461, output.get(1, 0), 1e-6);
        assertEquals(1.28399541, output.get(1, 1), 1e-6);
        assertEquals(1.0, output.get(2, 0), 1e-6);
        assertEquals(1.33333333, output.get(2, 1), 1e-6);
    }

    @Test
    void outputShapeIsSeqLenByHeadDim() {
        SelfAttention attention = new SelfAttention(WQ, WK, WV);

        Matrix output = attention.forward(X);

        assertEquals(3, output.rows());
        assertEquals(2, output.cols());
    }

    @Test
    void backwardMatchesNumericalGradientsWithoutAMask() {
        assertBackwardMatchesNumericalGradients(null);
    }

    @Test
    void backwardMatchesNumericalGradientsWithACausalMask() {
        assertBackwardMatchesNumericalGradients(CausalMask.create(3));
    }

    private static void assertBackwardMatchesNumericalGradients(Matrix mask) {
        Matrix wq = WQ.copy();
        Matrix wk = WK.copy();
        Matrix wv = WV.copy();
        SelfAttention attention = new SelfAttention(wq, wk, wv);
        Matrix input = X.copy();
        Matrix dOutput = new Matrix(new double[][]{
                {0.3, -0.2},
                {-0.4, 0.5},
                {0.1, 0.2}
        });

        Matrix dInput = attention.backward(input, mask, dOutput);

        for (int r = 0; r < input.rows(); r++) {
            for (int c = 0; c < input.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenInput(attention, input, mask, dOutput, row, col, x), input.get(r, c));
                assertEquals(numerical, dInput.get(r, c), 1e-6);
            }
        }

        for (int r = 0; r < wq.rows(); r++) {
            for (int c = 0; c < wq.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenWeight(attention, wq, input, mask, dOutput, row, col, x), wq.get(r, c));
                assertEquals(numerical, attention.wqGradients().get(r, c), 1e-6);
            }
        }
    }

    private static double totalLoss(SelfAttention attention, Matrix input, Matrix mask, Matrix dOutput) {
        Matrix output = attention.forward(input, mask);
        double loss = 0.0;
        for (int r = 0; r < output.rows(); r++) {
            for (int c = 0; c < output.cols(); c++) {
                loss += dOutput.get(r, c) * output.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenInput(
            SelfAttention attention, Matrix input, Matrix mask, Matrix dOutput, int row, int col, double x) {
        double original = input.get(row, col);
        input.set(row, col, x);
        double loss = totalLoss(attention, input, mask, dOutput);
        input.set(row, col, original);
        return loss;
    }

    private static double lossGivenWeight(
            SelfAttention attention, Matrix weight, Matrix input, Matrix mask, Matrix dOutput,
            int row, int col, double x) {
        double original = weight.get(row, col);
        weight.set(row, col, x);
        double loss = totalLoss(attention, input, mask, dOutput);
        weight.set(row, col, original);
        return loss;
    }
}
