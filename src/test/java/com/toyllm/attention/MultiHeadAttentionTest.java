package com.toyllm.attention;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class MultiHeadAttentionTest {

    private static final Matrix X = new Matrix(new double[][]{
            {1, 0, 1, 0},
            {0, 1, 0, 1},
            {1, 1, 0, 0}
    });

    @Test
    void combinesTwoHeadsAndProjectsBackToEmbeddingDimension() {
        SelfAttention head1 = new SelfAttention(
                new Matrix(new double[][]{{1, 0}, {0, 1}, {1, 1}, {0, 0}}),
                new Matrix(new double[][]{{0, 1}, {1, 0}, {0, 1}, {1, 0}}),
                new Matrix(new double[][]{{1, 1}, {0, 1}, {1, 0}, {0, 0}}));

        SelfAttention head2 = new SelfAttention(
                new Matrix(new double[][]{{0, 1}, {1, 0}, {0, 0}, {1, 1}}),
                new Matrix(new double[][]{{1, 0}, {0, 0}, {1, 1}, {0, 1}}),
                new Matrix(new double[][]{{0, 1}, {1, 1}, {0, 0}, {1, 0}}));

        Matrix outputProjection = new Matrix(new double[][]{
                {1, 0, 0, 1},
                {0, 1, 1, 0},
                {1, 1, 0, 0},
                {0, 0, 1, 1}
        });

        MultiHeadAttention multiHead = new MultiHeadAttention(
                new SelfAttention[]{head1, head2}, outputProjection);

        Matrix output = multiHead.forward(X);

        assertEquals(3, output.rows());
        assertEquals(4, output.cols());

        // Verified independently in Python: see Chapter 30's HTML for the full trace.
        assertEquals(1.5640539, output.get(0, 0), 1e-6);
        assertEquals(2.28399541, output.get(0, 1), 1e-6);
        assertEquals(2.48177122, output.get(0, 2), 1e-6);
        assertEquals(1.76182971, output.get(0, 3), 1e-6);
    }

    @Test
    void backwardMatchesNumericalGradientsForInputAndOutputProjection() {
        SelfAttention head1 = new SelfAttention(
                new Matrix(new double[][]{{1, 0}, {0, 1}, {1, 1}, {0, 0}}),
                new Matrix(new double[][]{{0, 1}, {1, 0}, {0, 1}, {1, 0}}),
                new Matrix(new double[][]{{1, 1}, {0, 1}, {1, 0}, {0, 0}}));
        SelfAttention head2 = new SelfAttention(
                new Matrix(new double[][]{{0, 1}, {1, 0}, {0, 0}, {1, 1}}),
                new Matrix(new double[][]{{1, 0}, {0, 0}, {1, 1}, {0, 1}}),
                new Matrix(new double[][]{{0, 1}, {1, 1}, {0, 0}, {1, 0}}));
        Matrix outputProjection = new Matrix(new double[][]{
                {1, 0, 0, 1},
                {0, 1, 1, 0},
                {1, 1, 0, 0},
                {0, 0, 1, 1}
        });
        MultiHeadAttention multiHead = new MultiHeadAttention(new SelfAttention[]{head1, head2}, outputProjection);

        Matrix input = X.copy();
        Matrix mask = CausalMask.create(3);
        Matrix dOutput = new Matrix(new double[][]{
                {0.2, -0.3, 0.1, 0.4},
                {-0.1, 0.2, -0.2, 0.3},
                {0.3, 0.1, -0.4, 0.2}
        });

        Matrix dInput = multiHead.backward(input, mask, dOutput);

        for (int r = 0; r < input.rows(); r++) {
            for (int c = 0; c < input.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenInput(multiHead, input, mask, dOutput, row, col, x), input.get(r, c));
                assertEquals(numerical, dInput.get(r, c), 1e-6);
            }
        }

        for (int r = 0; r < outputProjection.rows(); r++) {
            for (int c = 0; c < outputProjection.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenOutputProjection(multiHead, outputProjection, input, mask, dOutput, row, col, x),
                        outputProjection.get(r, c));
                assertEquals(numerical, multiHead.outputProjectionGradients().get(r, c), 1e-6);
            }
        }
    }

    private static double totalLoss(MultiHeadAttention multiHead, Matrix input, Matrix mask, Matrix dOutput) {
        Matrix output = multiHead.forward(input, mask);
        double loss = 0.0;
        for (int r = 0; r < output.rows(); r++) {
            for (int c = 0; c < output.cols(); c++) {
                loss += dOutput.get(r, c) * output.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenInput(
            MultiHeadAttention multiHead, Matrix input, Matrix mask, Matrix dOutput, int row, int col, double x) {
        double original = input.get(row, col);
        input.set(row, col, x);
        double loss = totalLoss(multiHead, input, mask, dOutput);
        input.set(row, col, original);
        return loss;
    }

    private static double lossGivenOutputProjection(
            MultiHeadAttention multiHead, Matrix outputProjection, Matrix input, Matrix mask, Matrix dOutput,
            int row, int col, double x) {
        double original = outputProjection.get(row, col);
        outputProjection.set(row, col, x);
        double loss = totalLoss(multiHead, input, mask, dOutput);
        outputProjection.set(row, col, original);
        return loss;
    }
}
