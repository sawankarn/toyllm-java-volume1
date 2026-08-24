package com.toyllm.transformer;

import com.toyllm.attention.CausalMask;
import com.toyllm.attention.MultiHeadAttention;
import com.toyllm.attention.SelfAttention;
import com.toyllm.nn.FeedForward;
import com.toyllm.nn.LayerNorm;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class TransformerBlockTest {

    private static final Matrix X = new Matrix(new double[][]{
            {1, 0, 1, 0},
            {0, 1, 0, 1},
            {1, 1, 0, 0}
    });

    private static TransformerBlock block() {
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
        MultiHeadAttention attention = new MultiHeadAttention(new SelfAttention[]{head1, head2}, outputProjection);

        Linear firstLayer = new Linear(new Matrix(new double[][]{
                {1, 0, 1, 0},
                {0, 1, 0, 1},
                {1, 0, 0, 1},
                {0, 1, 1, 0}
        }), new double[]{0.05, -0.05, 0.0, 0.1});
        Linear secondLayer = new Linear(new Matrix(new double[][]{
                {1, 0, 1, 0},
                {0, 1, 1, 0},
                {1, 1, 0, 0},
                {0, 0, 1, 1}
        }), new double[]{0.0, 0.1, 0.0, -0.1});
        FeedForward feedForward = new FeedForward(firstLayer, secondLayer);

        return new TransformerBlock(LayerNorm.identity(4), attention, LayerNorm.identity(4), feedForward);
    }

    @Test
    void forwardMatchesTheHandCalculatedTransformerBlockOutput() {
        TransformerBlock block = block();

        Matrix output = block.forward(X);

        // Verified independently in Python: see Chapter 33's HTML for the full trace.
        assertEquals(1.47108318, output.get(0, 0), 1e-5);
        assertEquals(1.80342725, output.get(0, 1), 1e-5);
        assertEquals(1.63689693, output.get(0, 2), 1e-5);
        assertEquals(-0.57847666, output.get(0, 3), 1e-5);

        assertEquals(0.94186895, output.get(1, 0), 1e-5);
        assertEquals(0.93203901, output.get(1, 1), 1e-5);
        assertEquals(0.54127067, output.get(1, 2), 1e-5);
        assertEquals(3.85170453, output.get(1, 3), 1e-5);
    }

    @Test
    void outputShapeAlwaysMatchesInputShape() {
        SelfAttention head = new SelfAttention(
                new Matrix(4, 4), new Matrix(4, 4), new Matrix(4, 4));
        MultiHeadAttention attention = new MultiHeadAttention(
                new SelfAttention[]{head}, new Matrix(4, 4));
        FeedForward feedForward = new FeedForward(
                new Linear(new Matrix(4, 4), new double[4]),
                new Linear(new Matrix(4, 4), new double[4]));

        TransformerBlock block = new TransformerBlock(
                LayerNorm.identity(4), attention, LayerNorm.identity(4), feedForward);

        Matrix output = block.forward(X);

        assertEquals(X.rows(), output.rows());
        assertEquals(X.cols(), output.cols());
    }

    @Test
    void backwardMatchesNumericalGradientsForInput() {
        TransformerBlock block = block();
        Matrix input = X.copy();
        Matrix mask = CausalMask.create(3);
        Matrix dOutput = new Matrix(new double[][]{
                {0.2, -0.1, 0.3, -0.2},
                {-0.3, 0.2, 0.1, 0.4},
                {0.1, 0.1, -0.2, 0.3}
        });

        Matrix dInput = block.backward(input, mask, dOutput);

        for (int r = 0; r < input.rows(); r++) {
            for (int c = 0; c < input.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenInput(block, input, mask, dOutput, row, col, x), input.get(r, c));
                assertEquals(numerical, dInput.get(r, c), 1e-6);
            }
        }
    }

    private static double totalLoss(TransformerBlock block, Matrix input, Matrix mask, Matrix dOutput) {
        Matrix output = block.forward(input, mask);
        double loss = 0.0;
        for (int r = 0; r < output.rows(); r++) {
            for (int c = 0; c < output.cols(); c++) {
                loss += dOutput.get(r, c) * output.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenInput(
            TransformerBlock block, Matrix input, Matrix mask, Matrix dOutput, int row, int col, double x) {
        double original = input.get(row, col);
        input.set(row, col, x);
        double loss = totalLoss(block, input, mask, dOutput);
        input.set(row, col, original);
        return loss;
    }
}
