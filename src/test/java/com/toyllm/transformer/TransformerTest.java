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
import static org.junit.jupiter.api.Assertions.assertThrows;

class TransformerTest {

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
    void stackingTwoIdenticalBlocksMatchesApplyingTheBlockTwice() {
        Transformer transformer = new Transformer(new TransformerBlock[]{block(), block()});

        Matrix output = transformer.forward(X);

        // Verified independently in Python: run the same block's forward pass
        // twice, feeding block 1's output straight into block 2. See
        // Chapter 34's HTML for the full trace.
        assertEquals(2.16033492, output.get(0, 0), 1e-5);
        assertEquals(2.13487943, output.get(0, 1), 1e-5);
        assertEquals(1.98358533, output.get(0, 2), 1e-5);
        assertEquals(-0.00258627, output.get(0, 3), 1e-5);

        assertEquals(1.69933470, output.get(1, 0), 1e-5);
        assertEquals(3.63671625, output.get(1, 1), 1e-5);
        assertEquals(1.36892205, output.get(1, 2), 1e-5);
        assertEquals(3.82261316, output.get(1, 3), 1e-5);
    }

    @Test
    void aSingleBlockStackMatchesCallingThatBlockDirectly() {
        TransformerBlock singleBlock = block();
        Transformer transformer = new Transformer(new TransformerBlock[]{singleBlock});

        Matrix viaTransformer = transformer.forward(X);
        Matrix viaBlockDirectly = singleBlock.forward(X);

        for (int r = 0; r < X.rows(); r++) {
            for (int c = 0; c < X.cols(); c++) {
                assertEquals(viaBlockDirectly.get(r, c), viaTransformer.get(r, c), 1e-12);
            }
        }
    }

    @Test
    void rejectsAnEmptyStack() {
        assertThrows(IllegalArgumentException.class, () -> new Transformer(new TransformerBlock[0]));
    }

    @Test
    void backwardMatchesNumericalGradientsAcrossTwoStackedBlocks() {
        Transformer transformer = new Transformer(new TransformerBlock[]{block(), block()});
        Matrix input = X.copy();
        Matrix mask = CausalMask.create(3);
        Matrix dOutput = new Matrix(new double[][]{
                {0.1, -0.2, 0.3, 0.1},
                {-0.2, 0.1, -0.1, 0.4},
                {0.2, 0.2, -0.3, 0.1}
        });

        Matrix dInput = transformer.backward(input, mask, dOutput);

        for (int r = 0; r < input.rows(); r++) {
            for (int c = 0; c < input.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenInput(transformer, input, mask, dOutput, row, col, x), input.get(r, c));
                assertEquals(numerical, dInput.get(r, c), 1e-6);
            }
        }
    }

    private static double totalLoss(Transformer transformer, Matrix input, Matrix mask, Matrix dOutput) {
        Matrix output = transformer.forward(input, mask);
        double loss = 0.0;
        for (int r = 0; r < output.rows(); r++) {
            for (int c = 0; c < output.cols(); c++) {
                loss += dOutput.get(r, c) * output.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenInput(
            Transformer transformer, Matrix input, Matrix mask, Matrix dOutput, int row, int col, double x) {
        double original = input.get(row, col);
        input.set(row, col, x);
        double loss = totalLoss(transformer, input, mask, dOutput);
        input.set(row, col, original);
        return loss;
    }
}
