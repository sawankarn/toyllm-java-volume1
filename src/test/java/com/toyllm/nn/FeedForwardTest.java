package com.toyllm.nn;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class FeedForwardTest {

    private static final Matrix X = new Matrix(new double[][]{
            {1, 0, 1, 0},
            {0, 1, 0, 1}
    });

    private static Linear firstLayer() {
        // 3 outputs (hidden units) x 4 inputs
        return new Linear(new Matrix(new double[][]{
                {1, 0, 1, 0},
                {0, 1, 1, 0},
                {1, 1, 0, 1}
        }), new double[]{0.1, -0.1, 0.0});
    }

    private static Linear secondLayer() {
        // 4 outputs x 3 inputs (hidden units)
        return new Linear(new Matrix(new double[][]{
                {1, 0, 1},
                {0, 1, 0},
                {0, 1, 1},
                {1, 0, 0}
        }), new double[]{0.0, 0.0, 0.1, 0.0});
    }

    @Test
    void forwardMatchesTheHandCalculatedOutput() {
        FeedForward feedForward = new FeedForward(firstLayer(), secondLayer());

        Matrix output = feedForward.forward(X);

        // Verified independently in Python: see Chapter 31's HTML for the full trace.
        assertEquals(2.903861, output.get(0, 0), 1e-5);
        assertEquals(0.73422849, output.get(0, 1), 1e-5);
        assertEquals(1.67542048, output.get(0, 2), 1e-5);
        assertEquals(2.062669, output.get(0, 3), 1e-5);

        assertEquals(2.00858045, output.get(1, 0), 1e-5);
        assertEquals(0.73422849, output.get(1, 1), 1e-5);
        assertEquals(2.78882618, output.get(1, 2), 1e-5);
        assertEquals(0.05398275, output.get(1, 3), 1e-5);
    }

    @Test
    void outputShapeMatchesSecondLayersOutputSize() {
        FeedForward feedForward = new FeedForward(firstLayer(), secondLayer());

        Matrix output = feedForward.forward(X);

        assertEquals(2, output.rows());
        assertEquals(4, output.cols());
    }

    @Test
    void rejectsMismatchedLayerDimensions() {
        Linear first = new Linear(new Matrix(3, 4), new double[]{0, 0, 0}); // outputs 3 values
        Linear second = new Linear(new Matrix(5, 2), new double[]{0, 0, 0, 0, 0}); // expects 2 inputs

        assertThrows(IllegalArgumentException.class, () -> new FeedForward(first, second));
    }

    @Test
    void backwardMatchesNumericalGradientsForInput() {
        FeedForward feedForward = new FeedForward(firstLayer(), secondLayer());
        Matrix input = X.copy();
        Matrix dOutput = new Matrix(new double[][]{
                {0.3, -0.2, 0.1, 0.4},
                {-0.1, 0.2, -0.3, 0.2}
        });

        Matrix dInput = feedForward.backward(input, dOutput);

        for (int r = 0; r < input.rows(); r++) {
            for (int c = 0; c < input.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenInput(feedForward, input, dOutput, row, col, x), input.get(r, c));
                assertEquals(numerical, dInput.get(r, c), 1e-6);
            }
        }
    }

    private static double totalLoss(FeedForward feedForward, Matrix input, Matrix dOutput) {
        Matrix output = feedForward.forward(input);
        double loss = 0.0;
        for (int r = 0; r < output.rows(); r++) {
            for (int c = 0; c < output.cols(); c++) {
                loss += dOutput.get(r, c) * output.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenInput(
            FeedForward feedForward, Matrix input, Matrix dOutput, int row, int col, double x) {
        double original = input.get(row, col);
        input.set(row, col, x);
        double loss = totalLoss(feedForward, input, dOutput);
        input.set(row, col, original);
        return loss;
    }
}
