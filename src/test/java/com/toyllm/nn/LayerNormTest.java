package com.toyllm.nn;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LayerNormTest {

    @Test
    void normalizesARowToZeroMeanAndUnitVarianceWithIdentityAffine() {
        LayerNorm layerNorm = LayerNorm.identity(4);
        Matrix input = new Matrix(new double[][]{{1, 2, 3, 4}});

        Matrix output = layerNorm.forward(input);

        // Verified independently: mean=2.5, variance=1.25.
        assertEquals(-1.34163542, output.get(0, 0), 1e-6);
        assertEquals(-0.44721181, output.get(0, 1), 1e-6);
        assertEquals(0.44721181, output.get(0, 2), 1e-6);
        assertEquals(1.34163542, output.get(0, 3), 1e-6);
    }

    @Test
    void appliesLearnedGammaAndBetaAfterNormalizing() {
        LayerNorm layerNorm = new LayerNorm(
                new double[]{2.0, 1.0, 0.5, 1.0},
                new double[]{0.1, 0.0, 0.0, -0.1});
        Matrix input = new Matrix(new double[][]{{1, 2, 3, 4}});

        Matrix output = layerNorm.forward(input);

        assertEquals(-2.58327084, output.get(0, 0), 1e-6);
        assertEquals(-0.44721181, output.get(0, 1), 1e-6);
        assertEquals(0.2236059, output.get(0, 2), 1e-6);
        assertEquals(1.24163542, output.get(0, 3), 1e-6);
    }

    @Test
    void normalizesEveryRowIndependently() {
        LayerNorm layerNorm = LayerNorm.identity(4);
        Matrix input = new Matrix(new double[][]{
                {1, 2, 3, 4},
                {10, 20, 30, 40}
        });

        Matrix output = layerNorm.forward(input);

        // Both rows have the same relative shape, so normalization
        // should produce nearly the identical result for each, despite the
        // second row's values being ten times larger. A tiny difference
        // remains because epsilon is a fixed absolute value, not scaled to
        // each row's own variance.
        for (int c = 0; c < 4; c++) {
            assertEquals(output.get(0, c), output.get(1, c), 1e-4);
        }
    }

    @Test
    void rejectsMismatchedGammaAndBetaLengths() {
        assertThrows(IllegalArgumentException.class,
                () -> new LayerNorm(new double[]{1, 1}, new double[]{0, 0, 0}));
    }

    @Test
    void backwardMatchesNumericalGradientsForInputGammaAndBeta() {
        LayerNorm layerNorm = new LayerNorm(
                new double[]{2.0, 1.0, 0.5, 1.0},
                new double[]{0.1, 0.0, 0.0, -0.1});
        Matrix input = new Matrix(new double[][]{
                {1, 2, 3, 4},
                {0.5, -1.0, 2.0, 1.5}
        });
        Matrix dOutput = new Matrix(new double[][]{
                {0.3, -0.2, 0.5, 0.1},
                {-0.4, 0.2, 0.1, 0.3}
        });

        Matrix dInput = layerNorm.backward(input, dOutput);

        for (int r = 0; r < input.rows(); r++) {
            for (int c = 0; c < input.cols(); c++) {
                final int row = r;
                final int col = c;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenInput(layerNorm, input, dOutput, row, col, x), input.get(r, c));
                assertEquals(numerical, dInput.get(r, c), 1e-6);
            }
        }

        double[] gamma = layerNorm.gamma();
        for (int i = 0; i < gamma.length; i++) {
            final int index = i;
            double numerical = NumericalGradient.estimate(
                    x -> lossGivenGamma(layerNorm, input, dOutput, index, x), gamma[i]);
            assertEquals(numerical, layerNorm.gammaGradients()[i], 1e-6);
        }

        double[] beta = layerNorm.beta();
        for (int i = 0; i < beta.length; i++) {
            final int index = i;
            double numerical = NumericalGradient.estimate(
                    x -> lossGivenBeta(layerNorm, input, dOutput, index, x), beta[i]);
            assertEquals(numerical, layerNorm.betaGradients()[i], 1e-6);
        }
    }

    private static double totalLoss(LayerNorm layerNorm, Matrix input, Matrix dOutput) {
        Matrix output = layerNorm.forward(input);
        double loss = 0.0;
        for (int r = 0; r < output.rows(); r++) {
            for (int c = 0; c < output.cols(); c++) {
                loss += dOutput.get(r, c) * output.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenInput(LayerNorm layerNorm, Matrix input, Matrix dOutput, int row, int col, double x) {
        double original = input.get(row, col);
        input.set(row, col, x);
        double loss = totalLoss(layerNorm, input, dOutput);
        input.set(row, col, original);
        return loss;
    }

    private static double lossGivenGamma(LayerNorm layerNorm, Matrix input, Matrix dOutput, int index, double x) {
        double original = layerNorm.gamma()[index];
        layerNorm.gamma()[index] = x;
        double loss = totalLoss(layerNorm, input, dOutput);
        layerNorm.gamma()[index] = original;
        return loss;
    }

    private static double lossGivenBeta(LayerNorm layerNorm, Matrix input, Matrix dOutput, int index, double x) {
        double original = layerNorm.beta()[index];
        layerNorm.beta()[index] = x;
        double loss = totalLoss(layerNorm, input, dOutput);
        layerNorm.beta()[index] = original;
        return loss;
    }
}
