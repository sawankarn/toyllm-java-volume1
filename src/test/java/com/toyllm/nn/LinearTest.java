package com.toyllm.nn;

import com.toyllm.tensor.Matrix;
import com.toyllm.tensor.Vectors;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LinearTest {

    @Test
    void forwardComputesWeightsTimesInputPlusBiasPerOutput() {
        Matrix weights = new Matrix(new double[][]{
                {1, 2},
                {0, 1}
        });
        Linear layer = new Linear(weights, new double[]{0.5, -1.0});

        double[] output = layer.forward(new double[]{3, 4});

        // output[0] = (1*3 + 2*4) + 0.5 = 11.5
        // output[1] = (0*3 + 1*4) - 1.0 = 3.0
        assertEquals(11.5, output[0], 1e-9);
        assertEquals(3.0, output[1], 1e-9);
    }

    @Test
    void rejectsMismatchedWeightsAndBiasShapes() {
        Matrix weights = new Matrix(2, 3);

        assertThrows(IllegalArgumentException.class, () -> new Linear(weights, new double[]{1.0}));
    }

    @Test
    void applyGradientMovesEachWeightAgainstItsOwnGradientTerm() {
        Matrix weights = new Matrix(new double[][]{{1.0}});
        Linear layer = new Linear(weights, new double[]{0.0});

        layer.forward(new double[]{2.0});
        layer.applyGradient(new double[]{2.0}, new double[]{0.5}, 0.1);

        // weight -= learningRate * delta * input = 1.0 - 0.1*0.5*2.0 = 0.9
        assertEquals(0.9, layer.weightsRow(0)[0], 1e-9);
        // bias -= learningRate * delta = 0.0 - 0.1*0.5 = -0.05
        assertEquals(-0.05, layer.bias(0), 1e-9);
    }

    @Test
    void backwardMatchesNumericalGradientsForInputWeightsAndBias() {
        Matrix weights = new Matrix(new double[][]{
                {1.0, -2.0, 0.5},
                {0.3, 0.7, -1.1}
        });
        Linear layer = new Linear(weights, new double[]{0.2, -0.4});
        double[] input = {1.5, -0.5, 2.0};
        // An arbitrary upstream gradient, as if this Linear sat in the
        // middle of a larger network -- treating it as fixed makes
        // loss = dot(dOutput, output) a genuine scalar function whose
        // gradient with respect to every input/weight/bias equals exactly
        // what backward() should report.
        double[] dOutput = {0.7, -1.3};

        double[] dInput = layer.backward(input, dOutput);

        for (int j = 0; j < input.length; j++) {
            final int col = j;
            double numerical = NumericalGradient.estimate(
                    x -> lossGivenInput(layer, input, dOutput, col, x), input[j]);
            assertEquals(numerical, dInput[j], 1e-6);
        }

        for (int i = 0; i < weights.rows(); i++) {
            for (int j = 0; j < weights.cols(); j++) {
                final int row = i;
                final int col = j;
                double numerical = NumericalGradient.estimate(
                        x -> lossGivenWeight(layer, weights, input, dOutput, row, col, x),
                        weights.get(i, j));
                assertEquals(numerical, layer.weightGradients().get(i, j), 1e-6);
            }
        }

        for (int i = 0; i < layer.outputSize(); i++) {
            final int index = i;
            double numerical = NumericalGradient.estimate(
                    x -> lossGivenBias(layer, input, dOutput, index, x), layer.bias(i));
            assertEquals(numerical, layer.biasGradients()[i], 1e-6);
        }
    }

    private static double lossGivenInput(Linear layer, double[] input, double[] dOutput, int col, double x) {
        double[] perturbed = input.clone();
        perturbed[col] = x;
        return Vectors.dotProduct(dOutput, layer.forward(perturbed));
    }

    private static double lossGivenWeight(
            Linear layer, Matrix weights, double[] input, double[] dOutput, int row, int col, double x) {
        double original = weights.get(row, col);
        weights.set(row, col, x);
        double loss = Vectors.dotProduct(dOutput, layer.forward(input));
        weights.set(row, col, original);
        return loss;
    }

    private static double lossGivenBias(Linear layer, double[] input, double[] dOutput, int index, double x) {
        double original = layer.bias(index);
        layer.biasArray()[index] = x;
        double loss = Vectors.dotProduct(dOutput, layer.forward(input));
        layer.biasArray()[index] = original;
        return loss;
    }
}
