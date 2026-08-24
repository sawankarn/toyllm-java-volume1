package com.toyllm.nn;

import com.toyllm.tensor.Matrix;
import com.toyllm.tensor.Vectors;
import com.toyllm.training.Adam;

/**
 * A linear (fully-connected) layer: {@code output = weights * input + bias}.
 * No activation function is applied here -- that's a separate, composable
 * step (Chapter 8's {@link Activations}), matching how Part VIII's
 * transformer blocks separate a linear projection from whatever
 * nonlinearity follows it.
 */
public class Linear {

    private final Matrix weights;
    private final double[] bias;

    private final Matrix weightGradients;
    private final double[] biasGradients;
    private final Matrix weightMoment1;
    private final Matrix weightMoment2;
    private final double[] biasMoment1;
    private final double[] biasMoment2;

    public Linear(Matrix weights, double[] bias) {
        if (weights.rows() != bias.length) {
            throw new IllegalArgumentException(
                    "weights has " + weights.rows() + " output rows but bias has " + bias.length + " entries");
        }
        this.weights = weights;
        this.bias = bias.clone();

        this.weightGradients = new Matrix(weights.rows(), weights.cols());
        this.biasGradients = new double[bias.length];
        this.weightMoment1 = new Matrix(weights.rows(), weights.cols());
        this.weightMoment2 = new Matrix(weights.rows(), weights.cols());
        this.biasMoment1 = new double[bias.length];
        this.biasMoment2 = new double[bias.length];
    }

    public int inputSize() {
        return weights.cols();
    }

    public int outputSize() {
        return weights.rows();
    }

    public double[] weightsRow(int outputIndex) {
        return weights.row(outputIndex);
    }

    /** The live weight matrix, not a copy -- lets Chapter 37's optimizer update it in place. */
    public Matrix weights() {
        return weights;
    }

    /** The live bias array, not a copy -- lets Chapter 37's optimizer update it in place. */
    public double[] biasArray() {
        return bias;
    }

    public double bias(int outputIndex) {
        return bias[outputIndex];
    }

    public double[] forward(double[] input) {
        double[] output = new double[weights.rows()];
        for (int i = 0; i < output.length; i++) {
            output[i] = Vectors.dotProduct(weights.row(i), input) + bias[i];
        }
        return output;
    }

    /**
     * Applies a pre-computed gradient signal directly, one entry per output
     * -- the same "already know the delta, just apply it" primitive as
     * {@link Neuron#applyGradient}, generalized from one neuron to a whole
     * layer's worth of them sharing one weight matrix.
     *
     * @param input        this layer's input for the example being trained on
     * @param dLossDOutput dLoss/dOutput_i for every output i
     * @param learningRate step size
     */
    public void applyGradient(double[] input, double[] dLossDOutput, double learningRate) {
        for (int i = 0; i < weights.rows(); i++) {
            for (int j = 0; j < weights.cols(); j++) {
                weights.set(i, j, weights.get(i, j) - learningRate * dLossDOutput[i] * input[j]);
            }
            bias[i] -= learningRate * dLossDOutput[i];
        }
    }

    /**
     * The backward half of {@code output = weights * input + bias}, for
     * training via {@link Adam} rather than the plain SGD update above.
     * Given {@code dLoss/dOutput}, returns {@code dLoss/dInput} (so the
     * gradient can keep flowing backward into whatever produced this
     * layer's input) and <em>accumulates</em> {@code dLoss/dWeights} and
     * {@code dLoss/dBias} internally, ready for {@link #applyAccumulatedGradients}.
     *
     * @param input   this layer's input for the example being trained on
     * @param dOutput dLoss/dOutput_i for every output i
     * @return dLoss/dInput_j for every input j
     */
    public double[] backward(double[] input, double[] dOutput) {
        double[] dInput = new double[weights.cols()];
        for (int i = 0; i < weights.rows(); i++) {
            double dOut = dOutput[i];
            for (int j = 0; j < weights.cols(); j++) {
                dInput[j] += dOut * weights.get(i, j);
                weightGradients.set(i, j, weightGradients.get(i, j) + dOut * input[j]);
            }
            biasGradients[i] += dOut;
        }
        return dInput;
    }

    /** Clears every accumulated gradient -- called at the start of each training step. */
    public void zeroGradients() {
        for (int i = 0; i < weights.rows(); i++) {
            for (int j = 0; j < weights.cols(); j++) {
                weightGradients.set(i, j, 0.0);
            }
            biasGradients[i] = 0.0;
        }
    }

    /** The live weight-gradient accumulator, not a copy -- exposed for gradient-check tests. */
    public Matrix weightGradients() {
        return weightGradients;
    }

    /** The live bias-gradient accumulator, not a copy -- exposed for gradient-check tests. */
    public double[] biasGradients() {
        return biasGradients;
    }

    /**
     * Averages this step's accumulated gradients over {@code batchSize}
     * examples and applies one Adam update to {@code weights} and
     * {@code bias}, using this layer's own persistent moment estimates.
     */
    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        Matrix averagedWeightGradients = new Matrix(weights.rows(), weights.cols());
        for (int i = 0; i < weights.rows(); i++) {
            for (int j = 0; j < weights.cols(); j++) {
                averagedWeightGradients.set(i, j, weightGradients.get(i, j) / batchSize);
            }
        }
        double[] averagedBiasGradients = new double[bias.length];
        for (int i = 0; i < bias.length; i++) {
            averagedBiasGradients[i] = biasGradients[i] / batchSize;
        }

        adam.update(weights, averagedWeightGradients, weightMoment1, weightMoment2, timestep);
        adam.update(bias, averagedBiasGradients, biasMoment1, biasMoment2, timestep);
    }
}
