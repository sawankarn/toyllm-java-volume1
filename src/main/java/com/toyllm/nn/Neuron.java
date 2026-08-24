package com.toyllm.nn;

import com.toyllm.tensor.Vectors;

/**
 * A single sigmoid neuron: a weighted sum of its inputs (Chapter 6's dot
 * product), plus a bias, passed through sigmoid (Chapter 8). Trainable by
 * gradient descent, using the chain rule worked out by hand -- the same
 * mechanism Chapter 14 generalizes into backpropagation across many layers.
 */
public class Neuron {

    private final double[] weights;
    private double bias;

    public Neuron(double[] initialWeights, double initialBias) {
        this.weights = initialWeights.clone();
        this.bias = initialBias;
    }

    public double[] weights() {
        return weights.clone();
    }

    public double bias() {
        return bias;
    }

    /**
     * Overwrites a single weight directly -- used by Chapter 14's gradient
     * checking to probe how the network's loss changes as one weight moves,
     * without needing to rebuild the whole network for each probe.
     */
    public void setWeight(int index, double value) {
        weights[index] = value;
    }

    /**
     * Applies an externally-computed gradient signal directly, without
     * recomputing it -- the primitive Chapter 14's network-wide
     * backpropagation uses once it has already worked out, layer by layer,
     * how much each neuron contributed to the loss.
     *
     * @param inputs       this neuron's inputs for the example being trained on
     * @param delta        dLoss/dZ for this neuron on this example -- already
     *                     combines how wrong the output was with how sensitive
     *                     the activation function is at that point
     * @param learningRate step size
     */
    public void applyGradient(double[] inputs, double delta, double learningRate) {
        for (int j = 0; j < weights.length; j++) {
            weights[j] -= learningRate * delta * inputs[j];
        }
        bias -= learningRate * delta;
    }

    public double weightedSum(double[] inputs) {
        return Vectors.dotProduct(weights, inputs) + bias;
    }

    public double predict(double[] inputs) {
        return Activations.sigmoid(weightedSum(inputs));
    }

    /**
     * One epoch of batch gradient descent over the whole dataset. For each
     * example, the chain rule connects the loss to every weight:
     *
     * <pre>
     * output = sigmoid(weightedSum)
     * dLoss/dOutput   = 2 * (output - target)              // Chapter 9's MSE gradient
     * dOutput/dZ      = output * (1 - output)               // sigmoid's own derivative
     * dZ/dWeight_i    = input_i                              // weightedSum is linear in each weight
     * dLoss/dWeight_i = dLoss/dOutput * dOutput/dZ * input_i // chain rule
     * </pre>
     *
     * @return the mean squared error loss measured before this epoch's update
     */
    public double trainOneEpoch(double[][] inputs, double[] targets, double learningRate) {
        if (inputs.length != targets.length || inputs.length == 0) {
            throw new IllegalArgumentException("inputs and targets must be the same non-zero length");
        }

        double[] weightGradientSum = new double[weights.length];
        double biasGradientSum = 0.0;
        double lossSum = 0.0;

        for (int i = 0; i < inputs.length; i++) {
            double output = predict(inputs[i]);
            double error = output - targets[i];
            lossSum += error * error;

            double dLossDOutput = 2 * error;
            double dOutputDZ = Activations.sigmoidDerivativeFromOutput(output);
            double dLossDZ = dLossDOutput * dOutputDZ;

            for (int j = 0; j < weights.length; j++) {
                weightGradientSum[j] += dLossDZ * inputs[i][j];
            }
            biasGradientSum += dLossDZ;
        }

        int n = inputs.length;
        for (int j = 0; j < weights.length; j++) {
            weights[j] -= learningRate * weightGradientSum[j] / n;
        }
        bias -= learningRate * biasGradientSum / n;

        return lossSum / n;
    }
}
