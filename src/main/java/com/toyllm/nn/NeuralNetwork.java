package com.toyllm.nn;

import java.util.ArrayList;
import java.util.List;

/**
 * An ordered stack of {@link Layer}s: Chapter 12's Input -&gt; Hidden Layer(s)
 * -&gt; Output Layer structure. {@link #forward} runs a plain forward pass;
 * {@link #trainOneExample} implements backpropagation (Chapter 14) by
 * running the same forward pass, then walking the layers backward to work
 * out how much each neuron contributed to the final error.
 */
public class NeuralNetwork {

    private final Layer[] layers;

    public NeuralNetwork(Layer... layers) {
        if (layers.length == 0) {
            throw new IllegalArgumentException("A network must have at least one layer");
        }
        this.layers = layers;
    }

    public Layer[] layers() {
        return layers.clone();
    }

    public double[] forward(double[] input) {
        List<double[]> activations = forwardWithIntermediates(input);
        return activations.get(activations.size() - 1);
    }

    /**
     * Runs the forward pass and returns every layer's output along the way,
     * starting with the raw input itself: {@code [input, layer0Output,
     * layer1Output, ...]}. Chapter 13 uses this to trace a forward pass step
     * by step; Chapter 14's backpropagation uses it as the cache of
     * activations the chain rule needs at every layer.
     */
    public List<double[]> forwardWithIntermediates(double[] input) {
        List<double[]> activations = new ArrayList<>();
        activations.add(input);

        double[] current = input;
        for (Layer layer : layers) {
            current = layer.forward(current);
            activations.add(current);
        }
        return activations;
    }

    /**
     * One step of backpropagation, on one training example. Computes, for
     * every neuron in every layer, dLoss/dZ ("delta") by working backward
     * from the output layer's error, then applies each neuron's gradient
     * immediately (online/stochastic gradient descent -- Chapter 14 explains
     * why this chapter uses one example at a time rather than a full-batch
     * average).
     *
     * @return the mean squared error loss for this example, measured before
     * this step's update
     */
    public double trainOneExample(double[] input, double[] targets, double learningRate) {
        List<double[]> activations = forwardWithIntermediates(input);
        double[] output = activations.get(activations.size() - 1);

        if (output.length != targets.length) {
            throw new IllegalArgumentException(
                    "Network has " + output.length + " outputs but " + targets.length + " targets were given");
        }

        double[][] deltasByLayer = new double[layers.length][];

        double lossSum = 0.0;
        double[] outputDeltas = new double[output.length];
        for (int k = 0; k < output.length; k++) {
            double error = output[k] - targets[k];
            lossSum += error * error;
            double dLossDOutput = 2.0 * error / output.length;
            double dOutputDZ = Activations.sigmoidDerivativeFromOutput(output[k]);
            outputDeltas[k] = dLossDOutput * dOutputDZ;
        }
        deltasByLayer[layers.length - 1] = outputDeltas;

        for (int l = layers.length - 2; l >= 0; l--) {
            Neuron[] nextLayerNeurons = layers[l + 1].neurons();
            double[] nextDeltas = deltasByLayer[l + 1];
            double[] thisLayerOutputs = activations.get(l + 1);

            double[] deltas = new double[layers[l].size()];
            for (int j = 0; j < deltas.length; j++) {
                double propagatedError = 0.0;
                for (int k = 0; k < nextLayerNeurons.length; k++) {
                    propagatedError += nextDeltas[k] * nextLayerNeurons[k].weights()[j];
                }
                deltas[j] = propagatedError * Activations.sigmoidDerivativeFromOutput(thisLayerOutputs[j]);
            }
            deltasByLayer[l] = deltas;
        }

        for (int l = 0; l < layers.length; l++) {
            double[] layerInput = activations.get(l);
            Neuron[] neurons = layers[l].neurons();
            for (int j = 0; j < neurons.length; j++) {
                neurons[j].applyGradient(layerInput, deltasByLayer[l][j], learningRate);
            }
        }

        return lossSum / output.length;
    }
}
