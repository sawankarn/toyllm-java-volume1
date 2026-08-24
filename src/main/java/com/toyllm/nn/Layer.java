package com.toyllm.nn;

/**
 * An ordered group of {@link Neuron}s that all see the same input and
 * produce one output value each -- Chapter 12's "hidden layer" or "output
 * layer."
 */
public class Layer {

    private final Neuron[] neurons;

    public Layer(Neuron... neurons) {
        if (neurons.length == 0) {
            throw new IllegalArgumentException("A layer must have at least one neuron");
        }
        this.neurons = neurons;
    }

    public int size() {
        return neurons.length;
    }

    public Neuron[] neurons() {
        return neurons.clone();
    }

    public double[] forward(double[] inputs) {
        double[] outputs = new double[neurons.length];
        for (int i = 0; i < neurons.length; i++) {
            outputs[i] = neurons[i].predict(inputs);
        }
        return outputs;
    }
}
