package com.toyllm.ch10;

import com.toyllm.nn.Activations;
import com.toyllm.tensor.Vectors;

/**
 * A single, hand-walked neuron forward pass, composed entirely from Part
 * II's existing tools -- Chapter 6's dot product and Chapter 8's sigmoid.
 * Nothing here learns anything; there is no trainable class yet. That's
 * Chapter 11's job, once every piece of this computation has a name.
 */
public final class NeuronForwardPassDemo {

    private NeuronForwardPassDemo() {
    }

    /**
     * inputs -> weighted sum (dot product + bias) -> activation -> output.
     */
    public static double forwardPass(double[] inputs, double[] weights, double bias) {
        double weightedSum = Vectors.dotProduct(inputs, weights) + bias;
        return Activations.sigmoid(weightedSum);
    }
}
