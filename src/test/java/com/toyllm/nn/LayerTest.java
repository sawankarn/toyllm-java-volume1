package com.toyllm.nn;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LayerTest {

    @Test
    void forwardRunsEveryNeuronAgainstTheSameInput() {
        Neuron passThroughHigh = new Neuron(new double[]{100, 100}, -50);  // ~1 whenever any input is 1
        Neuron alwaysLow = new Neuron(new double[]{0, 0}, -100);           // ~0 regardless of input

        Layer layer = new Layer(passThroughHigh, alwaysLow);

        double[] outputs = layer.forward(new double[]{1, 0});

        assertEquals(1.0, outputs[0], 0.01);
        assertEquals(0.0, outputs[1], 0.01);
    }

    @Test
    void rejectsAnEmptyLayer() {
        assertThrows(IllegalArgumentException.class, Layer::new);
    }
}
