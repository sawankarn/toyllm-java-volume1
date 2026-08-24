package com.toyllm.nn;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NeuronTest {

    private static final double[][] GATE_INPUTS = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};

    @Test
    void weightedSumIsTheDotProductOfWeightsAndInputsPlusBias() {
        Neuron neuron = new Neuron(new double[]{0.5, -0.6}, 0.1);

        // (1*0.5) + (0*-0.6) + 0.1 = 0.6
        assertEquals(0.6, neuron.weightedSum(new double[]{1, 0}), 1e-9);
    }

    @Test
    void predictAppliesSigmoidToTheWeightedSum() {
        Neuron neuron = new Neuron(new double[]{0.5, -0.6}, 0.1);

        assertEquals(Activations.sigmoid(0.6), neuron.predict(new double[]{1, 0}), 1e-9);
    }

    @Test
    void trainingOnTheAndGateConvergesToCorrectlySeparatedPredictions() {
        Neuron neuron = new Neuron(new double[]{0.1, -0.2}, 0.0);
        double[] andTargets = {0, 0, 0, 1};

        double loss = Double.NaN;
        for (int epoch = 0; epoch < 2000; epoch++) {
            loss = neuron.trainOneEpoch(GATE_INPUTS, andTargets, 0.5);
        }

        assertTrue(loss < 0.01, "AND is linearly separable -- loss should collapse close to zero");
        assertTrue(neuron.predict(new double[]{1, 1}) > 0.5, "(1,1) should predict true");
        assertTrue(neuron.predict(new double[]{0, 0}) < 0.5, "(0,0) should predict false");
        assertTrue(neuron.predict(new double[]{0, 1}) < 0.5, "(0,1) should predict false");
        assertTrue(neuron.predict(new double[]{1, 0}) < 0.5, "(1,0) should predict false");
    }

    @Test
    void trainingOnTheXorGateFailsToSeparateBecauseItIsNotLinearlySeparable() {
        Neuron neuron = new Neuron(new double[]{0.1, -0.2}, 0.0);
        double[] xorTargets = {0, 1, 1, 0};

        double loss = Double.NaN;
        for (int epoch = 0; epoch < 2000; epoch++) {
            loss = neuron.trainOneEpoch(GATE_INPUTS, xorTargets, 0.5);
        }

        // A single neuron collapses toward predicting 0.5 for every XOR
        // input -- the best it can do when no straight line separates the
        // true and false cases. Loss floors at 0.25 (the variance of a
        // constant 0.5 prediction against targets 0/1/1/0), not near zero.
        assertEquals(0.25, loss, 0.01);
        for (double[] input : GATE_INPUTS) {
            assertEquals(0.5, neuron.predict(input), 0.02);
        }
    }

    @Test
    void rejectsMismatchedInputAndTargetLengths() {
        Neuron neuron = new Neuron(new double[]{0.1, 0.1}, 0.0);

        assertThrows(IllegalArgumentException.class,
                () -> neuron.trainOneEpoch(new double[][]{{0, 0}}, new double[]{0, 1}, 0.1));
    }
}
