package com.toyllm.nn;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class ActivationsTest {

    @Test
    void sigmoidOfZeroIsExactlyOneHalf() {
        assertEquals(0.5, Activations.sigmoid(0.0), 1e-9);
    }

    @Test
    void sigmoidSaturatesTowardZeroAndOneAtTheExtremes() {
        assertEquals(0.0, Activations.sigmoid(-20.0), 1e-6);
        assertEquals(1.0, Activations.sigmoid(20.0), 1e-6);
    }

    @Test
    void sigmoidDerivativeAtItsMidpointIsExactlyOneQuarter() {
        double output = Activations.sigmoid(0.0);

        assertEquals(0.25, Activations.sigmoidDerivativeFromOutput(output), 1e-9);
    }

    @Test
    void sigmoidDerivativeApproachesZeroAtTheExtremes() {
        assertEquals(0.0, Activations.sigmoidDerivativeFromOutput(Activations.sigmoid(20.0)), 1e-6);
        assertEquals(0.0, Activations.sigmoidDerivativeFromOutput(Activations.sigmoid(-20.0)), 1e-6);
    }

    @Test
    void reluPassesThroughPositiveValuesAndZerosOutNegativeOnes() {
        assertEquals(2.0, Activations.relu(2.0), 1e-9);
        assertEquals(0.0, Activations.relu(-2.0), 1e-9);
        assertEquals(0.0, Activations.relu(0.0), 1e-9);
    }

    @Test
    void geluAtZeroIsZero() {
        assertEquals(0.0, Activations.gelu(0.0), 1e-9);
    }

    @Test
    void geluApproximatesReluForLargePositiveInputs() {
        assertEquals(5.0, Activations.gelu(5.0), 0.01);
    }

    @Test
    void softmaxOfKnownLogitsMatchesHandCalculation() {
        double[] probabilities = Activations.softmax(new double[]{1.0, 2.0, 3.0});

        assertEquals(0.0900, probabilities[0], 1e-4);
        assertEquals(0.2447, probabilities[1], 1e-4);
        assertEquals(0.6652, probabilities[2], 1e-4);
    }

    @Test
    void softmaxAlwaysSumsToOne() {
        double[] probabilities = Activations.softmax(new double[]{5.0, -3.0, 0.0, 2.0});

        double sum = 0.0;
        for (double p : probabilities) {
            sum += p;
        }
        assertEquals(1.0, sum, 1e-9);
    }

    @Test
    void softmaxOfEqualLogitsIsUniform() {
        double[] probabilities = Activations.softmax(new double[]{4.0, 4.0, 4.0, 4.0});

        for (double p : probabilities) {
            assertEquals(0.25, p, 1e-9);
        }
    }

    @Test
    void softmaxDoesNotOverflowOnLargeLogits() {
        double[] probabilities = Activations.softmax(new double[]{1000.0, 1000.0});

        assertEquals(0.5, probabilities[0], 1e-9);
        assertEquals(0.5, probabilities[1], 1e-9);
    }
}
