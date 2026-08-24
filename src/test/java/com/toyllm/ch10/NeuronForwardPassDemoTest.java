package com.toyllm.ch10;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class NeuronForwardPassDemoTest {

    @Test
    void forwardPassMatchesHandCalculation() {
        double[] inputs = {1, 0};
        double[] weights = {0.5, -0.6};
        double bias = 0.1;

        // weightedSum = (1*0.5) + (0*-0.6) + 0.1 = 0.6
        // sigmoid(0.6) ~= 0.6457
        double output = NeuronForwardPassDemo.forwardPass(inputs, weights, bias);

        assertEquals(0.6457, output, 1e-4);
    }
}
