package com.toyllm.training;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class AdamTest {

    @Test
    void twoStepsOnAScalarParameterMatchTheHandComputedUpdateRule() {
        Adam adam = new Adam(0.1, 0.9, 0.999, 1e-8);
        double[] param = {1.0};
        double[] m = {0.0};
        double[] v = {0.0};

        // Verified independently in Python: see Chapter 37's HTML for the full trace.
        adam.update(param, new double[]{0.5}, m, v, 1);
        assertEquals(0.9000000020, param[0], 1e-9);

        adam.update(param, new double[]{0.3}, m, v, 2);
        assertEquals(0.8042509867, param[0], 1e-8);
    }

    @Test
    void theFirstStepMovesByAlmostExactlyTheLearningRateRegardlessOfGradientMagnitude() {
        Adam adam = new Adam(0.1);

        double[] smallGradientParam = {1.0};
        adam.update(smallGradientParam, new double[]{0.1}, new double[]{0.0}, new double[]{0.0}, 1);

        double[] largeGradientParam = {1.0};
        adam.update(largeGradientParam, new double[]{5.0}, new double[]{0.0}, new double[]{0.0}, 1);

        // On step 1, starting from m=v=0, bias correction exactly recovers
        // mHat=gradient and vHat=gradient^2 -- so the update reduces to
        // lr * g / (|g| + epsilon), which is almost exactly lr * sign(g) no
        // matter how large or small |g| is. This is a genuine, well-known
        // property of Adam's first step, not an approximation this test
        // is being loose about.
        double smallMove = 1.0 - smallGradientParam[0];
        double largeMove = 1.0 - largeGradientParam[0];
        assertEquals(0.1, smallMove, 1e-6);
        assertEquals(0.1, largeMove, 1e-6);
    }
}
