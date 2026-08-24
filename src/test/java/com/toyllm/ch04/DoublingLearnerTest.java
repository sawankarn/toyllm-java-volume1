package com.toyllm.ch04;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DoublingLearnerTest {

    private static final double[] XS = {1, 2, 3, 4, 5};
    private static final double[] YS = {2, 4, 6, 8, 10};

    @Test
    void predictMultipliesInputByCurrentWeight() {
        DoublingLearner learner = new DoublingLearner(3.0);

        assertEquals(15.0, learner.predict(5.0), 1e-9);
    }

    @Test
    void oneEpochMovesTheWeightTowardTwoWhenStartingBelowIt() {
        DoublingLearner learner = new DoublingLearner(0.0);

        learner.trainOneEpoch(XS, YS, 0.01);

        assertTrue(learner.weight() > 0.0, "weight should move away from 0 toward the target of 2.0");
        assertTrue(learner.weight() < 2.0, "a single small step should not overshoot the target");
    }

    @Test
    void fiveHundredEpochsConvergesCloseToTheTrueDoublingWeight() {
        DoublingLearner learner = new DoublingLearner(0.0);

        double lastLoss = Double.MAX_VALUE;
        for (int epoch = 0; epoch < 500; epoch++) {
            lastLoss = learner.trainOneEpoch(XS, YS, 0.01);
        }

        assertEquals(2.0, learner.weight(), 0.01);
        assertTrue(lastLoss < 1e-4, "loss should have collapsed to near zero by epoch 500");
    }

    @Test
    void trainedLearnerExtrapolatesBeyondTheTrainingRange() {
        DoublingLearner learner = new DoublingLearner(0.0);
        for (int epoch = 0; epoch < 500; epoch++) {
            learner.trainOneEpoch(XS, YS, 0.01);
        }

        assertEquals(12.0, learner.predict(6.0), 0.1);
    }

    @Test
    void rejectsMismatchedInputLengths() {
        DoublingLearner learner = new DoublingLearner(0.0);

        assertThrows(IllegalArgumentException.class,
                () -> learner.trainOneEpoch(new double[]{1, 2}, new double[]{1}, 0.01));
    }
}
