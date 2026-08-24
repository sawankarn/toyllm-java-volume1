package com.toyllm.training;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class LossTest {

    @Test
    void meanSquaredErrorOfAPerfectPredictionIsZero() {
        double[] predictions = {2, 4, 6};
        double[] targets = {2, 4, 6};

        assertEquals(0.0, Loss.meanSquaredError(predictions, targets), 1e-9);
    }

    @Test
    void meanSquaredErrorOfTheChapterFourFirstStepMatchesTheHandCalculation() {
        // Chapter 4's dataset (1,2),(2,4),(3,6),(4,8),(5,10) with w=0:
        // predictions are all 0, errors are -2,-4,-6,-8,-10, mean squared error = 44.0
        double[] predictions = {0, 0, 0, 0, 0};
        double[] targets = {2, 4, 6, 8, 10};

        assertEquals(44.0, Loss.meanSquaredError(predictions, targets), 1e-9);
    }

    @Test
    void gradientPointsTowardIncreasingPredictionWhenPredictionIsTooLow() {
        double[] predictions = {0};
        double[] targets = {2};

        double[] gradient = Loss.meanSquaredErrorGradient(predictions, targets);

        assertEquals(-4.0, gradient[0], 1e-9);
    }

    @Test
    void rejectsMismatchedLengths() {
        assertThrows(IllegalArgumentException.class,
                () -> Loss.meanSquaredError(new double[]{1, 2}, new double[]{1}));
    }

    @Test
    void crossEntropyOfAConfidentCorrectPredictionIsSmall() {
        double[] probabilities = {0.01, 0.01, 0.97, 0.01};

        assertEquals(0.030459, Loss.crossEntropy(probabilities, 2), 1e-6);
    }

    @Test
    void crossEntropyOfAConfidentWrongPredictionIsLarge() {
        double[] probabilities = {0.97, 0.01, 0.01, 0.01};

        // Punishes confident mistakes far more harshly than MSE would.
        assertEquals(4.60517, Loss.crossEntropy(probabilities, 2), 1e-4);
    }

    @Test
    void crossEntropyMatchesTheHandCalculatedVocabularyExample() {
        // logits [1.2, 0.5, 2.1, 1.8, 0.3] for ["java","is","popular","powerful","python"],
        // softmax gives roughly [0.1617, 0.0803, 0.3977, 0.2946, 0.0657];
        // true next word is "popular" (index 2).
        double[] probabilities = com.toyllm.nn.Activations.softmax(new double[]{1.2, 0.5, 2.1, 1.8, 0.3});

        assertEquals(0.161685, probabilities[0], 1e-6);
        assertEquals(0.397680, probabilities[2], 1e-6);
        assertEquals(0.922107, Loss.crossEntropy(probabilities, 2), 1e-5);
    }

    @Test
    void softmaxCrossEntropyGradientIsProbabilitiesMinusOneHotTarget() {
        double[] probabilities = {0.1617, 0.0803, 0.3977, 0.2946, 0.0657};

        double[] gradient = Loss.softmaxCrossEntropyGradient(probabilities, 2);

        assertEquals(0.1617, gradient[0], 1e-9);
        assertEquals(0.0803, gradient[1], 1e-9);
        assertEquals(0.3977 - 1.0, gradient[2], 1e-9);
        assertEquals(0.2946, gradient[3], 1e-9);
        assertEquals(0.0657, gradient[4], 1e-9);
    }
}
