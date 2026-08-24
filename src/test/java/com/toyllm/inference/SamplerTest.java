package com.toyllm.inference;

import com.toyllm.nn.Activations;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SamplerTest {

    private static final double[] LOGITS = {2.0, 1.0, 0.5, 0.1, -1.0};

    @Test
    void greedyAlwaysPicksTheHighestScoringIndex() {
        assertEquals(0, Sampler.greedy(LOGITS));
        assertEquals(2, Sampler.greedy(new double[]{-1.0, 0.5, 3.0, 2.9}));
    }

    @Test
    void lowerTemperatureSharpensTheDistributionTowardTheTopChoice() {
        double[] probabilities = Activations.softmax(LOGITS);

        double[] sharpened = Activations.softmax(Sampler.applyTemperature(LOGITS, 0.5));
        double[] flattened = Activations.softmax(Sampler.applyTemperature(LOGITS, 2.0));

        // Verified independently in Python: see Chapter 38's HTML for the full trace.
        assertEquals(0.82646549, sharpened[0], 1e-6);
        assertEquals(0.37191749, flattened[0], 1e-6);

        // Sharpening must increase confidence in the top choice relative to
        // the unscaled distribution; flattening must decrease it.
        assertEquals(true, sharpened[0] > probabilities[0]);
        assertEquals(true, flattened[0] < probabilities[0]);
    }

    @Test
    void temperatureRejectsNonPositiveValues() {
        assertThrows(IllegalArgumentException.class, () -> Sampler.applyTemperature(LOGITS, 0.0));
        assertThrows(IllegalArgumentException.class, () -> Sampler.applyTemperature(LOGITS, -1.0));
    }

    @Test
    void topKKeepsOnlyTheKLargestProbabilitiesAndRenormalizes() {
        double[] probabilities = Activations.softmax(LOGITS);

        double[] filtered = Sampler.topK(probabilities, 2);

        // Verified independently in Python: see Chapter 38's HTML for the full trace.
        assertEquals(0.73105858, filtered[0], 1e-6);
        assertEquals(0.26894142, filtered[1], 1e-6);
        assertEquals(0.0, filtered[2], 1e-12);
        assertEquals(0.0, filtered[3], 1e-12);
        assertEquals(0.0, filtered[4], 1e-12);

        double sum = 0.0;
        for (double value : filtered) {
            sum += value;
        }
        assertEquals(1.0, sum, 1e-9);
    }

    @Test
    void topPKeepsTheSmallestNucleusReachingTheTargetCumulativeProbability() {
        double[] probabilities = Activations.softmax(LOGITS);

        double[] filtered = Sampler.topP(probabilities, 0.85);

        // Verified independently in Python: see Chapter 38's HTML for the full trace.
        assertEquals(0.62853172, filtered[0], 1e-6);
        assertEquals(0.2312239, filtered[1], 1e-6);
        assertEquals(0.14024438, filtered[2], 1e-6);
        assertEquals(0.0, filtered[3], 1e-12);
        assertEquals(0.0, filtered[4], 1e-12);
    }

    @Test
    void sampleFromDistributionOnlyEverReturnsIndicesWithNonZeroProbability() {
        double[] probabilities = Sampler.topK(Activations.softmax(LOGITS), 2);
        Random random = new Random(38);

        for (int trial = 0; trial < 200; trial++) {
            int chosen = Sampler.sampleFromDistribution(probabilities, random);
            assertEquals(true, chosen == 0 || chosen == 1,
                    "top-2 filtering must make indices 2, 3, and 4 impossible to draw");
        }
    }

    @Test
    void sampleFromDistributionRoughlyMatchesTheGivenProbabilities() {
        double[] probabilities = {0.7, 0.3};
        Random random = new Random(38);

        int firstIndexCount = 0;
        int trials = 5000;
        for (int i = 0; i < trials; i++) {
            if (Sampler.sampleFromDistribution(probabilities, random) == 0) {
                firstIndexCount++;
            }
        }

        double empiricalProbability = (double) firstIndexCount / trials;
        assertEquals(0.7, empiricalProbability, 0.03);
    }
}
