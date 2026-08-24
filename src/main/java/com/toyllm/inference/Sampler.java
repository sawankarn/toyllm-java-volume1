package com.toyllm.inference;

import java.util.Arrays;
import java.util.Random;

/**
 * Turns a probability distribution over the vocabulary into one chosen
 * next token, four different ways -- each one a strictly bigger toolbox
 * than the last. Greedy always takes the single most likely token.
 * Temperature reshapes the whole distribution before choosing. Top-k and
 * top-p both restrict the choice to a subset of likely tokens, chosen two
 * different ways, before sampling from what's left.
 */
public final class Sampler {

    private Sampler() {
    }

    /** Always the single highest-probability (or highest-logit) index -- fully deterministic, no randomness at all. */
    public static int greedy(double[] scores) {
        int best = 0;
        for (int i = 1; i < scores.length; i++) {
            if (scores[i] > scores[best]) {
                best = i;
            }
        }
        return best;
    }

    /**
     * Divides every logit by {@code temperature} before softmax would be
     * applied. Below 1.0, this sharpens the distribution (more confident,
     * closer to greedy); above 1.0, it flattens the distribution (more
     * random, closer to uniform); exactly 1.0 leaves it unchanged.
     */
    public static double[] applyTemperature(double[] logits, double temperature) {
        if (temperature <= 0.0) {
            throw new IllegalArgumentException("temperature must be positive, got " + temperature);
        }
        double[] scaled = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            scaled[i] = logits[i] / temperature;
        }
        return scaled;
    }

    /**
     * Zeroes out every probability except the {@code k} largest, then
     * renormalizes what's left so it still sums to 1 -- restricting the
     * sampling pool to only the {@code k} most likely tokens, regardless
     * of how much or how little probability mass they collectively hold.
     */
    public static double[] topK(double[] probabilities, int k) {
        if (k <= 0 || k > probabilities.length) {
            throw new IllegalArgumentException("k must be between 1 and " + probabilities.length + ", got " + k);
        }
        double threshold = nthLargest(probabilities, k);
        double[] filtered = new double[probabilities.length];
        for (int i = 0; i < probabilities.length; i++) {
            filtered[i] = probabilities[i] >= threshold ? probabilities[i] : 0.0;
        }
        return renormalize(filtered);
    }

    /**
     * Keeps the smallest set of highest-probability tokens whose
     * cumulative probability reaches at least {@code p} (the "nucleus"),
     * zeroes everything else, and renormalizes -- unlike top-k's fixed
     * count, top-p's pool size adapts to how concentrated or spread out
     * the distribution already is.
     */
    public static double[] topP(double[] probabilities, double p) {
        if (p <= 0.0 || p > 1.0) {
            throw new IllegalArgumentException("p must be in (0, 1], got " + p);
        }
        Integer[] indicesByDescendingProbability = sortedIndicesDescending(probabilities);

        double[] filtered = new double[probabilities.length];
        double cumulative = 0.0;
        for (int index : indicesByDescendingProbability) {
            filtered[index] = probabilities[index];
            cumulative += probabilities[index];
            if (cumulative >= p) {
                break;
            }
        }
        return renormalize(filtered);
    }

    /** A weighted random draw: each index's chance of being chosen equals its own probability. */
    public static int sampleFromDistribution(double[] probabilities, Random random) {
        double target = random.nextDouble();
        double cumulative = 0.0;
        for (int i = 0; i < probabilities.length; i++) {
            cumulative += probabilities[i];
            if (target < cumulative) {
                return i;
            }
        }
        return probabilities.length - 1;
    }

    private static double nthLargest(double[] values, int n) {
        double[] sorted = values.clone();
        Arrays.sort(sorted);
        return sorted[sorted.length - n];
    }

    private static Integer[] sortedIndicesDescending(double[] values) {
        Integer[] indices = new Integer[values.length];
        for (int i = 0; i < values.length; i++) {
            indices[i] = i;
        }
        Arrays.sort(indices, (a, b) -> Double.compare(values[b], values[a]));
        return indices;
    }

    private static double[] renormalize(double[] values) {
        double sum = 0.0;
        for (double value : values) {
            sum += value;
        }
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = values[i] / sum;
        }
        return result;
    }
}
