package com.toyllm.ch16;

import java.util.Random;

/**
 * The simplest possible character-level language model: count how often
 * each character is followed by each other character in a corpus, then
 * predict (or sample) the next character purely from those counts. No
 * gradient descent, no neural network -- just frequencies. Chapter 19
 * replaces this counting table with a trained one, using the exact same
 * underlying idea (predict a distribution over the next character).
 */
public class BigramFrequencyModel {

    private final CharacterTokenizer tokenizer;
    private final int[][] counts;

    public BigramFrequencyModel(String corpus) {
        this.tokenizer = new CharacterTokenizer(corpus);
        int vocabSize = tokenizer.vocabularySize();
        this.counts = new int[vocabSize][vocabSize];

        for (int i = 0; i < corpus.length() - 1; i++) {
            int current = tokenizer.encode(corpus.charAt(i));
            int next = tokenizer.encode(corpus.charAt(i + 1));
            counts[current][next]++;
        }
    }

    public CharacterTokenizer tokenizer() {
        return tokenizer;
    }

    /**
     * Normalizes the raw counts following {@code current} into a
     * probability distribution over the vocabulary. A character never seen
     * in the corpus, or one that was always the last character (no
     * recorded successor), produces a uniform distribution instead of
     * dividing by zero.
     */
    public double[] nextCharacterDistribution(char current) {
        int currentIndex = tokenizer.encode(current);
        int[] rowCounts = counts[currentIndex];

        int total = 0;
        for (int count : rowCounts) {
            total += count;
        }

        double[] distribution = new double[rowCounts.length];
        if (total == 0) {
            double uniform = 1.0 / rowCounts.length;
            java.util.Arrays.fill(distribution, uniform);
            return distribution;
        }

        for (int i = 0; i < rowCounts.length; i++) {
            distribution[i] = (double) rowCounts[i] / total;
        }
        return distribution;
    }

    public char mostLikelyNext(char current) {
        double[] distribution = nextCharacterDistribution(current);
        int best = 0;
        for (int i = 1; i < distribution.length; i++) {
            if (distribution[i] > distribution[best]) {
                best = i;
            }
        }
        return tokenizer.decode(best);
    }

    /**
     * Samples the next character proportional to its observed frequency,
     * rather than always greedily picking the most common one -- the same
     * idea Chapter 38 revisits, properly, for a trained model's
     * probabilities.
     */
    public char sampleNext(char current, Random random) {
        double[] distribution = nextCharacterDistribution(current);
        double roll = random.nextDouble();

        double cumulative = 0.0;
        for (int i = 0; i < distribution.length; i++) {
            cumulative += distribution[i];
            if (roll < cumulative) {
                return tokenizer.decode(i);
            }
        }
        return tokenizer.decode(distribution.length - 1);
    }

    public String generate(char seed, int length, Random random) {
        StringBuilder result = new StringBuilder();
        result.append(seed);
        char current = seed;
        for (int i = 1; i < length; i++) {
            current = sampleNext(current, random);
            result.append(current);
        }
        return result.toString();
    }
}
