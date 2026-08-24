package com.toyllm.ch17;

/**
 * The word-level counterpart to Chapter 16's {@code BigramFrequencyModel}
 * -- same counting idea, same predict/sample shape, operating on whole
 * words instead of characters. Deliberately structured identically to
 * Chapter 16's model so the only real difference visible in the code is
 * the tokenizer it's built from.
 */
public class WordBigramModel {

    private final WordTokenizer tokenizer;
    private final int[][] counts;

    public WordBigramModel(String corpus) {
        this.tokenizer = new WordTokenizer(corpus);
        int vocabSize = tokenizer.vocabularySize();
        this.counts = new int[vocabSize][vocabSize];

        var words = WordTokenizer.splitIntoWords(corpus);
        for (int i = 0; i < words.size() - 1; i++) {
            int current = tokenizer.encode(words.get(i));
            int next = tokenizer.encode(words.get(i + 1));
            counts[current][next]++;
        }
    }

    public WordTokenizer tokenizer() {
        return tokenizer;
    }

    public double[] nextWordDistribution(String currentWord) {
        int currentIndex = tokenizer.encode(currentWord);
        int[] rowCounts = counts[currentIndex];

        int total = 0;
        for (int count : rowCounts) {
            total += count;
        }

        double[] distribution = new double[rowCounts.length];
        if (total == 0) {
            java.util.Arrays.fill(distribution, 1.0 / rowCounts.length);
            return distribution;
        }
        for (int i = 0; i < rowCounts.length; i++) {
            distribution[i] = (double) rowCounts[i] / total;
        }
        return distribution;
    }

    public String mostLikelyNext(String currentWord) {
        double[] distribution = nextWordDistribution(currentWord);
        int best = 0;
        for (int i = 1; i < distribution.length; i++) {
            if (distribution[i] > distribution[best]) {
                best = i;
            }
        }
        return tokenizer.decode(best);
    }

    /** How many distinct words have ever followed {@code currentWord}. */
    public int distinctSuccessorCount(String currentWord) {
        int currentIndex = tokenizer.encode(currentWord);
        int distinct = 0;
        for (int count : counts[currentIndex]) {
            if (count > 0) {
                distinct++;
            }
        }
        return distinct;
    }
}
