package com.toyllm.ch26;

import java.util.Map;

/**
 * Demonstrates the exact limitation that motivates attention: a static
 * embedding table (Chapter 24) hands back the identical vector for a word
 * every single time, regardless of which sentence it appears in. For a
 * word like "it," whose actual referent changes from sentence to
 * sentence, that's a real problem no amount of training a better static
 * embedding table can fix -- the representation needs to change based on
 * context, and a lookup table has no mechanism for that.
 */
public final class StaticEmbeddingLimitation {

    private static final Map<String, double[]> EMBEDDINGS = Map.of(
            "the", new double[]{0.1, 0.1},
            "cat", new double[]{0.9, 0.1},
            "trophy", new double[]{0.1, 0.9},
            "it", new double[]{0.5, 0.5},
            "was", new double[]{0.2, 0.2},
            "tired", new double[]{0.8, 0.3},
            "too", new double[]{0.2, 0.3},
            "big", new double[]{0.3, 0.8}
    );

    private StaticEmbeddingLimitation() {
    }

    public static double[] embeddingOf(String word) {
        double[] vector = EMBEDDINGS.get(word);
        if (vector == null) {
            throw new IllegalArgumentException("No embedding for: " + word);
        }
        return vector.clone();
    }

    /**
     * Looks up "it"'s embedding as it appears in two different sentences.
     * With a static embedding table, this always returns the identical
     * vector -- proving the table itself carries no information about
     * which noun "it" actually refers to in either sentence.
     */
    public static boolean itsEmbeddingIsIdenticalRegardlessOfSentence() {
        double[] itInSentenceOne = embeddingOf("it"); // "The cat ... because it was tired."
        double[] itInSentenceTwo = embeddingOf("it");  // "The trophy ... because it was too big."
        return java.util.Arrays.equals(itInSentenceOne, itInSentenceTwo);
    }
}
