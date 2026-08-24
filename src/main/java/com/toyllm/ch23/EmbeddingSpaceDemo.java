package com.toyllm.ch23;

import com.toyllm.tensor.Vectors;

/**
 * Four hand-picked, two-dimensional embedding vectors -- not learned,
 * placed by hand specifically to make "similar meaning, nearby vectors"
 * concrete before Chapter 24 ever trains a real embedding table. Compare
 * to Chapter 20's token IDs: those numbers were arbitrary; these numbers
 * are deliberately positioned so that cosine similarity (Chapter 6)
 * reflects a real, intended relationship.
 */
public final class EmbeddingSpaceDemo {

    private EmbeddingSpaceDemo() {
    }

    public static double[] vectorFor(String word) {
        return switch (word) {
            case "king" -> new double[]{0.90, 0.10};
            case "queen" -> new double[]{0.85, 0.15};
            case "dog" -> new double[]{0.10, 0.90};
            case "cat" -> new double[]{0.15, 0.85};
            default -> throw new IllegalArgumentException("No hand-picked vector for: " + word);
        };
    }

    public static double similarity(String wordA, String wordB) {
        return Vectors.cosineSimilarity(vectorFor(wordA), vectorFor(wordB));
    }
}
