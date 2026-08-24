package com.toyllm.tensor;

/**
 * Pure functions over plain {@code double[]} vectors -- dot product,
 * magnitude, and cosine similarity. Chapter 5 deliberately keeps vectors as
 * plain Java arrays rather than a wrapper class; this class holds the
 * operations that make those arrays useful.
 */
public final class Vectors {

    private Vectors() {
    }

    public static double dotProduct(double[] a, double[] b) {
        requireSameLength(a, b);

        double sum = 0.0;
        for (int i = 0; i < a.length; i++) {
            sum += a[i] * b[i];
        }
        return sum;
    }

    public static double magnitude(double[] v) {
        return Math.sqrt(dotProduct(v, v));
    }

    public static double cosineSimilarity(double[] a, double[] b) {
        requireSameLength(a, b);

        double denominator = magnitude(a) * magnitude(b);
        if (denominator == 0.0) {
            return 0.0;
        }
        return dotProduct(a, b) / denominator;
    }

    private static void requireSameLength(double[] a, double[] b) {
        if (a.length != b.length) {
            throw new IllegalArgumentException(
                    "Vectors must have the same length: " + a.length + " vs " + b.length);
        }
    }
}
