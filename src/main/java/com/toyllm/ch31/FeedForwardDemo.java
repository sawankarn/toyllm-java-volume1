package com.toyllm.ch31;

import com.toyllm.nn.FeedForward;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;

import java.util.Random;

/**
 * Runs {@link FeedForward} at a blueprint-scale configuration -- embedding
 * dimension 64, with the conventional 4x expansion into a 256-wide hidden
 * layer -- on a short, randomly-initialized 5-token sequence, to confirm
 * the shapes and mechanics scale up cleanly from this chapter's hand-checked
 * 4-dimensional example.
 */
public final class FeedForwardDemo {

    private static final int EMBEDDING_DIM = 64;
    private static final int HIDDEN_DIM = EMBEDDING_DIM * 4;
    private static final int SEQUENCE_LENGTH = 5;

    private FeedForwardDemo() {
    }

    public static void main(String[] args) {
        Random random = new Random(31);

        Matrix input = randomMatrix(SEQUENCE_LENGTH, EMBEDDING_DIM, random);

        Linear firstLayer = new Linear(randomMatrix(HIDDEN_DIM, EMBEDDING_DIM, random), randomVector(HIDDEN_DIM, random));
        Linear secondLayer = new Linear(randomMatrix(EMBEDDING_DIM, HIDDEN_DIM, random), randomVector(EMBEDDING_DIM, random));
        FeedForward feedForward = new FeedForward(firstLayer, secondLayer);

        Matrix output = feedForward.forward(input);

        System.out.printf("input shape:  %d x %d%n", input.rows(), input.cols());
        System.out.printf("hidden dim (4x expansion): %d%n", HIDDEN_DIM);
        System.out.printf("output shape: %d x %d (matches input shape, as it must)%n", output.rows(), output.cols());
        System.out.println();
        System.out.println("output row 0 (first 8 of 64 values): "
                + java.util.Arrays.toString(java.util.Arrays.copyOf(output.row(0), 8)));
    }

    private static Matrix randomMatrix(int rows, int cols, Random random) {
        Matrix matrix = new Matrix(rows, cols);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                matrix.set(r, c, (random.nextDouble() * 2 - 1) * 0.1);
            }
        }
        return matrix;
    }

    private static double[] randomVector(int size, Random random) {
        double[] vector = new double[size];
        for (int i = 0; i < size; i++) {
            vector[i] = (random.nextDouble() * 2 - 1) * 0.1;
        }
        return vector;
    }
}
