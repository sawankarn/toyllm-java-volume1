package com.toyllm.ch30;

import com.toyllm.attention.MultiHeadAttention;
import com.toyllm.attention.SelfAttention;
import com.toyllm.tensor.Matrix;

import java.util.Random;

/**
 * Runs {@link MultiHeadAttention} at the blueprint's suggested small
 * configuration -- embedding dimension 16, 4 heads (so each head projects
 * down to a 4-dimensional headDim) -- on a short, randomly-initialized
 * 5-token sequence, to confirm the shapes and mechanics scale up cleanly
 * from Chapter 28's hand-checked 4-dimensional, single-head example.
 */
public final class MultiHeadAttentionDemo {

    private static final int EMBEDDING_DIM = 16;
    private static final int NUM_HEADS = 4;
    private static final int HEAD_DIM = EMBEDDING_DIM / NUM_HEADS;
    private static final int SEQUENCE_LENGTH = 5;

    private MultiHeadAttentionDemo() {
    }

    public static void main(String[] args) {
        Random random = new Random(7);

        Matrix input = randomMatrix(SEQUENCE_LENGTH, EMBEDDING_DIM, random);

        SelfAttention[] heads = new SelfAttention[NUM_HEADS];
        for (int h = 0; h < NUM_HEADS; h++) {
            heads[h] = new SelfAttention(
                    randomMatrix(EMBEDDING_DIM, HEAD_DIM, random),
                    randomMatrix(EMBEDDING_DIM, HEAD_DIM, random),
                    randomMatrix(EMBEDDING_DIM, HEAD_DIM, random));
        }
        Matrix outputProjection = randomMatrix(EMBEDDING_DIM, EMBEDDING_DIM, random);
        MultiHeadAttention multiHead = new MultiHeadAttention(heads, outputProjection);

        Matrix output = multiHead.forward(input);

        System.out.printf("input shape:  %d x %d%n", input.rows(), input.cols());
        System.out.printf("heads: %d, headDim: %d%n", NUM_HEADS, HEAD_DIM);
        System.out.printf("output shape: %d x %d (matches input shape, as it must)%n", output.rows(), output.cols());
        System.out.println();
        System.out.println("output row 0: " + java.util.Arrays.toString(output.row(0)));
    }

    private static Matrix randomMatrix(int rows, int cols, Random random) {
        Matrix matrix = new Matrix(rows, cols);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                matrix.set(r, c, (random.nextDouble() * 2 - 1) * 0.5);
            }
        }
        return matrix;
    }
}
