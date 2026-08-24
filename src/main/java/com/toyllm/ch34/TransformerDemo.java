package com.toyllm.ch34;

import com.toyllm.attention.MultiHeadAttention;
import com.toyllm.attention.SelfAttention;
import com.toyllm.nn.FeedForward;
import com.toyllm.nn.LayerNorm;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.transformer.Transformer;
import com.toyllm.transformer.TransformerBlock;

import java.util.Random;

/**
 * Runs a full {@link Transformer} stack at the blueprint's suggested tiny
 * configuration -- embedding dimension 64, 4 attention heads, 4 layers,
 * on a 10-token sequence (a small slice of the 64-128 suggested context
 * length) -- to confirm the shape holds all the way through a real,
 * multi-layer stack, not just a single hand-checked block.
 */
public final class TransformerDemo {

    private static final int EMBEDDING_DIM = 64;
    private static final int NUM_HEADS = 4;
    private static final int HEAD_DIM = EMBEDDING_DIM / NUM_HEADS;
    private static final int NUM_LAYERS = 4;
    private static final int HIDDEN_DIM = EMBEDDING_DIM * 4;
    private static final int SEQUENCE_LENGTH = 10;

    private TransformerDemo() {
    }

    public static void main(String[] args) {
        Random random = new Random(34);

        Matrix input = randomMatrix(SEQUENCE_LENGTH, EMBEDDING_DIM, random);

        TransformerBlock[] blocks = new TransformerBlock[NUM_LAYERS];
        for (int layer = 0; layer < NUM_LAYERS; layer++) {
            blocks[layer] = buildBlock(random);
        }
        Transformer transformer = new Transformer(blocks);

        long start = System.nanoTime();
        Matrix output = transformer.forward(input);
        long elapsedMillis = (System.nanoTime() - start) / 1_000_000;

        System.out.printf("input shape:  %d x %d%n", input.rows(), input.cols());
        System.out.printf("layers: %d, heads: %d, headDim: %d, hiddenDim: %d%n",
                NUM_LAYERS, NUM_HEADS, HEAD_DIM, HIDDEN_DIM);
        System.out.printf("output shape: %d x %d (matches input shape, as it must)%n", output.rows(), output.cols());
        System.out.printf("forward pass time: %d ms%n", elapsedMillis);
        System.out.println();
        System.out.println("output row 0 (first 8 of 64 values): "
                + java.util.Arrays.toString(java.util.Arrays.copyOf(output.row(0), 8)));
    }

    private static TransformerBlock buildBlock(Random random) {
        SelfAttention[] heads = new SelfAttention[NUM_HEADS];
        for (int h = 0; h < NUM_HEADS; h++) {
            heads[h] = new SelfAttention(
                    randomMatrix(EMBEDDING_DIM, HEAD_DIM, random),
                    randomMatrix(EMBEDDING_DIM, HEAD_DIM, random),
                    randomMatrix(EMBEDDING_DIM, HEAD_DIM, random));
        }
        Matrix outputProjection = randomMatrix(EMBEDDING_DIM, EMBEDDING_DIM, random);
        MultiHeadAttention attention = new MultiHeadAttention(heads, outputProjection);

        Linear firstLayer = new Linear(randomMatrix(HIDDEN_DIM, EMBEDDING_DIM, random), randomVector(HIDDEN_DIM, random));
        Linear secondLayer = new Linear(randomMatrix(EMBEDDING_DIM, HIDDEN_DIM, random), randomVector(EMBEDDING_DIM, random));
        FeedForward feedForward = new FeedForward(firstLayer, secondLayer);

        return new TransformerBlock(LayerNorm.identity(EMBEDDING_DIM), attention,
                LayerNorm.identity(EMBEDDING_DIM), feedForward);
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
