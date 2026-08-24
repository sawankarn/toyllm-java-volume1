package com.toyllm.nn;

import com.toyllm.training.Adam;

import java.util.HashMap;
import java.util.Map;
import java.util.Random;

/**
 * A learned lookup table: each token ID maps to its own row of {@code
 * embeddingDim} numbers. Unlike {@link Linear}, whose gradient touches
 * every weight on every training example, an embedding's gradient only
 * ever touches the one row that was actually looked up -- every other
 * token's vector is completely untouched by that example. Chapter 19
 * already discovered this shape by accident (a one-hot input into a
 * Linear layer reduces to reading one weight column); this class makes it
 * explicit, efficient, and named.
 */
public class Embedding {

    private final double[][] table;
    private final int embeddingDim;

    private final Map<Integer, double[]> gradientAccumulator = new HashMap<>();
    private final double[][] moment1;
    private final double[][] moment2;

    public Embedding(int vocabSize, int embeddingDim, Random random) {
        this.embeddingDim = embeddingDim;
        this.table = new double[vocabSize][embeddingDim];
        for (int i = 0; i < vocabSize; i++) {
            for (int j = 0; j < embeddingDim; j++) {
                table[i][j] = (random.nextDouble() * 2 - 1) * 0.1;
            }
        }
        this.moment1 = new double[vocabSize][embeddingDim];
        this.moment2 = new double[vocabSize][embeddingDim];
    }

    public int vocabSize() {
        return table.length;
    }

    public int embeddingDim() {
        return embeddingDim;
    }

    public double[] lookup(int tokenId) {
        return table[tokenId].clone();
    }

    /** Direct, live mutation of one entry -- exposed for gradient-check tests, not used by training. */
    public void set(int tokenId, int index, double value) {
        table[tokenId][index] = value;
    }

    /**
     * Updates only {@code tokenId}'s row -- every other row is left
     * completely untouched by this call, which is the entire point of a
     * lookup table over a dense layer applied to a one-hot vector.
     */
    public void applyGradient(int tokenId, double[] gradient, double learningRate) {
        double[] row = table[tokenId];
        for (int j = 0; j < embeddingDim; j++) {
            row[j] -= learningRate * gradient[j];
        }
    }

    /**
     * The backward half of {@link #lookup}: since {@code lookup(tokenId)}
     * returns {@code table[tokenId]} completely unchanged, {@code
     * dLoss/dRow} <em>is</em> {@code dOutput} -- there is no transformation
     * to chain through. What backward actually contributes is accumulating
     * that gradient into the right (and only the right) row, across
     * however many times {@code tokenId} was looked up in this training
     * step, ready for {@link #applyAccumulatedGradients}.
     */
    public void accumulateGradient(int tokenId, double[] dOutput) {
        double[] accumulated = gradientAccumulator.computeIfAbsent(tokenId, id -> new double[embeddingDim]);
        for (int j = 0; j < embeddingDim; j++) {
            accumulated[j] += dOutput[j];
        }
    }

    public void zeroGradients() {
        gradientAccumulator.clear();
    }

    /** The live per-token accumulated gradient, or all zeros if that token was never touched this step. */
    public double[] gradientFor(int tokenId) {
        return gradientAccumulator.getOrDefault(tokenId, new double[embeddingDim]);
    }

    /**
     * Applies one Adam update to every row that was actually touched this
     * step -- untouched rows, and their moment estimates, are left
     * completely alone, preserving the sparse-update property real
     * embedding training relies on at large vocabulary sizes.
     */
    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        for (Map.Entry<Integer, double[]> entry : gradientAccumulator.entrySet()) {
            int tokenId = entry.getKey();
            double[] averagedGradient = new double[embeddingDim];
            for (int j = 0; j < embeddingDim; j++) {
                averagedGradient[j] = entry.getValue()[j] / batchSize;
            }
            adam.update(table[tokenId], averagedGradient, moment1[tokenId], moment2[tokenId], timestep);
        }
    }
}
