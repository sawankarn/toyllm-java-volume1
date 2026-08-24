package com.toyllm;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ToyLLMTest {

    @Test
    void forwardProducesOneLogitRowPerInputPosition() {
        ToyLLMConfig config = ToyLLMConfig.learningConfiguration();
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(35));

        int[] tokenIds = {5, 12, 200, 7};
        Matrix logits = model.forward(tokenIds);

        assertEquals(tokenIds.length, logits.rows());
        assertEquals(config.vocabularySize(), logits.cols());
    }

    @Test
    void rejectsASequenceLongerThanContextLength() {
        ToyLLMConfig config = ToyLLMConfig.learningConfiguration();
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(35));

        int[] tooLong = new int[config.contextLength() + 1];

        assertThrows(IllegalArgumentException.class, () -> model.forward(tooLong));
    }

    @Test
    void learningConfigurationParameterCountMatchesChapter35sHandComputedTarget() {
        ToyLLM model = ToyLLM.randomlyInitialized(ToyLLMConfig.learningConfiguration(), new Random(35));

        // Verified independently in Python: see Chapter 35's HTML for the full derivation.
        assertEquals(232_680L, model.parameterCount());
    }

    @Test
    void laptopConfigurationParameterCountMatchesChapter35sHandComputedTarget() {
        ToyLLM model = ToyLLM.randomlyInitialized(ToyLLMConfig.laptopConfiguration(), new Random(35));

        assertEquals(1_835_680L, model.parameterCount());
    }

    @Test
    void backwardMatchesNumericalGradientsForTokenAndPositionalEmbeddings() {
        ToyLLMConfig config = new ToyLLMConfig(8, 5, 4, 1, 2, 8);
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(37));
        int[] tokenIds = {2, 5, 2};

        Matrix dLogits = new Matrix(new double[][]{
                {0.1, -0.1, 0.2, 0.0, -0.2, 0.1, 0.0, 0.1},
                {-0.1, 0.2, 0.0, 0.1, 0.1, -0.2, 0.1, 0.0},
                {0.2, 0.0, -0.1, 0.1, 0.0, 0.1, -0.1, 0.2}
        });

        model.zeroGradients();
        model.backward(tokenIds, dLogits);

        // Token 2 was looked up twice (positions 0 and 2), so its gradient
        // must be the SUM of both positions' contributions -- gradient
        // checking a repeated token exercises exactly that accumulation.
        int repeatedToken = 2;
        for (int dim = 0; dim < config.embeddingDim(); dim++) {
            final int d = dim;
            double original = model.tokenEmbedding().lookup(repeatedToken)[dim];
            double numerical = NumericalGradient.estimate(
                    x -> lossGivenTokenEmbeddingEntry(model, tokenIds, dLogits, repeatedToken, d, x), original);
            assertEquals(numerical, model.tokenEmbedding().gradientFor(repeatedToken)[dim], 1e-5);
        }

        int position = 1;
        for (int dim = 0; dim < config.embeddingDim(); dim++) {
            final int d = dim;
            double original = model.positionEmbedding().lookup(position)[dim];
            double numerical = NumericalGradient.estimate(
                    x -> lossGivenPositionEmbeddingEntry(model, tokenIds, dLogits, position, d, x), original);
            assertEquals(numerical, model.positionEmbedding().gradientFor(position)[dim], 1e-5);
        }
    }

    private static double totalLoss(ToyLLM model, int[] tokenIds, Matrix dLogits) {
        Matrix logits = model.forward(tokenIds);
        double loss = 0.0;
        for (int r = 0; r < logits.rows(); r++) {
            for (int c = 0; c < logits.cols(); c++) {
                loss += dLogits.get(r, c) * logits.get(r, c);
            }
        }
        return loss;
    }

    private static double lossGivenTokenEmbeddingEntry(
            ToyLLM model, int[] tokenIds, Matrix dLogits, int tokenId, int dim, double x) {
        double original = model.tokenEmbedding().lookup(tokenId)[dim];
        model.tokenEmbedding().set(tokenId, dim, x);
        double loss = totalLoss(model, tokenIds, dLogits);
        model.tokenEmbedding().set(tokenId, dim, original);
        return loss;
    }

    private static double lossGivenPositionEmbeddingEntry(
            ToyLLM model, int[] tokenIds, Matrix dLogits, int position, int dim, double x) {
        double original = model.positionEmbedding().lookup(position)[dim];
        model.positionEmbedding().set(position, dim, x);
        double loss = totalLoss(model, tokenIds, dLogits);
        model.positionEmbedding().set(position, dim, original);
        return loss;
    }
}
