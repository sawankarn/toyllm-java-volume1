package com.toyllm.ch25;

import com.toyllm.nn.Activations;
import com.toyllm.nn.Embedding;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.tensor.Vectors;
import com.toyllm.tokenizer.Tokenizer;
import com.toyllm.training.Loss;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

/**
 * A minimal skip-gram trainer: for every word in a corpus, predict each
 * word within a small window on either side of it. Training pushes two
 * words' embeddings to become similar whenever they tend to appear in
 * similar contexts -- the distributional hypothesis (words that keep
 * similar company end up with similar meaning-vectors) made into
 * runnable code, not a slogan.
 *
 * <p>This is a genuine simplification of production word2vec: real
 * skip-gram uses negative sampling to avoid a full softmax over a huge
 * vocabulary; this chapter's vocabularies are small enough that a full
 * softmax is fine, and simpler to read.
 */
public class SkipGramTrainer {

    private final Tokenizer tokenizer;
    private final Embedding embedding;
    private final Linear outputLayer;
    private final int windowSize;

    public SkipGramTrainer(String corpus, int embeddingDim, int windowSize, Random random) {
        this.tokenizer = new Tokenizer(corpus);
        this.windowSize = windowSize;
        int vocabSize = tokenizer.vocabulary().size();

        this.embedding = new Embedding(vocabSize, embeddingDim, random);

        Matrix outputWeights = new Matrix(vocabSize, embeddingDim);
        for (int i = 0; i < vocabSize; i++) {
            for (int j = 0; j < embeddingDim; j++) {
                outputWeights.set(i, j, (random.nextDouble() * 2 - 1) * 0.1);
            }
        }
        this.outputLayer = new Linear(outputWeights, new double[vocabSize]);
    }

    public Tokenizer tokenizer() {
        return tokenizer;
    }

    public Embedding embedding() {
        return embedding;
    }

    /** Every (centerWord, contextWord) pair within {@code windowSize} positions, across the whole corpus. */
    public List<int[]> buildTrainingPairs(String corpus) {
        int[] ids = tokenizer.encode(corpus);
        List<int[]> pairs = new ArrayList<>();
        for (int i = 0; i < ids.length; i++) {
            for (int offset = -windowSize; offset <= windowSize; offset++) {
                if (offset == 0) {
                    continue;
                }
                int j = i + offset;
                if (j >= 0 && j < ids.length) {
                    pairs.add(new int[]{ids[i], ids[j]});
                }
            }
        }
        return pairs;
    }

    public double trainOneExample(int centerId, int contextId, double learningRate) {
        double[] vector = embedding.lookup(centerId);
        double[] logits = outputLayer.forward(vector);
        double[] probabilities = Activations.softmax(logits);

        double loss = Loss.crossEntropy(probabilities, contextId);
        double[] dLossDLogits = Loss.softmaxCrossEntropyGradient(probabilities, contextId);

        double[] dLossDEmbedding = new double[vector.length];
        for (int j = 0; j < vector.length; j++) {
            double sum = 0.0;
            for (int k = 0; k < dLossDLogits.length; k++) {
                sum += dLossDLogits[k] * outputLayer.weightsRow(k)[j];
            }
            dLossDEmbedding[j] = sum;
        }

        outputLayer.applyGradient(vector, dLossDLogits, learningRate);
        embedding.applyGradient(centerId, dLossDEmbedding, learningRate);

        return loss;
    }

    public double cosineSimilarity(String wordA, String wordB) {
        double[] a = embedding.lookup(tokenizer.vocabulary().idOf(wordA));
        double[] b = embedding.lookup(tokenizer.vocabulary().idOf(wordB));
        return Vectors.cosineSimilarity(a, b);
    }
}
