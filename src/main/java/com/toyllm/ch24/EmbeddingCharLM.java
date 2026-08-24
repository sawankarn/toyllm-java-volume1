package com.toyllm.ch24;

import com.toyllm.nn.Activations;
import com.toyllm.nn.Embedding;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.training.Loss;

import java.util.Random;

/**
 * A character-level language model with an explicit embedding stage:
 * token ID -&gt; {@link Embedding} lookup -&gt; {@link Linear} projection to
 * vocabulary-sized logits -&gt; softmax. Structurally this is Chapter 2's
 * pipeline made real for the first time all the way through the
 * embeddings stage: Text -&gt; Tokens -&gt; Token IDs -&gt; Embeddings -&gt; ... -&gt;
 * Logits. Chapter 19's model fused the embedding and projection into one
 * step by accident (a one-hot vector into a single Linear layer); this
 * class deliberately separates them, at a genuinely smaller intermediate
 * dimension.
 */
public class EmbeddingCharLM {

    private final Embedding embedding;
    private final Linear outputLayer;

    public EmbeddingCharLM(int vocabSize, int embeddingDim, Random random) {
        this.embedding = new Embedding(vocabSize, embeddingDim, random);

        Matrix outputWeights = new Matrix(vocabSize, embeddingDim);
        for (int i = 0; i < vocabSize; i++) {
            for (int j = 0; j < embeddingDim; j++) {
                outputWeights.set(i, j, (random.nextDouble() * 2 - 1) * 0.1);
            }
        }
        this.outputLayer = new Linear(outputWeights, new double[vocabSize]);
    }

    public Embedding embedding() {
        return embedding;
    }

    public double[] predictDistribution(int currentCharIndex) {
        double[] vector = embedding.lookup(currentCharIndex);
        double[] logits = outputLayer.forward(vector);
        return Activations.softmax(logits);
    }

    /**
     * One gradient step. The embedding table's gradient is the output
     * layer's own gradient, propagated backward through its weights --
     * exactly Chapter 14's hidden-layer delta formula, with the embedding
     * lookup playing the role of the earlier layer.
     *
     * @return the cross-entropy loss for this example, measured before the update
     */
    public double trainOneExample(int currentCharIndex, int nextCharIndex, double learningRate) {
        double[] vector = embedding.lookup(currentCharIndex);
        double[] logits = outputLayer.forward(vector);
        double[] probabilities = Activations.softmax(logits);

        double loss = Loss.crossEntropy(probabilities, nextCharIndex);
        double[] dLossDLogits = Loss.softmaxCrossEntropyGradient(probabilities, nextCharIndex);

        double[] dLossDEmbedding = new double[vector.length];
        for (int j = 0; j < vector.length; j++) {
            double sum = 0.0;
            for (int k = 0; k < dLossDLogits.length; k++) {
                sum += dLossDLogits[k] * outputLayer.weightsRow(k)[j];
            }
            dLossDEmbedding[j] = sum;
        }

        outputLayer.applyGradient(vector, dLossDLogits, learningRate);
        embedding.applyGradient(currentCharIndex, dLossDEmbedding, learningRate);

        return loss;
    }
}
