package com.toyllm.ch19;

import com.toyllm.nn.Activations;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.training.Loss;

import java.util.Random;

/**
 * A trained character-level language model: one-hot(currentChar) -&gt;
 * {@link Linear} -&gt; softmax -&gt; probability distribution over the next
 * character, trained by backpropagating cross-entropy loss. Deliberately
 * does not use a learned embedding table yet -- Part VI builds that
 * concept directly. One-hot input into a linear layer already produces
 * something embedding-shaped, as this chapter's Code Explanation points
 * out: each weight column becomes, in effect, a learned representation of
 * one input character.
 */
public class TinyCharLM {

    private final Linear layer;
    private final int vocabSize;

    public TinyCharLM(int vocabSize, Random random) {
        this.vocabSize = vocabSize;
        Matrix weights = new Matrix(vocabSize, vocabSize);
        for (int i = 0; i < vocabSize; i++) {
            for (int j = 0; j < vocabSize; j++) {
                weights.set(i, j, (random.nextDouble() * 2 - 1) * 0.1);
            }
        }
        double[] bias = new double[vocabSize];
        this.layer = new Linear(weights, bias);
    }

    public double[] predictDistribution(int currentCharIndex) {
        double[] input = oneHot(currentCharIndex);
        double[] logits = layer.forward(input);
        return Activations.softmax(logits);
    }

    /**
     * One step of gradient descent on a single (currentChar, nextChar)
     * pair. The gradient of softmax + cross-entropy with respect to the
     * logits is exactly {@code probabilities - oneHot(target)} (Chapter
     * 18) -- no further chain rule through softmax is needed, since that
     * simplification is already baked into {@link Loss#softmaxCrossEntropyGradient}.
     *
     * @return the cross-entropy loss for this example, measured before the update
     */
    public double trainOneExample(int currentCharIndex, int nextCharIndex, double learningRate) {
        double[] input = oneHot(currentCharIndex);
        double[] logits = layer.forward(input);
        double[] probabilities = Activations.softmax(logits);

        double loss = Loss.crossEntropy(probabilities, nextCharIndex);
        double[] dLossDLogits = Loss.softmaxCrossEntropyGradient(probabilities, nextCharIndex);

        layer.applyGradient(input, dLossDLogits, learningRate);

        return loss;
    }

    private double[] oneHot(int index) {
        double[] vector = new double[vocabSize];
        vector[index] = 1.0;
        return vector;
    }
}
