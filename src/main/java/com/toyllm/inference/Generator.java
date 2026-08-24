package com.toyllm.inference;

import com.toyllm.ToyLLM;
import com.toyllm.nn.Activations;
import com.toyllm.tensor.Matrix;
import com.toyllm.tokenizer.Tokenizer;

import java.util.Arrays;
import java.util.Random;

/**
 * Turns a trained {@link ToyLLM} into actual text: encode a prompt, run
 * one forward pass, look only at the <em>last</em> position's logits
 * (the model's prediction for whatever comes after everything so far),
 * turn those logits into one chosen token via {@link Sampler}, append it,
 * and repeat -- the same "predict, append, repeat" loop Chapter 15
 * described in the abstract, now genuinely running end to end.
 */
public class Generator {

    private final ToyLLM model;
    private final Tokenizer tokenizer;

    public Generator(ToyLLM model, Tokenizer tokenizer) {
        this.model = model;
        this.tokenizer = tokenizer;
    }

    /**
     * @param greedyDecoding if true, always takes the single most likely token and every other field is ignored
     * @param temperature    reshapes the distribution before sampling (1.0 = unchanged); ignored when greedy
     * @param topK           restricts sampling to the topK most likely tokens, or null to skip this filter
     * @param topP           restricts sampling to the smallest nucleus reaching this cumulative probability, or null to skip
     */
    public record Options(boolean greedyDecoding, double temperature, Integer topK, Double topP) {

        public static Options greedy() {
            return new Options(true, 1.0, null, null);
        }

        public static Options temperature(double temperature) {
            return new Options(false, temperature, null, null);
        }

        public static Options topK(double temperature, int k) {
            return new Options(false, temperature, k, null);
        }

        public static Options topP(double temperature, double p) {
            return new Options(false, temperature, null, p);
        }
    }

    public String generate(String prompt, Options options, int maxNewTokens, Random random) {
        int[] promptIds = tokenizer.encode(prompt);
        int[] sequence = Arrays.copyOf(promptIds, promptIds.length);

        for (int i = 0; i < maxNewTokens; i++) {
            int[] window = lastWindow(sequence, model.contextLength());
            Matrix logits = model.forward(window);
            double[] lastRowLogits = logits.row(logits.rows() - 1);

            int nextToken = chooseNextToken(lastRowLogits, options, random);
            sequence = appendToken(sequence, nextToken);
        }

        return tokenizer.decode(sequence);
    }

    private static int chooseNextToken(double[] logits, Options options, Random random) {
        if (options.greedyDecoding()) {
            return Sampler.greedy(logits);
        }

        double[] scaled = Sampler.applyTemperature(logits, options.temperature());
        double[] probabilities = Activations.softmax(scaled);

        if (options.topK() != null) {
            probabilities = Sampler.topK(probabilities, options.topK());
        }
        if (options.topP() != null) {
            probabilities = Sampler.topP(probabilities, options.topP());
        }
        return Sampler.sampleFromDistribution(probabilities, random);
    }

    private static int[] lastWindow(int[] sequence, int contextLength) {
        if (sequence.length <= contextLength) {
            return sequence;
        }
        return Arrays.copyOfRange(sequence, sequence.length - contextLength, sequence.length);
    }

    private static int[] appendToken(int[] sequence, int token) {
        int[] result = new int[sequence.length + 1];
        System.arraycopy(sequence, 0, result, 0, sequence.length);
        result[sequence.length] = token;
        return result;
    }
}
