package com.toyllm.ch36;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import com.toyllm.tensor.Matrix;

import java.util.Random;

/**
 * Confirms Chapter 35's hand-computed parameter counts against a real,
 * constructed {@link ToyLLM}, and runs one real forward pass at each
 * configuration to confirm the whole nine-stage pipeline actually
 * executes end to end, producing a correctly-shaped logits matrix.
 */
public final class ToyLLMDemo {

    private ToyLLMDemo() {
    }

    public static void main(String[] args) {
        report("Learning Configuration", ToyLLMConfig.learningConfiguration());
        System.out.println();
        report("Laptop Configuration", ToyLLMConfig.laptopConfiguration());
    }

    private static void report(String label, ToyLLMConfig config) {
        Random random = new Random(36);
        ToyLLM model = ToyLLM.randomlyInitialized(config, random);

        System.out.println(label + ":");
        System.out.printf("  vocab=%d, context=%d, dim=%d, layers=%d, heads=%d, headDim=%d, hiddenDim=%d%n",
                config.vocabularySize(), config.contextLength(), config.embeddingDim(),
                config.numLayers(), config.numHeads(), config.headDim(), config.hiddenDim());
        System.out.printf("  parameter count (real, measured): %,d%n", model.parameterCount());

        int seqLen = Math.min(10, config.contextLength());
        int[] tokenIds = new int[seqLen];
        for (int i = 0; i < seqLen; i++) {
            tokenIds[i] = random.nextInt(config.vocabularySize());
        }

        long start = System.nanoTime();
        Matrix logits = model.forward(tokenIds);
        long elapsedMillis = (System.nanoTime() - start) / 1_000_000;

        System.out.printf("  logits shape: %d x %d (seqLen x vocabularySize)%n", logits.rows(), logits.cols());
        System.out.printf("  forward pass time: %d ms%n", elapsedMillis);

        int lastRow = seqLen - 1;
        int argmax = 0;
        double best = Double.NEGATIVE_INFINITY;
        for (int v = 0; v < logits.cols(); v++) {
            if (logits.get(lastRow, v) > best) {
                best = logits.get(lastRow, v);
                argmax = v;
            }
        }
        System.out.printf("  most likely next token ID at the final position (random weights, meaningless yet): %d (logit=%.4f)%n",
                argmax, best);
    }
}
