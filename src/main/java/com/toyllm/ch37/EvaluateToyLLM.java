package com.toyllm.ch37;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import com.toyllm.ch16.ShakespeareCorpus;
import com.toyllm.nn.Activations;
import com.toyllm.tensor.Matrix;
import com.toyllm.tokenizer.Tokenizer;
import com.toyllm.training.Checkpoint;
import com.toyllm.training.Loss;

import java.nio.file.Path;
import java.util.Random;

/**
 * Loads the checkpoint {@link TrainToyLLM} saved and measures its average
 * cross-entropy loss on two different slices of Tiny Shakespeare: the
 * exact 15,000 characters it was trained on, and the next 3,000
 * characters immediately after -- text the model never saw during
 * training. The gap between these two numbers is a real, measured check
 * on whether training actually generalized or just memorized.
 */
public final class EvaluateToyLLM {

    private EvaluateToyLLM() {
    }

    public static void main(String[] args) throws Exception {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");

        String trainingCorpus = ShakespeareCorpus.loadSubset(csvPath, 15_000);
        String heldOutCorpus = ShakespeareCorpus.loadSubset(csvPath, 18_000).substring(15_000);

        Tokenizer tokenizer = new Tokenizer(trainingCorpus);

        ToyLLMConfig config = ToyLLMConfig.learningConfiguration();
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(0));
        Checkpoint.load(model, Path.of("models/toyllm-learning-config.ckpt"));

        double trainingLoss = averageLoss(model, tokenizer, trainingCorpus, config.contextLength());
        double heldOutLoss = averageLossOnUnseenText(model, tokenizer, heldOutCorpus, config.contextLength());

        System.out.printf("average loss on the 15,000 training characters: %.4f%n", trainingLoss);
        System.out.printf("average loss on 3,000 characters never seen during training: %.4f%n", heldOutLoss);
    }

    private static double averageLoss(ToyLLM model, Tokenizer tokenizer, String corpus, int contextLength) {
        int[] tokens = tokenizer.encode(corpus);
        return averageLossOverWindows(model, tokens, contextLength);
    }

    private static double averageLossOnUnseenText(ToyLLM model, Tokenizer tokenizer, String corpus, int contextLength) {
        // encode() maps any word never seen while building the training
        // vocabulary to <UNK> -- expected and realistic for held-out text.
        int[] tokens = tokenizer.encode(corpus);
        return averageLossOverWindows(model, tokens, contextLength);
    }

    private static double averageLossOverWindows(ToyLLM model, int[] tokens, int contextLength) {
        int windowCount = 0;
        double totalLoss = 0.0;
        for (int start = 0; start + contextLength < tokens.length; start += contextLength) {
            int[] input = java.util.Arrays.copyOfRange(tokens, start, start + contextLength);
            int[] target = java.util.Arrays.copyOfRange(tokens, start + 1, start + contextLength + 1);

            Matrix logits = model.forward(input);
            for (int r = 0; r < logits.rows(); r++) {
                double[] probabilities = Activations.softmax(logits.row(r));
                totalLoss += Loss.crossEntropy(probabilities, target[r]);
            }
            windowCount += logits.rows();
        }
        return totalLoss / windowCount;
    }
}
