package com.toyllm.ch24;

import com.toyllm.ch16.CharacterTokenizer;
import com.toyllm.ch16.ShakespeareCorpus;

import java.nio.file.Path;
import java.util.Random;

/**
 * Trains {@link EmbeddingCharLM} on the same 5,000-character Tiny
 * Shakespeare subset Chapter 19 used, with an explicit 8-dimensional
 * embedding stage instead of Chapter 19's fused one-hot-into-Linear
 * design -- an honest comparison of the two, not a demonstration rigged
 * to make one look better.
 */
public final class EmbeddingCharLMExperiment {

    private EmbeddingCharLMExperiment() {
    }

    public static void main(String[] args) {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");
        String corpus = ShakespeareCorpus.loadSubset(csvPath, 5000);
        CharacterTokenizer tokenizer = new CharacterTokenizer(corpus);

        EmbeddingCharLM model = new EmbeddingCharLM(tokenizer.vocabularySize(), 8, new Random(7));
        double learningRate = 0.05;
        int epochs = 500;

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double lossSum = 0.0;
            int count = 0;
            for (int i = 0; i < corpus.length() - 1; i++) {
                int current = tokenizer.encode(corpus.charAt(i));
                int next = tokenizer.encode(corpus.charAt(i + 1));
                lossSum += model.trainOneExample(current, next, learningRate);
                count++;
            }
            if (epoch == 1 || epoch % 50 == 0) {
                System.out.printf("epoch %-3d mean cross-entropy loss=%.6f%n", epoch, lossSum / count);
            }
        }

        System.out.println();
        System.out.println("Chapter 19 (one-hot fused into Linear, vocabSize columns): final loss 2.323467");
        System.out.println("Chapter 24 (explicit 8-dim embedding, then Linear): final loss printed above");
    }
}
