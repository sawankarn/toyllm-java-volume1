package com.toyllm.ch19;

import com.toyllm.ch16.CharacterTokenizer;
import com.toyllm.ch16.ShakespeareCorpus;

import java.nio.file.Path;
import java.util.Random;

/**
 * Trains {@link TinyCharLM} on the same 5,000-character Tiny Shakespeare
 * subset Chapter 16's counting-based bigram model used, and generates text
 * from it -- a direct, same-corpus comparison between "predict the next
 * character by counting" and "predict the next character by training a
 * linear layer with backpropagation."
 */
public final class TinyCharLMExperiment {

    private TinyCharLMExperiment() {
    }

    public static void main(String[] args) {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");
        String corpus = ShakespeareCorpus.loadSubset(csvPath, 5000);
        CharacterTokenizer tokenizer = new CharacterTokenizer(corpus);

        TinyCharLM model = new TinyCharLM(tokenizer.vocabularySize(), new Random(7));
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
        System.out.println("Generated text:");
        System.out.println(generate(model, tokenizer, 'T', 80, new Random(7)));
    }

    private static String generate(TinyCharLM model, CharacterTokenizer tokenizer,
                                     char seed, int length, Random random) {
        StringBuilder result = new StringBuilder();
        result.append(seed);
        int current = tokenizer.encode(seed);

        for (int i = 1; i < length; i++) {
            double[] distribution = model.predictDistribution(current);
            double roll = random.nextDouble();
            double cumulative = 0.0;
            int next = distribution.length - 1;
            for (int j = 0; j < distribution.length; j++) {
                cumulative += distribution[j];
                if (roll < cumulative) {
                    next = j;
                    break;
                }
            }
            result.append(tokenizer.decode(next));
            current = next;
        }
        return result.toString();
    }
}
