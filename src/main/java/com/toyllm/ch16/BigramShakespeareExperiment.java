package com.toyllm.ch16;

import java.nio.file.Path;
import java.util.Random;

/**
 * Trains a character-level bigram frequency model on progressively larger
 * Tiny Shakespeare subsets and generates sample text from each, to make
 * the effect of corpus size on generated text concrete and observable.
 */
public final class BigramShakespeareExperiment {

    private BigramShakespeareExperiment() {
    }

    public static void main(String[] args) {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");

        for (int size : new int[]{5000, 10000, 50000}) {
            String corpus = ShakespeareCorpus.loadSubset(csvPath, size);
            BigramFrequencyModel model = new BigramFrequencyModel(corpus);

            System.out.printf("=== %,d characters, vocabulary size %d ===%n",
                    size, model.tokenizer().vocabularySize());
            System.out.println(model.generate('T', 80, new Random(7)));
            System.out.println();
        }
    }
}
