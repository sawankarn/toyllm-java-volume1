package com.toyllm.ch25;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;

/**
 * Trains skip-gram embeddings on a small, controlled synthetic corpus
 * (where the "correct" answer is known by construction) and then on a
 * real subset of Alice's Adventures in Wonderland, printing cosine
 * similarities between chosen word pairs -- the distributional hypothesis,
 * checked first where the answer is guaranteed, then where it isn't.
 *
 * <p><b>Dataset:</b> Alice's Adventures in Wonderland (Lewis Carroll,
 * 1865). <b>Official source:</b> <a href="https://www.gutenberg.org/ebooks/11">
 * https://www.gutenberg.org/ebooks/11</a>. <b>License:</b> public domain
 * (CC0 per the specific edition this book's dataset was sourced from).
 * <b>What's used:</b> the first 20,000 characters. <b>Redistribution:</b>
 * not shipped in this repo -- see {@code toyllm/.gitignore} and this
 * chapter's HTML for download instructions.
 */
public final class SkipGramExperiment {

    private SkipGramExperiment() {
    }

    public static void main(String[] args) throws IOException {
        runSyntheticExperiment();
        System.out.println();
        runAliceExperiment();
    }

    private static void runSyntheticExperiment() {
        String corpus = "the king ruled the kingdom . the queen ruled the kingdom . "
                + "the king was wise . the queen was wise . "
                + "the king loved the queen . the queen loved the king . "
                + "a dog ran in the park . a dog barked at the park . "
                + "the cat slept on the mat . the cat slept all day .";

        System.out.println("=== Synthetic corpus (known distributional structure) ===");
        SkipGramTrainer trainer = new SkipGramTrainer(corpus, 8, 2, new Random(42));
        train(trainer, corpus, 0.1, 500);

        System.out.printf("cosine(king, queen) = %.4f%n", trainer.cosineSimilarity("king", "queen"));
        System.out.printf("cosine(king, dog)   = %.4f%n", trainer.cosineSimilarity("king", "dog"));
        System.out.printf("cosine(king, cat)   = %.4f%n", trainer.cosineSimilarity("king", "cat"));
        System.out.printf("cosine(dog, cat)    = %.4f%n", trainer.cosineSimilarity("dog", "cat"));
    }

    private static void runAliceExperiment() throws IOException {
        Path path = Path.of("../datasets/alice-in-wonderland.txt");
        String full = Files.readString(path, StandardCharsets.UTF_8);
        String corpus = full.substring(0, Math.min(20_000, full.length()));

        System.out.println("=== Alice's Adventures in Wonderland, first 20,000 characters ===");
        SkipGramTrainer trainer = new SkipGramTrainer(corpus, 8, 2, new Random(42));
        train(trainer, corpus, 0.05, 100);

        System.out.printf("cosine(alice, she)    = %.4f%n", trainer.cosineSimilarity("alice", "she"));
        System.out.printf("cosine(said, cried)   = %.4f%n", trainer.cosineSimilarity("said", "cried"));
        System.out.printf("cosine(said, thought) = %.4f%n", trainer.cosineSimilarity("said", "thought"));
        System.out.printf("cosine(alice, said)   = %.4f%n", trainer.cosineSimilarity("alice", "said"));
    }

    private static void train(SkipGramTrainer trainer, String corpus, double learningRate, int epochs) {
        List<int[]> pairs = trainer.buildTrainingPairs(corpus);
        System.out.printf("vocabulary size: %d, training pairs: %d%n",
                trainer.tokenizer().vocabulary().size(), pairs.size());

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double lossSum = 0.0;
            for (int[] pair : pairs) {
                lossSum += trainer.trainOneExample(pair[0], pair[1], learningRate);
            }
            if (epoch == 1 || epoch % (epochs / 10) == 0) {
                System.out.printf("epoch %-4d mean loss=%.6f%n", epoch, lossSum / pairs.size());
            }
        }
        System.out.println();
    }
}
