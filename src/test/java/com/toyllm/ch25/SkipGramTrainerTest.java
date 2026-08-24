package com.toyllm.ch25;

import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SkipGramTrainerTest {

    private static final String CORPUS =
            "the king ruled the kingdom . the queen ruled the kingdom . "
                    + "the king was wise . the queen was wise . "
                    + "the king loved the queen . the queen loved the king . "
                    + "a dog ran in the park . a dog barked at the park . "
                    + "the cat slept on the mat . the cat slept all day .";

    @Test
    void buildTrainingPairsIncludesEveryWordWithinTheWindowButNotItself() {
        SkipGramTrainer trainer = new SkipGramTrainer("a b c", 4, 1, new Random(1));

        List<int[]> pairs = trainer.buildTrainingPairs("a b c");

        // window=1 around each of 3 tokens: a-b, b-a, b-c, c-b -- 4 pairs, never a token paired with itself.
        assertEquals(4, pairs.size());
        for (int[] pair : pairs) {
            assertTrue(pair[0] != pair[1], "a token should never be paired with itself");
        }
    }

    @Test
    void trainingPullsDistributionallySimilarWordsTogether() {
        SkipGramTrainer trainer = new SkipGramTrainer(CORPUS, 8, 2, new Random(42));
        List<int[]> pairs = trainer.buildTrainingPairs(CORPUS);

        for (int epoch = 0; epoch < 500; epoch++) {
            for (int[] pair : pairs) {
                trainer.trainOneExample(pair[0], pair[1], 0.1);
            }
        }

        double kingQueen = trainer.cosineSimilarity("king", "queen");
        double kingDog = trainer.cosineSimilarity("king", "dog");
        double kingCat = trainer.cosineSimilarity("king", "cat");

        // "king" and "queen" appear in nearly identical sentence patterns
        // throughout this corpus; neither "dog" nor "cat" shares that pattern.
        assertTrue(kingQueen > 0.8, "expected king/queen to be highly similar, got " + kingQueen);
        assertTrue(kingQueen > kingDog, "king/queen should be far more similar than king/dog");
        assertTrue(kingQueen > kingCat, "king/queen should be far more similar than king/cat");
    }
}
