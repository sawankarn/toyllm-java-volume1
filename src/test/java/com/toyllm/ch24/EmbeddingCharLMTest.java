package com.toyllm.ch24;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EmbeddingCharLMTest {

    @Test
    void predictDistributionSumsToOne() {
        EmbeddingCharLM model = new EmbeddingCharLM(5, 4, new Random(1));

        double[] distribution = model.predictDistribution(0);

        double sum = 0.0;
        for (double p : distribution) {
            sum += p;
        }
        assertEquals(1.0, sum, 1e-9);
    }

    @Test
    void trainingReducesLossOnARepeatedSingleBigram() {
        EmbeddingCharLM model = new EmbeddingCharLM(4, 4, new Random(1));

        double firstLoss = model.trainOneExample(0, 1, 0.5);
        double lossAfterManySteps = Double.NaN;
        for (int i = 0; i < 200; i++) {
            lossAfterManySteps = model.trainOneExample(0, 1, 0.5);
        }

        assertTrue(lossAfterManySteps < firstLoss);
        assertTrue(lossAfterManySteps < 0.05);
    }

    @Test
    void trainingOnlyMovesTheEmbeddingRowForTheCharacterActuallyTrainedOn() {
        EmbeddingCharLM model = new EmbeddingCharLM(4, 4, new Random(1));
        double[] untouchedBefore = model.embedding().lookup(2);

        for (int i = 0; i < 50; i++) {
            model.trainOneExample(0, 1, 0.5);
        }

        double[] untouchedAfter = model.embedding().lookup(2);
        assertEquals(untouchedBefore[0], untouchedAfter[0], 1e-12,
                "character 2 was never the current character in any training example, so its embedding must be unchanged");
    }
}
