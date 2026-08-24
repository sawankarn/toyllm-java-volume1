package com.toyllm.ch19;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TinyCharLMTest {

    @Test
    void predictDistributionSumsToOne() {
        TinyCharLM model = new TinyCharLM(5, new Random(1));

        double[] distribution = model.predictDistribution(0);

        double sum = 0.0;
        for (double p : distribution) {
            sum += p;
        }
        assertEquals(1.0, sum, 1e-9);
    }

    @Test
    void trainingReducesLossOnARepeatedSingleBigram() {
        TinyCharLM model = new TinyCharLM(4, new Random(1));

        double firstLoss = model.trainOneExample(0, 1, 0.5);
        double lossAfterManySteps = Double.NaN;
        for (int i = 0; i < 200; i++) {
            lossAfterManySteps = model.trainOneExample(0, 1, 0.5);
        }

        assertTrue(lossAfterManySteps < firstLoss,
                "loss should drop well below its initial value after 200 steps on one repeated pair");
        assertTrue(lossAfterManySteps < 0.05, "should become highly confident on a single repeated bigram");
    }

    @Test
    void trainedModelAssignsHighestProbabilityToTheLearnedNextCharacter() {
        TinyCharLM model = new TinyCharLM(4, new Random(1));

        for (int i = 0; i < 300; i++) {
            model.trainOneExample(0, 2, 0.5);
        }

        double[] distribution = model.predictDistribution(0);
        int best = 0;
        for (int i = 1; i < distribution.length; i++) {
            if (distribution[i] > distribution[best]) {
                best = i;
            }
        }
        assertEquals(2, best);
    }
}
