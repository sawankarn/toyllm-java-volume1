package com.toyllm.training;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TrainerTest {

    @Test
    void trainingOnARepeatingPatternMeaningfullyReducesLoss() {
        int[] pattern = {1, 2, 3, 4};
        int[] tokens = new int[pattern.length * 40];
        for (int i = 0; i < tokens.length; i++) {
            tokens[i] = pattern[i % pattern.length];
        }

        ToyLLMConfig config = new ToyLLMConfig(6, 8, 16, 1, 2, 32);
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(37));
        DataLoader dataLoader = new DataLoader(tokens, config.contextLength(), new Random(37));
        Trainer trainer = new Trainer(model, dataLoader, new Adam(0.01), 4);

        double firstStepLoss = trainer.trainStep();

        double lastFiveStepsLoss = 0.0;
        int totalSteps = 150;
        for (int i = 1; i < totalSteps; i++) {
            double loss = trainer.trainStep();
            assertFalse(Double.isNaN(loss), "loss must never become NaN");
            if (i >= totalSteps - 5) {
                lastFiveStepsLoss += loss;
            }
        }
        lastFiveStepsLoss /= 5;

        // A trivially learnable, 4-symbol repeating pattern should let the
        // model reduce its loss substantially within 150 steps -- this is a
        // real, measured training run, not an assumption.
        assertTrue(lastFiveStepsLoss < firstStepLoss * 0.6,
                "expected meaningful loss reduction: first=" + firstStepLoss + " last5avg=" + lastFiveStepsLoss);
    }
}
