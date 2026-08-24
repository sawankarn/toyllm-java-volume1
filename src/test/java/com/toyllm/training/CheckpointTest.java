package com.toyllm.training;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import com.toyllm.tensor.Matrix;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

class CheckpointTest {

    @Test
    void loadingASavedCheckpointReproducesTheExactSameForwardPass(@TempDir Path tempDir) throws Exception {
        ToyLLMConfig config = new ToyLLMConfig(10, 6, 8, 1, 2, 16);
        ToyLLM trained = ToyLLM.randomlyInitialized(config, new Random(1));
        DataLoader dataLoader = new DataLoader(new int[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3}, config.contextLength(), new Random(1));
        Trainer trainer = new Trainer(trained, dataLoader, new Adam(0.01), 2);
        for (int i = 0; i < 5; i++) {
            trainer.trainStep();
        }

        Path checkpointFile = tempDir.resolve("toyllm.ckpt");
        Checkpoint.save(trained, checkpointFile);

        // A freshly-initialized model, from a DIFFERENT random seed --
        // its weights must be different from the trained model's before load.
        ToyLLM fresh = ToyLLM.randomlyInitialized(config, new Random(999));
        int[] probe = {1, 2, 3, 4};
        assertNotEqualLogits(trained.forward(probe), fresh.forward(probe));

        Checkpoint.load(fresh, checkpointFile);

        assertEqualLogits(trained.forward(probe), fresh.forward(probe));
    }

    private static void assertEqualLogits(Matrix expected, Matrix actual) {
        for (int r = 0; r < expected.rows(); r++) {
            for (int c = 0; c < expected.cols(); c++) {
                assertEquals(expected.get(r, c), actual.get(r, c), 1e-12);
            }
        }
    }

    private static void assertNotEqualLogits(Matrix a, Matrix b) {
        boolean anyDifferent = false;
        for (int r = 0; r < a.rows() && !anyDifferent; r++) {
            for (int c = 0; c < a.cols(); c++) {
                if (Math.abs(a.get(r, c) - b.get(r, c)) > 1e-9) {
                    anyDifferent = true;
                    break;
                }
            }
        }
        org.junit.jupiter.api.Assertions.assertTrue(anyDifferent,
                "a freshly-initialized model must not already match the trained model");
    }
}
