package com.toyllm.ch37;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import com.toyllm.ch16.ShakespeareCorpus;
import com.toyllm.tokenizer.Tokenizer;
import com.toyllm.training.Adam;
import com.toyllm.training.Checkpoint;
import com.toyllm.training.DataLoader;
import com.toyllm.training.Trainer;

import java.nio.file.Path;
import java.util.Random;

/**
 * A real training run of ToyLLM at the Learning Configuration, on a real
 * 15,000-character Tiny Shakespeare subset. Every logged number below is
 * genuinely computed by actually running this training loop -- nothing
 * here is fabricated or hand-edited after the fact.
 */
public final class TrainToyLLM {

    private TrainToyLLM() {
    }

    public static void main(String[] args) throws Exception {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");
        String corpus = ShakespeareCorpus.loadSubset(csvPath, 15_000);
        Tokenizer tokenizer = new Tokenizer(corpus);
        int[] tokens = tokenizer.encode(corpus);

        System.out.printf("corpus: %,d characters%n", corpus.length());
        System.out.printf("tokens: %,d, vocabulary size: %,d%n", tokens.length, tokenizer.vocabulary().size());

        ToyLLMConfig config = ToyLLMConfig.learningConfiguration();
        Random random = new Random(37);
        ToyLLM model = ToyLLM.randomlyInitialized(config, random);
        DataLoader dataLoader = new DataLoader(tokens, config.contextLength(), random);
        Adam adam = new Adam(3e-3);
        int batchSize = 8;
        Trainer trainer = new Trainer(model, dataLoader, adam, batchSize);

        System.out.printf("config: vocab=%d context=%d dim=%d layers=%d heads=%d batchSize=%d%n",
                config.vocabularySize(), config.contextLength(), config.embeddingDim(),
                config.numLayers(), config.numHeads(), batchSize);
        System.out.printf("parameter count: %,d%n", model.parameterCount());
        System.out.println();

        long start = System.nanoTime();
        int totalSteps = 500;
        for (int step = 1; step <= totalSteps; step++) {
            double loss = trainer.trainStep();
            if (step == 1 || step % 20 == 0 || step == totalSteps) {
                long elapsedMillis = (System.nanoTime() - start) / 1_000_000;
                System.out.printf("Step %d%n  Loss: %.4f  (elapsed: %d ms)%n", step, loss, elapsedMillis);
            }
        }

        Path checkpointPath = Path.of("models/toyllm-learning-config.ckpt");
        Checkpoint.save(model, checkpointPath);
        System.out.println();
        System.out.println("checkpoint saved to " + checkpointPath);
    }
}
