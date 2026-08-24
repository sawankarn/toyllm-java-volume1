package com.toyllm.ch38;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import com.toyllm.ch16.ShakespeareCorpus;
import com.toyllm.inference.Generator;
import com.toyllm.tokenizer.Tokenizer;
import com.toyllm.training.Checkpoint;

import java.nio.file.Path;
import java.util.Random;

/**
 * Loads the exact checkpoint {@link com.toyllm.ch37.TrainToyLLM} saved and
 * generates real text from it -- greedy, then three different sampling
 * strategies from the same trained weights, so the difference between
 * decoding strategies is visible on one genuinely trained model, not a
 * hypothetical one.
 */
public final class GenerateFromToyLLM {

    private GenerateFromToyLLM() {
    }

    public static void main(String[] args) throws Exception {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");
        String trainingCorpus = ShakespeareCorpus.loadSubset(csvPath, 15_000);
        Tokenizer tokenizer = new Tokenizer(trainingCorpus);

        ToyLLMConfig config = ToyLLMConfig.learningConfiguration();
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(0));
        Checkpoint.load(model, Path.of("models/toyllm-learning-config.ckpt"));

        Generator generator = new Generator(model, tokenizer);
        String prompt = "First Citizen:";
        int maxNewTokens = 30;

        System.out.println("prompt: \"" + prompt + "\"");
        System.out.println();

        System.out.println("greedy:");
        System.out.println(generator.generate(prompt, Generator.Options.greedy(), maxNewTokens, null));
        System.out.println();

        System.out.println("temperature=0.8:");
        System.out.println(generator.generate(prompt, Generator.Options.temperature(0.8), maxNewTokens, new Random(38)));
        System.out.println();

        System.out.println("temperature=1.2, topK=10:");
        System.out.println(generator.generate(prompt, Generator.Options.topK(1.2, 10), maxNewTokens, new Random(38)));
        System.out.println();

        System.out.println("temperature=1.0, topP=0.9:");
        System.out.println(generator.generate(prompt, Generator.Options.topP(1.0, 0.9), maxNewTokens, new Random(38)));
    }
}
