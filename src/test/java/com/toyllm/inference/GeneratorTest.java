package com.toyllm.inference;

import com.toyllm.ToyLLM;
import com.toyllm.ToyLLMConfig;
import com.toyllm.tokenizer.Tokenizer;
import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class GeneratorTest {

    @Test
    void generateAppendsAtLeastMaxNewTokensWorthOfContent() {
        Tokenizer tokenizer = new Tokenizer("the quick brown fox jumps over the lazy dog");
        ToyLLMConfig config = new ToyLLMConfig(tokenizer.vocabulary().size(), 8, 8, 1, 2, 16);
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(38));
        Generator generator = new Generator(model, tokenizer);

        String result = generator.generate("the quick", Generator.Options.greedy(), 5, null);

        int[] encoded = tokenizer.encode(result);
        int[] promptEncoded = tokenizer.encode("the quick");
        // Re-encoding the decoded text can produce MORE tokens than were
        // generated if the model (with untrained, random weights) happens
        // to generate the <UNK> placeholder, since "<UNK>" itself splits
        // into three tokens ("<", "UNK", ">") under the word/punctuation
        // tokenizer -- so this checks "at least", not "exactly".
        assertTrue(encoded.length >= promptEncoded.length + 5);
    }

    @Test
    void greedyGenerationIsFullyDeterministic() {
        Tokenizer tokenizer = new Tokenizer("the quick brown fox jumps over the lazy dog");
        ToyLLMConfig config = new ToyLLMConfig(tokenizer.vocabulary().size(), 8, 8, 1, 2, 16);
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(38));
        Generator generator = new Generator(model, tokenizer);

        String first = generator.generate("the quick", Generator.Options.greedy(), 5, null);
        String second = generator.generate("the quick", Generator.Options.greedy(), 5, null);

        assertEquals(first, second, "greedy decoding must always pick the same token given the same state");
    }

    @Test
    void generationNeverExceedsTheModelsContextLengthPerForwardPass() {
        Tokenizer tokenizer = new Tokenizer("the quick brown fox jumps over the lazy dog again and again");
        ToyLLMConfig config = new ToyLLMConfig(tokenizer.vocabulary().size(), 4, 8, 1, 2, 16);
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(38));
        Generator generator = new Generator(model, tokenizer);

        // Generating well past contextLength (4) would fail if the
        // sliding window in Generator.lastWindow weren't actually applied.
        String result = generator.generate("the quick brown fox jumps", Generator.Options.greedy(), 10, null);

        assertTrue(result.length() > 0);
    }

    @Test
    void nonGreedySamplingCanProduceDifferentTokensAcrossRuns() {
        Tokenizer tokenizer = new Tokenizer(
                "the quick brown fox jumps over the lazy dog the slow red fox sleeps under the old tree");
        ToyLLMConfig config = new ToyLLMConfig(tokenizer.vocabulary().size(), 8, 8, 1, 2, 16);
        ToyLLM model = ToyLLM.randomlyInitialized(config, new Random(38));
        Generator generator = new Generator(model, tokenizer);

        boolean anyDifferent = false;
        String first = generator.generate("the", Generator.Options.temperature(1.5), 8, new Random(1));
        for (int seed = 2; seed < 30; seed++) {
            String next = generator.generate("the", Generator.Options.temperature(1.5), 8, new Random(seed));
            if (!next.equals(first)) {
                anyDifferent = true;
                break;
            }
        }
        assertTrue(anyDifferent, "sampling with temperature across many random seeds should not always agree");
    }
}
