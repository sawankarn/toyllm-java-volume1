package com.toyllm.ch16;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;

class BigramFrequencyModelTest {

    private static final String CORPUS = "the cat sat on the mat";

    @Test
    void mostLikelyNextAfterAIsAlwaysTBecauseThatsTheOnlyObservedSuccessor() {
        BigramFrequencyModel model = new BigramFrequencyModel(CORPUS);

        assertEquals('t', model.mostLikelyNext('a'));
    }

    @Test
    void distributionAfterAPutsAllProbabilityOnT() {
        BigramFrequencyModel model = new BigramFrequencyModel(CORPUS);
        CharacterTokenizer tokenizer = model.tokenizer();

        double[] distribution = model.nextCharacterDistribution('a');

        assertEquals(1.0, distribution[tokenizer.encode('t')], 1e-9);
    }

    @Test
    void distributionAfterTSplitsEvenlyBetweenHAndSpace() {
        // In "the cat sat on the mat", 't' is followed by 'h' twice
        // (the, the) and by ' ' twice (cat_, sat_) -- a genuine 50/50 tie.
        BigramFrequencyModel model = new BigramFrequencyModel(CORPUS);
        CharacterTokenizer tokenizer = model.tokenizer();

        double[] distribution = model.nextCharacterDistribution('t');

        assertEquals(0.5, distribution[tokenizer.encode('h')], 1e-9);
        assertEquals(0.5, distribution[tokenizer.encode(' ')], 1e-9);
    }

    @Test
    void sampleNextAlwaysReturnsACharacterFromTheObservedDistribution() {
        BigramFrequencyModel model = new BigramFrequencyModel(CORPUS);
        Random random = new Random(1);

        for (int i = 0; i < 20; i++) {
            char sampled = model.sampleNext('t', random);
            org.junit.jupiter.api.Assertions.assertTrue(sampled == 'h' || sampled == ' ',
                    "expected 'h' or ' ' after 't', got '" + sampled + "'");
        }
    }

    @Test
    void generateProducesTheRequestedLengthStartingWithTheSeed() {
        BigramFrequencyModel model = new BigramFrequencyModel(CORPUS);

        String generated = model.generate('t', 10, new Random(42));

        assertEquals(10, generated.length());
        assertEquals('t', generated.charAt(0));
    }
}
