package com.toyllm.ch17;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class WordBigramModelTest {

    private static final String CORPUS =
            "java is popular python is simple java is powerful python is elegant";

    @Test
    void javaIsAlwaysFollowedByIs() {
        WordBigramModel model = new WordBigramModel(CORPUS);

        assertEquals("is", model.mostLikelyNext("java"));
    }

    @Test
    void isHasFourDistinctEquallyLikelySuccessors() {
        WordBigramModel model = new WordBigramModel(CORPUS);

        assertEquals(4, model.distinctSuccessorCount("is"));

        double[] distribution = model.nextWordDistribution("is");
        WordTokenizer tokenizer = model.tokenizer();
        assertEquals(0.25, distribution[tokenizer.encode("popular")], 1e-9);
        assertEquals(0.25, distribution[tokenizer.encode("simple")], 1e-9);
        assertEquals(0.25, distribution[tokenizer.encode("powerful")], 1e-9);
        assertEquals(0.25, distribution[tokenizer.encode("elegant")], 1e-9);
    }

    @Test
    void pythonIsAlwaysFollowedByIs() {
        WordBigramModel model = new WordBigramModel(CORPUS);

        assertEquals("is", model.mostLikelyNext("python"));
    }
}
