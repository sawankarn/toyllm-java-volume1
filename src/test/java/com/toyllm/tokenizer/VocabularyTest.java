package com.toyllm.tokenizer;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class VocabularyTest {

    @Test
    void reservesUnknownAndPadAtFixedIds() {
        Vocabulary vocabulary = new Vocabulary(List.of("java", "python"));

        assertEquals(Vocabulary.UNKNOWN_ID, vocabulary.idOf(Vocabulary.UNKNOWN_TOKEN));
        assertEquals(Vocabulary.PAD_ID, vocabulary.idOf(Vocabulary.PAD_TOKEN));
        assertEquals(0, Vocabulary.UNKNOWN_ID);
        assertEquals(1, Vocabulary.PAD_ID);
    }

    @Test
    void sizeIncludesTheTwoReservedTokens() {
        Vocabulary vocabulary = new Vocabulary(List.of("java", "python"));

        // <UNK>, <PAD>, java, python -- 4 total
        assertEquals(4, vocabulary.size());
    }

    @Test
    void unseenTokensEncodeToUnknownInsteadOfThrowing() {
        Vocabulary vocabulary = new Vocabulary(List.of("java", "python"));

        assertEquals(Vocabulary.UNKNOWN_ID, vocabulary.idOf("rust"));
        assertTrue(!vocabulary.contains("rust"));
    }

    @Test
    void idOfAndTokenOfRoundTripForKnownTokens() {
        Vocabulary vocabulary = new Vocabulary(List.of("java", "python"));

        int id = vocabulary.idOf("java");
        assertEquals("java", vocabulary.tokenOf(id));
    }

    @Test
    void duplicateInputTokensOnlyOccupyOneSlot() {
        Vocabulary vocabulary = new Vocabulary(List.of("java", "java", "java"));

        // <UNK>, <PAD>, java -- 3 total, not 5
        assertEquals(3, vocabulary.size());
    }
}
