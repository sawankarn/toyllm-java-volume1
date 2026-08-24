package com.toyllm.ch26;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;

class StaticEmbeddingLimitationTest {

    @Test
    void itsEmbeddingNeverChangesBetweenTheTwoSentences() {
        assertTrue(StaticEmbeddingLimitation.itsEmbeddingIsIdenticalRegardlessOfSentence(),
                "a static embedding table cannot distinguish 'it' referring to the cat from 'it' referring to the trophy");
    }

    @Test
    void rejectsAWordWithNoStaticEmbedding() {
        assertThrows(IllegalArgumentException.class, () -> StaticEmbeddingLimitation.embeddingOf("suitcase"));
    }
}
