package com.toyllm.ch23;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assertions.assertThrows;

class EmbeddingSpaceDemoTest {

    @Test
    void kingAndQueenAreNearlyIdenticalInThisHandPickedSpace() {
        assertEquals(0.9980, EmbeddingSpaceDemo.similarity("king", "queen"), 1e-4);
    }

    @Test
    void dogAndCatAreNearlyIdenticalInThisHandPickedSpace() {
        assertEquals(0.9980, EmbeddingSpaceDemo.similarity("dog", "cat"), 1e-4);
    }

    @Test
    void royaltyWordsAreFarFromAnimalWords() {
        assertTrue(EmbeddingSpaceDemo.similarity("king", "dog") < 0.3);
        assertTrue(EmbeddingSpaceDemo.similarity("king", "cat") < 0.3);
    }

    @Test
    void rejectsAWordWithNoHandPickedVector() {
        assertThrows(IllegalArgumentException.class, () -> EmbeddingSpaceDemo.vectorFor("bicycle"));
    }
}
