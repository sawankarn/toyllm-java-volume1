package com.toyllm.ch16;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class CharacterTokenizerTest {

    @Test
    void vocabularySizeMatchesTheNumberOfUniqueCharacters() {
        CharacterTokenizer tokenizer = new CharacterTokenizer("the cat sat on the mat");

        // unique characters: ' ', a, c, e, h, m, n, o, s, t -- 10 total
        assertEquals(10, tokenizer.vocabularySize());
    }

    @Test
    void encodeThenDecodeRoundTripsToTheOriginalCharacter() {
        CharacterTokenizer tokenizer = new CharacterTokenizer("the cat sat on the mat");

        for (char c : "the cat".toCharArray()) {
            int id = tokenizer.encode(c);
            assertEquals(c, tokenizer.decode(id));
        }
    }

    @Test
    void vocabularyIsSortedForAReproducibleOrdering() {
        CharacterTokenizer tokenizer = new CharacterTokenizer("cba");

        assertEquals(0, tokenizer.encode('a'));
        assertEquals(1, tokenizer.encode('b'));
        assertEquals(2, tokenizer.encode('c'));
    }

    @Test
    void rejectsACharacterNeverSeenInTheCorpus() {
        CharacterTokenizer tokenizer = new CharacterTokenizer("abc");

        assertThrows(IllegalArgumentException.class, () -> tokenizer.encode('z'));
    }
}
