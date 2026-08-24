package com.toyllm.tokenizer;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class TokenizerTest {

    @Test
    void splitsPunctuationAwayFromWordsUnlikeChapterSeventeensWhitespaceSplitter() {
        List<String> tokens = Tokenizer.splitIntoTokens("Java is great. Java is fun!");

        assertEquals(List.of("Java", "is", "great", ".", "Java", "is", "fun", "!"), tokens);
    }

    @Test
    void javaAndJavaWithPunctuationShareTheSameVocabularyEntry() {
        Tokenizer tokenizer = new Tokenizer("Java is great. Java is fun!");

        // "Java, is this Java?" tokenizes to ["Java", ",", "is", "this", "Java", "?"]
        int[] encoded = tokenizer.encode("Java, is this Java?");

        // "Java" always encodes to the same id, whether or not it's followed by punctuation.
        assertEquals(tokenizer.vocabulary().idOf("Java"), encoded[0]);
        assertEquals(tokenizer.vocabulary().idOf("Java"), encoded[4]);
    }

    @Test
    void encodeThenDecodeRoundTripsKnownText() {
        Tokenizer tokenizer = new Tokenizer("the cat sat on the mat");

        int[] encoded = tokenizer.encode("the cat");
        String decoded = tokenizer.decode(encoded);

        assertEquals("the cat", decoded);
    }

    @Test
    void unseenWordsEncodeToUnknownRatherThanThrowing() {
        Tokenizer tokenizer = new Tokenizer("the cat sat on the mat");

        int[] encoded = tokenizer.encode("the dog");

        assertEquals(Vocabulary.UNKNOWN_ID, encoded[1]);
    }
}
