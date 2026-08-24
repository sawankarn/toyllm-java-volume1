package com.toyllm.ch17;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class WordTokenizerTest {

    @Test
    void vocabularySizeCountsDistinctWordsOnly() {
        WordTokenizer tokenizer = new WordTokenizer("java is popular python is simple");

        // distinct words: is, java, popular, python, simple -- 5 total
        assertEquals(5, tokenizer.vocabularySize());
    }

    @Test
    void encodeThenDecodeRoundTrips() {
        WordTokenizer tokenizer = new WordTokenizer("java is popular python is simple");

        int id = tokenizer.encode("python");
        assertEquals("python", tokenizer.decode(id));
    }

    @Test
    void splitIntoWordsIgnoresExtraWhitespace() {
        var words = WordTokenizer.splitIntoWords("java   is\npopular");

        assertEquals(3, words.size());
        assertEquals("java", words.get(0));
        assertEquals("is", words.get(1));
        assertEquals("popular", words.get(2));
    }
}
