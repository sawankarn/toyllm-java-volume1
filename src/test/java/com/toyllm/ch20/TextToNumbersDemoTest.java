package com.toyllm.ch20;

import com.toyllm.ch16.CharacterTokenizer;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class TextToNumbersDemoTest {

    @Test
    void everyCharacterBecomesItsOwnVocabularyId() {
        CharacterTokenizer tokenizer = new CharacterTokenizer("cba");

        int[] ids = TextToNumbersDemo.textToTokenIds("abc", tokenizer);

        // sorted vocabulary is a=0, b=1, c=2
        assertArrayEquals(new int[]{0, 1, 2}, ids);
    }

    @Test
    void repeatedCharactersProduceTheSameId() {
        CharacterTokenizer tokenizer = new CharacterTokenizer("java");

        int[] ids = TextToNumbersDemo.textToTokenIds("aa", tokenizer);

        assertArrayEquals(new int[]{ids[0], ids[0]}, ids);
    }
}
