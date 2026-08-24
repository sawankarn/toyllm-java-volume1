package com.toyllm.ch17;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

/**
 * Turns text into whole-word tokens and back, splitting purely on
 * whitespace. Structurally identical to Chapter 16's {@code
 * CharacterTokenizer} -- same vocabulary-building idea, same encode/decode
 * shape -- just applied to a different unit of text. That similarity is
 * the point: moving from characters to words changes what a "token" is,
 * not how tokenization works.
 */
public class WordTokenizer {

    private final String[] indexToWord;
    private final Map<String, Integer> wordToIndex = new HashMap<>();

    public WordTokenizer(String corpus) {
        TreeSet<String> uniqueWords = new TreeSet<>(List.of(corpus.trim().split("\\s+")));

        indexToWord = new String[uniqueWords.size()];
        int i = 0;
        for (String word : uniqueWords) {
            indexToWord[i] = word;
            wordToIndex.put(word, i);
            i++;
        }
    }

    public int vocabularySize() {
        return indexToWord.length;
    }

    public int encode(String word) {
        Integer index = wordToIndex.get(word);
        if (index == null) {
            throw new IllegalArgumentException("Word not in vocabulary: " + word);
        }
        return index;
    }

    public String decode(int index) {
        return indexToWord[index];
    }

    public static List<String> splitIntoWords(String text) {
        return List.of(text.trim().split("\\s+"));
    }
}
