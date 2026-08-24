package com.toyllm.ch16;

import java.util.HashMap;
import java.util.Map;
import java.util.TreeSet;

/**
 * Turns text into integer character IDs and back. The vocabulary is built
 * from whatever characters actually appear in a corpus, sorted for a
 * stable, reproducible ordering -- not a fixed, predetermined alphabet.
 * Part V replaces this with a general-purpose, subword-aware tokenizer;
 * this one only ever sees single characters.
 */
public class CharacterTokenizer {

    private final char[] indexToChar;
    private final Map<Character, Integer> charToIndex = new HashMap<>();

    public CharacterTokenizer(String corpus) {
        TreeSet<Character> uniqueChars = new TreeSet<>();
        for (char c : corpus.toCharArray()) {
            uniqueChars.add(c);
        }

        indexToChar = new char[uniqueChars.size()];
        int i = 0;
        for (char c : uniqueChars) {
            indexToChar[i] = c;
            charToIndex.put(c, i);
            i++;
        }
    }

    public int vocabularySize() {
        return indexToChar.length;
    }

    public int encode(char c) {
        Integer index = charToIndex.get(c);
        if (index == null) {
            throw new IllegalArgumentException("Character not in vocabulary: " + c);
        }
        return index;
    }

    public char decode(int index) {
        return indexToChar[index];
    }
}
