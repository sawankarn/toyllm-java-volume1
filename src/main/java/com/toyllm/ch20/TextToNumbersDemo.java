package com.toyllm.ch20;

import com.toyllm.ch16.CharacterTokenizer;

/**
 * Makes "text becomes numbers" concrete using a tool already built --
 * Chapter 16's {@code CharacterTokenizer} -- rather than introducing
 * anything new. This chapter's only job is showing exactly what a neural
 * network receives instead of text, and why that has to be true at all.
 */
public final class TextToNumbersDemo {

    private TextToNumbersDemo() {
    }

    public static int[] textToTokenIds(String text, CharacterTokenizer tokenizer) {
        int[] ids = new int[text.length()];
        for (int i = 0; i < text.length(); i++) {
            ids[i] = tokenizer.encode(text.charAt(i));
        }
        return ids;
    }
}
