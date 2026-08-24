package com.toyllm.tokenizer;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.TreeSet;

/**
 * A bidirectional mapping between tokens (arbitrary strings -- single
 * characters, whole words, or subword pieces) and integer IDs, with two
 * reserved special tokens every vocabulary carries regardless of corpus:
 *
 * <ul>
 *   <li>{@code <UNK>} (id 0) -- stands in for any token encountered at
 *       encode time that was never seen while building the vocabulary.
 *       Chapters 16 and 17's tokenizers had no such token; they simply
 *       threw an exception on an unseen character or word instead.</li>
 *   <li>{@code <PAD>} (id 1) -- a placeholder reserved for batching
 *       sequences of different lengths to a common length (not exercised
 *       by this book's training loops yet, but a standard fixture of
 *       every real tokenizer's vocabulary).</li>
 * </ul>
 */
public class Vocabulary {

    public static final String UNKNOWN_TOKEN = "<UNK>";
    public static final String PAD_TOKEN = "<PAD>";
    public static final int UNKNOWN_ID = 0;
    public static final int PAD_ID = 1;

    private final List<String> idToToken = new ArrayList<>();
    private final Map<String, Integer> tokenToId = new HashMap<>();

    public Vocabulary(Iterable<String> tokens) {
        addReserved(UNKNOWN_TOKEN);
        addReserved(PAD_TOKEN);

        TreeSet<String> uniqueSorted = new TreeSet<>();
        for (String token : tokens) {
            uniqueSorted.add(token);
        }
        for (String token : uniqueSorted) {
            addReserved(token);
        }
    }

    private void addReserved(String token) {
        if (tokenToId.containsKey(token)) {
            return;
        }
        int id = idToToken.size();
        idToToken.add(token);
        tokenToId.put(token, id);
    }

    public int size() {
        return idToToken.size();
    }

    public int idOf(String token) {
        return tokenToId.getOrDefault(token, UNKNOWN_ID);
    }

    public String tokenOf(int id) {
        return idToToken.get(id);
    }

    public boolean contains(String token) {
        return tokenToId.containsKey(token);
    }
}
