package com.toyllm.tokenizer;

import java.util.ArrayList;
import java.util.List;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * A general-purpose word/punctuation tokenizer: splits text into word
 * chunks and punctuation marks as separate tokens, builds a {@link
 * Vocabulary} from a corpus, and exposes encode/decode. This directly
 * fixes Chapter 17's whitespace-splitting problem -- {@code "Java,"} and
 * {@code "Java"} become the two tokens {@code ["Java", ","]}, sharing the
 * same {@code "Java"} vocabulary entry instead of silently fragmenting it.
 */
public class Tokenizer {

    private static final Pattern WORD_OR_PUNCTUATION = Pattern.compile("\\w+|[^\\w\\s]");

    private final Vocabulary vocabulary;

    public Tokenizer(String corpus) {
        this.vocabulary = new Vocabulary(splitIntoTokens(corpus));
    }

    public static List<String> splitIntoTokens(String text) {
        List<String> tokens = new ArrayList<>();
        Matcher matcher = WORD_OR_PUNCTUATION.matcher(text);
        while (matcher.find()) {
            tokens.add(matcher.group());
        }
        return tokens;
    }

    public Vocabulary vocabulary() {
        return vocabulary;
    }

    public int[] encode(String text) {
        List<String> tokens = splitIntoTokens(text);
        int[] ids = new int[tokens.size()];
        for (int i = 0; i < tokens.size(); i++) {
            ids[i] = vocabulary.idOf(tokens.get(i));
        }
        return ids;
    }

    public String decode(int[] ids) {
        StringBuilder result = new StringBuilder();
        for (int i = 0; i < ids.length; i++) {
            if (i > 0) {
                result.append(' ');
            }
            result.append(vocabulary.tokenOf(ids[i]));
        }
        return result.toString();
    }
}
