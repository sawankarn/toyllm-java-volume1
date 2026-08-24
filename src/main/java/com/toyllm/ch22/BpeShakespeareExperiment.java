package com.toyllm.ch22;

import com.toyllm.ch16.ShakespeareCorpus;
import com.toyllm.tokenizer.BpeTokenizer;
import com.toyllm.tokenizer.Tokenizer;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Trains BPE on a real 10K-character Tiny Shakespeare subset and reports
 * the first 15 learned merges, plus how a real, previously-unseen-in-this-
 * exact-form word tokenizes once those merges exist.
 */
public final class BpeShakespeareExperiment {

    private BpeShakespeareExperiment() {
    }

    public static void main(String[] args) {
        Path csvPath = Path.of("../datasets/tiny shakespeare/train.csv");
        String corpus = ShakespeareCorpus.loadSubset(csvPath, 10_000);

        List<String> words = Tokenizer.splitIntoTokens(corpus);
        Map<String, Integer> frequencies = new TreeMap<>();
        for (String word : words) {
            frequencies.merge(word, 1, Integer::sum);
        }
        System.out.printf("Corpus: %,d characters, %,d word occurrences, %,d distinct words%n",
                corpus.length(), words.size(), frequencies.size());

        BpeTokenizer bpe = new BpeTokenizer(corpus, 30);
        System.out.println();
        System.out.println("First 15 learned merges:");
        List<String[]> merges = bpe.merges();
        for (int i = 0; i < 15 && i < merges.size(); i++) {
            String[] merge = merges.get(i);
            System.out.printf("  merge %-2d: \"%s\" + \"%s\" -> \"%s\"%n",
                    i + 1, merge[0], merge[1], merge[0] + merge[1]);
        }

        System.out.println();
        for (String word : new String[]{"lowest", "wherefore", "unhappiness"}) {
            System.out.printf("tokenize(\"%s\") = %s%n", word, bpe.tokenizeWord(word));
        }
    }
}
