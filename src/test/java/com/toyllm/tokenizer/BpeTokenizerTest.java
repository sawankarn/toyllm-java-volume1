package com.toyllm.tokenizer;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class BpeTokenizerTest {

    // The classic Sennrich et al. BPE example: "low" and "newer"-family
    // words with deliberately skewed frequencies, small enough to trace
    // every merge by hand.
    private static final String CORPUS =
            "low low low low low lowest lowest newer newer newer newer newer newer wider wider wider new new";

    @Test
    void firstMergeIsTheMostFrequentAdjacentPairAcrossTheWholeCorpus() {
        BpeTokenizer tokenizer = new BpeTokenizer(CORPUS, 1);

        List<String[]> merges = tokenizer.merges();
        assertEquals(1, merges.size());
        // 'e'+'r' occurs 9 times total: newer(x6) + wider(x3), more than any other pair.
        assertEquals("e", merges.get(0)[0]);
        assertEquals("r", merges.get(0)[1]);
    }

    @Test
    void sixMergesReproduceTheClassicWorkedExample() {
        BpeTokenizer tokenizer = new BpeTokenizer(CORPUS, 6);

        assertEquals(List.of("low"), tokenizer.tokenizeWord("low"));
        assertEquals(List.of("low", "e", "s", "t"), tokenizer.tokenizeWord("lowest"));
        assertEquals(List.of("newer"), tokenizer.tokenizeWord("newer"));
        assertEquals(List.of("w", "i", "d", "er"), tokenizer.tokenizeWord("wider"));
        assertEquals(List.of("new"), tokenizer.tokenizeWord("new"));
    }

    @Test
    void mergesAreLearnedInAFixedReproducibleOrder() {
        BpeTokenizer tokenizer = new BpeTokenizer(CORPUS, 6);

        List<String[]> merges = tokenizer.merges();
        assertEquals(6, merges.size());
        assertEquals("e", merges.get(0)[0]);
        assertEquals("r", merges.get(0)[1]);
        assertEquals("n", merges.get(1)[0]);
        assertEquals("e", merges.get(1)[1]);
        assertEquals("ne", merges.get(2)[0]);
        assertEquals("w", merges.get(2)[1]);
        assertEquals("l", merges.get(3)[0]);
        assertEquals("o", merges.get(3)[1]);
        assertEquals("lo", merges.get(4)[0]);
        assertEquals("w", merges.get(4)[1]);
        assertEquals("new", merges.get(5)[0]);
        assertEquals("er", merges.get(5)[1]);
    }

    @Test
    void aWordNeverSeenDuringTrainingStillTokenizesIntoKnownSubwordPieces() {
        BpeTokenizer tokenizer = new BpeTokenizer(CORPUS, 6);

        // "lower" was never in the training corpus. Applying the six
        // learned merges in order: l+o->lo, lo+w->low, e+r->er (learned
        // first, so it fires on the standalone "e","r" left over) --
        // "new"+"er" never matches since no "new" symbol exists here.
        List<String> tokens = tokenizer.tokenizeWord("lower");

        assertEquals(List.of("low", "er"), tokens);
    }

    @Test
    void stopsEarlyIfFewerMergesThanRequestedAreLearnable() {
        BpeTokenizer tokenizer = new BpeTokenizer("aa", 10);

        // "aa" has exactly one possible merge ('a'+'a'); requesting 10 must not fail.
        assertEquals(1, tokenizer.merges().size());
    }
}
