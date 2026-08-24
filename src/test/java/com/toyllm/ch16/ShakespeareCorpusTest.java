package com.toyllm.ch16;

import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class ShakespeareCorpusTest {

    // toyllm/datasets/tiny shakespeare/train.csv, relative to the Maven
    // project root (toyllm/code/). Not committed to the repository --
    // readers download it themselves from the official HuggingFace source
    // (see toyllm/.gitignore and this chapter's dataset-attribution note).
    private static final Path TRAIN_CSV = Path.of("../datasets/tiny shakespeare/train.csv");

    @Test
    void loadsTheFullCorpusAtItsKnownLength() {
        assumeTrue(Files.exists(TRAIN_CSV), "Tiny Shakespeare train.csv not present locally -- see README for download instructions");

        String corpus = ShakespeareCorpus.loadFull(TRAIN_CSV);

        assertEquals(1_003_854, corpus.length());
        assertTrue(corpus.startsWith("First Citizen:"));
    }

    @Test
    void loadSubsetTruncatesToTheRequestedCharacterCount() {
        assumeTrue(Files.exists(TRAIN_CSV), "Tiny Shakespeare train.csv not present locally -- see README for download instructions");

        String subset = ShakespeareCorpus.loadSubset(TRAIN_CSV, 5000);

        assertEquals(5000, subset.length());
        assertTrue(subset.startsWith("First Citizen:"));
    }
}
