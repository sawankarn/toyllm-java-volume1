package com.toyllm.ch16;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Loads the Tiny Shakespeare corpus from its HuggingFace CSV export.
 *
 * <p><b>Dataset:</b> Tiny Shakespeare (Andrej Karpathy).
 * <b>Official source:</b> <a href="https://huggingface.co/datasets/karpathy/tiny_shakespeare">
 * https://huggingface.co/datasets/karpathy/tiny_shakespeare</a>.
 * <b>What's used:</b> the {@code train.csv} split, progressively larger
 * character subsets per chapter (see each chapter's HTML for the exact
 * stage). <b>Redistribution:</b> this class does not ship a copy of the
 * dataset -- it reads a local file the reader downloads themselves.
 *
 * <p>The CSV has one column ({@code text}) and exactly one data row: the
 * entire corpus, double-quoted, with literal newlines preserved inside the
 * quotes (valid per RFC 4180). There are no escaped/doubled quotes
 * anywhere in this file, so this loader only needs to strip the header
 * line and the field's opening/closing quote -- a general-purpose CSV
 * parser would be overkill for this one specific, verified shape.
 */
public final class ShakespeareCorpus {

    private ShakespeareCorpus() {
    }

    public static String loadFull(Path csvPath) {
        String raw;
        try {
            raw = Files.readString(csvPath, StandardCharsets.UTF_8);
        } catch (IOException e) {
            throw new UncheckedIOException("Could not read Tiny Shakespeare corpus from " + csvPath, e);
        }

        int firstNewline = raw.indexOf('\n');
        if (firstNewline == -1 || !raw.substring(0, firstNewline).trim().equals("text")) {
            throw new IllegalArgumentException("Expected a 'text' header line in " + csvPath);
        }

        String field = raw.substring(firstNewline + 1).stripTrailing();
        if (field.length() < 2 || field.charAt(0) != '"' || field.charAt(field.length() - 1) != '"') {
            throw new IllegalArgumentException("Expected the text column to be a single quoted field in " + csvPath);
        }
        return field.substring(1, field.length() - 1);
    }

    /**
     * Loads only the first {@code characterCount} characters -- the
     * blueprint's staged progression (5K, then 10K, then 50K characters)
     * for working with a manageable subset before scaling up.
     */
    public static String loadSubset(Path csvPath, int characterCount) {
        String full = loadFull(csvPath);
        return full.substring(0, Math.min(characterCount, full.length()));
    }
}
