package com.toyllm.training;

import org.junit.jupiter.api.Test;

import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class DataLoaderTest {

    @Test
    void targetIsInputShiftedOnePositionLater() {
        int[] tokens = {10, 11, 12, 13, 14, 15, 16, 17};
        DataLoader loader = new DataLoader(tokens, 3, new Random(1));

        DataLoader.Example example = loader.randomExample();

        assertEquals(3, example.input().length);
        assertEquals(3, example.target().length);
        for (int i = 0; i < example.input().length - 1; i++) {
            assertEquals(example.input()[i + 1], example.target()[i],
                    "target[i] must equal input[i+1] -- the token that actually came next");
        }
    }

    @Test
    void everyExampleIsAContiguousWindowOfTheOriginalTokenStream() {
        int[] tokens = {10, 11, 12, 13, 14, 15, 16, 17};
        DataLoader loader = new DataLoader(tokens, 3, new Random(2));

        for (int trial = 0; trial < 20; trial++) {
            DataLoader.Example example = loader.randomExample();
            boolean matchedSomewhere = false;
            for (int start = 0; start <= tokens.length - 4; start++) {
                int[] expectedInput = {tokens[start], tokens[start + 1], tokens[start + 2]};
                int[] expectedTarget = {tokens[start + 1], tokens[start + 2], tokens[start + 3]};
                if (java.util.Arrays.equals(expectedInput, example.input())
                        && java.util.Arrays.equals(expectedTarget, example.target())) {
                    matchedSomewhere = true;
                    break;
                }
            }
            assertEquals(true, matchedSomewhere, "every sampled example must be a real window of the token stream");
        }
    }

    @Test
    void randomBatchProducesExactlyTheRequestedCount() {
        int[] tokens = new int[100];
        for (int i = 0; i < tokens.length; i++) {
            tokens[i] = i;
        }
        DataLoader loader = new DataLoader(tokens, 8, new Random(3));

        DataLoader.Example[] batch = loader.randomBatch(5);

        assertEquals(5, batch.length);
        for (DataLoader.Example example : batch) {
            assertEquals(8, example.input().length);
            assertEquals(8, example.target().length);
        }
    }

    @Test
    void rejectsATokenStreamTooShortToFormEvenOneExample() {
        int[] tooShort = {1, 2, 3};

        assertThrows(IllegalArgumentException.class, () -> new DataLoader(tooShort, 5, new Random(1)));
    }
}
