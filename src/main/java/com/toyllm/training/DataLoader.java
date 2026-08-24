package com.toyllm.training;

import java.util.Arrays;
import java.util.Random;

/**
 * Turns one long stream of token IDs into (input, target) training pairs
 * for autoregressive next-token prediction: {@code target} is exactly
 * {@code input} shifted one position to the right, so training on
 * position {@code i} always means "given everything up to here, predict
 * the token that actually came next" -- the same setup Chapter 19's
 * bigram model used, generalized to a full context window instead of one
 * character of history.
 */
public class DataLoader {

    private final int[] tokens;
    private final int contextLength;
    private final Random random;

    public DataLoader(int[] tokens, int contextLength, Random random) {
        if (tokens.length <= contextLength) {
            throw new IllegalArgumentException(
                    "need more than contextLength+1 tokens to form even one example: have "
                            + tokens.length + ", need > " + contextLength);
        }
        this.tokens = tokens;
        this.contextLength = contextLength;
        this.random = random;
    }

    public record Example(int[] input, int[] target) {
    }

    /** One randomly-positioned window of contextLength tokens, and that same window shifted one position later. */
    public Example randomExample() {
        int maxStart = tokens.length - contextLength - 1;
        int start = random.nextInt(maxStart + 1);
        int[] input = Arrays.copyOfRange(tokens, start, start + contextLength);
        int[] target = Arrays.copyOfRange(tokens, start + 1, start + contextLength + 1);
        return new Example(input, target);
    }

    /**
     * {@code batchSize} independently-sampled examples. This book processes
     * each example in a batch with its own forward and backward pass,
     * accumulating gradients before one shared optimizer step -- real
     * batching, mathematically, just not vectorized into one big matrix
     * operation the way a production implementation would for speed.
     */
    public Example[] randomBatch(int batchSize) {
        Example[] batch = new Example[batchSize];
        for (int i = 0; i < batchSize; i++) {
            batch[i] = randomExample();
        }
        return batch;
    }
}
