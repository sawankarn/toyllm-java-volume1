package com.toyllm;

/**
 * The handful of numbers that fully determine a ToyLLM's size --
 * Chapter 35 worked out, by hand, exactly how each one trades off against
 * memory. This record exists purely so the Learning and Laptop
 * Configurations can be passed around as one value instead of five loose
 * ints that are easy to mix up.
 */
public record ToyLLMConfig(
        int vocabularySize,
        int contextLength,
        int embeddingDim,
        int numLayers,
        int numHeads,
        int hiddenDim) {

    public ToyLLMConfig {
        if (embeddingDim % numHeads != 0) {
            throw new IllegalArgumentException(
                    "embeddingDim " + embeddingDim + " must divide evenly by numHeads " + numHeads);
        }
    }

    /** Chapter 35's Learning Configuration: extremely small, optimized for understanding and debugging. */
    public static ToyLLMConfig learningConfiguration() {
        return new ToyLLMConfig(1000, 64, 64, 2, 2, 256);
    }

    /** Chapter 35's Laptop Configuration: still small, but capable of producing more interesting results. */
    public static ToyLLMConfig laptopConfiguration() {
        return new ToyLLMConfig(4000, 128, 128, 4, 4, 512);
    }

    public int headDim() {
        return embeddingDim / numHeads;
    }
}
