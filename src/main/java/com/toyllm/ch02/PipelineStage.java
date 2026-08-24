package com.toyllm.ch02;

/**
 * The nine stages every LLM request passes through, from raw text to
 * generated text. Chapter 2 only names and orders these stages -- nothing
 * in this package is a real tokenizer, embedding layer, or transformer.
 * Those are built for real starting in Part V (tokenizer), Part VI
 * (embeddings), and Part VIII (transformer).
 */
public enum PipelineStage {

    TEXT("Text", "The raw string a user typed."),
    TOKENS("Tokens", "The text split into small pieces -- characters, words, or subwords."),
    TOKEN_IDS("Token IDs", "Each token looked up in a vocabulary and replaced by an integer."),
    EMBEDDINGS("Embeddings", "Each token ID replaced by a learned vector of numbers."),
    TRANSFORMER("Transformer", "Stacked attention + feed-forward blocks that mix information across the sequence."),
    LOGITS("Logits", "One raw score per vocabulary entry, describing how likely it is to come next."),
    PROBABILITIES("Probabilities", "Logits turned into a proper probability distribution via softmax."),
    NEXT_TOKEN("Next Token", "One token sampled (or picked greedily) from that distribution."),
    GENERATED_TEXT("Generated Text", "The chosen token decoded back to text and appended to the output.");

    private final String label;
    private final String description;

    PipelineStage(String label, String description) {
        this.label = label;
        this.description = description;
    }

    public String label() {
        return label;
    }

    public String description() {
        return description;
    }
}
