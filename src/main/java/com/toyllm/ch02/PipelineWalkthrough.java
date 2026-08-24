package com.toyllm.ch02;

import java.util.List;

/**
 * A hardcoded, illustrative walk through {@link PipelineStage} for the
 * prompt "I love Jav". Every value here is made up by hand -- there is no
 * real tokenizer or model behind it yet. The point is to make the pipeline
 * diagram concrete before any stage is actually implemented.
 */
public final class PipelineWalkthrough {

    private PipelineWalkthrough() {
    }

    public static List<String> narrate(String prompt) {
        return List.of(
                describe(PipelineStage.TEXT, "\"" + prompt + "\""),
                describe(PipelineStage.TOKENS, "[\"I\", \" love\", \" Jav\"]"),
                describe(PipelineStage.TOKEN_IDS, "[301, 891, 47]"),
                describe(PipelineStage.EMBEDDINGS, "[[0.12, -0.08, ...], [0.55, 0.31, ...], [-0.02, 0.44, ...]]"),
                describe(PipelineStage.TRANSFORMER, "context-mixed vectors, same shape as the embeddings"),
                describe(PipelineStage.LOGITS, "[..., 2.1 (\"a\"), ..., -0.4 (\"Script\"), ...]"),
                describe(PipelineStage.PROBABILITIES, "[..., 0.86 (\"a\"), ..., 0.03 (\"Script\"), ...]"),
                describe(PipelineStage.NEXT_TOKEN, "\"a\" (highest probability)"),
                describe(PipelineStage.GENERATED_TEXT, "\"I love Java\"")
        );
    }

    private static String describe(PipelineStage stage, String exampleValue) {
        return stage.label() + ": " + exampleValue;
    }
}
