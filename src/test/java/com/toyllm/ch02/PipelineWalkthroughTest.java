package com.toyllm.ch02;

import org.junit.jupiter.api.Test;

import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class PipelineWalkthroughTest {

    @Test
    void narratesAllNineStagesInOrder() {
        List<String> narration = PipelineWalkthrough.narrate("I love Jav");

        assertEquals(PipelineStage.values().length, narration.size());
        assertTrue(narration.get(0).startsWith("Text:"));
        assertTrue(narration.get(narration.size() - 1).startsWith("Generated Text:"));
    }

    @Test
    void endsWithTheCompletedWordFromTheExamplePrompt() {
        List<String> narration = PipelineWalkthrough.narrate("I love Jav");

        assertTrue(narration.get(narration.size() - 1).contains("I love Java"));
    }
}
