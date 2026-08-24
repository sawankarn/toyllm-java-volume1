package com.toyllm.ch15;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class ToyNextTokenPredictorTest {

    @Test
    void predictsOneCharacterAtATimeFromAKnownContext() {
        ToyNextTokenPredictor predictor = new ToyNextTokenPredictor();

        assertEquals('v', predictor.predictNext("I love Ja"));
        assertEquals('a', predictor.predictNext("I love Jav"));
    }

    @Test
    void predictsTheHighestProbabilityOptionWhenMultipleExist() {
        ToyNextTokenPredictor predictor = new ToyNextTokenPredictor();

        // "I love Java" -> '!' at 0.6 vs '.' at 0.4; '!' should win.
        assertEquals('!', predictor.predictNext("I love Java"));
    }

    @Test
    void generateFeedsEachPredictionBackInAsTheNextContext() {
        ToyNextTokenPredictor predictor = new ToyNextTokenPredictor();

        String result = predictor.generate("I love Ja", 3);

        assertEquals("I love Java!", result);
    }

    @Test
    void rejectsAContextWithNoKnownDistribution() {
        ToyNextTokenPredictor predictor = new ToyNextTokenPredictor();

        assertThrows(IllegalArgumentException.class, () -> predictor.predictNext("something unseen"));
    }
}
