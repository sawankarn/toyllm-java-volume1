package com.toyllm.ch15;

import java.util.LinkedHashMap;
import java.util.Map;

/**
 * A hand-built, hardcoded illustration of "predict the next token, then
 * feed the result back in and repeat" -- the mechanism Chapter 1 claimed
 * explains every LLM capability, made literal and executable for the
 * first time. The distributions here are entirely made up, keyed by exact
 * context strings; Chapter 16 replaces this with distributions actually
 * learned by counting characters in real text.
 */
public class ToyNextTokenPredictor {

    private final Map<String, Map<Character, Double>> distributions = new LinkedHashMap<>();

    public ToyNextTokenPredictor() {
        distributions.put("I love Ja", Map.of('v', 1.0));
        distributions.put("I love Jav", Map.of('a', 1.0));
        distributions.put("I love Java", Map.of('!', 0.6, '.', 0.4));
    }

    public char predictNext(String context) {
        Map<Character, Double> distribution = distributions.get(context);
        if (distribution == null) {
            throw new IllegalArgumentException("No distribution known for context: \"" + context + "\"");
        }

        char best = ' ';
        double bestProbability = -1.0;
        for (Map.Entry<Character, Double> entry : distribution.entrySet()) {
            if (entry.getValue() > bestProbability) {
                best = entry.getKey();
                bestProbability = entry.getValue();
            }
        }
        return best;
    }

    /**
     * Generation is exactly this loop: predict one token, append it,
     * predict again from the now-longer context. Nothing about generating
     * a whole sentence is different in kind from generating one character
     * -- it's this same step, repeated.
     */
    public String generate(String seed, int stepsToGenerate) {
        StringBuilder result = new StringBuilder(seed);
        for (int i = 0; i < stepsToGenerate; i++) {
            char next = predictNext(result.toString());
            result.append(next);
        }
        return result.toString();
    }
}
