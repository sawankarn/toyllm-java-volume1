package com.toyllm.ch01;

/**
 * The five terms Chapter 1 untangles, in nesting order: each one is a
 * narrower idea living inside the one before it. This is a glossary, not a
 * model -- it holds definitions, not behavior. The real building starts in
 * Chapter 4.
 */
public enum AITerm {

    ARTIFICIAL_INTELLIGENCE(
            "Any technique that makes a computer behave in a way we'd call intelligent -- "
                    + "including plain hardcoded rules that involve no learning at all."),

    MACHINE_LEARNING(
            "A way of building AI where the behavior comes from patterns found in data, "
                    + "instead of being hand-written as explicit rules."),

    DEEP_LEARNING(
            "A way of doing machine learning using layered networks of many simple units, "
                    + "each layer learning a slightly more abstract pattern than the one before it."),

    GENERATIVE_AI(
            "A use of machine learning (usually deep learning) that produces new content -- "
                    + "text, images, audio -- rather than only predicting a label or a number."),

    LARGE_LANGUAGE_MODEL(
            "A deep learning model, trained on enormous amounts of text, whose one job is to "
                    + "predict the next token -- and whose generated text is that prediction repeated.");

    private final String definition;

    AITerm(String definition) {
        this.definition = definition;
    }

    public String definition() {
        return definition;
    }
}
