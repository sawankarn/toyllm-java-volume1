package com.toyllm.ch01;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;

class AITermTest {

    @Test
    void definesExactlyTheFiveNestedTermsInOrder() {
        AITerm[] terms = AITerm.values();

        assertEquals(5, terms.length);
        assertEquals(AITerm.ARTIFICIAL_INTELLIGENCE, terms[0]);
        assertEquals(AITerm.LARGE_LANGUAGE_MODEL, terms[terms.length - 1]);
    }

    @Test
    void everyTermHasANonBlankDefinition() {
        for (AITerm term : AITerm.values()) {
            assertFalse(term.definition().isBlank(), term + " must have a definition");
        }
    }
}
