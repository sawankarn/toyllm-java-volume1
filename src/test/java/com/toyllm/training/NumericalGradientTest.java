package com.toyllm.training;

import com.toyllm.ch04.DoublingLearner;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;

class NumericalGradientTest {

    @Test
    void estimatesTheDerivativeOfXSquaredAtThreeAsSix() {
        // d/dx(x^2) = 2x, so at x=3 the true derivative is 6.
        double estimate = NumericalGradient.estimate(x -> x * x, 3.0);

        assertEquals(6.0, estimate, 1e-4);
    }

    @Test
    void estimatesTheDerivativeOfAConstantFunctionAsZero() {
        double estimate = NumericalGradient.estimate(x -> 42.0, 7.0);

        assertEquals(0.0, estimate, 1e-9);
    }

    @Test
    void matchesChapterFoursHandDerivedGradientAtTheStartingWeight() {
        double[] xs = {1, 2, 3, 4, 5};
        double[] ys = {2, 4, 6, 8, 10};

        // Chapter 4 derived dL/dw = -44.0 by hand at w = 0. This checks
        // that same point purely by evaluating the loss at two nearby
        // weights -- no derivative formula, no chain rule, just numbers.
        double estimate = NumericalGradient.estimate(w -> lossAt(w, xs, ys), 0.0);

        assertEquals(-44.0, estimate, 1e-3);
    }

    private static double lossAt(double weight, double[] xs, double[] ys) {
        double[] predictions = new double[xs.length];
        for (int i = 0; i < xs.length; i++) {
            predictions[i] = weight * xs[i];
        }
        return Loss.meanSquaredError(predictions, ys);
    }

    @Test
    void agreesWithDoublingLearnersOwnAnalyticalGradientAfterOneEpoch() {
        double[] xs = {1, 2, 3, 4, 5};
        double[] ys = {2, 4, 6, 8, 10};

        DoublingLearner learner = new DoublingLearner(0.0);
        double lossBefore = learner.trainOneEpoch(xs, ys, 0.01);
        // weight moved from 0.0 by (learningRate * gradient) = 0.01 * 44.0 = 0.44
        double impliedAnalyticalGradient = -(learner.weight() - 0.0) / 0.01;

        double numericalGradient = NumericalGradient.estimate(w -> lossAt(w, xs, ys), 0.0);

        assertEquals(numericalGradient, impliedAnalyticalGradient, 1e-2);
        assertEquals(44.0, lossBefore, 1e-9);
    }
}
