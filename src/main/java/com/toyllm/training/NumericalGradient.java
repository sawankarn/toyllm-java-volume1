package com.toyllm.training;

import java.util.function.DoubleUnaryOperator;

/**
 * Estimates a derivative purely by evaluating the function at two nearby
 * points -- no calculus rules, no symbolic differentiation. This is
 * "gradient checking": a real technique used to verify that a hand-derived
 * or backpropagated gradient (Chapter 14) is actually correct, by comparing
 * it against this slower but much harder-to-get-wrong estimate.
 */
public final class NumericalGradient {

    private static final double DEFAULT_EPSILON = 1e-5;

    private NumericalGradient() {
    }

    public static double estimate(DoubleUnaryOperator f, double x) {
        return estimate(f, x, DEFAULT_EPSILON);
    }

    /**
     * Central difference: (f(x+epsilon) - f(x-epsilon)) / (2*epsilon).
     * Central difference is used instead of the simpler forward difference
     * ((f(x+epsilon) - f(x)) / epsilon) because it cancels out the next
     * term of the Taylor expansion, making it a noticeably more accurate
     * estimate for the same epsilon.
     */
    public static double estimate(DoubleUnaryOperator f, double x, double epsilon) {
        double forward = f.applyAsDouble(x + epsilon);
        double backward = f.applyAsDouble(x - epsilon);
        return (forward - backward) / (2 * epsilon);
    }
}
