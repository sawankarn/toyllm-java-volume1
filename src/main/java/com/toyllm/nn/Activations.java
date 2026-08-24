package com.toyllm.nn;

/**
 * The activation functions this book actually needs, implemented directly
 * against their formulas -- no library, so every curve is something you can
 * trace by hand.
 */
public final class Activations {

    private Activations() {
    }

    public static double sigmoid(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    /**
     * The derivative of sigmoid, expressed in terms of its own output:
     * sigmoid'(x) = sigmoid(x) * (1 - sigmoid(x)). Taking an already-computed
     * output instead of re-taking the input avoids calling {@code exp} twice
     * for the same neuron during backpropagation (Chapter 11, Chapter 14).
     */
    public static double sigmoidDerivativeFromOutput(double output) {
        return output * (1.0 - output);
    }

    public static double tanh(double x) {
        return Math.tanh(x);
    }

    public static double relu(double x) {
        return Math.max(0.0, x);
    }

    /**
     * The tanh-based GELU approximation used by GPT-2-style models:
     * 0.5x(1 + tanh(sqrt(2/pi) * (x + 0.044715x^3))).
     */
    public static double gelu(double x) {
        double inner = Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x);
        return 0.5 * x * (1.0 + Math.tanh(inner));
    }

    /** Applies {@link #gelu(double)} to every entry -- Chapter 31's feed-forward network needs this, not one value at a time. */
    public static double[] geluEach(double[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = gelu(values[i]);
        }
        return result;
    }

    /**
     * The derivative of {@link #gelu}, differentiating the tanh
     * approximation directly (product rule across {@code 0.5x} and
     * {@code 1+tanh(inner)}, chain rule through {@code inner}'s own
     * derivative) -- needed for Chapter 37's backward pass through the
     * feed-forward network, verified independently against numerical
     * differentiation before being trusted here.
     */
    public static double geluDerivative(double x) {
        double c = Math.sqrt(2.0 / Math.PI);
        double inner = c * (x + 0.044715 * x * x * x);
        double t = Math.tanh(inner);
        double dInner = c * (1.0 + 3.0 * 0.044715 * x * x);
        return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * dInner;
    }

    public static double[] geluDerivativeEach(double[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = geluDerivative(values[i]);
        }
        return result;
    }

    /**
     * Turns arbitrary logits into a probability distribution that sums to
     * 1. The max logit is subtracted before exponentiating -- this doesn't
     * change the mathematical result (softmax is shift-invariant) but
     * prevents {@code Math.exp} from overflowing on large logits.
     */
    public static double[] softmax(double[] logits) {
        double max = Double.NEGATIVE_INFINITY;
        for (double logit : logits) {
            max = Math.max(max, logit);
        }

        double[] exps = new double[logits.length];
        double sumExps = 0.0;
        for (int i = 0; i < logits.length; i++) {
            exps[i] = Math.exp(logits[i] - max);
            sumExps += exps[i];
        }

        double[] probabilities = new double[logits.length];
        for (int i = 0; i < logits.length; i++) {
            probabilities[i] = exps[i] / sumExps;
        }
        return probabilities;
    }
}
