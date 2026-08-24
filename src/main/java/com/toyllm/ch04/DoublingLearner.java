package com.toyllm.ch04;

/**
 * The smallest possible learning experiment: learn a single weight {@code w}
 * so that {@code predict(x) = w * x} matches a tiny doubling dataset
 * (1-&gt;2, 2-&gt;4, 3-&gt;6, ...). No library, no autograd -- the gradient of
 * mean squared error with respect to {@code w} is derived by hand in
 * Chapter 4 and coded directly here.
 */
public class DoublingLearner {

    private double weight;

    public DoublingLearner(double initialWeight) {
        this.weight = initialWeight;
    }

    public double weight() {
        return weight;
    }

    public double predict(double x) {
        return weight * x;
    }

    /**
     * Runs one epoch of batch gradient descent over the whole dataset and
     * returns the mean squared error loss <em>before</em> this epoch's
     * update, so callers can watch loss fall epoch over epoch.
     *
     * <p>Loss: L = mean((w*x - y)^2)
     * <p>Gradient: dL/dw = mean(2 * (w*x - y) * x)
     */
    public double trainOneEpoch(double[] xs, double[] ys, double learningRate) {
        if (xs.length != ys.length || xs.length == 0) {
            throw new IllegalArgumentException("xs and ys must be the same non-zero length");
        }

        double lossSum = 0.0;
        double gradientSum = 0.0;

        for (int i = 0; i < xs.length; i++) {
            double error = weight * xs[i] - ys[i];
            lossSum += error * error;
            gradientSum += 2 * error * xs[i];
        }

        double meanLoss = lossSum / xs.length;
        double meanGradient = gradientSum / xs.length;

        weight -= learningRate * meanGradient;

        return meanLoss;
    }
}
