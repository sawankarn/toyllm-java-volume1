package com.toyllm.training;

/**
 * Mean squared error: the loss function {@code DoublingLearner} (Chapter 4)
 * used, pulled out into its own reusable, model-agnostic building block.
 */
public final class Loss {

    private Loss() {
    }

    public static double meanSquaredError(double[] predictions, double[] targets) {
        requireSameLength(predictions, targets);

        double sum = 0.0;
        for (int i = 0; i < predictions.length; i++) {
            double error = predictions[i] - targets[i];
            sum += error * error;
        }
        return sum / predictions.length;
    }

    /**
     * The gradient of mean squared error with respect to each prediction:
     * dL/dPrediction_i = 2*(prediction_i - target_i) / n. A model still
     * needs its own dPrediction/dWeight to turn this into dL/dWeight via
     * the chain rule -- Chapter 14 (backpropagation) is that chain rule,
     * applied automatically across every layer instead of by hand.
     */
    public static double[] meanSquaredErrorGradient(double[] predictions, double[] targets) {
        requireSameLength(predictions, targets);

        double[] gradient = new double[predictions.length];
        for (int i = 0; i < predictions.length; i++) {
            gradient[i] = 2.0 * (predictions[i] - targets[i]) / predictions.length;
        }
        return gradient;
    }

    private static void requireSameLength(double[] predictions, double[] targets) {
        if (predictions.length != targets.length) {
            throw new IllegalArgumentException(
                    "predictions and targets must have the same length: " +
                            predictions.length + " vs " + targets.length);
        }
    }

    /**
     * Cross-entropy loss: -log(probability the model assigned to the
     * actually-correct class). A confident, correct prediction (probability
     * near 1) produces a loss near 0; a confident, wrong prediction
     * (probability near 0) produces a very large loss -- cross-entropy
     * punishes confident mistakes far more harshly than mean squared error
     * does, which is exactly why it's the standard loss for classification
     * and for next-token prediction (Chapter 18).
     */
    public static double crossEntropy(double[] probabilities, int targetIndex) {
        return -Math.log(probabilities[targetIndex]);
    }

    /**
     * The gradient of cross-entropy loss with respect to the LOGITS,
     * assuming those logits were passed through softmax to produce
     * {@code probabilities} -- softmax and cross-entropy combine into this
     * remarkably simple form: predicted probabilities minus the one-hot
     * target. Deriving this requires the chain rule through softmax itself,
     * which is why it's stated here rather than re-derived from scratch
     * every time it's used.
     */
    public static double[] softmaxCrossEntropyGradient(double[] probabilities, int targetIndex) {
        double[] gradient = probabilities.clone();
        gradient[targetIndex] -= 1.0;
        return gradient;
    }
}
