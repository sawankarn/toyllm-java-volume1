package com.toyllm.ch04;

/**
 * Runnable entry point for Chapter 4's first experiment. Trains a
 * {@link DoublingLearner} on the dataset 1-&gt;2, 2-&gt;4, 3-&gt;6, 4-&gt;8, 5-&gt;10
 * and prints the loss log the chapter's prose walks through.
 */
public final class FirstExperiment {

    private FirstExperiment() {
    }

    public static void main(String[] args) {
        double[] xs = {1, 2, 3, 4, 5};
        double[] ys = {2, 4, 6, 8, 10};

        DoublingLearner learner = new DoublingLearner(0.0);
        double learningRate = 0.01;
        int epochs = 500;

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double weightBeforeUpdate = learner.weight();
            double loss = learner.trainOneEpoch(xs, ys, learningRate);
            if (epoch <= 10 || epoch % 100 == 0) {
                System.out.printf("Step %-4d weight: %.4f  Loss: %.6f  -> new weight: %.4f%n",
                        epoch, weightBeforeUpdate, loss, learner.weight());
            }
        }

        System.out.printf("%nLearned weight: %.4f (target: 2.0000)%n", learner.weight());
        System.out.printf("predict(6) = %.4f (expected close to 12.0, never seen during training)%n",
                learner.predict(6));
    }
}
