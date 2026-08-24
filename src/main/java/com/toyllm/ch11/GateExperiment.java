package com.toyllm.ch11;

import com.toyllm.nn.Neuron;

import java.util.Arrays;

/**
 * Trains a single {@link Neuron} on two gates: AND (linearly separable --
 * one straight line can split its true and false cases) and XOR (not
 * linearly separable -- no straight line can). The AND run succeeds; the
 * XOR run is left running in this same class specifically to demonstrate
 * that it does not, and cannot, with only one neuron.
 */
public final class GateExperiment {

    private static final double[][] INPUTS = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};

    private GateExperiment() {
    }

    public static void main(String[] args) {
        System.out.println("=== AND gate ===");
        run(new double[]{0, 0, 0, 1}, 2000, 0.5);

        System.out.println("=== XOR gate ===");
        run(new double[]{0, 1, 1, 0}, 2000, 0.5);
    }

    private static void run(double[] targets, int epochs, double learningRate) {
        Neuron neuron = new Neuron(new double[]{0.1, -0.2}, 0.0);

        double loss = Double.NaN;
        for (int epoch = 1; epoch <= epochs; epoch++) {
            loss = neuron.trainOneEpoch(INPUTS, targets, learningRate);
            if (epoch == 1 || epoch % 200 == 0) {
                double[] w = neuron.weights();
                System.out.printf("epoch %-4d loss=%.6f weights=[%.4f, %.4f] bias=%.4f%n",
                        epoch, loss, w[0], w[1], neuron.bias());
            }
        }

        System.out.println("Final predictions:");
        for (int i = 0; i < INPUTS.length; i++) {
            System.out.printf("  input=%s -> predict=%.4f (target=%.1f)%n",
                    Arrays.toString(INPUTS[i]), neuron.predict(INPUTS[i]), targets[i]);
        }
        System.out.println();
    }
}
