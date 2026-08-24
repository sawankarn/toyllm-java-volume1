package com.toyllm.ch14;

import com.toyllm.nn.Layer;
import com.toyllm.nn.NeuralNetwork;
import com.toyllm.nn.Neuron;

import java.util.Random;

/**
 * Trains a 2-2-1 network on XOR using {@link NeuralNetwork#trainOneExample}
 * (real backpropagation), starting from small random weights -- not the
 * hand-solved network from Chapter 12/13. Where Chapter 11's single neuron
 * plateaued at 0.25 loss and 0.5 predictions, this network, with one hidden
 * layer and a real chain-rule-based training algorithm, should not.
 */
public final class XorBackpropExperiment {

    private static final double[][] INPUTS = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    private static final double[] TARGETS = {0, 1, 1, 0};

    private XorBackpropExperiment() {
    }

    public static void main(String[] args) {
        NeuralNetwork network = randomlyInitializedNetwork(new Random(42));
        double learningRate = 0.5;
        int epochs = 5000;

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double lastLoss = Double.NaN;
            for (int i = 0; i < INPUTS.length; i++) {
                lastLoss = network.trainOneExample(INPUTS[i], new double[]{TARGETS[i]}, learningRate);
            }
            if (epoch == 1 || epoch % 500 == 0) {
                System.out.printf("epoch %-4d loss (last example)=%.6f%n", epoch, lastLoss);
            }
        }

        System.out.println("Final predictions:");
        for (int i = 0; i < INPUTS.length; i++) {
            double prediction = network.forward(INPUTS[i])[0];
            System.out.printf("  input=[%.0f, %.0f] -> predict=%.4f (target=%.1f)%n",
                    INPUTS[i][0], INPUTS[i][1], prediction, TARGETS[i]);
        }
    }

    private static NeuralNetwork randomlyInitializedNetwork(Random random) {
        Layer hidden = new Layer(randomNeuron(random, 2), randomNeuron(random, 2));
        Layer output = new Layer(randomNeuron(random, 2));
        return new NeuralNetwork(hidden, output);
    }

    private static Neuron randomNeuron(Random random, int inputCount) {
        double[] weights = new double[inputCount];
        for (int i = 0; i < inputCount; i++) {
            weights[i] = random.nextDouble() * 2 - 1;
        }
        return new Neuron(weights, random.nextDouble() * 2 - 1);
    }
}
