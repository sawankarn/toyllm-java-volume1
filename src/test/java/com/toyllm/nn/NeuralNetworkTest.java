package com.toyllm.nn;

import com.toyllm.training.NumericalGradient;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class NeuralNetworkTest {

    private static final double[][] XOR_INPUTS = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    private static final double[] XOR_TARGETS = {0, 1, 1, 0};

    /**
     * A hand-picked 2-2-1 network that structurally solves XOR: a hidden
     * OR-like neuron, a hidden AND-like neuron, and an output neuron
     * computing "OR and not AND." Nothing here is trained -- these weights
     * were derived by hand specifically to prove a multi-layer network CAN
     * represent XOR, before Chapter 14 trains one from scratch.
     */
    private static NeuralNetwork handBuiltXorSolver() {
        Neuron orLike = new Neuron(new double[]{20, 20}, -10);
        Neuron andLike = new Neuron(new double[]{20, 20}, -30);
        Layer hidden = new Layer(orLike, andLike);

        Neuron combiner = new Neuron(new double[]{20, -20}, -10);
        Layer output = new Layer(combiner);

        return new NeuralNetwork(hidden, output);
    }

    @Test
    void handBuiltNetworkForwardPassMatchesXorTruthTableClosely() {
        NeuralNetwork network = handBuiltXorSolver();

        assertEquals(0.000045, network.forward(new double[]{0, 0})[0], 1e-5);
        assertEquals(0.999955, network.forward(new double[]{0, 1})[0], 1e-5);
        assertEquals(0.999955, network.forward(new double[]{1, 0})[0], 1e-5);
        assertEquals(0.000045, network.forward(new double[]{1, 1})[0], 1e-5);
    }

    @Test
    void forwardWithIntermediatesReturnsInputThenEveryLayersOutput() {
        NeuralNetwork network = handBuiltXorSolver();

        List<double[]> activations = network.forwardWithIntermediates(new double[]{0, 1});

        assertEquals(3, activations.size(), "input, hidden layer output, output layer output");
        assertEquals(2, activations.get(0).length, "the raw 2-element input");
        assertEquals(2, activations.get(1).length, "the hidden layer's 2 neuron outputs");
        assertEquals(1, activations.get(2).length, "the output layer's 1 neuron output");
        assertEquals(0.999955, activations.get(2)[0], 1e-5);
    }

    /**
     * A small, deliberately asymmetric (not hand-solved) 2-2-1 network,
     * used only to verify that backpropagation computes correct gradients
     * -- not to demonstrate a trained, working XOR solver.
     */
    private static NeuralNetwork smallAsymmetricNetwork() {
        Neuron h1 = new Neuron(new double[]{0.15, 0.20}, 0.10);
        Neuron h2 = new Neuron(new double[]{0.25, -0.10}, -0.05);
        Layer hidden = new Layer(h1, h2);

        Neuron out = new Neuron(new double[]{0.30, -0.20}, 0.05);
        Layer output = new Layer(out);

        return new NeuralNetwork(hidden, output);
    }

    @Test
    void backpropagatedOutputLayerGradientMatchesANumericalEstimate() {
        NeuralNetwork network = smallAsymmetricNetwork();
        Neuron outputNeuron = network.layers()[1].neurons()[0];
        double weightBefore = outputNeuron.weights()[0];
        double learningRate = 0.001;

        network.trainOneExample(new double[]{0, 1}, new double[]{1}, learningRate);
        double weightAfter = outputNeuron.weights()[0];
        double impliedGradient = -(weightAfter - weightBefore) / learningRate;

        double numericalGradient = NumericalGradient.estimate(
                candidate -> lossWithOutputWeightZeroSetTo(candidate),
                weightBefore);

        assertEquals(numericalGradient, impliedGradient, 1e-3);
    }

    @Test
    void backpropagatedHiddenLayerGradientMatchesANumericalEstimate() {
        NeuralNetwork network = smallAsymmetricNetwork();
        Neuron hiddenNeuron = network.layers()[0].neurons()[0];
        double weightBefore = hiddenNeuron.weights()[1];
        double learningRate = 0.001;

        network.trainOneExample(new double[]{0, 1}, new double[]{1}, learningRate);
        double weightAfter = hiddenNeuron.weights()[1];
        double impliedGradient = -(weightAfter - weightBefore) / learningRate;

        double numericalGradient = NumericalGradient.estimate(
                candidate -> lossWithHiddenWeightOneSetTo(candidate),
                weightBefore);

        assertEquals(numericalGradient, impliedGradient, 1e-3);
    }

    /**
     * Rebuilds a fresh copy of {@link #smallAsymmetricNetwork()} -- with
     * every weight at its original, pre-training value -- and overwrites
     * only the output neuron's first weight, to evaluate the network's
     * loss as a pure function of that one weight.
     */
    private static double lossWithOutputWeightZeroSetTo(double candidateWeight) {
        NeuralNetwork probe = smallAsymmetricNetwork();
        probe.layers()[1].neurons()[0].setWeight(0, candidateWeight);

        double prediction = probe.forward(new double[]{0, 1})[0];
        double error = prediction - 1.0;
        return error * error;
    }

    private static double lossWithHiddenWeightOneSetTo(double candidateWeight) {
        NeuralNetwork probe = smallAsymmetricNetwork();
        probe.layers()[0].neurons()[0].setWeight(1, candidateWeight);

        double prediction = probe.forward(new double[]{0, 1})[0];
        double error = prediction - 1.0;
        return error * error;
    }

    @Test
    void trainingFromScratchSolvesXorWhereASingleNeuronCouldNot() {
        NeuralNetwork network = randomlyInitializedNetwork(new Random(42));

        double lastLoss = Double.NaN;
        for (int epoch = 0; epoch < 5000; epoch++) {
            for (int i = 0; i < XOR_INPUTS.length; i++) {
                lastLoss = network.trainOneExample(XOR_INPUTS[i], new double[]{XOR_TARGETS[i]}, 0.5);
            }
        }

        assertTrue(lastLoss < 0.01, "backprop should drive XOR's loss close to zero, unlike a single neuron");
        assertTrue(network.forward(new double[]{0, 0})[0] < 0.1);
        assertTrue(network.forward(new double[]{0, 1})[0] > 0.9);
        assertTrue(network.forward(new double[]{1, 0})[0] > 0.9);
        assertTrue(network.forward(new double[]{1, 1})[0] < 0.1);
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
