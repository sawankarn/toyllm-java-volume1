package com.toyllm.ch14;

import com.toyllm.nn.Layer;
import com.toyllm.nn.NeuralNetwork;
import com.toyllm.nn.Neuron;

import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

/**
 * Trains a 4-8-3 network (four sepal/petal measurements, one hidden layer,
 * three species) on the real UCI Iris dataset -- Part III's first
 * experiment on real-world data instead of a synthetic gate. Classifies by
 * taking the argmax of three independent sigmoid outputs, trained with
 * mean squared error; a proper softmax + cross-entropy classifier is
 * Chapter 18's job, once that loss has actually been introduced.
 */
public final class IrisClassificationExperiment {

    public static void main(String[] args) {
        Path csvPath = Path.of("../datasets/Iris.csv");
        List<IrisExample> examples = IrisDataset.normalizeFeatures(IrisDataset.loadFrom(csvPath));

        List<IrisExample> shuffled = new ArrayList<>(examples);
        Collections.shuffle(shuffled, new Random(7));

        int trainSize = (int) Math.round(shuffled.size() * 0.8);
        List<IrisExample> train = shuffled.subList(0, trainSize);
        List<IrisExample> test = shuffled.subList(trainSize, shuffled.size());

        NeuralNetwork network = randomlyInitializedNetwork(new Random(123));
        double learningRate = 0.3;
        int epochs = 1000;

        for (int epoch = 1; epoch <= epochs; epoch++) {
            double lossSum = 0.0;
            for (IrisExample example : train) {
                lossSum += network.trainOneExample(example.features(), example.oneHotLabel(), learningRate);
            }
            if (epoch == 1 || epoch % 100 == 0) {
                System.out.printf("epoch %-4d mean training loss=%.6f%n", epoch, lossSum / train.size());
            }
        }

        System.out.printf("%nTrain accuracy: %.2f%% (%d examples)%n",
                accuracy(network, train) * 100, train.size());
        System.out.printf("Test accuracy:  %.2f%% (%d examples)%n",
                accuracy(network, test) * 100, test.size());
    }

    private static double accuracy(NeuralNetwork network, List<IrisExample> examples) {
        int correct = 0;
        for (IrisExample example : examples) {
            double[] output = network.forward(example.features());
            if (argMax(output) == argMax(example.oneHotLabel())) {
                correct++;
            }
        }
        return (double) correct / examples.size();
    }

    private static int argMax(double[] values) {
        int best = 0;
        for (int i = 1; i < values.length; i++) {
            if (values[i] > values[best]) {
                best = i;
            }
        }
        return best;
    }

    private static NeuralNetwork randomlyInitializedNetwork(Random random) {
        Neuron[] hiddenNeurons = new Neuron[8];
        for (int i = 0; i < hiddenNeurons.length; i++) {
            hiddenNeurons[i] = randomNeuron(random, 4);
        }
        Layer hidden = new Layer(hiddenNeurons);

        Layer output = new Layer(randomNeuron(random, 8), randomNeuron(random, 8), randomNeuron(random, 8));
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
