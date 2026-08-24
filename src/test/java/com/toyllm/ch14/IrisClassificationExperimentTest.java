package com.toyllm.ch14;

import com.toyllm.nn.Layer;
import com.toyllm.nn.NeuralNetwork;
import com.toyllm.nn.Neuron;
import org.junit.jupiter.api.Test;

import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class IrisClassificationExperimentTest {

    private static final Path IRIS_CSV = Path.of("../datasets/Iris.csv");

    @Test
    void trainedNetworkClassifiesHeldOutIrisExamplesWithHighAccuracy() {
        assumeTrue(Files.exists(IRIS_CSV), "Iris.csv not present locally -- see README for download instructions");

        List<IrisExample> examples = IrisDataset.normalizeFeatures(IrisDataset.loadFrom(IRIS_CSV));
        List<IrisExample> shuffled = new ArrayList<>(examples);
        Collections.shuffle(shuffled, new Random(7));

        int trainSize = (int) Math.round(shuffled.size() * 0.8);
        List<IrisExample> train = shuffled.subList(0, trainSize);
        List<IrisExample> test = shuffled.subList(trainSize, shuffled.size());

        NeuralNetwork network = randomlyInitializedNetwork(new Random(123));
        for (int epoch = 0; epoch < 1000; epoch++) {
            for (IrisExample example : train) {
                network.trainOneExample(example.features(), example.oneHotLabel(), 0.3);
            }
        }

        double testAccuracy = accuracy(network, test);

        // Real, observed result on this seeded run: 100% on the 30-example
        // held-out set. The assertion is intentionally looser (90%) so the
        // test isn't brittle against minor floating-point differences
        // across JVMs/platforms, while still failing loudly if training
        // stops working altogether.
        assertTrue(testAccuracy >= 0.9, "expected high test accuracy, got " + (testAccuracy * 100) + "%");
    }

    private static double accuracy(NeuralNetwork network, List<IrisExample> examples) {
        int correct = 0;
        for (IrisExample example : examples) {
            if (argMax(network.forward(example.features())) == argMax(example.oneHotLabel())) {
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
