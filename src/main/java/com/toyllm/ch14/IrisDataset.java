package com.toyllm.ch14;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Loads the UCI Iris dataset from a local CSV file.
 *
 * <p><b>Dataset:</b> Iris (R.A. Fisher, 1936; donated to the UCI Machine
 * Learning Repository by Michael Marshall).
 * <b>Official source:</b> <a href="https://archive.ics.uci.edu/dataset/53/iris">
 * https://archive.ics.uci.edu/dataset/53/iris</a>.
 * <b>License:</b> CC BY 4.0.
 * <b>What's used:</b> all 150 rows, all four numeric features.
 * <b>Redistribution:</b> this class does not ship a copy of the dataset --
 * it reads a local file the reader downloads themselves from the official
 * source (see this chapter's HTML for download instructions). The CSV this
 * loader expects has the common header
 * {@code Id,SepalLengthCm,SepalWidthCm,PetalLengthCm,PetalWidthCm,Species}.
 */
public final class IrisDataset {

    private static final List<String> SPECIES_IN_LABEL_ORDER =
            List.of("Iris-setosa", "Iris-versicolor", "Iris-virginica");

    private IrisDataset() {
    }

    public static List<IrisExample> loadFrom(Path csvPath) {
        try (BufferedReader reader = Files.newBufferedReader(csvPath)) {
            List<IrisExample> examples = new ArrayList<>();
            String header = reader.readLine();
            if (header == null) {
                throw new IllegalArgumentException("Iris CSV is empty: " + csvPath);
            }

            String line;
            while ((line = reader.readLine()) != null) {
                if (line.isBlank()) {
                    continue;
                }
                examples.add(parseRow(line));
            }
            return examples;
        } catch (IOException e) {
            throw new UncheckedIOException("Could not read Iris dataset from " + csvPath, e);
        }
    }

    private static IrisExample parseRow(String line) {
        String[] fields = line.split(",");
        // fields[0] is the Id column -- not a feature, intentionally skipped.
        double[] features = {
                Double.parseDouble(fields[1]),
                Double.parseDouble(fields[2]),
                Double.parseDouble(fields[3]),
                Double.parseDouble(fields[4])
        };
        String species = fields[5].trim();

        int labelIndex = SPECIES_IN_LABEL_ORDER.indexOf(species);
        if (labelIndex == -1) {
            throw new IllegalArgumentException("Unknown species label: " + species);
        }
        double[] oneHot = new double[SPECIES_IN_LABEL_ORDER.size()];
        oneHot[labelIndex] = 1.0;

        return new IrisExample(features, species, oneHot);
    }

    /**
     * Min-max normalizes every feature to [0, 1], using the min/max
     * observed across the given examples. Without this, raw measurements
     * (sepal length up to 7.9, for instance) push a neuron's weighted sum
     * far enough from zero to saturate sigmoid (Chapter 8) before training
     * has a chance to learn anything useful from the gradient.
     */
    public static List<IrisExample> normalizeFeatures(List<IrisExample> examples) {
        int featureCount = examples.get(0).features().length;
        double[] min = new double[featureCount];
        double[] max = new double[featureCount];
        java.util.Arrays.fill(min, Double.POSITIVE_INFINITY);
        java.util.Arrays.fill(max, Double.NEGATIVE_INFINITY);

        for (IrisExample example : examples) {
            for (int i = 0; i < featureCount; i++) {
                min[i] = Math.min(min[i], example.features()[i]);
                max[i] = Math.max(max[i], example.features()[i]);
            }
        }

        List<IrisExample> normalized = new ArrayList<>();
        for (IrisExample example : examples) {
            double[] scaled = new double[featureCount];
            for (int i = 0; i < featureCount; i++) {
                double range = max[i] - min[i];
                scaled[i] = range == 0.0 ? 0.0 : (example.features()[i] - min[i]) / range;
            }
            normalized.add(new IrisExample(scaled, example.species(), example.oneHotLabel()));
        }
        return normalized;
    }

    public static Map<String, Integer> speciesLabelOrder() {
        Map<String, Integer> order = new java.util.LinkedHashMap<>();
        for (int i = 0; i < SPECIES_IN_LABEL_ORDER.size(); i++) {
            order.put(SPECIES_IN_LABEL_ORDER.get(i), i);
        }
        return order;
    }
}
