package com.toyllm.ch14;

import org.junit.jupiter.api.Test;

import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class IrisDatasetTest {

    // toyllm/datasets/Iris.csv, relative to the Maven project root (toyllm/code/).
    // This file is intentionally NOT committed to the repository (see
    // toyllm/.gitignore and this chapter's dataset-attribution note) --
    // readers download it themselves from the official UCI source. These
    // tests skip cleanly, rather than fail, when it isn't present locally.
    private static final Path IRIS_CSV = Path.of("../datasets/Iris.csv");

    @Test
    void loadsAllOneHundredFiftyRowsWithFiftyPerSpecies() {
        assumeTrue(java.nio.file.Files.exists(IRIS_CSV), "Iris.csv not present locally -- see README for download instructions");

        List<IrisExample> examples = IrisDataset.loadFrom(IRIS_CSV);

        assertEquals(150, examples.size());
        long setosaCount = examples.stream().filter(e -> e.species().equals("Iris-setosa")).count();
        long versicolorCount = examples.stream().filter(e -> e.species().equals("Iris-versicolor")).count();
        long virginicaCount = examples.stream().filter(e -> e.species().equals("Iris-virginica")).count();

        assertEquals(50, setosaCount);
        assertEquals(50, versicolorCount);
        assertEquals(50, virginicaCount);
    }

    @Test
    void oneHotEncodesEachSpeciesToADistinctVector() {
        assumeTrue(java.nio.file.Files.exists(IRIS_CSV), "Iris.csv not present locally -- see README for download instructions");

        List<IrisExample> examples = IrisDataset.loadFrom(IRIS_CSV);

        IrisExample setosaExample = examples.stream().filter(e -> e.species().equals("Iris-setosa")).findFirst().orElseThrow();
        assertEquals(1.0, setosaExample.oneHotLabel()[0]);
        assertEquals(0.0, setosaExample.oneHotLabel()[1]);
        assertEquals(0.0, setosaExample.oneHotLabel()[2]);
    }

    @Test
    void normalizeFeaturesScalesEveryFeatureIntoZeroToOne() {
        assumeTrue(java.nio.file.Files.exists(IRIS_CSV), "Iris.csv not present locally -- see README for download instructions");

        List<IrisExample> examples = IrisDataset.normalizeFeatures(IrisDataset.loadFrom(IRIS_CSV));

        for (IrisExample example : examples) {
            for (double feature : example.features()) {
                org.junit.jupiter.api.Assertions.assertTrue(feature >= 0.0 && feature <= 1.0,
                        "normalized feature out of [0,1]: " + feature);
            }
        }
    }
}
