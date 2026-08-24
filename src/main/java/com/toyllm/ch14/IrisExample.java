package com.toyllm.ch14;

/**
 * One parsed row of the UCI Iris dataset: four numeric measurements and
 * the species label, encoded both as text and as a one-hot target vector
 * for the three-class network this chapter trains.
 */
public record IrisExample(double[] features, String species, double[] oneHotLabel) {
}
