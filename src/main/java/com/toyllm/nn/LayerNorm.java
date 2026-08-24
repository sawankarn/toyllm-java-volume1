package com.toyllm.nn;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;

/**
 * Normalizes each row (each token's vector) independently to zero mean
 * and unit variance, then applies a learned per-dimension scale ({@code
 * gamma}) and shift ({@code beta}). Unlike Chapter 8's softmax, which
 * mixes information across a row's entries to produce a distribution,
 * layer normalization's job is purely to keep each row's numbers in a
 * consistent, well-behaved range before the next operation sees them.
 */
public class LayerNorm {

    private static final double EPSILON = 1e-5;

    private final double[] gamma;
    private final double[] beta;

    private final double[] gammaGradients;
    private final double[] betaGradients;
    private final double[] gammaMoment1;
    private final double[] gammaMoment2;
    private final double[] betaMoment1;
    private final double[] betaMoment2;

    public LayerNorm(double[] gamma, double[] beta) {
        if (gamma.length != beta.length) {
            throw new IllegalArgumentException("gamma and beta must have the same length");
        }
        this.gamma = gamma.clone();
        this.beta = beta.clone();

        int dimension = gamma.length;
        this.gammaGradients = new double[dimension];
        this.betaGradients = new double[dimension];
        this.gammaMoment1 = new double[dimension];
        this.gammaMoment2 = new double[dimension];
        this.betaMoment1 = new double[dimension];
        this.betaMoment2 = new double[dimension];
    }

    public static LayerNorm identity(int dimension) {
        double[] gamma = new double[dimension];
        double[] beta = new double[dimension];
        java.util.Arrays.fill(gamma, 1.0);
        return new LayerNorm(gamma, beta);
    }

    public int dimension() {
        return gamma.length;
    }

    /** The live gamma array, not a copy -- lets Chapter 37's optimizer update it in place. */
    public double[] gamma() {
        return gamma;
    }

    public double[] beta() {
        return beta;
    }

    public Matrix forward(Matrix input) {
        Matrix result = new Matrix(input.rows(), input.cols());
        for (int r = 0; r < input.rows(); r++) {
            double[] normalized = normalizeRow(input.row(r));
            for (int c = 0; c < input.cols(); c++) {
                result.set(r, c, normalized[c]);
            }
        }
        return result;
    }

    private double[] normalizeRow(double[] row) {
        double mean = mean(row);
        double std = std(row, mean);

        double[] result = new double[row.length];
        for (int i = 0; i < row.length; i++) {
            double normalized = (row[i] - mean) / std;
            result[i] = normalized * gamma[i] + beta[i];
        }
        return result;
    }

    /**
     * Backpropagates through {@link #forward}, row by row. Returns {@code
     * dLoss/dInput}, and accumulates {@code dLoss/dGamma} and {@code
     * dLoss/dBeta} internally (summed across every row, since gamma and
     * beta are shared by every row), ready for {@link #applyAccumulatedGradients}.
     *
     * <p>The per-row formula, in terms of the normalized-before-affine
     * value {@code xhat} and {@code dxhat = dOutput * gamma}:
     * <pre>
     * dInput = (1/n) * (1/std) * (n*dxhat - sum(dxhat) - xhat * sum(dxhat*xhat))
     * </pre>
     * derived from the chain rule through mean, variance, and the square
     * root together -- every term verified independently against numerical
     * gradient checking before being trusted here.
     */
    public Matrix backward(Matrix input, Matrix dOutput) {
        int n = input.cols();
        Matrix dInput = new Matrix(input.rows(), input.cols());

        for (int r = 0; r < input.rows(); r++) {
            double[] row = input.row(r);
            double[] dOutRow = dOutput.row(r);
            double mean = mean(row);
            double std = std(row, mean);

            double[] xhat = new double[n];
            double[] dxhat = new double[n];
            double sumDxhat = 0.0;
            double sumDxhatTimesXhat = 0.0;
            for (int i = 0; i < n; i++) {
                xhat[i] = (row[i] - mean) / std;
                dxhat[i] = dOutRow[i] * gamma[i];
                sumDxhat += dxhat[i];
                sumDxhatTimesXhat += dxhat[i] * xhat[i];

                gammaGradients[i] += dOutRow[i] * xhat[i];
                betaGradients[i] += dOutRow[i];
            }

            for (int i = 0; i < n; i++) {
                double value = (n * dxhat[i] - sumDxhat - xhat[i] * sumDxhatTimesXhat) / (n * std);
                dInput.set(r, i, value);
            }
        }
        return dInput;
    }

    public void zeroGradients() {
        java.util.Arrays.fill(gammaGradients, 0.0);
        java.util.Arrays.fill(betaGradients, 0.0);
    }

    public double[] gammaGradients() {
        return gammaGradients;
    }

    public double[] betaGradients() {
        return betaGradients;
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        double[] averagedGammaGradients = new double[gamma.length];
        double[] averagedBetaGradients = new double[beta.length];
        for (int i = 0; i < gamma.length; i++) {
            averagedGammaGradients[i] = gammaGradients[i] / batchSize;
            averagedBetaGradients[i] = betaGradients[i] / batchSize;
        }
        adam.update(gamma, averagedGammaGradients, gammaMoment1, gammaMoment2, timestep);
        adam.update(beta, averagedBetaGradients, betaMoment1, betaMoment2, timestep);
    }

    private static double mean(double[] row) {
        double mean = 0.0;
        for (double value : row) {
            mean += value;
        }
        return mean / row.length;
    }

    private static double std(double[] row, double mean) {
        double variance = 0.0;
        for (double value : row) {
            variance += (value - mean) * (value - mean);
        }
        variance /= row.length;
        return Math.sqrt(variance + EPSILON);
    }
}
