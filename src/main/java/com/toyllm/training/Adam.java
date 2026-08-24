package com.toyllm.training;

import com.toyllm.tensor.Matrix;

/**
 * Adam: momentum (a running average of the gradient itself, {@code m})
 * combined with adaptive scaling (a running average of the gradient
 * <em>squared</em>, {@code v}), so every parameter effectively gets its own
 * learning rate that shrinks for parameters with consistently large
 * gradients and stays larger for parameters with small or noisy ones.
 * Plain SGD (Chapter 14's {@code applyGradient} methods) uses one fixed
 * step size for every parameter, every step; Adam is the standard
 * replacement almost every real transformer is trained with instead.
 *
 * <p>This class is deliberately stateless -- {@code m}, {@code v}, and the
 * timestep are owned by whichever class holds the actual parameter (see
 * {@link com.toyllm.nn.Linear#applyAccumulatedGradients}), so one {@code
 * Adam} instance's fixed hyperparameters can be shared across every
 * parameter in a model.
 */
public class Adam {

    private static final double DEFAULT_BETA1 = 0.9;
    private static final double DEFAULT_BETA2 = 0.999;
    private static final double DEFAULT_EPSILON = 1e-8;

    private final double learningRate;
    private final double beta1;
    private final double beta2;
    private final double epsilon;

    public Adam(double learningRate) {
        this(learningRate, DEFAULT_BETA1, DEFAULT_BETA2, DEFAULT_EPSILON);
    }

    public Adam(double learningRate, double beta1, double beta2, double epsilon) {
        this.learningRate = learningRate;
        this.beta1 = beta1;
        this.beta2 = beta2;
        this.epsilon = epsilon;
    }

    /**
     * Updates {@code param} in place using {@code gradient}, mutating the
     * caller-owned moment estimates {@code m} and {@code v} (same length as
     * {@code param}) and the 1-indexed {@code timestep} used for bias
     * correction.
     */
    public void update(double[] param, double[] gradient, double[] m, double[] v, int timestep) {
        double biasCorrection1 = 1.0 - Math.pow(beta1, timestep);
        double biasCorrection2 = 1.0 - Math.pow(beta2, timestep);

        for (int i = 0; i < param.length; i++) {
            m[i] = beta1 * m[i] + (1 - beta1) * gradient[i];
            v[i] = beta2 * v[i] + (1 - beta2) * gradient[i] * gradient[i];

            double mHat = m[i] / biasCorrection1;
            double vHat = v[i] / biasCorrection2;

            param[i] -= learningRate * mHat / (Math.sqrt(vHat) + epsilon);
        }
    }

    /** The same update, element-wise, for a Matrix-shaped parameter. */
    public void update(Matrix param, Matrix gradient, Matrix m, Matrix v, int timestep) {
        double biasCorrection1 = 1.0 - Math.pow(beta1, timestep);
        double biasCorrection2 = 1.0 - Math.pow(beta2, timestep);

        for (int r = 0; r < param.rows(); r++) {
            for (int c = 0; c < param.cols(); c++) {
                double g = gradient.get(r, c);
                double newM = beta1 * m.get(r, c) + (1 - beta1) * g;
                double newV = beta2 * v.get(r, c) + (1 - beta2) * g * g;
                m.set(r, c, newM);
                v.set(r, c, newV);

                double mHat = newM / biasCorrection1;
                double vHat = newV / biasCorrection2;

                param.set(r, c, param.get(r, c) - learningRate * mHat / (Math.sqrt(vHat) + epsilon));
            }
        }
    }
}
