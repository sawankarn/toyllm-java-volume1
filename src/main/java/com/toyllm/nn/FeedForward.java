package com.toyllm.nn;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;

/**
 * Linear -&gt; GELU -&gt; Linear, applied independently to every row (every
 * token) of the input. Unlike attention, which mixes information across
 * positions, the feed-forward network processes each position entirely
 * on its own -- its job is to transform what attention already gathered,
 * not to gather anything new from other positions.
 */
public class FeedForward {

    private final Linear firstLayer;
    private final Linear secondLayer;

    public FeedForward(Linear firstLayer, Linear secondLayer) {
        if (firstLayer.outputSize() != secondLayer.inputSize()) {
            throw new IllegalArgumentException(
                    "firstLayer outputs " + firstLayer.outputSize() +
                            " values but secondLayer expects " + secondLayer.inputSize());
        }
        this.firstLayer = firstLayer;
        this.secondLayer = secondLayer;
    }

    public Linear firstLayer() {
        return firstLayer;
    }

    public Linear secondLayer() {
        return secondLayer;
    }

    public Matrix forward(Matrix input) {
        Matrix result = new Matrix(input.rows(), secondLayer.outputSize());
        for (int r = 0; r < input.rows(); r++) {
            double[] hidden = firstLayer.forward(input.row(r));
            double[] activated = Activations.geluEach(hidden);
            double[] output = secondLayer.forward(activated);
            for (int c = 0; c < output.length; c++) {
                result.set(r, c, output[c]);
            }
        }
        return result;
    }

    /**
     * The backward half of {@link #forward}, one row at a time: undo the
     * second Linear, undo GELU elementwise (the one genuinely nonlinear
     * step), then undo the first Linear -- each {@code Linear.backward}
     * call accumulates that layer's own weight/bias gradients internally,
     * summed automatically across every row this method is called for.
     */
    public Matrix backward(Matrix input, Matrix dOutput) {
        Matrix dInput = new Matrix(input.rows(), input.cols());
        for (int r = 0; r < input.rows(); r++) {
            double[] inputRow = input.row(r);
            double[] hidden = firstLayer.forward(inputRow);
            double[] activated = Activations.geluEach(hidden);

            double[] dActivated = secondLayer.backward(activated, dOutput.row(r));

            double[] geluDerivative = Activations.geluDerivativeEach(hidden);
            double[] dHidden = new double[hidden.length];
            for (int i = 0; i < hidden.length; i++) {
                dHidden[i] = dActivated[i] * geluDerivative[i];
            }

            double[] dInputRow = firstLayer.backward(inputRow, dHidden);
            for (int c = 0; c < dInputRow.length; c++) {
                dInput.set(r, c, dInputRow[c]);
            }
        }
        return dInput;
    }

    public void zeroGradients() {
        firstLayer.zeroGradients();
        secondLayer.zeroGradients();
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        firstLayer.applyAccumulatedGradients(adam, batchSize, timestep);
        secondLayer.applyAccumulatedGradients(adam, batchSize, timestep);
    }
}
