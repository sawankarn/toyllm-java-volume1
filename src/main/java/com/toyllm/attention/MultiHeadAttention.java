package com.toyllm.attention;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;

/**
 * Runs several {@link SelfAttention} heads in parallel, each with its own
 * learned Q/K/V projections into a smaller {@code headDim}, concatenates
 * their outputs side by side, and projects the result back to {@code
 * embeddingDim} with one final learned matrix. Each head can learn a
 * different notion of "which positions matter to which" -- one might
 * learn to track nearby words, another might learn to track a sentence's
 * subject, without either head being told in advance what to specialize in.
 */
public class MultiHeadAttention {

    private final SelfAttention[] heads;
    private final Matrix outputProjection;

    private final Matrix outputProjectionGradients;
    private final Matrix outputProjectionMoment1;
    private final Matrix outputProjectionMoment2;

    public MultiHeadAttention(SelfAttention[] heads, Matrix outputProjection) {
        this.heads = heads;
        this.outputProjection = outputProjection;

        this.outputProjectionGradients = new Matrix(outputProjection.rows(), outputProjection.cols());
        this.outputProjectionMoment1 = new Matrix(outputProjection.rows(), outputProjection.cols());
        this.outputProjectionMoment2 = new Matrix(outputProjection.rows(), outputProjection.cols());
    }

    public SelfAttention[] heads() {
        return heads;
    }

    public Matrix outputProjection() {
        return outputProjection;
    }

    public Matrix forward(Matrix input) {
        return forward(input, null);
    }

    public Matrix forward(Matrix input, Matrix additiveMask) {
        return concatenateHeadOutputs(input, additiveMask).multiply(outputProjection);
    }

    /**
     * The backward half of {@link #forward}: undo the output projection,
     * split the result back into each head's own slice of columns (the
     * exact inverse of {@link #concatenateColumns}), and let each {@link
     * SelfAttention} head backpropagate its own slice independently. Every
     * head shares the same input, so their individual {@code dInput}
     * contributions are summed together at the end.
     */
    public Matrix backward(Matrix input, Matrix additiveMask, Matrix dOutput) {
        Matrix concatenated = concatenateHeadOutputs(input, additiveMask);

        Matrix dConcatenated = dOutput.multiply(outputProjection.transpose());
        accumulate(outputProjectionGradients, concatenated.transpose().multiply(dOutput));

        Matrix dInput = new Matrix(input.rows(), input.cols());
        int colOffset = 0;
        for (SelfAttention head : heads) {
            int headDim = head.wq().cols();
            Matrix dHeadOutput = sliceColumns(dConcatenated, colOffset, headDim);
            Matrix dInputFromHead = head.backward(input, additiveMask, dHeadOutput);
            addInto(dInput, dInputFromHead);
            colOffset += headDim;
        }
        return dInput;
    }

    public void zeroGradients() {
        for (SelfAttention head : heads) {
            head.zeroGradients();
        }
        clear(outputProjectionGradients);
    }

    public Matrix outputProjectionGradients() {
        return outputProjectionGradients;
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        for (SelfAttention head : heads) {
            head.applyAccumulatedGradients(adam, batchSize, timestep);
        }
        Matrix averaged = new Matrix(outputProjectionGradients.rows(), outputProjectionGradients.cols());
        for (int r = 0; r < averaged.rows(); r++) {
            for (int c = 0; c < averaged.cols(); c++) {
                averaged.set(r, c, outputProjectionGradients.get(r, c) / batchSize);
            }
        }
        adam.update(outputProjection, averaged, outputProjectionMoment1, outputProjectionMoment2, timestep);
    }

    private Matrix concatenateHeadOutputs(Matrix input, Matrix additiveMask) {
        Matrix[] headOutputs = new Matrix[heads.length];
        for (int i = 0; i < heads.length; i++) {
            headOutputs[i] = heads[i].forward(input, additiveMask);
        }
        return concatenateColumns(headOutputs);
    }

    private static Matrix concatenateColumns(Matrix[] matrices) {
        int rows = matrices[0].rows();
        int totalCols = 0;
        for (Matrix m : matrices) {
            totalCols += m.cols();
        }

        Matrix result = new Matrix(rows, totalCols);
        int colOffset = 0;
        for (Matrix m : matrices) {
            for (int r = 0; r < rows; r++) {
                for (int c = 0; c < m.cols(); c++) {
                    result.set(r, colOffset + c, m.get(r, c));
                }
            }
            colOffset += m.cols();
        }
        return result;
    }

    private static Matrix sliceColumns(Matrix matrix, int colOffset, int width) {
        Matrix result = new Matrix(matrix.rows(), width);
        for (int r = 0; r < matrix.rows(); r++) {
            for (int c = 0; c < width; c++) {
                result.set(r, c, matrix.get(r, colOffset + c));
            }
        }
        return result;
    }

    private static void addInto(Matrix accumulator, Matrix delta) {
        for (int r = 0; r < accumulator.rows(); r++) {
            for (int c = 0; c < accumulator.cols(); c++) {
                accumulator.set(r, c, accumulator.get(r, c) + delta.get(r, c));
            }
        }
    }

    private static void accumulate(Matrix accumulator, Matrix delta) {
        addInto(accumulator, delta);
    }

    private static void clear(Matrix matrix) {
        for (int r = 0; r < matrix.rows(); r++) {
            for (int c = 0; c < matrix.cols(); c++) {
                matrix.set(r, c, 0.0);
            }
        }
    }
}
