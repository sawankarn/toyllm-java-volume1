package com.toyllm.attention;

import com.toyllm.nn.Activations;
import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;

/**
 * Self-attention from scratch: project the input into Query, Key, and
 * Value matrices, score every position against every other position,
 * scale, softmax into attention weights, and combine the Values by those
 * weights. Every step is a Matrix operation this book already built and
 * tested -- Chapter 7's multiply, Chapter 28's own transpose, Chapter 8's
 * softmax, applied one row at a time.
 */
public class SelfAttention {

    private final Matrix wq;
    private final Matrix wk;
    private final Matrix wv;

    private final Matrix wqGradients;
    private final Matrix wkGradients;
    private final Matrix wvGradients;
    private final Matrix wqMoment1;
    private final Matrix wqMoment2;
    private final Matrix wkMoment1;
    private final Matrix wkMoment2;
    private final Matrix wvMoment1;
    private final Matrix wvMoment2;

    public SelfAttention(Matrix wq, Matrix wk, Matrix wv) {
        this.wq = wq;
        this.wk = wk;
        this.wv = wv;

        this.wqGradients = new Matrix(wq.rows(), wq.cols());
        this.wkGradients = new Matrix(wk.rows(), wk.cols());
        this.wvGradients = new Matrix(wv.rows(), wv.cols());
        this.wqMoment1 = new Matrix(wq.rows(), wq.cols());
        this.wqMoment2 = new Matrix(wq.rows(), wq.cols());
        this.wkMoment1 = new Matrix(wk.rows(), wk.cols());
        this.wkMoment2 = new Matrix(wk.rows(), wk.cols());
        this.wvMoment1 = new Matrix(wv.rows(), wv.cols());
        this.wvMoment2 = new Matrix(wv.rows(), wv.cols());
    }

    /** The live weight matrix, not a copy -- lets Chapter 37's optimizer update it in place. */
    public Matrix wq() {
        return wq;
    }

    public Matrix wk() {
        return wk;
    }

    public Matrix wv() {
        return wv;
    }

    /** @param input seqLen x embeddingDim */
    public Matrix forward(Matrix input) {
        return forward(input, null);
    }

    /**
     * @param input      seqLen x embeddingDim
     * @param additiveMask seqLen x seqLen, added onto the scaled scores before
     *                     softmax (0 to allow a position, negative infinity to
     *                     forbid it -- Chapter 29's causal mask), or {@code null}
     *                     for no masking at all.
     */
    public Matrix forward(Matrix input, Matrix additiveMask) {
        return forwardWithIntermediates(input, additiveMask).output;
    }

    /**
     * The backward half of {@link #forward}. Recomputes Q, K, V, and the
     * attention weights rather than caching them from a prior forward call
     * -- a deliberate simplicity-over-speed trade-off this book makes
     * because ToyLLM's tiny scale makes the extra compute negligible; a
     * production implementation would cache these instead of recomputing
     * them. Returns {@code dLoss/dInput} and accumulates {@code
     * dLoss/dWq}, {@code dLoss/dWk}, and {@code dLoss/dWv} internally.
     */
    public Matrix backward(Matrix input, Matrix additiveMask, Matrix dOutput) {
        Intermediates fwd = forwardWithIntermediates(input, additiveMask);
        int seqLen = input.rows();
        double scaleFactor = Math.sqrt(wq.cols());

        // output = attentionWeights @ V
        Matrix dAttentionWeights = dOutput.multiply(fwd.v.transpose());
        Matrix dV = fwd.attentionWeights.transpose().multiply(dOutput);

        // softmax backward, one row at a time: dScaled[j] = a[j]*(da[j] - sum(a*da))
        Matrix dScaledScores = new Matrix(seqLen, seqLen);
        for (int r = 0; r < seqLen; r++) {
            double[] a = fwd.attentionWeights.row(r);
            double[] da = dAttentionWeights.row(r);
            double dot = 0.0;
            for (int j = 0; j < seqLen; j++) {
                dot += a[j] * da[j];
            }
            for (int j = 0; j < seqLen; j++) {
                dScaledScores.set(r, j, a[j] * (da[j] - dot));
            }
        }

        // scaledScores = rawScores * (1/scaleFactor); the additive mask is a
        // constant, so it contributes nothing further to the gradient.
        Matrix dRawScores = new Matrix(seqLen, seqLen);
        for (int r = 0; r < seqLen; r++) {
            for (int c = 0; c < seqLen; c++) {
                dRawScores.set(r, c, dScaledScores.get(r, c) / scaleFactor);
            }
        }

        // rawScores = Q @ K^T
        Matrix dQ = dRawScores.multiply(fwd.k);
        Matrix dK = dRawScores.transpose().multiply(fwd.q);

        // Q = input @ Wq, K = input @ Wk, V = input @ Wv
        accumulate(wqGradients, input.transpose().multiply(dQ));
        accumulate(wkGradients, input.transpose().multiply(dK));
        accumulate(wvGradients, input.transpose().multiply(dV));

        Matrix dInputFromQ = dQ.multiply(wq.transpose());
        Matrix dInputFromK = dK.multiply(wk.transpose());
        Matrix dInputFromV = dV.multiply(wv.transpose());
        return dInputFromQ.add(dInputFromK).add(dInputFromV);
    }

    public void zeroGradients() {
        clear(wqGradients);
        clear(wkGradients);
        clear(wvGradients);
    }

    public Matrix wqGradients() {
        return wqGradients;
    }

    public Matrix wkGradients() {
        return wkGradients;
    }

    public Matrix wvGradients() {
        return wvGradients;
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        adam.update(wq, averaged(wqGradients, batchSize), wqMoment1, wqMoment2, timestep);
        adam.update(wk, averaged(wkGradients, batchSize), wkMoment1, wkMoment2, timestep);
        adam.update(wv, averaged(wvGradients, batchSize), wvMoment1, wvMoment2, timestep);
    }

    private static Matrix averaged(Matrix gradients, int batchSize) {
        Matrix result = new Matrix(gradients.rows(), gradients.cols());
        for (int r = 0; r < gradients.rows(); r++) {
            for (int c = 0; c < gradients.cols(); c++) {
                result.set(r, c, gradients.get(r, c) / batchSize);
            }
        }
        return result;
    }

    private static void accumulate(Matrix accumulator, Matrix delta) {
        for (int r = 0; r < accumulator.rows(); r++) {
            for (int c = 0; c < accumulator.cols(); c++) {
                accumulator.set(r, c, accumulator.get(r, c) + delta.get(r, c));
            }
        }
    }

    private static void clear(Matrix matrix) {
        for (int r = 0; r < matrix.rows(); r++) {
            for (int c = 0; c < matrix.cols(); c++) {
                matrix.set(r, c, 0.0);
            }
        }
    }

    private Intermediates forwardWithIntermediates(Matrix input, Matrix additiveMask) {
        Matrix q = input.multiply(wq);
        Matrix k = input.multiply(wk);
        Matrix v = input.multiply(wv);

        Matrix rawScores = q.multiply(k.transpose());
        double scaleFactor = Math.sqrt(wq.cols());
        Matrix scaledScores = scaleBy(rawScores, 1.0 / scaleFactor);

        if (additiveMask != null) {
            scaledScores = scaledScores.add(additiveMask);
        }

        Matrix attentionWeights = softmaxEachRow(scaledScores);
        Matrix output = attentionWeights.multiply(v);
        return new Intermediates(q, k, v, attentionWeights, output);
    }

    private static Matrix scaleBy(Matrix matrix, double factor) {
        Matrix result = new Matrix(matrix.rows(), matrix.cols());
        for (int r = 0; r < matrix.rows(); r++) {
            for (int c = 0; c < matrix.cols(); c++) {
                result.set(r, c, matrix.get(r, c) * factor);
            }
        }
        return result;
    }

    private static Matrix softmaxEachRow(Matrix matrix) {
        Matrix result = new Matrix(matrix.rows(), matrix.cols());
        for (int r = 0; r < matrix.rows(); r++) {
            double[] probabilities = Activations.softmax(matrix.row(r));
            for (int c = 0; c < matrix.cols(); c++) {
                result.set(r, c, probabilities[c]);
            }
        }
        return result;
    }

    private record Intermediates(Matrix q, Matrix k, Matrix v, Matrix attentionWeights, Matrix output) {
    }
}
