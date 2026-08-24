package com.toyllm.transformer;

import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;

/**
 * A stack of {@link TransformerBlock}s, each with its own learned weights,
 * applied one after another. Every block has the exact same shape in and
 * out ({@code seqLen x embeddingDim}), which is why stacking them is just
 * a loop -- block N's output is block N+1's input, unchanged in shape no
 * matter how many blocks come before it.
 */
public class Transformer {

    private final TransformerBlock[] blocks;

    public Transformer(TransformerBlock[] blocks) {
        if (blocks.length == 0) {
            throw new IllegalArgumentException("A transformer needs at least one block");
        }
        this.blocks = blocks;
    }

    public TransformerBlock[] blocks() {
        return blocks;
    }

    public Matrix forward(Matrix input) {
        return forward(input, null);
    }

    public Matrix forward(Matrix input, Matrix additiveMask) {
        Matrix current = input;
        for (TransformerBlock block : blocks) {
            current = block.forward(current, additiveMask);
        }
        return current;
    }

    /**
     * The backward half of {@link #forward}: since block N's output is
     * block N+1's input, the gradient flows through the exact same blocks
     * in the exact opposite order -- the last block backpropagates first,
     * and whatever it reports as {@code dLoss/dInput} becomes the {@code
     * dLoss/dOutput} the second-to-last block backpropagates with, and so
     * on down to the first block.
     */
    public Matrix backward(Matrix input, Matrix additiveMask, Matrix dOutput) {
        Matrix[] blockInputs = new Matrix[blocks.length];
        Matrix current = input;
        for (int i = 0; i < blocks.length; i++) {
            blockInputs[i] = current;
            current = blocks[i].forward(current, additiveMask);
        }

        Matrix dCurrent = dOutput;
        for (int i = blocks.length - 1; i >= 0; i--) {
            dCurrent = blocks[i].backward(blockInputs[i], additiveMask, dCurrent);
        }
        return dCurrent;
    }

    public void zeroGradients() {
        for (TransformerBlock block : blocks) {
            block.zeroGradients();
        }
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        for (TransformerBlock block : blocks) {
            block.applyAccumulatedGradients(adam, batchSize, timestep);
        }
    }
}
