package com.toyllm.training;

import com.toyllm.ToyLLM;
import com.toyllm.nn.Activations;
import com.toyllm.tensor.Matrix;

/**
 * Ties every piece Part IX built into one training loop: sample a batch,
 * run each example's forward pass, turn its logits into a cross-entropy
 * loss and gradient, backpropagate, accumulate every example's gradients,
 * and apply one shared Adam step. Nothing here is new mathematics -- this
 * class only decides the order to call things in, the same role {@link
 * com.toyllm.transformer.TransformerBlock} played for a single block.
 */
public class Trainer {

    private final ToyLLM model;
    private final DataLoader dataLoader;
    private final Adam adam;
    private final int batchSize;

    private int step = 0;

    public Trainer(ToyLLM model, DataLoader dataLoader, Adam adam, int batchSize) {
        this.model = model;
        this.dataLoader = dataLoader;
        this.adam = adam;
        this.batchSize = batchSize;
    }

    public int step() {
        return step;
    }

    /**
     * Runs one full training step: a batch of {@code batchSize} examples,
     * each with its own forward pass, loss, and backward pass, gradients
     * accumulated across the whole batch, then one Adam update applied to
     * every parameter in the model.
     *
     * @return the batch's average cross-entropy loss, in nats per token
     */
    public double trainStep() {
        model.zeroGradients();

        DataLoader.Example[] batch = dataLoader.randomBatch(batchSize);
        double totalLoss = 0.0;
        for (DataLoader.Example example : batch) {
            totalLoss += forwardBackwardOneExample(example);
        }

        step++;
        model.applyAccumulatedGradients(adam, batchSize, step);

        return totalLoss / batchSize;
    }

    private double forwardBackwardOneExample(DataLoader.Example example) {
        Matrix logits = model.forward(example.input());
        int seqLen = logits.rows();

        Matrix dLogits = new Matrix(seqLen, logits.cols());
        double exampleLoss = 0.0;
        for (int r = 0; r < seqLen; r++) {
            double[] probabilities = Activations.softmax(logits.row(r));
            int targetId = example.target()[r];
            exampleLoss += Loss.crossEntropy(probabilities, targetId);

            double[] gradient = Loss.softmaxCrossEntropyGradient(probabilities, targetId);
            for (int c = 0; c < gradient.length; c++) {
                // Averaged over positions so a longer context doesn't
                // automatically produce a larger gradient just from having
                // more positions to sum over.
                dLogits.set(r, c, gradient[c] / seqLen);
            }
        }

        model.backward(example.input(), dLogits);
        return exampleLoss / seqLen;
    }
}
