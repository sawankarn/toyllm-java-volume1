package com.toyllm.transformer;

import com.toyllm.attention.MultiHeadAttention;
import com.toyllm.nn.FeedForward;
import com.toyllm.nn.LayerNorm;
import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;

/**
 * The repeating unit every layer of a real transformer is built from:
 *
 * <pre>
 * LayerNorm -&gt; MultiHeadAttention -&gt; Residual -&gt; LayerNorm -&gt; FeedForward -&gt; Residual
 * </pre>
 *
 * Normalizing <em>before</em> each sub-layer (rather than after) is the
 * "Pre-LN" arrangement GPT-2 and later models use, chosen specifically
 * because it trains more stably than the original 2017 Transformer
 * paper's "Post-LN" ordering -- everything this block does was already
 * built and tested in an earlier chapter; this class only decides the
 * order to call things in.
 */
public class TransformerBlock {

    private final LayerNorm normBeforeAttention;
    private final MultiHeadAttention attention;
    private final LayerNorm normBeforeFeedForward;
    private final FeedForward feedForward;

    public TransformerBlock(LayerNorm normBeforeAttention, MultiHeadAttention attention,
                             LayerNorm normBeforeFeedForward, FeedForward feedForward) {
        this.normBeforeAttention = normBeforeAttention;
        this.attention = attention;
        this.normBeforeFeedForward = normBeforeFeedForward;
        this.feedForward = feedForward;
    }

    public LayerNorm normBeforeAttention() {
        return normBeforeAttention;
    }

    public MultiHeadAttention attention() {
        return attention;
    }

    public LayerNorm normBeforeFeedForward() {
        return normBeforeFeedForward;
    }

    public FeedForward feedForward() {
        return feedForward;
    }

    public Matrix forward(Matrix input) {
        return forward(input, null);
    }

    public Matrix forward(Matrix input, Matrix additiveMask) {
        Matrix normed1 = normBeforeAttention.forward(input);
        Matrix attentionOutput = attention.forward(normed1, additiveMask);
        Matrix afterFirstResidual = input.add(attentionOutput);

        Matrix normed2 = normBeforeFeedForward.forward(afterFirstResidual);
        Matrix feedForwardOutput = feedForward.forward(normed2);
        return afterFirstResidual.add(feedForwardOutput);
    }

    /**
     * The backward half of {@link #forward}. Each residual connection
     * splits the incoming gradient down two branches -- straight through
     * the identity path, and back through whatever sub-layer that
     * residual wrapped -- so this method is, structurally, the forward
     * pass's six steps run in reverse, with two additions along the way
     * instead of two.
     */
    public Matrix backward(Matrix input, Matrix additiveMask, Matrix dOutput) {
        Matrix normed1 = normBeforeAttention.forward(input);
        Matrix attentionOutput = attention.forward(normed1, additiveMask);
        Matrix afterFirstResidual = input.add(attentionOutput);
        Matrix normed2 = normBeforeFeedForward.forward(afterFirstResidual);

        // x3 = afterFirstResidual + feedForward(normed2)
        Matrix dNormed2 = feedForward.backward(normed2, dOutput);
        Matrix dAfterFirstResidualFromNorm = normBeforeFeedForward.backward(afterFirstResidual, dNormed2);
        Matrix dAfterFirstResidual = dOutput.add(dAfterFirstResidualFromNorm);

        // afterFirstResidual = input + attention(normed1)
        Matrix dNormed1 = attention.backward(normed1, additiveMask, dAfterFirstResidual);
        Matrix dInputFromNorm = normBeforeAttention.backward(input, dNormed1);
        return dAfterFirstResidual.add(dInputFromNorm);
    }

    public void zeroGradients() {
        normBeforeAttention.zeroGradients();
        attention.zeroGradients();
        normBeforeFeedForward.zeroGradients();
        feedForward.zeroGradients();
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        normBeforeAttention.applyAccumulatedGradients(adam, batchSize, timestep);
        attention.applyAccumulatedGradients(adam, batchSize, timestep);
        normBeforeFeedForward.applyAccumulatedGradients(adam, batchSize, timestep);
        feedForward.applyAccumulatedGradients(adam, batchSize, timestep);
    }
}
