package com.toyllm;

import com.toyllm.attention.CausalMask;
import com.toyllm.attention.MultiHeadAttention;
import com.toyllm.attention.SelfAttention;
import com.toyllm.nn.Embedding;
import com.toyllm.nn.FeedForward;
import com.toyllm.nn.LayerNorm;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.training.Adam;
import com.toyllm.transformer.Transformer;
import com.toyllm.transformer.TransformerBlock;

import java.util.Random;

/**
 * The complete model, following Chapter 35's nine-stage pipeline exactly:
 * token IDs become token embeddings, positional embeddings are added on
 * top, the sum flows through a stack of transformer blocks, a final
 * LayerNorm normalizes the result, and a Linear language model head
 * projects it to one logit per vocabulary entry, per position. Every
 * component here is reused directly from an earlier chapter -- this
 * class contributes no new mathematics, only the assembly.
 */
public class ToyLLM {

    private final Embedding tokenEmbedding;
    private final Embedding positionEmbedding;
    private final Transformer transformer;
    private final LayerNorm finalNorm;
    private final Linear lmHead;
    private final int contextLength;

    public ToyLLM(Embedding tokenEmbedding, Embedding positionEmbedding, Transformer transformer,
                  LayerNorm finalNorm, Linear lmHead, int contextLength) {
        this.tokenEmbedding = tokenEmbedding;
        this.positionEmbedding = positionEmbedding;
        this.transformer = transformer;
        this.finalNorm = finalNorm;
        this.lmHead = lmHead;
        this.contextLength = contextLength;
    }

    /**
     * Builds a fresh, randomly-initialized ToyLLM at the given
     * configuration. LayerNorm parameters start at the identity affine
     * (gamma=1, beta=0) -- the standard real-world initialization, not a
     * simplification -- while every other weight starts as small random
     * noise, exactly like every random-initialization demo since Chapter 30.
     */
    public static ToyLLM randomlyInitialized(ToyLLMConfig config, Random random) {
        Embedding tokenEmbedding = new Embedding(config.vocabularySize(), config.embeddingDim(), random);
        Embedding positionEmbedding = new Embedding(config.contextLength(), config.embeddingDim(), random);

        TransformerBlock[] blocks = new TransformerBlock[config.numLayers()];
        for (int layer = 0; layer < config.numLayers(); layer++) {
            blocks[layer] = randomBlock(config, random);
        }
        Transformer transformer = new Transformer(blocks);

        LayerNorm finalNorm = LayerNorm.identity(config.embeddingDim());
        Linear lmHead = new Linear(
                randomMatrix(config.vocabularySize(), config.embeddingDim(), random),
                new double[config.vocabularySize()]);

        return new ToyLLM(tokenEmbedding, positionEmbedding, transformer, finalNorm, lmHead, config.contextLength());
    }

    private static TransformerBlock randomBlock(ToyLLMConfig config, Random random) {
        int embeddingDim = config.embeddingDim();
        int headDim = embeddingDim / config.numHeads();

        SelfAttention[] heads = new SelfAttention[config.numHeads()];
        for (int h = 0; h < config.numHeads(); h++) {
            heads[h] = new SelfAttention(
                    randomMatrix(embeddingDim, headDim, random),
                    randomMatrix(embeddingDim, headDim, random),
                    randomMatrix(embeddingDim, headDim, random));
        }
        Matrix outputProjection = randomMatrix(embeddingDim, embeddingDim, random);
        MultiHeadAttention attention = new MultiHeadAttention(heads, outputProjection);

        Linear firstLayer = new Linear(
                randomMatrix(config.hiddenDim(), embeddingDim, random), new double[config.hiddenDim()]);
        Linear secondLayer = new Linear(
                randomMatrix(embeddingDim, config.hiddenDim(), random), new double[embeddingDim]);
        FeedForward feedForward = new FeedForward(firstLayer, secondLayer);

        return new TransformerBlock(LayerNorm.identity(embeddingDim), attention,
                LayerNorm.identity(embeddingDim), feedForward);
    }

    private static Matrix randomMatrix(int rows, int cols, Random random) {
        Matrix matrix = new Matrix(rows, cols);
        for (int r = 0; r < rows; r++) {
            for (int c = 0; c < cols; c++) {
                matrix.set(r, c, (random.nextDouble() * 2 - 1) * 0.1);
            }
        }
        return matrix;
    }

    /**
     * @param tokenIds at most {@code contextLength} token IDs
     * @return seqLen x vocabularySize logits, one row per input position
     */
    public Matrix forward(int[] tokenIds) {
        return forwardWithIntermediates(tokenIds).logits;
    }

    /**
     * The backward half of {@link #forward}, given {@code dLoss/dLogits}
     * (typically {@link com.toyllm.training.Loss#softmaxCrossEntropyGradient}
     * applied row by row). Walks the pipeline in reverse -- LM head, final
     * LayerNorm, the transformer stack -- then splits the resulting
     * gradient between the token and positional embeddings exactly the
     * way the forward pass combined them: unchanged, to both, since
     * addition sends the same gradient down both of its branches.
     */
    public void backward(int[] tokenIds, Matrix dLogits) {
        Intermediates fwd = forwardWithIntermediates(tokenIds);
        int seqLen = tokenIds.length;

        Matrix dNormed = new Matrix(seqLen, fwd.normed.cols());
        for (int r = 0; r < seqLen; r++) {
            double[] dNormedRow = lmHead.backward(fwd.normed.row(r), dLogits.row(r));
            for (int c = 0; c < dNormedRow.length; c++) {
                dNormed.set(r, c, dNormedRow[c]);
            }
        }

        Matrix dTransformerOutput = finalNorm.backward(fwd.transformerOutput, dNormed);
        Matrix dEmbeddingsSum = transformer.backward(fwd.embeddingsSum, fwd.causalMask, dTransformerOutput);

        for (int r = 0; r < seqLen; r++) {
            double[] dRow = dEmbeddingsSum.row(r);
            tokenEmbedding.accumulateGradient(tokenIds[r], dRow);
            positionEmbedding.accumulateGradient(r, dRow);
        }
    }

    public void zeroGradients() {
        tokenEmbedding.zeroGradients();
        positionEmbedding.zeroGradients();
        transformer.zeroGradients();
        finalNorm.zeroGradients();
        lmHead.zeroGradients();
    }

    public void applyAccumulatedGradients(Adam adam, int batchSize, int timestep) {
        tokenEmbedding.applyAccumulatedGradients(adam, batchSize, timestep);
        positionEmbedding.applyAccumulatedGradients(adam, batchSize, timestep);
        transformer.applyAccumulatedGradients(adam, batchSize, timestep);
        finalNorm.applyAccumulatedGradients(adam, batchSize, timestep);
        lmHead.applyAccumulatedGradients(adam, batchSize, timestep);
    }

    private Intermediates forwardWithIntermediates(int[] tokenIds) {
        if (tokenIds.length > contextLength) {
            throw new IllegalArgumentException(
                    "sequence length " + tokenIds.length + " exceeds contextLength " + contextLength);
        }

        int seqLen = tokenIds.length;
        int embeddingDim = tokenEmbedding.embeddingDim();
        Matrix embeddingsSum = new Matrix(seqLen, embeddingDim);
        for (int r = 0; r < seqLen; r++) {
            double[] tokenVector = tokenEmbedding.lookup(tokenIds[r]);
            double[] positionVector = positionEmbedding.lookup(r);
            for (int c = 0; c < embeddingDim; c++) {
                embeddingsSum.set(r, c, tokenVector[c] + positionVector[c]);
            }
        }

        Matrix causalMask = CausalMask.create(seqLen);
        Matrix transformerOutput = transformer.forward(embeddingsSum, causalMask);
        Matrix normed = finalNorm.forward(transformerOutput);

        Matrix logits = new Matrix(seqLen, lmHead.outputSize());
        for (int r = 0; r < seqLen; r++) {
            double[] rowLogits = lmHead.forward(normed.row(r));
            for (int c = 0; c < rowLogits.length; c++) {
                logits.set(r, c, rowLogits[c]);
            }
        }
        return new Intermediates(embeddingsSum, causalMask, transformerOutput, normed, logits);
    }

    private record Intermediates(
            Matrix embeddingsSum, Matrix causalMask, Matrix transformerOutput, Matrix normed, Matrix logits) {
    }

    public Embedding tokenEmbedding() {
        return tokenEmbedding;
    }

    public Embedding positionEmbedding() {
        return positionEmbedding;
    }

    public Transformer transformer() {
        return transformer;
    }

    public LayerNorm finalNorm() {
        return finalNorm;
    }

    public Linear lmHead() {
        return lmHead;
    }

    public int contextLength() {
        return contextLength;
    }

    /** Sums every learnable parameter across every component -- Chapter 35's formula, confirmed against real objects. */
    public long parameterCount() {
        long total = 0;
        total += (long) tokenEmbedding.vocabSize() * tokenEmbedding.embeddingDim();
        total += (long) positionEmbedding.vocabSize() * positionEmbedding.embeddingDim();

        for (TransformerBlock block : transformer.blocks()) {
            total += matrixParams(block.attention().outputProjection());
            for (SelfAttention head : block.attention().heads()) {
                total += matrixParams(head.wq()) + matrixParams(head.wk()) + matrixParams(head.wv());
            }
            total += layerNormParams(block.normBeforeAttention());
            total += layerNormParams(block.normBeforeFeedForward());
            total += linearParams(block.feedForward().firstLayer());
            total += linearParams(block.feedForward().secondLayer());
        }

        total += layerNormParams(finalNorm);
        total += linearParams(lmHead);
        return total;
    }

    private static long matrixParams(Matrix matrix) {
        return (long) matrix.rows() * matrix.cols();
    }

    private static long linearParams(Linear linear) {
        return (long) linear.inputSize() * linear.outputSize() + linear.outputSize();
    }

    private static long layerNormParams(LayerNorm layerNorm) {
        return 2L * layerNorm.dimension();
    }
}
