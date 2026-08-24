package com.toyllm.training;

import com.toyllm.ToyLLM;
import com.toyllm.attention.MultiHeadAttention;
import com.toyllm.attention.SelfAttention;
import com.toyllm.nn.Embedding;
import com.toyllm.nn.LayerNorm;
import com.toyllm.nn.Linear;
import com.toyllm.tensor.Matrix;
import com.toyllm.transformer.TransformerBlock;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * Saves and restores every learnable number in a {@link ToyLLM} as plain
 * text -- no serialization library, so the format is just as readable as
 * everything else this book has built. Loading writes values directly
 * into an already-constructed model's live parameter arrays (the exact
 * same references {@link com.toyllm.training.Adam} updates during
 * training), rather than reconstructing the object graph from scratch.
 */
public final class Checkpoint {

    private Checkpoint() {
    }

    public static void save(ToyLLM model, Path path) throws IOException {
        try (BufferedWriter writer = Files.newBufferedWriter(path)) {
            writeEmbeddingTable(writer, model.tokenEmbedding());
            writeEmbeddingTable(writer, model.positionEmbedding());

            for (TransformerBlock block : model.transformer().blocks()) {
                writeVector(writer, block.normBeforeAttention().gamma());
                writeVector(writer, block.normBeforeAttention().beta());

                MultiHeadAttention attention = block.attention();
                for (SelfAttention head : attention.heads()) {
                    writeMatrix(writer, head.wq());
                    writeMatrix(writer, head.wk());
                    writeMatrix(writer, head.wv());
                }
                writeMatrix(writer, attention.outputProjection());

                writeVector(writer, block.normBeforeFeedForward().gamma());
                writeVector(writer, block.normBeforeFeedForward().beta());

                writeMatrix(writer, block.feedForward().firstLayer().weights());
                writeVector(writer, block.feedForward().firstLayer().biasArray());
                writeMatrix(writer, block.feedForward().secondLayer().weights());
                writeVector(writer, block.feedForward().secondLayer().biasArray());
            }

            writeVector(writer, model.finalNorm().gamma());
            writeVector(writer, model.finalNorm().beta());
            writeMatrix(writer, model.lmHead().weights());
            writeVector(writer, model.lmHead().biasArray());
        }
    }

    /** Overwrites {@code model}'s live parameters in place -- {@code model} must already have the checkpoint's exact shape. */
    public static void load(ToyLLM model, Path path) throws IOException {
        try (BufferedReader reader = Files.newBufferedReader(path)) {
            readEmbeddingTable(reader, model.tokenEmbedding());
            readEmbeddingTable(reader, model.positionEmbedding());

            for (TransformerBlock block : model.transformer().blocks()) {
                readVectorInto(reader, block.normBeforeAttention().gamma());
                readVectorInto(reader, block.normBeforeAttention().beta());

                MultiHeadAttention attention = block.attention();
                for (SelfAttention head : attention.heads()) {
                    readMatrixInto(reader, head.wq());
                    readMatrixInto(reader, head.wk());
                    readMatrixInto(reader, head.wv());
                }
                readMatrixInto(reader, attention.outputProjection());

                readVectorInto(reader, block.normBeforeFeedForward().gamma());
                readVectorInto(reader, block.normBeforeFeedForward().beta());

                readMatrixInto(reader, block.feedForward().firstLayer().weights());
                readVectorInto(reader, block.feedForward().firstLayer().biasArray());
                readMatrixInto(reader, block.feedForward().secondLayer().weights());
                readVectorInto(reader, block.feedForward().secondLayer().biasArray());
            }

            readVectorInto(reader, model.finalNorm().gamma());
            readVectorInto(reader, model.finalNorm().beta());
            readMatrixInto(reader, model.lmHead().weights());
            readVectorInto(reader, model.lmHead().biasArray());
        }
    }

    private static void writeEmbeddingTable(BufferedWriter writer, Embedding embedding) throws IOException {
        for (int tokenId = 0; tokenId < embedding.vocabSize(); tokenId++) {
            writeVector(writer, embedding.lookup(tokenId));
        }
    }

    private static void readEmbeddingTable(BufferedReader reader, Embedding embedding) throws IOException {
        for (int tokenId = 0; tokenId < embedding.vocabSize(); tokenId++) {
            double[] row = readVector(reader, embedding.embeddingDim());
            for (int j = 0; j < row.length; j++) {
                embedding.set(tokenId, j, row[j]);
            }
        }
    }

    private static void writeMatrix(BufferedWriter writer, Matrix matrix) throws IOException {
        for (int r = 0; r < matrix.rows(); r++) {
            writeVector(writer, matrix.row(r));
        }
    }

    private static void readMatrixInto(BufferedReader reader, Matrix matrix) throws IOException {
        for (int r = 0; r < matrix.rows(); r++) {
            double[] row = readVector(reader, matrix.cols());
            for (int c = 0; c < row.length; c++) {
                matrix.set(r, c, row[c]);
            }
        }
    }

    private static void writeVector(BufferedWriter writer, double[] vector) throws IOException {
        StringBuilder line = new StringBuilder();
        for (int i = 0; i < vector.length; i++) {
            if (i > 0) {
                line.append(' ');
            }
            line.append(vector[i]);
        }
        writer.write(line.toString());
        writer.newLine();
    }

    private static double[] readVector(BufferedReader reader, int expectedLength) throws IOException {
        String line = reader.readLine();
        if (line == null) {
            throw new IOException("checkpoint file ended early; expected a line of " + expectedLength + " values");
        }
        String[] parts = line.split(" ");
        if (parts.length != expectedLength) {
            throw new IOException("expected " + expectedLength + " values but found " + parts.length);
        }
        double[] values = new double[expectedLength];
        for (int i = 0; i < expectedLength; i++) {
            values[i] = Double.parseDouble(parts[i]);
        }
        return values;
    }

    private static void readVectorInto(BufferedReader reader, double[] target) throws IOException {
        double[] values = readVector(reader, target.length);
        System.arraycopy(values, 0, target, 0, target.length);
    }
}
