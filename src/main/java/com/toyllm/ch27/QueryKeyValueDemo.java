package com.toyllm.ch27;

import com.toyllm.tensor.Matrix;

/**
 * Computes Query, Key, and Value matrices from an input -- the exact
 * projections self-attention (Chapter 28) is built from, isolated here so
 * the three matrix multiplications can be understood on their own first.
 * Nothing here computes attention scores or an output yet.
 */
public final class QueryKeyValueDemo {

    private QueryKeyValueDemo() {
    }

    public static Matrix computeQueries(Matrix input, Matrix wq) {
        return input.multiply(wq);
    }

    public static Matrix computeKeys(Matrix input, Matrix wk) {
        return input.multiply(wk);
    }

    public static Matrix computeValues(Matrix input, Matrix wv) {
        return input.multiply(wv);
    }
}
