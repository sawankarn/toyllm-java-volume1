package com.toyllm.tensor;

import java.util.Arrays;

/**
 * A dense, row-major matrix backed by a plain {@code double[][]}. Chapter 5
 * introduces this as the smallest possible wrapper around Java arrays;
 * Chapter 7 adds {@link #multiply(Matrix)} once matrix multiplication has
 * been worked out by hand first.
 */
public class Matrix {

    private final double[][] data;
    private final int rows;
    private final int cols;

    public Matrix(int rows, int cols) {
        if (rows <= 0 || cols <= 0) {
            throw new IllegalArgumentException("A matrix must have at least one row and one column");
        }
        this.rows = rows;
        this.cols = cols;
        this.data = new double[rows][cols];
    }

    public Matrix(double[][] data) {
        if (data.length == 0 || data[0].length == 0) {
            throw new IllegalArgumentException("A matrix must have at least one row and one column");
        }
        int expectedCols = data[0].length;
        for (double[] row : data) {
            if (row.length != expectedCols) {
                throw new IllegalArgumentException("Every row must have the same number of columns");
            }
        }
        this.rows = data.length;
        this.cols = expectedCols;
        this.data = new double[rows][cols];
        for (int r = 0; r < rows; r++) {
            System.arraycopy(data[r], 0, this.data[r], 0, cols);
        }
    }

    public int rows() {
        return rows;
    }

    public int cols() {
        return cols;
    }

    public double get(int row, int col) {
        return data[row][col];
    }

    public void set(int row, int col, double value) {
        data[row][col] = value;
    }

    public double[] row(int row) {
        return data[row].clone();
    }

    /** A deep copy -- mutating the result never affects this matrix, or vice versa. */
    public Matrix copy() {
        Matrix result = new Matrix(rows, cols);
        for (int r = 0; r < rows; r++) {
            System.arraycopy(data[r], 0, result.data[r], 0, cols);
        }
        return result;
    }

    /**
     * Matrix multiplication: {@code this} (rows x n) times {@code other}
     * (n x cols) produces a (rows x cols) result, where each entry is the
     * dot product of a row of {@code this} and a column of {@code other}.
     */
    public Matrix multiply(Matrix other) {
        if (this.cols != other.rows) {
            throw new IllegalArgumentException(
                    "Cannot multiply a " + this.rows + "x" + this.cols +
                            " matrix by a " + other.rows + "x" + other.cols + " matrix: " +
                            "the first matrix's column count must equal the second matrix's row count");
        }

        Matrix result = new Matrix(this.rows, other.cols);
        for (int r = 0; r < this.rows; r++) {
            for (int c = 0; c < other.cols; c++) {
                double sum = 0.0;
                for (int k = 0; k < this.cols; k++) {
                    sum += this.data[r][k] * other.data[k][c];
                }
                result.data[r][c] = sum;
            }
        }
        return result;
    }

    /**
     * Element-wise addition: {@code this} and {@code other} must share the
     * same shape. Chapter 29 uses this to add a causal mask (0 or negative
     * infinity per entry) onto attention scores before softmax.
     */
    public Matrix add(Matrix other) {
        if (this.rows != other.rows || this.cols != other.cols) {
            throw new IllegalArgumentException(
                    "Cannot add a " + this.rows + "x" + this.cols +
                            " matrix to a " + other.rows + "x" + other.cols + " matrix: shapes must match");
        }
        Matrix result = new Matrix(this.rows, this.cols);
        for (int r = 0; r < this.rows; r++) {
            for (int c = 0; c < this.cols; c++) {
                result.data[r][c] = this.data[r][c] + other.data[r][c];
            }
        }
        return result;
    }

    /** Swaps rows and columns: a (rows x cols) matrix becomes (cols x rows). */
    public Matrix transpose() {
        Matrix result = new Matrix(this.cols, this.rows);
        for (int r = 0; r < this.rows; r++) {
            for (int c = 0; c < this.cols; c++) {
                result.data[c][r] = this.data[r][c];
            }
        }
        return result;
    }

    @Override
    public boolean equals(Object obj) {
        if (!(obj instanceof Matrix other)) {
            return false;
        }
        return rows == other.rows && cols == other.cols && Arrays.deepEquals(data, other.data);
    }

    @Override
    public int hashCode() {
        return Arrays.deepHashCode(data);
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        for (double[] row : data) {
            sb.append(Arrays.toString(row)).append('\n');
        }
        return sb.toString();
    }
}
