"""Serial fixed-matrix sparse LU oracle for native pressure precision experiments."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def build(matrix_diags, offsets):
    import jax

    shape = matrix_diags[0].shape
    nx, ny = shape
    rows, columns, values = [], [], []
    for diag, (di, dj) in zip(matrix_diags, offsets):
        i, j = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        valid = (i + di >= 0) & (i + di < nx) & (j + dj >= 0) & (j + dj < ny)
        rows.extend((i * ny + j)[valid])
        columns.extend(((i + di) * ny + j + dj)[valid])
        values.extend(np.asarray(diag)[valid])
    matrix = coo_matrix((values, (rows, columns)), shape=(nx * ny, nx * ny)).tocsc()
    factor = splu(matrix)

    def forward(operator, value):
        def callback(rhs):
            return factor.solve(np.asarray(rhs).reshape(-1)).reshape(shape).astype(rhs.dtype)

        return jax.pure_callback(callback, jax.ShapeDtypeStruct(value.shape, value.dtype), value)

    def transpose(operator, value):
        def callback(rhs):
            return factor.solve(np.asarray(rhs).reshape(-1), trans="T").reshape(shape).astype(rhs.dtype)

        return jax.pure_callback(callback, jax.ShapeDtypeStruct(value.shape, value.dtype), value)

    return forward, transpose
