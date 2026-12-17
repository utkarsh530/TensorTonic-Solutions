import numpy as np

def matrix_multiply(A: list, B: list) -> np.ndarray:
    """
    Returns the matrix product as a float64 array.
    """
    A = np.array(A)
    B = np.array(B)

    M, K = A.shape
    K, N = B.shape

    C = np.zeros((M,N))

    for i in range(M):
        for j in range(N):
            C[i][j] = np.sum(A[i,:] * B[:, j])

    return C