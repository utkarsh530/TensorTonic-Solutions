import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    N = len(y_pred)

    loss = 0

    for i in range(N):
        loss -= np.log(y_pred[i][y_true[i]])
    return loss / N