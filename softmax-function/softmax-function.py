import numpy as np

def softmax(x: list) -> np.ndarray:
    """
    Returns stable softmax probabilities as a NumPy array matching the shape of x.
    """
    # Write code here
    x = np.array(x)

    m = np.max(x, axis = -1, keepdims = True)
    x = x - m
    y = np.exp(x)
    y = y / np.sum(y, axis = -1, keepdims = True)
    return y