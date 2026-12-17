import numpy as np

def conv2d(x: list, W: list, b: list) -> np.ndarray:
    """
    Returns the convolved batch as a floating-point NumPy array.
    """
    # Write code here
    x = np.array(x)
    Wt = np.array(W)
    b = np.array(b)


    N, Cin, H, W = x.shape
    Cout, Cin, Kh, Kw = Wt.shape

    Hout = H - Kh + 1
    Wout = W - Kw + 1

    y = np.zeros((N, Cout, Hout, Wout))

    for c in range(Cout):
        for i in range(Hout):
            for j in range(Wout):
                patch = x[:, :, i: i + Kh, j:j + Kw]
                y[:, c, i ,j] = b[c] + np.sum(Wt[c:c+1,:,:,:] * patch, axis = (1,2,3))

    
    return y