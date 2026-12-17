import numpy as np

def conv2d(image: list, weight: list, bias: list, stride: int, padding: int) -> list:
    """
    Returns the channel-first convolution result as a nested list.
    """
    x = np.array(image)
    w = np.array(weight)
    bias = np.array(bias)

    Cin,H,W = x.shape
    Cout, Cin, Kh, Kw = w.shape

    Hout = (H + 2 * padding - Kh) // stride + 1
    Wout = (W + 2 * padding - Kw) // stride + 1

    x = np.pad(x, ((0,0),(padding, padding), (padding, padding)))

    print(x)

    y = np.zeros((Cout, Hout, Wout))

    for o in range(Cout):
        for i in range(Hout):
            for j in range(Wout):
                y[o][i][j] = bias[o] + np.sum(w[o,:, :, :] * x[:, i * stride : i * stride + Kh , j * stride : j * stride + Kw])

    return y