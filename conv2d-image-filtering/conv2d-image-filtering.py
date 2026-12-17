def conv2d(image: list, kernel: list, stride: int = 1, padding: int = 0) -> list:
    """
    Returns a two-dimensional list.
    """
    # Write code here

    Kh = len(kernel)
    Kw = len(kernel[0])
    H = len(image)
    W = len(image[0])

    Hout = (H + 2 * padding - Kh) // stride + 1
    Wout = (W + 2 * padding - Kw) // stride + 1

    x = [[0 for _ in range(W + 2 * padding)] for _ in range(H + 2* padding)]

    for i in range(H):
        for j in range(W):
            x[i + padding][j + padding] = image[i][j]

    y = [[0 for _ in range(Wout)] for _ in range(Hout)]

    for i in range(Hout):
        for j in range(Wout):
            for a in range(Kh):
                for b in range(Kw):
                    y[i][j] += x[i * stride + a][j * stride + b] * kernel[a][b]
            
    return y