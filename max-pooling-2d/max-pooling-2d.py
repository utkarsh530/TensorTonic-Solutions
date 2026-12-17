def max_pooling_2d(X: list, pool_size: int) -> list:
    """
    Returns non-overlapping maximum-pooled windows.
    """
    # Write code here
    H = len(X)
    W = len(X[0])

    Hout = H // pool_size
    Wout = W // pool_size

    y = [[9 for _ in range(Wout)] for _ in range(Hout)]

    for i in range(Hout):
        for j in range(Wout):
            y_max = float('-inf')
            for a in range(pool_size):
                for b in range(pool_size):
                    y_max = max(y_max, X[i * pool_size + a][j * pool_size + b])

            y[i][j] = y_max
            
    return y