import numpy as np


def get_y_from_matrix(config, matrix, weighted=False):
    """
    Args:
        config: Configuration object.
        matrix: 2D array of shape [T, S] (delay embedding).
        weighted: If True, use linearly increasing weights along each
            anti-diagonal; otherwise take the mean.

    Returns:
        1D array of length EMBEDDING_LEN - 1.
    """
    if not isinstance(matrix, np.ndarray) or matrix.ndim != 2:
        raise ValueError("matrix must be a 2D numpy array")

    L, m = matrix.shape
    if L < config.EMBEDDING_LEN or m < config.TRAIN_LEN:
        raise ValueError("matrix dimensions are smaller than required by config")

    if m == 1:
        # Single-variable case: flatten and average along anti-diagonals
        matrix = matrix.flatten()
        predict_y = []
        for i in range(config.EMBEDDING_LEN - 1):
            start_idx = config.TRAIN_LEN - config.EMBEDDING_LEN + i + 1
            diag_values = []
            for j in range(config.EMBEDDING_LEN - 1 - i):
                row_idx = config.EMBEDDING_LEN - 1 - j
                col_idx = start_idx + j
                if row_idx < L and col_idx < L:
                    diag_values.append(matrix[row_idx])
            if weighted and diag_values:
                w = np.arange(1, len(diag_values) + 1, dtype=np.float32)
                w /= w.sum()
                predict_y.append(float(np.dot(w, diag_values)))
            elif diag_values:
                predict_y.append(float(np.mean(diag_values)))
            else:
                predict_y.append(0.0)
        return np.array(predict_y)

    predict_y = []
    total_predictions = config.EMBEDDING_LEN - 1
    for i in range(total_predictions):
        y = []
        start_col = config.TRAIN_LEN - config.EMBEDDING_LEN + i + 1
        max_j = min(config.EMBEDDING_LEN - 1 - i, m - start_col)
        for j in range(max_j):
            row = config.EMBEDDING_LEN - 1 - j
            col = start_col + j
            if row < L and col < m:
                y.append(matrix[row, col])
        if not y:
            predict_y.append(0.0)
            continue
        if weighted:
            w = np.arange(1, len(y) + 1, dtype=np.float32)
            w /= w.sum()
            predict_y.append(float(np.dot(w, y)))
        else:
            predict_y.append(float(np.mean(y)))
    return np.array(predict_y[:total_predictions])