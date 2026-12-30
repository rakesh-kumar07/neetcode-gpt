import numpy as np
from typing import List


class Solution:
    def forward_and_backward(self,
                             x: List[float],
                             W1: List[List[float]], b1: List[float],
                             W2: List[List[float]], b2: List[float],
                             y_true: List[float]) -> dict:
        x = np.array(x, dtype=float)
        W1 = np.array(W1, dtype=float)
        b1 = np.array(b1, dtype=float)
        W2 = np.array(W2, dtype=float)
        b2 = np.array(b2, dtype=float)
        y_true = np.array(y_true, dtype=float)

        # Forward pass: W has shape (out_features, in_features)
        z1 = W1 @ x + b1
        a1 = np.maximum(0, z1)
        y_pred = W2 @ a1 + b2
        loss = np.mean((y_pred - y_true) ** 2)

        # Backward pass
        N = y_true.size
        dy_pred = 2 * (y_pred - y_true) / N
        dW2 = np.outer(dy_pred, a1)
        db2 = dy_pred

        da1 = W2.T @ dy_pred
        dz1 = da1 * (z1 > 0)

        dW1 = np.outer(dz1, x)
        db1 = dz1

        return {
            'loss': round(float(loss), 4),
            'dW1': np.round(dW1, 4).tolist(),
            'db1': np.round(db1, 4).tolist(),
            'dW2': np.round(dW2, 4).tolist(),
            'db2': np.round(db2, 4).tolist(),
        }
