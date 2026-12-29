import numpy as np
from numpy.typing import NDArray


class Solution:

    def binary_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: true labels (0 or 1)
        # y_pred: predicted probabilities
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        # pass
        eps=1e-7
        y_pred=np.clip(y_pred,eps,1-eps)
        loss= round(-np.mean((y_true*np.log(y_pred))+((1-y_true)*np.log(1-y_pred))),4)
        return 0.0 if np.isnan(loss) else loss

    def categorical_cross_entropy(self, y_true: NDArray[np.float64], y_pred: NDArray[np.float64]) -> float:
        # y_true: one-hot encoded true labels (shape: n_samples x n_classes)
        # y_pred: predicted probabilities (shape: n_samples x n_classes)
        # Hint: clip y_pred to [1e-7, 1 - 1e-7] to avoid log(0)
        # return round(your_answer, 4)
        # pass
        eps = 1e-7
        y_pred=np.clip(y_pred, eps, 1.0 - eps)
        cce= np.sum(y_true*np.log(y_pred),axis=1)
        return round(-np.mean(cce),4)
