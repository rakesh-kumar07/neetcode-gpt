import numpy as np
from numpy.typing import NDArray

class Solution:

    def get_model_prediction(self, X: NDArray[np.float64], weights: NDArray[np.float64]) -> NDArray[np.float64]:

        return np.round((np.array(X)@np.array(weights)),5)

    def get_error(self, model_prediction: NDArray[np.float64], ground_truth: NDArray[np.float64]) -> float:

        mse= np.mean((np.array(model_prediction)-np.array(ground_truth))**2)
        return round(mse,5)