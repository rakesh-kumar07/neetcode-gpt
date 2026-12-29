import numpy as np
from numpy.typing import NDArray


class Solution:
    def forward(self, x: NDArray[np.float64], w: NDArray[np.float64], b: float, activation: str) -> float:
        z = np.dot(x, w) + b
        if activation=='relu':
            o=np.maximum(0,z)
        else:
            o=1/(1+np.exp(-z))
        return np.round(o,5)