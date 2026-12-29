import numpy as np
from numpy.typing import NDArray


class Solution:

    def softmax(self, z: NDArray[np.float64]) -> NDArray[np.float64]:

        z_exp=np.exp(z-np.max(z))
        return np.round((z_exp/np.sum(z_exp)),4)

