import numpy as np
from sklearn.linear_model import LogisticRegression
from numpy.typing import NDArray

from .utils import get_noise


class PrivPropScoreModel(LogisticRegression):
    """
    This is a wrapper-style class for a differentially private propensity score model
    Note that this only works for a logistic regression model.
    Based on the output perturbation method presented by Chaudhuri et al. 2009
    """
    def __init__(
        self,
        eps: float,
        delta: float = 0.0,
        clip: float = 0.0,
        distr: str = 'laplacian',
        C: float = 1.0,
        **kwargs) -> None:


        super().__init__(C=C, l1_ratio=0.0, **kwargs)

        self.C = C
        self.eps: float = eps
        self.delta: float = delta
        self.clip: float = clip
        self.distr: str = distr

        if distr == 'gaussian' and delta == 0.0:
            raise ValueError("THE GAUSSIAN MECHANISM REQUIRES NONZERO VALUE FOR DELTA")

    def fit(self, Xs: NDArray, Ws: NDArray):
        """
        This method will fit the data and then add noise to the fitted weights of the model
        """

        # First we do a non-private fit
        super().fit(Xs, Ws)

        sensitivity = 2 / (len(Xs)* self.C)
        # now we add noise to the fitted weights!
        non_private_params: NDArray = self.coef_
        self.non_priv_params: NDArray = non_private_params # mainly for debugging purposes
        self.coef_ = self.coef_ - get_noise(self.eps, sensitivity, self.delta, len(non_private_params), self.distr)

    def get_prop_score(self, Xs: NDArray):
        """
        This will output (e_0, e_1) or in other words, probability of control, probability of treated.
        """

        # transpose because it is easier works better to have it be 2 by n instead of n by 2
        props = self.predict_proba(Xs).T
        return np.clip(props, self.clip, 1-self.clip)

