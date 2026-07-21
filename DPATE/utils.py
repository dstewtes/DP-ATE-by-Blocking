from math import sqrt, log
import numpy as np
from numpy.typing import NDArray

def calc_gaussian_noise(eps: float ,delta: float ,sensitivity: float) -> float:
    '''
    Calculates the STD necessary to preserve eps-delta differential privacy with the gaussian mechanism
    '''
    return ((sqrt(2*log(1.25 / delta))* sensitivity) / eps)

def get_noise(
    eps: float,
    sensitivity: float,
    delta: float = 0.0,
    size: int | tuple = None,
    distr: str = 'laplacian') -> float | NDArray:


    RNG = np.random.default_rng()
    
    if distr == 'gaussian':
        if delta == 0.0:
            raise ValueError("THE GAUSSIAN MECHANISM REQUIRES NONZERO VALUE FOR DELTA")
        
        return RNG.normal(0.0, calc_gaussian_noise(eps,delta,sensitivity), size)
    elif distr == 'laplacian':
        return RNG.laplace(0.0,sensitivity/eps,size)
    else:
        raise ValueError(f'DISTRIBUTION {distr} IS NOT IMPLEMENTED')


def calc_ate(Ws: NDArray, Ys: NDArray, e0: NDArray, e1: NDArray, g0: NDArray, g1:NDArray, estimator: str):
    if estimator == 'IPW':
        treated = sum(Ys*Ws / e1)
        control = sum(Ys*(1-Ws) / e0)
        return (treated - control) / len(Ws)

    elif estimator == 'NIPW':
        treated = sum(Ys * Ws / e1) / sum(Ws / e1)
        control = sum(Ys * (1-Ws) / e0) / sum((1-Ws) / e0)
        return treated-control

    elif estimator == 'AIPW':
        treated = sum(((Ys-g1) * Ws / e1) + g1)
        control = sum(((Ys-g0) * (1-Ws) / e0) + g0)
        return (treated - control) / len(Ws) 
               
    elif estimator == 'Reg':
        return sum(g1 - g0) / len(Ws)

    else:
        raise ValueError(f'ESTIMATOR: {estimator} NOT IMPLEMENTED')