import numpy as np
from numpy.typing import NDArray
from math import sqrt
import os
import matplotlib.pyplot as plt

class DataWrapper:
    def __init__(self, n, Xs, Ws, Ys, unscaled_Xs, true_props):
        self.n = n
        self.Xs = Xs
        self.Ws = Ws
        self.Ys = Ys
        self.unscaled_Xs = unscaled_Xs
        self.true_props = true_props


def covariance_data(n: int, tau:float = 2.0, overlap: str = 'high', RNG = None) -> DataWrapper:
    """
    heavily based on https://lsa.umich.edu/content/dam/econ-assets/Econdocs/HonorsTheses/Estimation%20of%20Average%20Treatment%20Effects.pdf

    -> n            : number of datapoints in the output dataset
    -> tau          : the true treatment effect
    -> overlap      : 'high' or 'low', one outputs higher overlap, one outputs lower overlap


    The output dataset will have 4 covariates, the true confounders have some covariance, so that gives an interesting distribution there
    Note that Y is clipped to (tau+1)/2

    This function is used for both the well specified, and the low overlap setting in the paper.
    """
    if not RNG:
        RNG = np.random.default_rng()

    Z_12 = RNG.multivariate_normal([2,4], [[1,0.2], [0.2,1]], n)
    Z_34 = RNG.multivariate_normal([2,4], [[1,0.2], [0.2,1]], n)

    Zs = np.concatenate((Z_12,Z_34), axis=1)    

    logits = np.zeros(n)
    if overlap == 'high':
        for i in range(n):
            logits[i] = 0.4 - Zs[i][0] + 0.5 * Zs[i][1] + 0.025 * Zs[i][1]**2 - 0.25 * Zs[i][2] - 0.1 * Zs[i][3]
    else:
        for i in range(n):
            logits[i] = 1.5 - 2* Zs[i][0] + Zs[i][1] + 0.05 * Zs[i][1]**2 - 0.5 * Zs[i][2] - 0.2 * Zs[i][3]


    true_props = 1 / (1+ np.exp(-logits))
    Ws = RNG.binomial(1,true_props)

    mus = np.zeros(n)
    for i in range(n):
        mus[i] = Ws[i]*tau + 0.1 * Zs[i][0] - 0.05 * Zs[i][1] + 0.05 * Zs[i][2] - 0.05 * Zs[i][3]

    Ys = RNG.normal(mus, 0.02)
    
    # this just centers it around 0 for the sake of making it easy to bound |Y| < Cy
    # In a more extreme case, this is a basically like saying "we know Y is in [8,10], so we will treat 9 as 0"
    Ys = Ys - tau/2

    # this is expected to be an over estimate of Cy
    clips = (tau+1)/2

    Ys = np.clip(Ys, -clips, clips)
    #print(min(Ys), max(Ys))



    # this should make sure it falls within the unit ball!
    Xs = np.clip(Zs, [-4.5,-6.5,-4.5,-6.5], [4.5,6.5,4.5,6.5]) 
    Xs = Xs / np.linalg.norm([4.5,6.5,4.5,6.5])

    return DataWrapper(n,Xs,Ws,Ys,Zs,true_props)



def binary_outcome_data(n: int, gamma: float, eta: float, features: int=4, rho: float = 0.2, RNG = None) -> tuple[DataWrapper, float]:
    # for comparison to guha and reiter 2024
    if RNG is None:
        RNG = np.random.default_rng()
    
    # get Xs!
    J = rho * np.ones((features,features))
    I = (1-rho) * np.eye(features)
    unclipped_Xs = RNG.multivariate_normal(np.zeros(features),I+J, size=n)
    Xs = np.clip(unclipped_Xs,-1,1)
    Xs = Xs / 2 # this should guarantee unit ball

    # treatment assignment time!
    prop_coefs = np.array([0.2*eta, 0.5*eta, -0.25*eta, -0.45*eta])
    prop_logit = lambda X : 0.1 + X @ prop_coefs
    
    true_props = 1 / (1+ np.exp(-prop_logit(unclipped_Xs)))
    Ws = RNG.binomial(1,true_props)

    out_coefs = np.array([-0.2, 0.3, -0.4,0.6])
    out_logit = lambda X,W: 0.15 + X@out_coefs + gamma*W


    continuous_Ys = 1/ (1+np.exp(-out_logit(unclipped_Xs,Ws)))
    unobserved_Ys = 1/ (1+np.exp(-out_logit(unclipped_Xs,1-Ws)))
    Ys = RNG.binomial(1,continuous_Ys) - 0.5

    diffs = np.zeros(n)
    for i in range(n):
        if Ws[i] == 1:
            diffs[i] = continuous_Ys[i] - unobserved_Ys[i]
        else:
            diffs[i] = unobserved_Ys[i] - continuous_Ys[i]
    
    tau = np.mean(diffs)
    
    data = DataWrapper(n,Xs, Ws, Ys, unclipped_Xs,true_props)
    return data, tau


def split_data(n: int, tau: float = 2.0, RNG = None) -> DataWrapper:
    """
    This will create an unbalanced sample using the generation process of the covariance data

    This is the function for the unbalanced setting.
    """
    if not RNG:
        RNG = np.random.default_rng()


    Z_12 = RNG.multivariate_normal([2,4], [[1,0.2], [0.2,1]], n)
    Z_34 = RNG.multivariate_normal([2,4], [[1,0.2], [0.2,1]], n)

    Zs = np.concatenate((Z_12,Z_34), axis=1)    

    logits = np.zeros(n)
    for i in range(n):
        logits[i] = -1.5 - Zs[i][0] + 0.5 * Zs[i][1] + 0.025 * Zs[i][1]**2 - 0.25 * Zs[i][2] - 0.1 * Zs[i][3]



    true_props = 1 / (1+ np.exp(-logits))
    Ws = RNG.binomial(1,true_props)

    #print(sum(Ws))

    mus = np.zeros(n)
    for i in range(n):
        mus[i] = Ws[i]*tau + 0.1 * Zs[i][0] - 0.05 * Zs[i][1] + 0.05 * Zs[i][2] - 0.05 * Zs[i][3]

    Ys = RNG.normal(mus, 0.02)
    
    # this just centers it around 0 for the sake of making it easy to bound |Y| < Cy
    # In a more extreme case, this is a basically like saying "we know Y is in [8,10], so we will treat 9 as 0"
    Ys = Ys - tau/2

    # this is expected to be an over estimate of Cy
    clips = (tau+1)/2

    Ys = np.clip(Ys, -clips, clips)
    #print(min(Ys), max(Ys))

    # this should make sure it falls within the unit ball!
    Xs = np.clip(Zs, [-4.5,-6.5,-4.5,-6.5], [4.5,6.5,4.5,6.5]) 
    Xs = Xs / np.linalg.norm([4.5,6.5,4.5,6.5])

    return DataWrapper(n,Xs,Ws,Ys,Zs,true_props)
