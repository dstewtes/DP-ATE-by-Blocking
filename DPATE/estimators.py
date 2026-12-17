import numpy as np
from numpy.typing import NDArray, ArrayLike
import scipy
from sklearn.linear_model import LogisticRegression, LinearRegression
from math import sqrt

from .models import PrivPropScoreModel
from .utils import get_noise, calc_ate
from .yuan_et_al_utils import *



def non_private_ate(
    Xs: NDArray,
    Ws: NDArray,
    Ys: NDArray,
    estimator: str = 'NIPW',
    crossfit: bool = True, 
    log_model_args: dict = {},
    lin_model_args: dict = {},
    **kwargs):
    """
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> estimator        : Which estimator to use: [AIPW, NIPW, IPW, Reg] are the options
    -> crossfit         : Whether or not you wish to crossfit the data (True by default)
    -> log_model_args   : any extra parameters for the Scikit-Learn logistic regression model
    -> lin_model_args   : any extra parameters for the Scikit-Learn linear regression model

    OUT:
    A non-private estimation of the average treatment effect using IPW, AIPW, or NIPW
    """


    if crossfit:
        # get random split of the dataset for the crossfitting
        indices = np.random.permutation(len(Ws))

        shuffled_Xs = Xs[indices]
        shuffled_Ws = Ws[indices]
        shuffled_Ys = Ys[indices]

        Xs1, Xs2 = np.array_split(shuffled_Xs, [len(Ws)//2])
        Ws1, Ws2 = np.array_split(shuffled_Ws, [len(Ws)//2])
        Ys1, Ys2 = np.array_split(shuffled_Ys, [len(Ws)//2])

        # prop scores (if necessary)
        if estimator in ['IPW', 'NIPW', 'AIPW']:
            pm1 = LogisticRegression(**log_model_args)
            pm2 = LogisticRegression(**log_model_args)



            # fit the two logistic regression models
            pm1.fit(Xs1, Ws1)
            pm2.fit(Xs2, Ws2)

            # estimate propensity scores:
            e01, e11 = pm2.predict_proba(Xs1).T
            e02, e12 = pm1.predict_proba(Xs2).T

            e0 = np.concatenate((e01,e02))
            e1 = np.concatenate((e11,e12))
        else:
            e0 = None
            e1 = None
        
        # get regression scores (if necessary)
        if estimator in ['AIPW', 'Reg']:
            gm11 = LinearRegression(**lin_model_args)
            gm01 = LinearRegression(**lin_model_args)
            gm12 = LinearRegression(**lin_model_args)
            gm02 = LinearRegression(**lin_model_args)

            gm11.fit(Xs1[Ws1 == 1], Ys1[Ws1 == 1])
            gm01.fit(Xs1[Ws1 == 0], Ys1[Ws1 == 0])
            gm12.fit(Xs2[Ws2 == 1], Ys2[Ws2 == 1])
            gm02.fit(Xs2[Ws2 == 0], Ys2[Ws2 == 0])
            
            g11 = gm12.predict(Xs1)
            g01 = gm02.predict(Xs1)
            g12 = gm11.predict(Xs2)
            g02 = gm01.predict(Xs2)

            g0 = np.concatenate((g01,g02))
            g1 = np.concatenate((g11,g12))

        else:
            g0 = None
            g1 = None

        return calc_ate(shuffled_Ws,shuffled_Ys,e0,e1,g0,g1,estimator)
    else:
        # no crossfitting
        if estimator in ['IPW', 'NIPW', 'AIPW']:
            prop_model = LogisticRegression(**log_model_args)

            prop_model.fit(Xs, Ws)

            # estimate propensity scores:
            e0, e1 = prop_model.predict_proba(Xs).T

        else:
            e0 = None
            e1 = None
        
        # get regression scores (if necessary)
        if estimator in ['AIPW', 'Reg']:
            gm1 = LinearRegression(**lin_model_args)
            gm0 = LinearRegression(**lin_model_args)

            gm1.fit(Xs[Ws == 1], Ys[Ws == 1])
            gm0.fit(Xs[Ws == 0], Ys[Ws == 0])
            
            g1 = gm1.predict(Xs)
            g0 = gm0.predict(Xs)

        else:
            g0 = None
            g1 = None

        return calc_ate(Ws,Ys,e0,e1,g0,g1,estimator)


def np_prop_blocking(Xs: NDArray,
    Ws: NDArray,
    Ys: NDArray,
    m = 5,
    **kwargs) -> float:
    """
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> m                : an int or a function for the number of bins.
    
    OUT:
    a non private estimate of the ATE using blocking on the propensity score.
    """
    if callable(m):
        m = m(len(Ws))
    
    
    prop_model = LogisticRegression(**kwargs)
    prop_model.fit(Xs,Ws)

    _, e1 = prop_model.predict_proba(Xs).T

    bins = np.quantile(e1,np.linspace(0.0,1.0,m+1))
    blockindices = np.digitize(e1, bins)

    # actually populate bins
    blockWs = [Ws[blockindices == i] for i in range(m)]
    blockYs = [Ys[blockindices == i] for i in range(m)]

    tau = 0.0
    n = 0
    for k in range(m):
        n1 = sum(blockWs[k])
        n0 = sum(1-blockWs[k])
        if n1 != 0 and n0 != 0:
            mu1 = sum(blockYs[k][blockWs[k] == 1]) / n1
            mu0 = sum(blockYs[k][blockWs[k] == 0]) / n0
            tau += (mu1 - mu0) * (n1 + n0)
            n += n1+n0            
    
    return tau / n



def dp_ipw_sequential(
    Xs: NDArray, 
    Ws: NDArray, 
    Ys: NDArray, 
    Y_bound: float | int, 
    eps: float, 
    prop_clip: float = 0.1, 
    alpha: float = 0.2, 
    delta: float = 0.0, 
    distr: str = 'laplacian',
    C: float = 1.0,
    **kwargs) -> float:
    """
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> Y_bound          : Bound on outcomes such that -Y_bound <= Y_i <= Y_bound for all i
    -> eps              : privacy budget
    -> prop_clip        : value to clip propensity scores by (omega in paper)
    -> alpha            : how much privacy budget to spend on the propensity score model
    -> delta            : privacy parameter
    -> distr            : Either 'laplacian' or 'gaussian' (determines which privacy mechanism to use)
    -> C                : regularization parameter for logistic regression
    -> **kwargs         : any other parameters for logistic regression model

    OUT:
    An (eps,delta)-DP estimation of the average treatment effect using inverse probability weighting with
    sequential composition.
    """
    n = len(Ws)

    Y_bound = 2 * Y_bound


    # split privacy budget
    eps1, eps2 = alpha * eps, (1-alpha) * eps
    delta1, delta2 = alpha * delta, (1-alpha) * delta

    # propensity scores
    prop_model = PrivPropScoreModel(eps1,delta1,prop_clip,distr,C,**kwargs)
    prop_model.fit(Xs, Ws)
    e0, e1 = prop_model.get_prop_score(Xs)

    non_priv_ate = calc_ate(Ws, Ys, e0,e1, None,None, 'IPW')

    return non_priv_ate + get_noise(eps2, Y_bound/(n * prop_clip), delta2, distr=distr)

def dp_ipw_split(
    Xs: NDArray, 
    Ws: NDArray, 
    Ys: NDArray, 
    Y_bound: float | int, 
    eps: float, 
    prop_clip: float = 0.1, 
    alpha: float = 0.3, 
    delta: float = 0.0,
    distr: str = 'laplacian',
    C: float = 1.0,
    **kwargs) -> float:
    """
    A differentilly private average treatment effect estimation algorithm based on Lee et al. 2019's algorithm.
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> Y_bound          : Bound on outcomes such that -Y_bound <= Y_i <= Y_bound for all i
    -> eps              : privacy budget
    -> prop_clip        : value to clip propensity scores by (omega in paper)
    -> alpha            : what proportion of the datapoints to use on the propensity score model
    -> delta            : privacy parameter
    -> distr            : Either 'laplacian' or 'gaussian' (determines which privacy mechanism to use)
    -> C                : regularization parameter for logistic regression
    -> **kwargs         : any other parameters for logistic regression model

    OUT:
    An (eps,delta)-DP estimation of the average treatment effect using inverse probability weighting with
    parallel composition.

    This is algorithm 1 in the main body of the paper
    """

    


    Y_bound = 2 * Y_bound


    # randomly split the dataset:
    indices = np.random.permutation(len(Ws))

    Xs = Xs[indices]
    Ws = Ws[indices]
    Ys = Ys[indices]
    
    m = int(len(Ws)*alpha)
    n = len(Ws) - m
    Xs1, Xs2 = np.array_split(Xs, [m])
    Ws1, Ws2 = np.array_split(Ws, [m])
    Ys1, Ys2 = np.array_split(Ys, [m])

    # propensity scores
    prop_model = PrivPropScoreModel(eps,delta, prop_clip, distr, C, **kwargs)
    prop_model.fit(Xs1, Ws1)
    e0, e1 = prop_model.get_prop_score(Xs2)

    # ate estimation
    non_priv_ate = calc_ate(Ws2, Ys2, e0, e1, None,None, 'IPW')

    return non_priv_ate + get_noise(eps, Y_bound/(n * prop_clip), delta, distr=distr)



def dp_prop_blocking(
    Xs: NDArray, 
    Ws: NDArray, 
    Ys: NDArray, 
    Y_bound: float | int, 
    eps: float, 
    m = lambda n,eps : max(3,np.floor((n+((eps-0.25)/0.25))/1000)),
    T = 1.5,
    a1: float = 0.1, 
    a2: float = 0.35, 
    a3: float = 0.55, 
    delta: float = 0.0,
    distr: str = 'laplacian',
    C: float = 1.0,
    normal_bins = False,
    **kwargs) -> float:
    """
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> Y_bound          : Bound on outcomes such that -Y_bound <= Y_i <= Y_bound for all i
    -> eps              : privacy budget
    -> m                : number of buckets (can be either an integer or a function of n and epsilon)
    -> T                : the minimum threshold for the noisy counts in the bins.
    -> a1, a2, a3       : how much privacy budget to spend on the propensity score model, noisy counts, 
                            and outcome sums respectively
    -> delta            : privacy parameter
    -> distr            : Either 'laplacian' or 'gaussian' (determines which privacy mechanism to use)
    -> C                : regularization parameter for logistic regression
    -> **kwargs         : other parameters for propensity score model

    OUT:
    An (eps,delta)-DP estimation of the average treatment effect using blocking-on-the-propensity score

    This is algorithm 2 in the main body of the paper
    """

    Y_bound = 2 * Y_bound



    if callable(m):
        m = int(m(len(Ws),eps))
    
    # split up privacy budget
    eps1, eps2, eps3 = a1*eps, a2*eps, a3*eps
    delta1, delta2, delta3 = a1*delta, a2*delta, a3*delta

    prop_model = PrivPropScoreModel(eps1, delta1, 0.0, distr, C, **kwargs)
    prop_model.fit(Xs,Ws)
    _, e1 = prop_model.get_prop_score(Xs)

    # set up bins
    bin_distr = scipy.stats.norm(loc=0.5,scale=0.1)
    bins = np.linspace(0, 1, m + 1)
    if normal_bins:
        bins = bin_distr.ppf(bins)
    blockindices = np.digitize(e1, bins)

    # actually populate bins
    blockWs = [Ws[blockindices == i] for i in range(m)]
    blockYs = [Ys[blockindices == i] for i in range(m)]

    # get all the histogram query values! Note, we are thinking about this as a single vector output for each thing.
    blocks = [np.zeros(4) for _ in range(m)]
    # this will hold n_k,0 n_k,1 S_k,0 S_k,1
    noisy_n = 0.0

    for i in range(m):
        blocks[i][1] = sum(blockWs[i][blockWs[i] == 1]) + get_noise(eps2, 2, delta2, distr=distr)
        blocks[i][0] = sum(1-blockWs[i][blockWs[i] == 0]) + get_noise(eps2, 2, delta2, distr=distr)
        if blocks[i][0] < T or blocks[i][1] < T:
            blocks[i][0] = 0.0
            blocks[i][1] = 0.0
        noisy_n += blocks[i][0] + blocks[i][1]

        blocks[i][3] = sum(blockYs[i][blockWs[i] == 1]) + get_noise(eps3,Y_bound, delta3, distr=distr)
        blocks[i][2] = sum(blockYs[i][blockWs[i] == 0]) + get_noise(eps3,Y_bound, delta3, distr=distr)

    if noisy_n == 0:
        # this protects from returning NaN in the case that there is a poor choice in buckets or whatever.
        return 0.0

    tau = np.zeros(m)

    for i in range(m):
        if blocks[i][0] > 0.0 and blocks[i][1] > 0.0:
            tau[i] = (blocks[i][1] + blocks[i][0]) * (blocks[i][3]/blocks[i][1] - blocks[i][2]/blocks[i][0])

    ate = np.sum(tau) / noisy_n

    return ate

def dp_ate_by_aggregation(
    Xs: NDArray,
    Ws: NDArray,
    Ys: NDArray,
    Y_bound: float | int,
    eps: float,
    delta: float = 0.0,
    K = lambda n: int(sqrt(n)),
    distr: str = 'laplacian',
    priv_step: str = 'end',
    log_model_args: dict = {},
    *args) -> float:
    """
    A differentilly private average treatment effect estimation algorithm that mimics the point-estimation part of Guha and Reiter's algorithm.
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> Y_bound          : Bound on outcomes such that -Y_bound <= Y_i <= Y_bound for all i
    -> eps              : privacy budget
    -> delta            : privacy parameter
    -> K                : determines number of subsamples, either a function or integer
    -> distr            : Either 'laplacian' or 'gaussian' (determines which privacy mechanism to use)
    -> priv_step        : determines when noise is added. 
                            'end' adds noise to the aggregated sum
                            'mid' adds noise to each subsample tau estimate
    -> C                : regularization parameter for logistic regression
    -> log_model_args   : other parameters for propensity score model

    OUT:
    An (eps,delta)-DP estimation of the average treatment effect using subsample and aggregate
    As of now, only normalized inverse probability weighting is set up, but in the future more
    estimators may be set up
    """

    n = len(Ws)

    Y_bound = 2 * Y_bound


    if callable(K):
        K = int(K(n))
    
    indices = np.random.permutation(len(Ws))

    Xs = Xs[indices]
    Ws = Ws[indices]
    Ys = Ys[indices]

    subsample_Xs = np.array_split(Xs, K)
    subsample_Ws = np.array_split(Ws, K)
    subsample_Ys = np.array_split(Ys, K)


    tau_hats = np.zeros(K)
    for i in range(K):

        prop_model = LogisticRegression(**log_model_args)
        prop_model.fit(subsample_Xs[i], subsample_Ws[i])
        e0, e1 = prop_model.predict_proba(subsample_Xs[i]).T

        sub_ate = calc_ate(subsample_Ws[i],subsample_Ys[i],e0,e1,None,None,'NIPW')
        
        if priv_step == 'end':
            tau_hats[i] = sub_ate
        elif priv_step == 'mid':
            tau_hats[i] = sub_ate + get_noise(eps,Y_bound,delta,distr=distr)
        else:
            raise ValueError(f'priv_step must be mid or end, but got {priv_step}.')
    
    ate = sum(tau_hats) / K
    if priv_step == 'end':
        ate += get_noise(eps, Y_bound / K, delta, distr=distr)
    
    return ate

def dp_nuisance_aggregation(
    Xs: NDArray,
    Ws: NDArray,
    Ys: NDArray,
    Y_bound: float | int,
    eps: float,
    delta: float = 0.0,
    prop_clip: float = 0.1,
    K = lambda n: int(sqrt(n)),
    estimator = 'AIPW',
    distr: str = 'laplacian',
    log_model_args: dict = {},
    lin_model_args: dict = {},
    *args) -> float:
    """
    A differentilly private average treatment effect estimation algorithm based on Lebeda et al. 2025's algorithm.
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> Y_bound          : Bound on outcomes such that -Y_bound <= Y_i <= Y_bound for all i
    -> eps              : privacy budget
    -> delta            : privacy parameter
    -> prop_clip        : value to clip propensity scores by
    -> K                : determines number of subsamples, either a function or integer
    -> estimator        : Which estimator to use: [AIPW, IPW, Reg] are the options
    -> distr            : Either 'laplacian' or 'gaussian' (determines which privacy mechanism to use)
    -> log_model_args   : optional parameters for propensity score model
    -> lin_model_args   : optional parameters for regression models

    OUT:
    An (eps,delta)-DP estimation of the average treatment effect using subsample and aggregate on nuisance estimators
    """
    n = len(Ws)

    Y_bound = 2 * Y_bound


    if callable(K):
        K = int(K(n))


    # split the data!
    indices = np.random.permutation(len(Ws))

    Xs = Xs[indices]
    Ws = Ws[indices]
    Ys = Ys[indices]

    subsample_Xs = np.array_split(Xs, K)
    subsample_Ws = np.array_split(Ws, K)
    subsample_Ys = np.array_split(Ys, K)

    # fit models:
    prop_models = [LogisticRegression(**log_model_args) for _ in range(K)]
    treated_reg = [LinearRegression(**lin_model_args) for _ in range(K)]
    control_reg = [LinearRegression(**lin_model_args) for _ in range(K)]

    for i in range(K):
        if estimator in ['IPW', 'NIPW', 'AIPW']:
            prop_models[i].fit(subsample_Xs[i], subsample_Ws[i])
        if estimator in ['AIPW', 'Reg']:
            treated_reg[i].fit(subsample_Xs[i][subsample_Ws[i]==1], subsample_Ys[i][subsample_Ws[i]==1])
            control_reg[i].fit(subsample_Xs[i][subsample_Ws[i]==0], subsample_Ys[i][subsample_Ws[i]==0])

    # get all the nuisance stuff:
    props0 = [np.zeros(len(subsample_Ws[i])) for i in range(K)]
    props1 = [np.zeros(len(subsample_Ws[i])) for i in range(K)]
    gform1 = [np.zeros(len(subsample_Ws[i])) for i in range(K)]
    gform0 = [np.zeros(len(subsample_Ws[i])) for i in range(K)]

    # get regression and propensity scores:
    for i in range(K):
        for j in range(K):
            if i != j:
                if estimator in ['IPW', 'AIPW']:
                    e0, e1 = np.clip(prop_models[j].predict_proba(subsample_Xs[i]).T, prop_clip, 1-prop_clip)
                    props0[i] += e0
                    props1[i] += e1
                if estimator in ['AIPW', 'Reg']:
                    g0 = control_reg[j].predict(subsample_Xs[i])
                    g1 = treated_reg[j].predict(subsample_Xs[i])
                    gform1[i] += g1
                    gform0[i] += g0
        props0[i] /= (K-1)
        props1[i] /= (K-1)


        gform0[i] /= (K-1)
        gform1[i] /= (K-1)

    g0 = np.concatenate(gform0)
    g1 = np.concatenate(gform1)
    e0 = np.concatenate(props0)
    e1 = np.concatenate(props1)

    ate = calc_ate(Ws,Ys,e0,e1,g0,g1,estimator)

    nk_sense = 1/n + 1/ (K-1)

    if estimator == 'IPW':
        return ate + get_noise(eps, Y_bound/prop_clip *nk_sense,delta,distr=distr)
    if estimator == 'AIPW':
        return ate + get_noise(eps, 2*Y_bound*(1+1/prop_clip) * nk_sense, delta, distr=distr)
    if estimator == 'Reg':
        return ate + get_noise(eps, 2*Y_bound * nk_sense,delta, distr=distr)
    else:
        raise ValueError(f'ESTIMATOR {estimator} NOT A VALID CHOICE FOR THIS METHOD.')



def dp_nipw_sequential(
    Xs: NDArray, 
    Ws: NDArray, 
    Ys: NDArray, 
    Y_bound: float | int, 
    eps: float, 
    prop_clip: float = 0.1, 
    alpha: float = 0.2, 
    beta: float = 0.5,
    delta: float = 0.0, 
    distr: str = 'laplacian',
    C: float = 1.0,
    **kwargs) -> float:
    """
    A generalization of Yuki and Ohnishi 2025's algorithm.
    IN:
    -> Xs               : NDArray of shape (n,features) that holds the covariates
    -> Ws               : NDArray of shape (n,) that holds the treatment assignments
    -> Ys               : NDArray of shape (n,) that holds the outcome values.
    -> Y_bound          : Bound on outcomes such that -Y_bound <= Y_i <= Y_bound for all i
    -> eps              : privacy budget
    -> prop_clip        : value to clip propensity scores by (omega in paper)
    -> alpha            : how much privacy budget to spend on the propensity score model
    -> delta            : privacy parameter
    -> distr            : Either 'laplacian' or 'gaussian' (determines which privacy mechanism to use)
    -> C                : regularization parameter for logistic regression
    -> **kwargs         : any other parameters for logistic regression model

    OUT:
    An (eps,delta)-DP estimation of the average treatment effect using normalized inverse probability 
    weighting with sequential composition.
    """
    n = len(Ws)

    Y_bound = 2 * Y_bound


    # split privacy budget
    eps1, eps2 = alpha * eps, (1-alpha) * eps
    delta1, delta2 = alpha * delta, (1-alpha) * delta

    # propensity scores
    prop_model = PrivPropScoreModel(eps1,delta1,prop_clip,distr,C,**kwargs)
    prop_model.fit(Xs, Ws)
    e0, e1 = prop_model.get_prop_score(Xs)


    nom1 = sum(Ys[Ws==1] / e1[Ws==1]) + get_noise(eps2 * beta, Y_bound/prop_clip, delta2 * beta, distr=distr)
    nom2 = sum(Ys[Ws==0] / e0[Ws==0])+ get_noise(eps2 * beta, Y_bound/prop_clip, delta2 * beta, distr=distr)
    dem1 = sum(1/ e1[Ws==1])+ get_noise(eps2 * (1-beta), 2/prop_clip, delta2 * (1-beta), distr=distr)
    dem2 = sum(1/ e0[Ws==0])+ get_noise(eps2 * (1-beta), 2/prop_clip, delta2 * (1-beta), distr=distr)

    ate = nom1 / dem1 - nom2 / dem2

    return ate




def dp_psm(
    Xs,
    Ws,
    Ys,
    eps,
    n_neighbors,
    h,
    e1_r,
    e2_r,
    Y_bound
):
    # based on Yuan et al.
    # mostly copied and pasted from https://github.com/sec-priv/PrivATE/blob/main/main_sample.py

    # translate variable names to make sure their code works as is
    B = 2 * Y_bound
    epsilon = eps


    # set up privacy budget
    model_r = 0.5
    e3_r = 1 - e1_r - e2_r

    e11_r = e1_r * model_r
    e12_r = e1_r - e11_r

    data_len = len(Ys)

    

    data = pd.DataFrame(np.column_stack((Xs, Ws, Ys)), columns = [f"x{cov}" for cov in range(Xs.shape[1])] + ["treatment", "y_factual"])


    eps11 = epsilon * e11_r
    eps12 = epsilon * e12_r
    eps2 = epsilon * e2_r
    eps3 = epsilon * e3_r

    cov_ind = 0 # hard coded based on how i set up df
    cov_len = Xs.shape[1]
    covariates = data[[f'x{i}' for i in range(cov_ind, cov_ind+cov_len)]].values

    data_len = len(data)

    reg_C = 1.0

    model = LogisticRegression(C=reg_C, solver='lbfgs') # deleted the penalty since that's deprecated...
    model.fit(covariates, data['treatment'])
    w_star = model.coef_.flatten()  
    sensitivity_w = 2 * len(w_star) / (data_len * reg_C)

    data['propensity_score'] = model.predict_proba(covariates)[:, 1]
    propensity_score = np.array(data['propensity_score']).reshape(data_len,1)

    distance_matrix_true = cal_dis_mat(covariates)

    treat_ind_true = data[data['treatment']==1].index
    control_ind_true = data[data['treatment']==0].index

    len_treat = len(treat_ind_true)
    len_control = len(control_ind_true)

    df_matched, control_match_count, treated_match_count = psm_match(data,n_neighbors)

    max_control_matches = np.max(control_match_count)
    max_treated_matches = np.max(treated_match_count)

    
    # eps11: add noise to the true weight
    noise_w = np.random.laplace(0, sensitivity_w / eps11, size=w_star.shape)
    w_dp = w_star + noise_w 


    # eps12: add noise to the e(X)
    logits = np.dot(covariates, w_dp) 
    propensity_scores = 1 / (1 + np.exp(-logits))  # sigmoid 
    
    noise_p = np.random.laplace(0, 1 / eps12, size=propensity_scores.shape)
    propensity_scores_dp = np.clip(propensity_scores + noise_p, 0, 1)
    
    data['propensity_score_dp'] = propensity_scores_dp
    
    # eps2: add noise to the treated/control
    data['treatment_dp'] = data['treatment'].apply(lambda t: random_response(t, eps2))


    len_treat = len(data[data['treatment_dp'] == 1])
    len_control = len(data[data['treatment_dp'] == 0])


    treat_ind = data[data['treatment_dp']==1].index
    control_ind = data[data['treatment_dp']==0].index

    
    sel_cov_noisy = data['propensity_score_dp'].values.reshape(-1,1)

    sel_dis_mat = cal_dis_mat(sel_cov_noisy)

    M_noise = cal_M1(sel_dis_mat,treat_ind,control_ind,n_neighbors)
    k1, k2 = cal_k_sample(eps3,len_treat,len_control,M_noise,h)
    
    return cal_ate(data,sel_dis_mat,eps3,B,n_neighbors,k1,k2)
