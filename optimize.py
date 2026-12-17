import numpy as np
import os
import json

from math import sqrt

from DPATE import *
from figures import param_plots_with_const_eps

basic_params = {
    'LPGM19': {'alpha': 0.5, 'delta': pow(10,-6), 'distr': 'gaussian', 'prop_clip' : 0.1},
    'Split': {'alpha': 0.3, 'delta': 0.0, 'distr': 'laplacian', 'prop_clip' : 0.1},
    'SeqComp': {'alpha': 0.2, 'delta': 0.0, 'distr': 'laplacian', 'prop_clip' : 0.1},
    'LEBJ25': {'K' : 200, 'delta' : pow(10,-6), 'distr': 'gaussian', 'prop_clip' : 0.1},
    'NonPriv': {'crossfit': True},
    'AggNPP': {'K': lambda x: np.sqrt(x), 'distr': 'laplacian', 'delta': 0.0},
    'HistBlocking': {'m' : lambda n,eps : max(3,np.floor((n+((eps-0.25)/0.25))/1000)), 'a1': 0.1, 'a2': 0.35, 'a3': 0.55, 'distr': 'laplacian', 'delta': 0.0, 'T': 1.5}
}



algs_dict = {
    'LPGM19' : dp_ipw_split,
    'Split' : dp_ipw_split,
    'SeqComp' : dp_ipw_sequential,
    'LEBJ25' : dp_nuisance_aggregation,
    'NonPriv': non_private_ate,
    'AggNPP': dp_ate_by_aggregation,
    'HistBlocking': dp_prop_blocking
}


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)
    


def optimize_seqipw():
    nums = [1000,1500,2000,2500,3000,4000,5000]
    epsilon = [0.25,0.5,1.0]
    alpha = [0.2,0.3,0.4,0.5,0.6,0.7,0.8]


    summary = {str(n): {str(eps): {str(a): {'bias': 0.0, 'rmse': 0.0} for a in alpha} for eps in epsilon} for n in nums}
    summary2 = {str(n): {str(eps): {str(a): {'bias': 0.0, 'rmse': 0.0} for a in alpha} for eps in epsilon} for n in nums}


    tau = 2.0
    trials = 500

    tau2 = 1.0
    C2 = 2.0

    for n in nums:
        for eps in epsilon:
            
            for t in range(trials):
                
                dataset = covariance_data(n,tau=2.0)
                dataset2 = normal_data(n, tau2, C2)

                for a in alpha:
                    ate = dp_ipw_sequential(dataset.Xs, dataset.Ws, dataset.Ys,1.5, eps, alpha = a)
                    ate2 = dp_ipw_sequential(dataset2.Xs, dataset2.Ws, dataset2.Ys,C2, eps, alpha = a)


                    # difference and squared error for later:
                    summary[str(n)][str(eps)][str(a)]['bias'] += ate - tau
                    summary[str(n)][str(eps)][str(a)]['rmse'] += (ate - tau) ** 2
                    summary2[str(n)][str(eps)][str(a)]['bias'] += ate2 - tau2
                    summary2[str(n)][str(eps)][str(a)]['rmse'] += (ate2 - tau2) ** 2

                if t % 100 == 0:
                    print(f'Trial {t} of {trials}: n = {n}, eps = {eps}')

            for a in alpha:
                summary[str(n)][str(eps)][str(a)]['bias'] /= trials
                summary[str(n)][str(eps)][str(a)]['rmse'] /= trials
                summary[str(n)][str(eps)][str(a)]['rmse'] = sqrt(summary[str(n)][str(eps)][str(a)]['rmse'])
                summary2[str(n)][str(eps)][str(a)]['bias'] /= trials
                summary2[str(n)][str(eps)][str(a)]['rmse'] /= trials
                summary2[str(n)][str(eps)][str(a)]['rmse'] = sqrt(summary2[str(n)][str(eps)][str(a)]['rmse'])

            
            with open(os.path.join('res', 'optim_seqipw_cov.json'), 'w') as f:
                json.dump(summary, f, indent=2, cls=NumpyEncoder)
            with open(os.path.join('res', 'optim_seqipw_norm.json'), 'w') as f:
                json.dump(summary2, f, indent=2, cls=NumpyEncoder)

    
    param_plots_with_const_eps('optim_seqipw_cov.json', nums, epsilon, 'rmse', alpha, 3, 'seqipw_cov', 'alpha')
    param_plots_with_const_eps('optim_seqipw_cov.json', nums, epsilon, 'bias', alpha, 3, 'seqipw_cov', 'alpha')

    param_plots_with_const_eps('optim_seqipw_norm.json', nums, epsilon, 'rmse', alpha, 3, 'seqipw_norm', 'alpha')
    param_plots_with_const_eps('optim_seqipw_norm.json', nums, epsilon, 'bias', alpha, 3, 'seqipw_norm', 'alpha')


def optimize_prop_blocking():

    alpha1 = [0.1, 0.2]
    alpha2 = [0.3,0.35,0.4,0.45]
    Ts = [0.5,1.0,1.5,2.0]
    ms = [3,4,5,6,7,8,9,10]
    nums = [1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]
    eps = [0.25, 0.5, 1.0]

    trials = 500
    tau = 2.0
    summary = {}
    for n in nums:
        summary[n] = {}
        for eps in epsilon:
            summary[n][eps] = {}
            for a1 in alpha1:
                summary[n][eps][a1]= {}
                for a2 in alpha2:
                    summary[n][eps][a1][a2] = {}
                    a3 = 1 - (a2+ a1)
                    for m in ms:
                        summary[n][eps][a1][a2][m] = {}
                        for T in Ts:
                            summary[n][eps][a1][a2][m][T] = {'bias': 0.0, 'rmse':0.0}
                            mse = 0.0
                            bias = 0.0
                            for _ in range(trials):
                                data = covariance_data(n)
                                ate = dp_prop_blocking(data.Xs,data.Ws,data.Ys,1.5,eps,m,T,a1,a2,a3)
                                mse += (ate - tau) ** 2
                                bias += ate - tau
                             
                            summary[n][eps][a1][a2][m][T]['rmse'] = sqrt(mse / trials)
                            summary[n][eps][a1][a2][m][T]['bias'] =  bias / trials

                            with open(os.path.join('res', 'optim_dpblocking.json'), 'w') as f:
                                json.dump(summary, f, indent=2)
                            print(f'Done with: {n}, {eps}, {a1}, {a2}, {m}, {T}')

def read_prop_optim():
    nums = [1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]
    eps = [0.25, 0.5, 1.0]
    with open(os.path.join('res', 'optim_dpblocking.json'), 'r') as f:
        summary = json.load(f)

    def flatten_dict(nested_dict, parent_key='', sep='_'):
        items = []
        for key, value in nested_dict.items():
            if key == 'bias':
                continue
            # Construct the new path key
            new_key = f"{parent_key}{sep}{key}" if parent_key else key
            
            # If the value is another dictionary, recurse
            if isinstance(value, dict):
                items.extend(flatten_dict(value, new_key, sep=sep))
            else:
                items.append((new_key, value))
        return items

    flat = {str(n): {str(eps): sorted(flatten_dict(summary[str(n)][str(eps)])[:50], key=lambda x: x[1])for eps in epsilon} for n in nums}

    with open(os.path.join('res', 'optim_dpblocking_flat.json'), 'w') as f:
        json.dump(flat,f,indent=2)


def prop_optim_2():
    nums = [1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]
    epsilon = [0.25, 0.5, 1.0, 1.5, 2.0]
    trials = 500
    T = 1.5
    a1 = 0.1
    a2 = 0.35
    a3 = 0.55
    ms = [3,4,5,6,7,8,9,10,11,12,13,14,15]
    tau = 2.0

    summary = {str(n): {str(eps): {str(m) : {'rmse':0.0, 'bias':0.0} for m in ms} for eps in epsilon} for n in nums}

    for n in nums:
        for eps in epsilon:
            for m in ms:
                for t in range(trials):
                    mse = 0.0
                    bias = 0.0
                    data = covariance_data(n)
                    ate = dp_prop_blocking(data.Xs,data.Ws,data.Ys,1.5,eps,m,T,a1,a2,a3)
                    mse += ((ate - tau) ** 2)
                    bias += ate - tau
                    if t % 100 == 0:
                        print(f'Done with trial {t} of 500 for {n},{eps},{m}')
                summary[str(n)][str(eps)][str(m)]['rmse'] = sqrt(mse / trials)
                summary[str(n)][str(eps)][str(m)]['bias'] = bias / trials
                with open(os.path.join('res', 'optim_dpblocking2.json'), 'w') as f:
                    json.dump(summary, f, indent=2)



