import numpy as np
import os
import json
import pandas as pd

from math import sqrt

from DPATE import *
from figures import *


import matplotlib.pyplot as plt
import matplotlib.ticker


def calc_bins(n,eps=0):
    if n <= 5000:
        return 5
    elif n <= 25000:
        return 10
    else:
        return 20


basic_params = {
    'LGPM19': {'alpha': 0.5, 'delta': pow(10,-6), 'distr': 'gaussian', 'prop_clip' : 0.1},
    'SplitIPW': {'alpha': 0.5, 'delta': 0.0, 'distr': 'laplacian', 'prop_clip' : 0.1},
    'SeqIPW': {'alpha': 0.2, 'delta': 0.0, 'distr': 'laplacian', 'prop_clip' : 0.1},
    'LEBJ25': {'K' : 200, 'delta' : pow(10,-6), 'distr': 'gaussian', 'prop_clip' : 0.1},
    'DPNuisAgg': {'K': lambda x : np.sqrt(x), 'distr' : 'laplacian', 'prop_clip': 0.1, 'estimator': 'IPW'},
    'NIPW': {'crossfit': True},
    'AggNIPW': {'K': lambda x: np.sqrt(x), 'distr': 'laplacian', 'delta': 0.0},
    'DPBlocking': {'m' : lambda n,eps : min(max(5,int(eps*20)), max(3,np.floor((n/1000+((eps-0.25)/0.25))/2))), 'a1': 0.1, 'a2': 0.35, 'a3': 0.55, 'distr': 'laplacian', 'delta': 0.0, 'T': 1.5, 'normal_bins': False},
    'SeqNIPW': {'alpha': 0.5, 'delta': 0.0, 'distr': 'laplacian', 'prop_clip' : 0.1},
    'IPW': {'estimator': 'IPW'},
    'BPS': {'m' :calc_bins}
}


algs_dict = {
    'LGPM19' : dp_ipw_split,
    'SplitIPW' : dp_ipw_split,
    'SeqIPW' : dp_ipw_sequential,
    'LEBJ25' : dp_nuisance_aggregation,
    'DPNuisAgg': dp_nuisance_aggregation,
    'NonPriv': non_private_ate,
    'AggNIPW': dp_ate_by_aggregation,
    'DPBlocking': dp_prop_blocking,
    'SeqNIPW': dp_nipw_sequential,
    'IPW': non_private_ate,
    'BPS': np_prop_blocking
}



class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def covariance_data_test(algs, nums, epsilon, title, tau= 2.0, trials = 500, overlap= 'high', seed = 42):

    
    summary = {str(n): {str(eps): {a: {'bias': 0.0, 'rmse': 0.0} for a in algs} for eps in epsilon} for n in nums}


    Cy = (tau+1)/2
    RNG = np.random.default_rng(seed)
    for n in nums:
        for eps in epsilon:
            
            for t in range(trials):

                dataset = covariance_data(n,tau,overlap,RNG=RNG)

                for a in algs:

                    # restructure the methods to do the splitting theirselves.
                    if a in ['NonPriv', 'IPW', 'BPS']:
                        # We don't need to use the unscaled Xs lol
                        # probably would be easier to have the input be the datawrapper and deal with this in the non private bit idk
                        ate = algs_dict[a](Xs = dataset.unscaled_Xs,Ws= dataset.Ws,Ys = dataset.Ys, **basic_params[a])
                    else:
                        ate = algs_dict[a](Xs = dataset.Xs, Ws = dataset.Ws, Ys = dataset.Ys, eps = eps, Y_bound=Cy, **basic_params[a])


                    # difference and squared error for later:
                    summary[str(n)][str(eps)][a]['bias'] += ate - tau
                    summary[str(n)][str(eps)][a]['rmse'] += (ate - tau) ** 2
                
                
                if t % 100 == 0:
                    print(f'Trial {t} of {trials}: n = {n}, eps = {eps}')
            for a in algs:
                summary[str(n)][str(eps)][a]['bias'] /= trials

                summary[str(n)][str(eps)][a]['rmse'] /= trials
                summary[str(n)][str(eps)][a]['rmse'] = sqrt(summary[str(n)][str(eps)][a]['rmse'])

         
            
            with open(os.path.join('res', f'{title}.json'), 'w') as f:
                json.dump(summary, f, indent=2, cls=NumpyEncoder)
    return summary

def normal_data_test(algs, nums, epsilon, title, trials = 500, seed= None):

    
    summary = {str(n): {str(eps): {a: {'bias': 0.0, 'rmse': 0.0} for a in algs} for eps in epsilon} for n in nums}
    RNG = np.random.default_rng(seed)

    tau = 1.0
    Cy = 2.0
    for n in nums:
        for eps in epsilon:
            
            for t in range(trials):

                dataset = normal_data(n, tau=tau, rng=RNG)

                for a in algs:

                    # restructure the methods to do the splitting theirselves.
                    if a == 'NonPriv':
                        # We don't need to use the unscaled Xs lol
                        # probably would be easier to have the input be the datawrapper and deal with this in the non private bit idk
                        ate = non_private_ate(Xs = dataset.unscaled_Xs,Ws= dataset.Ws,Ys = dataset.Ys, crossfit=True)
                    else:
                        ate = algs_dict[a](Xs = dataset.Xs, Ws = dataset.Ws, Ys = dataset.Ys, eps = eps, Y_bound=Cy, **basic_params[a])


                    # difference and squared error for later:
                    summary[str(n)][str(eps)][a]['bias'] += ate - tau
                    summary[str(n)][str(eps)][a]['rmse'] += (ate - tau) ** 2
                
              

                if t % 100 == 0:
                    print(f'Trial {t} of {trials}: n = {n}, eps = {eps}')
            for a in algs:
                summary[str(n)][str(eps)][a]['bias'] /= trials

                summary[str(n)][str(eps)][a]['rmse'] /= trials
                summary[str(n)][str(eps)][a]['rmse'] = sqrt(summary[str(n)][str(eps)][a]['rmse'])


            
            with open(os.path.join('res', f'{title}.json'), 'w') as f:
                json.dump(summary, f, indent=2, cls=NumpyEncoder)


def split_data_test(algs, nums, epsilon, title, seed=42):

    # in this case,
    summary = {str(n): {str(eps): {a: {'bias': 0.0, 'rmse': 0.0} for a in algs} for eps in epsilon} for n in nums}

    trials = 500
    tau = 2.0
    Cy = (tau+1)/2
    RNG = np.random.default_rng(seed)
    for n in nums:
        for eps in epsilon:
            
            for t in range(trials):

                dataset = split_data(n, RNG=RNG)

                for a in algs:

                    # restructure the methods to do the splitting theirselves.
                    if a in ['NonPriv', 'IPW', 'BPS']:
                        # We don't need to use the unscaled Xs lol
                        # probably would be easier to have the input be the datawrapper and deal with this in the non private bit idk
                        ate = algs_dict[a](Xs = dataset.unscaled_Xs,Ws= dataset.Ws,Ys = dataset.Ys, **basic_params[a])
                    else:
                        ate = algs_dict[a](Xs = dataset.Xs, Ws = dataset.Ws, Ys = dataset.Ys, eps = eps, Y_bound=Cy, **basic_params[a])


                    # difference and squared error for later:
                    summary[str(n)][str(eps)][a]['bias'] += ate - tau
                    summary[str(n)][str(eps)][a]['rmse'] += (ate - tau) ** 2
                
                
                if t % 100 == 0:
                    print(f'Trial {t} of {trials}: n = {n}, eps = {eps}')
            for a in algs:
                summary[str(n)][str(eps)][a]['bias'] /= trials

                summary[str(n)][str(eps)][a]['rmse'] /= trials
                summary[str(n)][str(eps)][a]['rmse'] = sqrt(summary[str(n)][str(eps)][a]['rmse'])

            
            with open(os.path.join('res', f'{title}.json'), 'w') as f:
                json.dump(summary, f, indent=2, cls=NumpyEncoder)
    return summary


def binary_outcome_test():
    """
    This is just to compare to the values provided in prior work.
    """
    n = 10000
    eps = 1.0
    algs = ['DPBlocking', 'SeqIPW']
    gammas = [0.0,1.0,2.0]
    etas = [2.0,4.0]
    summary = { str(gamma): {str(eta): {a: {'bias':0.0, 'rmse': 0.0} for a in algs } for eta in etas} for gamma in gammas}

    trials = 500

    # to account for the fact that the data is not centered at 0, we translate the outcomes to be -0.5 and 0.5 instead of 0 and 1
    Cy = 0.5

    for gamma in gammas:
        for eta in etas:
            for t in range(trials):

                dataset, tau = binary_outcome_data(n,gamma,eta)
                
                for a in algs:

                    ate = algs_dict[a](Xs = dataset.Xs, Ws = dataset.Ws, Ys = dataset.Ys, eps = eps, Y_bound=Cy, **basic_params[a])

                    # difference and squared error for later:
                    summary[str(gamma)][str(eta)][a]['bias'] += ate - tau
                    summary[str(gamma)][str(eta)][a]['rmse'] += (ate - tau) ** 2
                if t % 100 == 0:
                    print(f'Trial {t} of {trials}: n = {n}, eps = {eps}')
            for a in algs:
                summary[str(gamma)][str(eta)][a]['bias'] /= trials

                summary[str(gamma)][str(eta)][a]['rmse'] /= trials
                summary[str(gamma)][str(eta)][a]['rmse'] = sqrt(summary[str(gamma)][str(eta)][a]['rmse'])

            with open(os.path.join('res', f'binary_compare_2.json'), 'w') as f:
                json.dump(summary, f, indent=2, cls=NumpyEncoder)


def percent_better():
    with open(os.path.join('res', f'figure_1_3_results_4.json'), 'r') as f:
        summary = json.load(f)
    with open(os.path.join('res', f'figure_1_3_results.json'), 'r') as f:
        summary2 = json.load(f)
    
    out = {}
    for n in summary:
        out[n] = {}
        for eps in summary[n]:
            out[n][eps] = summary[n][eps]['DPBlocking']['rmse'] / summary2[n][eps]['LGPM19']['rmse']
    
    with open(os.path.join('res','percent_better.json'), 'w') as f:
        json.dump(out,f,indent=2) 


def quick_math():
    with open(os.path.join('res', f'figure_1_3_results_4.json'), 'r') as f:
        summary = json.load(f)
    with open(os.path.join('res', f'figure_1_3_results.json'), 'r') as f:
        summary2 = json.load(f)

    for n in summary:
        for eps in summary[n]:
            summary2[n][eps]['DPBlocking'] = summary[n][eps]['DPBlocking']

    with open(os.path.join('res','well_specified_out.json'), 'w') as f:
        json.dump(summary2,f,indent=2) 

def real_data():
    Cy = 5.0
    def clean_data(df1):
        df1['re74'] = df1['re74'] / 10000
        df1['re75'] = df1['re75'] / 10000
        df1['re78'] = df1['re78'] / 10000

        Ws = df1['treat'].to_numpy()
        Xs = df1[['age','education','black','hispanic','married','nodegree', 're74', 're75']].to_numpy()


        bounds = np.array([55,18,1,1,1,1,10,10])

        priv_Xs = np.clip(Xs,0,bounds)
        priv_Xs = priv_Xs / np.linalg.norm(bounds)


        non_priv_scaled_Xs = Xs / max(np.linalg.norm(Xs,axis=1,keepdims=True))

        # outcome time!
        Ys = ((df1['re78'] - df1['re74'])).to_numpy()
        Ys = np.clip(Ys, -2.5,7.5)

        Ys = Ys - 2.5
        return DataWrapper(len(Ws), priv_Xs, Ws, Ys, non_priv_scaled_Xs, None)


    nsw_df = pd.read_stata(os.path.join('data', 'nsw_dw.dta'))
    cps_df = pd.read_stata(os.path.join('data','cps_controls.dta'))
    cps2_df = pd.read_stata(os.path.join('data', 'cps_controls2.dta'))
    cps3_df = pd.read_stata(os.path.join('data', 'cps_controls3.dta'))
    psid_df = pd.read_stata(os.path.join('data','psid_controls.dta'))
    psid2_df = pd.read_stata(os.path.join('data', 'psid_controls2.dta'))
    psid3_df = pd.read_stata(os.path.join('data', 'psid_controls3.dta'))

    nsw_treated = nsw_df[nsw_df['treat'] == 1]

    cps = clean_data(pd.concat([nsw_treated,cps_df], ignore_index = True))
    cps2 = clean_data(pd.concat([nsw_treated,cps2_df], ignore_index = True))
    cps3 = clean_data(pd.concat([nsw_treated,cps3_df], ignore_index = True))
    psid = clean_data(pd.concat([nsw_treated,psid_df], ignore_index = True))
    psid2 = clean_data(pd.concat([nsw_treated,psid2_df], ignore_index = True))
    psid3 = clean_data(pd.concat([nsw_treated,psid3_df], ignore_index = True))

    # get some non-private estimates:
    # for this I am going to save all of the results and just have the like 95% bars or whatever
    trials = 500
    epsilon = [0.25,1.0,3.0]


    out = {str(eps): {'cps' : {'SeqIPW':np.zeros(500), 'DPBlocking': np.zeros(500), 'LGPM19': np.zeros(500), 'NIPW': np.zeros(500)}, 
           'cps2': {'SeqIPW':np.zeros(500), 'DPBlocking': np.zeros(500), 'LGPM19': np.zeros(500), 'NIPW': np.zeros(500)},
           'cps3': {'SeqIPW':np.zeros(500), 'DPBlocking': np.zeros(500), 'LGPM19': np.zeros(500), 'NIPW': np.zeros(500)},
           'psid': {'SeqIPW':np.zeros(500), 'DPBlocking': np.zeros(500), 'LGPM19': np.zeros(500), 'NIPW': np.zeros(500)},
           'psid2': {'SeqIPW':np.zeros(500), 'DPBlocking': np.zeros(500), 'LGPM19': np.zeros(500), 'NIPW': np.zeros(500)},
           'psid3':{'SeqIPW':np.zeros(500), 'DPBlocking': np.zeros(500), 'LGPM19': np.zeros(500), 'NIPW': np.zeros(500)}} for eps in epsilon}
        
    for t in range(trials):
        for eps in epsilon:
            out[str(eps)]['cps']['SeqIPW'][t] = dp_ipw_sequential(cps.Xs,cps.Ws,cps.Ys,Cy,eps)
            out[str(eps)]['cps']['DPBlocking'][t] = dp_prop_blocking(cps.Xs,cps.Ws,cps.Ys,Cy,eps)
            out[str(eps)]['cps']['NIPW'][t] = non_private_ate(cps.Xs,cps.Ws,cps.Ys)
            out[str(eps)]['cps']['LGPM19'][t] = dp_ipw_split(cps.Xs,cps.Ws,cps.Ys,Cy,eps, alpha=0.5,delta=pow(10,-6),distr='gaussian')

            out[str(eps)]['cps2']['SeqIPW'][t] = dp_ipw_sequential(cps2.Xs,cps2.Ws,cps2.Ys,Cy,eps)
            out[str(eps)]['cps2']['DPBlocking'][t] = dp_prop_blocking(cps2.Xs,cps2.Ws,cps2.Ys,Cy,eps)
            out[str(eps)]['cps2']['NIPW'][t] = non_private_ate(cps2.Xs,cps2.Ws,cps2.Ys)
            out[str(eps)]['cps2']['LGPM19'][t] = dp_ipw_split(cps2.Xs,cps2.Ws,cps2.Ys,Cy,eps, alpha=0.5,delta=pow(10,-6),distr='gaussian')
            
            out[str(eps)]['cps3']['SeqIPW'][t] = dp_ipw_sequential(cps3.Xs,cps3.Ws,cps3.Ys,Cy,eps)
            out[str(eps)]['cps3']['DPBlocking'][t] = dp_prop_blocking(cps3.Xs,cps3.Ws,cps3.Ys,Cy,eps)
            out[str(eps)]['cps3']['NIPW'][t] = non_private_ate(cps3.Xs,cps3.Ws,cps3.Ys)
            out[str(eps)]['cps3']['LGPM19'][t] = dp_ipw_split(cps3.Xs,cps3.Ws,cps3.Ys,Cy,eps, alpha=0.5,delta=pow(10,-6),distr='gaussian')


            out[str(eps)]['psid']['SeqIPW'][t] = dp_ipw_sequential(psid.Xs,psid.Ws,psid.Ys,Cy,eps)
            out[str(eps)]['psid']['DPBlocking'][t] = dp_prop_blocking(psid.Xs,psid.Ws,psid.Ys,Cy,eps)
            out[str(eps)]['psid']['NIPW'][t] = non_private_ate(psid.Xs,psid.Ws,psid.Ys)
            out[str(eps)]['psid']['LGPM19'][t] = dp_ipw_split(psid.Xs,psid.Ws,psid.Ys,Cy,eps, alpha=0.5,delta=pow(10,-6),distr='gaussian')
        
            out[str(eps)]['psid2']['SeqIPW'][t] = dp_ipw_sequential(psid2.Xs,psid2.Ws,psid2.Ys,Cy,eps)
            out[str(eps)]['psid2']['DPBlocking'][t] = dp_prop_blocking(psid2.Xs,psid2.Ws,psid2.Ys,Cy,eps)
            out[str(eps)]['psid2']['NIPW'][t] = non_private_ate(psid2.Xs,psid2.Ws,psid2.Ys)
            out[str(eps)]['psid2']['LGPM19'][t] = dp_ipw_split(psid2.Xs,psid2.Ws,psid2.Ys,Cy,eps, alpha=0.5,delta=pow(10,-6),distr='gaussian')

            out[str(eps)]['psid3']['SeqIPW'][t] = dp_ipw_sequential(psid3.Xs,psid3.Ws,psid3.Ys,Cy,eps)
            out[str(eps)]['psid3']['DPBlocking'][t] = dp_prop_blocking(psid3.Xs,psid3.Ws,psid3.Ys,Cy,eps)
            out[str(eps)]['psid3']['NIPW'][t] = non_private_ate(psid3.Xs,psid3.Ws,psid3.Ys)
            out[str(eps)]['psid3']['LGPM19'][t] = dp_ipw_split(psid3.Xs,psid3.Ws,psid3.Ys,Cy,eps, alpha=0.5,delta=pow(10,-6),distr='gaussian')

        if t % 100 == 0:
            print(f'done with trial {t}')

    with open(os.path.join('res', f'real_data.json'), 'w') as f:
        json.dump(out, f, indent=2, cls=NumpyEncoder)


def read_real():
    with open(os.path.join('res', f'real_data.json'), 'r') as f:
        out = json.load(f)
    epsilon = [0.25,1.0,3.0]

    out2 = {str(eps): {'cps' : {'SeqIPW':np.zeros(3), 'DPBlocking': np.zeros(3),  'LGPM19': np.zeros(3),  'NIPW': np.zeros(2)}, 
           'cps2': {'SeqIPW':np.zeros(3), 'DPBlocking': np.zeros(3),  'LGPM19': np.zeros(3), 'NIPW': np.zeros(2)},
           'cps3': {'SeqIPW':np.zeros(3), 'DPBlocking': np.zeros(3),  'LGPM19': np.zeros(3), 'NIPW': np.zeros(2)},
           'psid': {'SeqIPW':np.zeros(3), 'DPBlocking': np.zeros(3),  'LGPM19': np.zeros(3), 'NIPW': np.zeros(2)},
           'psid2': {'SeqIPW':np.zeros(3), 'DPBlocking': np.zeros(3),  'LGPM19': np.zeros(3), 'NIPW': np.zeros(2)},
           'psid3':{'SeqIPW':np.zeros(3), 'DPBlocking': np.zeros(3),  'LGPM19': np.zeros(3), 'NIPW': np.zeros(2)}} for eps in epsilon}
    for eps in epsilon:
        for samp in ['cps', 'cps2', 'cps3', 'psid', 'psid2', 'psid3']:
            for alg in ['SeqIPW', 'DPBlocking', 'LGPM19', 'NIPW']:
                out2[str(eps)][samp][alg][0] = np.mean(out[str(eps)][samp][alg])
                out2[str(eps)][samp][alg][1] = np.std(out[str(eps)][samp][alg])
                
        
    with open(os.path.join('res', f'real_data_summary.json'), 'w') as f:
        json.dump(out2, f, indent=2, cls=NumpyEncoder)


def read_real2():
    with open(os.path.join('res', f'real_data.json'), 'r') as f:
        out = json.load(f)
    with open(os.path.join('res', f'real_data_summary.json'), 'r') as f:
        out2 = json.load(f)
    epsilon = [0.25,1.0,3.0]

    for eps in epsilon:
        for samp in ['cps', 'cps2', 'cps3', 'psid', 'psid2', 'psid3']:
            for alg in ['SeqIPW', 'DPBlocking', 'LGPM19']:
                error = 0.0
                for i in range(500):
                    temp = (out[str(eps)][samp][alg][i] - out2[str(eps)][samp]['NIPW'][0]) ** 2
                    error += temp
                error = sqrt(error / 500)
                out2[str(eps)][samp][alg][2] = error
    with open(os.path.join('res', f'real_data_summary_2.json'), 'w') as f:
        json.dump(out2, f, indent=2, cls=NumpyEncoder)


if __name__ == '__main__':
    quick_math()