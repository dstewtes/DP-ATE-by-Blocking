import numpy as np
import os
import json
from math import sqrt

import csv
import scipy


import matplotlib.pyplot as plt
import matplotlib.ticker

from experiments import *


colors = {
    'DPBlocking': 'r',
    'SeqIPW': 'g',
    'SplitIPW': 'b',
    'LGPM19': 'darkmagenta',
    'IPW': 'c',
    'BPS': 'brown',
    'LEBJ25': 'orange',
    'SeqNIPW': 'orange',
    'AggNIPW': 'magenta',
    'SeqIPWGauss': 'olive',
    'DPBlockingGauss': 'coral'
}

def well_specified_figures():
    # this will generate figures 1 and 2, which are RMSE and Bias in the well specified setting.
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS']
    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.25,1.0,3.0]
    res = covariance_data_test(algs,nums,epsilon,'figure_1_3_results', trials=500)


    # create figure 1
    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'well_specified_rmse.pdf'))

    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon[1:]):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['bias']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)

            axs[i].set_xscale('log')

            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')


            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'well_specified_bias.pdf'))

def unbalanced_and_low_overlap():

    # this generates figure 3
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS']
    nums = [1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]
    eps = 1.0

    lo_res = covariance_data_test(algs,nums,[eps], 'low_overlap_figure', overlap='low')
    ub_res = split_data_test(algs,nums,[eps],'unbalanced_fig')

    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')


    # left will be low overlap

    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = lo_res[str(n)][str(eps)][name]['rmse']
        
        axs[0].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
        axs[0].set_title("Low Overlap Setting")
        axs[0].axhline(0, linestyle=':', color = 'grey')
        axs[0].legend()
        axs[0].set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    # right will be unbalanced
    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = ub_res[str(n)][str(eps)][name]['rmse']
        
        axs[1].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
        axs[1].set_title("Unbalanced Setting")
        axs[1].axhline(0, linestyle=':', color = 'grey')
        axs[1].set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    fig.savefig(os.path.join('figs', 'paper_figs', 'low_overlap_unbalanced.pdf'))

def real_data_hypothesis_testing():

    with open(os.path.join('res', 'output', f'real_data.json'), 'r') as f:
        out = json.load(f)

    datas = ['psid', 'psid2', 'psid3']
    epsilon = [0.25, 1.0, 3.0]
    alg = ['SeqIPW', 'DPBlocking', 'LGPM19']
    hyp = {d: {str(eps): {a: {a2 : None for a2 in alg} for a in alg} for eps in epsilon} for d in datas}

    non_priv_taus = {'psid':0.224,'psid2':0.461,'psid3':0.387}

    for d in datas:
        for eps in epsilon:
            for a in alg:
                for i in range(500):
                    out[str(eps)][d][a][i] = abs(out[str(eps)][d][a][i] - non_priv_taus[d])
    for d in datas:
        for eps in epsilon:
            for a in alg:
                for a2 in alg:
                    if a != a2:
                        hyp[d][str(eps)][a][a2] = stats.wilcoxon(out[str(eps)][d][a], out[str(eps)][d][a2])
    
                    with open(os.path.join('res', 'hyp', f'real_data.json'), 'w') as f:
                                json.dump(hyp, f, indent=2, cls=NumpyEncoder)

    with open(os.path.join('res','hyp', 'real_data.csv'), 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['eps', 'dataset', 'DPBlocking V. SeqIPW', 'DPBlocking V. LGPM19', 'SeqIPW V. LGPM19'])
        for eps in epsilon:
            for d in datas:
                writer.writerow([eps,d,
                                '%.3g' % hyp[d][str(eps)]['DPBlocking']['SeqIPW'].pvalue,
                                '%.3g' % hyp[d][str(eps)]['DPBlocking']['LGPM19'].pvalue,
                                '%.3g' % hyp[d][str(eps)]['SeqIPW']['LGPM19'].pvalue])

def LEBJ_comparison():
    

    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'LEBJ25', 'IPW', 'BPS']
    nums = [5000,6000,7000,8000,9000,10000]
    eps = 1.0

    res = covariance_data_test(algs,nums, [eps], 'lebj_comparison')
    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    # left will be rmse
    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
        
        axs[0].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
        axs[0].set_title(r"Observed Error for $\varepsilon = 1.0$")
        axs[0].axhline(0, linestyle=':', color = 'grey')
        axs[0].legend()
        axs[0].set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    # right will be bias
    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = res[str(n)][str(eps)][name]['bias']
        
        axs[1].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
        axs[1].set_title(r"Observed Bias for $\varepsilon = 1.0$")
        axs[1].axhline(0, linestyle=':', color = 'grey')
        axs[1].set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'LEBJ_comparison.pdf'))


# supplementary material figures:

def gauss_lap():

    algs = ['DPBlocking', 'DPBlockingGauss', 'SeqIPW', 'SeqIPWGauss', 'SplitIPW', 'LGPM19']

    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.25,1.0,3.0]

    basic_params['DPBlockingGauss'] = {'m' : lambda n,eps : max(3,np.floor((n/1000+((eps-0.25)/0.25))/2)), 'a1': 0.1, 'a2': 0.35, 'a3': 0.55, 'distr': 'gaussian', 'delta': pow(10,-6), 'T': 1.5}
    basic_params['SeqIPWGauss'] = {'alpha': 0.2, 'delta': pow(10,-6), 'distr': 'gaussian', 'prop_clip' : 0.1}
    algs_dict['DPBlockingGauss'] = dp_prop_blocking
    algs_dict['SeqIPWGauss'] = dp_ipw_sequential
    

    summary = {str(n): {str(eps): {a: {'bias': 0.0, 'rmse': 0.0} for a in algs} for eps in epsilon} for n in nums}
    tau = 2.0
    seed = 42
    trials = 500

    Cy = (tau+1)/2
    RNG = np.random.default_rng(seed)
    for n in nums:
        for eps in epsilon:
            
            for t in range(trials):

                dataset = covariance_data(n,tau,RNG=RNG)

                for a in algs:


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


            with open(os.path.join('res', 'gauss_lap.json'), 'w') as f:
                json.dump(summary, f, indent=2, cls=NumpyEncoder)
    

    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                if name in ['DPBlocking', 'SeqIPW', 'LGPM19']:
                    Xs[k][j] = summary2[str(n)][str(eps)][name]['rmse']
                else:
                    Xs[k][j] = summary[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'gauss_lap.pdf'))


def generalizations():
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS', 'SeqNIPW', 'AggNIPW']


    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.25,1.0,3.0]
    
    res = covariance_data_test(algs,nums,epsilon,'all_estimators')


    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'all_estimators_rmse.pdf'))

    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['bias']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)

            axs[i].set_xscale('log')

            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')


            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'all_estimators_bias.pdf'))

def more_eps():

    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS']
    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.05,0.1,5.0]
    res = covariance_data_test(algs,nums,epsilon,'more_eps', trials=500)


    # create figure 1
    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'more_eps_rmse.pdf'))

    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon[1:]):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['bias']
            
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)

            axs[i].set_xscale('log')

            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')


            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'more_eps_bias.pdf'))

def real_data_test():
    real_data()
    read_real()
    read_real2()

if __name__ == '__main__':

    # these four functions will create all the figures present in the main paper
    well_specified_figures()
    unbalanced_and_low_overlap()
    binary_outcome_test()
    real_data_test()


    # and these will make the supplementary material:
    LEBJ_comparison()
    gauss_lap()
    more_eps()
    generalizations()
    optim_seqipw()
    