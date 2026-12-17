import numpy as np
import os
import json
from math import sqrt
from copy import deepcopy
import collections.abc

import matplotlib.pyplot as plt
import matplotlib.ticker

from experiments import *



colors = {
    'DPBlocking': '#AA3377',
    'SeqIPW': '#228833',
    'LGPM19': '#CCBB44',
    'IPW': '#EE6677',
    'BPS': '#4477AA',
    'LEBJ25': '#66CCEE',
    'SplitIPW': '#CCBB44',
    'SeqNIPW': '#EE6677',
    'AggNIPW': '#4477AA',
    'SeqIPWGauss': '#4477AA',
    'DPBlockingGauss': '#EE6677',
    'Yuan26': '#66CCEE',
}

markers = {
    'DPBlocking': '.',
    'SeqIPW': 's',
    'LGPM19': '^',
    'IPW': '+',
    'BPS': '*',
    'LEBJ25': 'D',
    'SplitIPW': 'x',
    'SeqNIPW': '+',
    'AggNIPW': '*',
    'SeqIPWGauss': '+',
    'DPBlockingGauss': '*',
    'Yuan26': 'D'
}

def well_specified_figures(run = True):
    # run determines whether or not you need to rerun the tests
    # this will generate figures 1 and 2, which are RMSE and Bias in the well specified setting.
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS']
    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.25,1.0,3.0]


    if run:
        res = covariance_data_test(algs,nums,epsilon,'figure_1_2', trials=500)
    else:
        with open(os.path.join("res","figure_1_2.json"), "r") as f:
            res = json.load(f)

    


    # create figure 1
    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
                
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,2000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()
        
    # Place single shared legend at the bottom of the figure
    fig.legend(handles, labels, loc='outside lower center', ncols=5, frameon=False)
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_1.pdf'))

    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon[1:]):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['bias']
            
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)

            axs[i].set_xscale('log')

            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')


            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()
        
    fig.legend(handles, labels, loc='outside lower center', ncols=5, frameon=False)
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_2.pdf'))

def unbalanced_and_low_overlap(run = True):

    # this generates figure 3
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS']
    nums = [1000,2000,3000,4000,5000,6000,7000,8000,9000,10000]
    eps = 1.0


    if run:
        lo_res = covariance_data_test(algs,nums,[eps], 'low_overlap', overlap='low')
        ub_res = split_data_test(algs,nums,[eps],'unbalanced')
    else:
        with open(os.path.join("res","low_overlap.json"), "r") as f:
            lo_res = json.load(f)
        with open(os.path.join("res","unbalanced.json"), "r") as f:
            ub_res = json.load(f)


    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')


    # left will be low overlap

    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = lo_res[str(n)][str(eps)][name]['rmse']
        
        axs[0].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
        axs[0].set_title("Low Overlap Setting")
        axs[0].axhline(0, linestyle=':', color = 'grey')
        axs[0].set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    # right will be unbalanced
    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = ub_res[str(n)][str(eps)][name]['rmse']
        
        axs[1].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
        axs[1].set_title("Unbalanced Setting")
        axs[1].axhline(0, linestyle=':', color = 'grey')
        axs[1].set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    handles, labels = axs[0].get_legend_handles_labels()
        
    fig.legend(handles, labels, loc='outside lower center', ncols=5, frameon=False)

    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_3.pdf'))

def LEBJ_comparison(run = True):
    

    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'LEBJ25', 'IPW', 'BPS']
    nums = [5000,6000,7000,8000,9000,10000]
    eps = 1.0

    if run:
        res = covariance_data_test(algs,nums, [eps], 'lebj_comparison')
    else:
        with open(os.path.join("res","lebj_comparison.json"), "r") as f:
            res = json.load(f)
    

    
    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    # left will be rmse
    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
        
        axs[0].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
        axs[0].set_title(r"Observed Error for $\varepsilon = 1.0$")
        axs[0].axhline(0, linestyle=':', color = 'grey')
        axs[0].legend()
        axs[0].set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    # right will be bias
    Xs = np.zeros((len(algs), len(nums)))
    for k, name in enumerate(algs):
        for j, n in enumerate(nums):
            Xs[k][j] = res[str(n)][str(eps)][name]['bias']
        
        axs[1].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
        axs[1].set_title(r"Observed Bias for $\varepsilon = 1.0$")
        axs[1].axhline(0, linestyle=':', color = 'grey')
        axs[1].set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_5.pdf'))


# supplementary material figures:

def gauss_lap(run = True):

    algs = ['DPBlocking', 'DPBlockingGauss', 'SeqIPW', 'SeqIPWGauss', 'SplitIPW', 'LGPM19']

    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.25,1.0,3.0]

    if run:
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
    
    else:
        with open(os.path.join('res', 'gauss_lap.json'), 'r') as f:
            summary = json.load(f)



    fig, axs = plt.subplots(1, 3, figsize=(12,5), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                if name in ['DPBlocking', 'SeqIPW', 'LGPM19']:
                    Xs[k][j] = summary[str(n)][str(eps)][name]['rmse']
                else:
                    Xs[k][j] = summary[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()

    # Place single shared legend at the bottom of the figure
    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_8.pdf'))


def generalizations(run = True):
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19',  'SeqNIPW', 'AggNIPW']


    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.25,1.0,3.0]
    if run:
        res = covariance_data_test(algs,nums,epsilon,'all_estimators')
    else:
        with open(os.path.join('res', 'all_estimators.json'), 'r') as f:
            res = json.load(f)

    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()

    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_10.pdf'))


def more_eps(run = True):

    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS']
    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]
    epsilon = [0.05,0.1,5.0]

    if run:
        res = covariance_data_test(algs,nums,epsilon,'more_eps', trials=500)
    else:
        with open(os.path.join('res', 'more_eps.json'), 'r') as f:
            res = json.load(f)

    # create figure 1
    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
            axs[i].set_yscale('log')
            axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_xticks([500,1000,10000,100000])
            axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()

    # Place single shared legend at the bottom of the figure
    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_9.pdf'))


def real_data_test():
    # this outputs a json file that contains the results for the real data experiments,
    real_data()
    read_real()
    read_real2()


def psm_comparison(run = True):
    algs = ['DPBlocking', 'SeqIPW', 'LGPM19', 'IPW', 'BPS', 'Yuan26']
    nums = [500,1000,2500,5000,7500,10000]
    epsilon = [0.25,1.0,3.0]

    if run:
        res = covariance_data_test(algs,nums,epsilon,'psm_comparison', trials=500)
    else:
        with open(os.path.join("res","psm_comparison.json"), "r") as f:
            res = json.load(f)

    


    
    fig, axs = plt.subplots(1, 3, figsize=(12,4), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']
            
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)
            axs[i].set_yscale('log')
            #axs[i].set_xscale('log')
            axs[i].set_yticks([0.01,0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            #axs[i].set_xticks([500,1000,10000,100000])
            #axs[i].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()
    
    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_6.pdf'))

    fig, axs = plt.subplots(1, 2, figsize=(12,6), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon[1:]):

        Xs = np.zeros((len(algs), len(nums)))
        for k, name in enumerate(algs):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['bias']
            
            axs[i].plot(nums, Xs[k], label=name,marker= markers[name], color=colors[name], alpha=0.75)

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')


            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    handles, labels = axs[0].get_legend_handles_labels()
    
    fig.legend(handles, labels, loc='outside lower center', ncols=3, frameon=False)
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')

    fig.savefig(os.path.join('figs', 'paper_figs', 'figure_7.pdf'))


if __name__ == '__main__':
    plt.rcParams['font.size'] = 14
    # these two functions will create all the figures present in the main paper
    well_specified_figures()
    unbalanced_and_low_overlap()

    # these two will output the data for the three tables present in the main paper
    binary_outcome_test()
    real_data_test()


    # and these will make the supplementary material figures
    LEBJ_comparison()
    gauss_lap()
    more_eps()
    generalizations()
    optim_seqipw()
    psm_comparison()
    