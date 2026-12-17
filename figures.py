import numpy as np
import os
import json
from math import sqrt

import matplotlib.pyplot as plt
import matplotlib.ticker

def param_plots_with_const_eps(res_file, 
                               nums, 
                               epsilon, 
                               metric, 
                               params,
                               cols,
                               prefix,
                               param_name):

    if len(epsilon) != cols:
        raise ValueError('BAD CHOICE OF ROWS AND COLUMNS')

    colors = ['r', 'g', 'b', 'k', 'darkmagenta', 'c', 'orange', 'darkviolet', 'magenta']
    nodes = ['+', 's', 'D', '^', '.']

    with open(os.path.join('res', res_file), 'r') as f:
        res = json.load(f)

    

    fig, axs = plt.subplots(1, cols, figsize=(12,np.ceil(12/cols)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(params), len(nums)))
        for k, p in enumerate(params):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][str(p)][metric]

                Xs[k][j] = Xs[k][j]


            
            axs[i].plot(nums, Xs[k], label=f'{param_name} of {params[k]}', color=colors[k], alpha=0.5)
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')
        axs[0].legend()
        
        for ax in axs.flat:
            if metric == 'rmse':
                ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
            else:
                ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')
                

        fig_name = prefix + '_' + metric + '.pdf'

        fig.savefig(os.path.join('figs', 'optim', fig_name))