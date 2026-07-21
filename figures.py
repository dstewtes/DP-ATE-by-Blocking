import numpy as np
import os
import json
from math import sqrt

import matplotlib.pyplot as plt
import matplotlib.ticker


def make_subplot_fig_const_eps(res_file, 
                               nums, 
                               epsilon, 
                               metric, 
                               names,
                               rows,
                               cols,
                               prefix):

    if len(epsilon) != rows * cols:
        raise ValueError('BAD CHOICE OF ROWS AND COLUMNS')

    colors = {
        'DPBlocking': 'r',
        'SeqIPW': 'g',
        'SplitIPW': 'b',
        'LGPM19': 'darkmagenta',
        'NonPriv': 'c',
        'LEBJ25': 'k',
        'DPNuisAgg': 'darkviolet',
        'SeqNIPW': 'orange',
        'AggNIPW': 'magenta'
    }

    #nodes = ['+', 's', 'D', '^', '.']

    with open(os.path.join('res', res_file), 'r') as f:
        res = json.load(f)
    
    

    fig, axs = plt.subplots(rows, cols, figsize=(10,10), sharex=True, gridspec_kw={'hspace': 0.2, 'wspace': 0.2})

    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(names), len(nums)))
        for k, name in enumerate(names):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name][metric]

                if metric == 'mse':
                    Xs[k][j] = sqrt(Xs[k][j])
                else:
                    Xs[k][j] = abs(Xs[k][j])


            
            #axs[i//2,i%2].plot(nums, Xs[k], label=names[k],marker= nodes[k], color=colors[k])
            axs[i//2,i%2].plot(nums, Xs[k], label=names[k], color=colors[name])
            
            axs[i//2,i%2].set_title(r"$\varepsilon$ = " + f'{eps}')
        if i == 0:
            axs[i//2,i%2].legend()
        
        for ax in axs.flat:
            if metric == 'mse' or metric == 'rmse':
                ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
            else:
                ax.set(xlabel='Number of Datapoints', ylabel='Absolute Value of Observed Bias')
                

        fig_name = prefix + '_' + str(rows) + '_' + str(cols) + '_' + metric + '.pdf'
        

        fig.savefig(os.path.join('figs', fig_name))


def make_row_fig(res_file, 
            nums, 
            epsilon, 
            metric, 
            names,
            cols,
            prefix):

    if len(epsilon) != cols:
        raise ValueError('BAD CHOICE OF ROWS AND COLUMNS')

    colors = {
        'DPBlocking': 'r',
        'SeqIPW': 'g',
        'SplitIPW': 'b',
        'LGPM19': 'darkmagenta',
        'IPW': 'c',
        'BPS': 'brown',
        'LEBJ25': 'k',
        'DPNuisAgg': 'darkviolet',
        'SeqNIPW': 'orange',
        'AggNIPW': 'magenta'
    }

    #nodes = ['+', 's', 'D', '^', '.']

    with open(os.path.join('res', res_file), 'r') as f:
        res = json.load(f)
    
    
    fig, axs = plt.subplots(1, cols, figsize=(12,np.ceil(12/cols)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')


    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(names), len(nums)))
        for k, name in enumerate(names):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name][metric]


            
            #axs[i].plot(nums, Xs[k], label=names[k],marker= nodes[k], color=colors[k])
            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
            
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        if metric == 'mse' or metric == 'rmse':
            ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
        else:
            ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')
            

    fig_name = prefix + '_'
    for name in names:
        fig_name += name+'_'
    
    fig_name += str(nums[-1]) + '_'
    
    fig_name += metric + '.pdf'

    fig.savefig(os.path.join('figs', fig_name))
    
def make_single_fig(res_file, 
            nums, 
            epsilon, 
            metric, 
            names,
            prefix):

    colors = {
        'DPBlocking': 'r',
        'SeqIPW': 'g',
        'SplitIPW': 'b',
        'LGPM19': 'darkmagenta',
        'NonPriv': 'c',
        'LEBJ25': 'k',
        'DPNuisAgg': 'darkviolet',
        'SeqNIPW': 'orange',
        'AggNIPW': 'magenta'
    }

    with open(os.path.join('res', res_file), 'r') as f:
        res = json.load(f)
    Xs = np.zeros((len(names), len(nums)))
    for k, name in enumerate(names):
        for j, n in enumerate(nums):
            #Xs[k][j] = res[str(n)][str(epsilon)][name][metric]
            Xs[k][j] = res[str(n)][name][metric]

        plt.plot(nums, Xs[k], label=names[k], color=colors[name])

    plt.title(r"$\varepsilon$ = " + f'{epsilon}')
    plt.legend()
    plt.xlabel("Number of Datapoints")
    plt.ylabel("Root Mean Squared Error")

    plt.savefig(os.path.join('figs', prefix))
    plt.clf()    



def make_row_log_x_fig(res_file, 
            nums, 
            epsilon, 
            metric, 
            names,
            cols,
            prefix):

    if len(epsilon) != cols:
        raise ValueError('BAD CHOICE OF ROWS AND COLUMNS')

    colors = {
        'DPBlocking': 'r',
        'SeqIPW': 'g',
        'SplitIPW': 'b',
        'LGPM19': 'darkmagenta',
        'NonPriv': 'c',
        'LEBJ25': 'k',
        'DPNuisAgg': 'darkviolet',
        'SeqNIPW': 'orange',
        'AggNIPW': 'magenta'
    }

    #nodes = ['+', 's', 'D', '^', '.']

    with open(os.path.join('res', res_file), 'r') as f:
        res = json.load(f)
    
    
    fig, axs = plt.subplots(1, cols, figsize=(12,np.ceil(12/cols)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')


    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(names), len(nums)))
        for k, name in enumerate(names):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name][metric]


            
            #axs[i].plot(nums, Xs[k], label=names[k],marker= nodes[k], color=colors[k])
            axs[i].plot(nums, Xs[k], label=names[k], color=colors[name], alpha=0.5)
            axs[i].set_xscale('log')
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        if metric == 'mse' or metric == 'rmse':
            ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
        else:
            ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')
            

    fig_name = prefix + '_'
    for name in names:
        fig_name += name+'_'
    
    fig_name += str(nums[-1]) + '_'
    
    fig_name += metric + '.pdf'

    fig.savefig(os.path.join('figs', fig_name))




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
            #axs[i//2,i%2].plot(nums, Xs[k], label=f'{param_name} of {params[k]}',marker= nodes[k], color=colors[k])
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')
        axs[0].legend()
        
        for ax in axs.flat:
            if metric == 'rmse':
                ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')
            else:
                ax.set(xlabel='Number of Datapoints', ylabel='Observed Bias')
                

        fig_name = prefix + '_' + metric + '.pdf'

        fig.savefig(os.path.join('figs', 'optim', fig_name))

colors = {
    'DPBlocking': 'r',
    'SeqIPW': 'g',
    'SplitIPW': 'b',
    'LGPM19': 'darkmagenta',
    'IPW': 'c',
    'LEBJ25': 'k',
    'DPNuisAgg': 'darkviolet',
    'SeqNIPW': 'orange',
    'AggNIPW': 'magenta'
}
nodes = {
    'DPBlocking': '+',
    'SeqIPW': '*',
    'SplitIPW': 'b',
    'LGPM19': 's',
    'IPW': 'o',
    'LEBJ25': 'k',
    'DPNuisAgg': 'darkviolet',
    'SeqNIPW': 'orange',
    'AggNIPW': 'magenta'
}

def ideas():
    with open(os.path.join('res', 'figures_ideas2.json'), 'r') as f:
        res = json.load(f)

    cols = 3
    epsilon = [0.25,0.5,1.0]
    names = ['DPBlocking', 'SeqIPW', 'IPW', 'LGPM19']
    nums = [500,1000,2500,5000,7500,10000,25000,50000,75000,100000]

    fig, axs = plt.subplots(1, cols, figsize=(12,np.ceil(12/cols)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')
    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(names), len(nums)))
        for k, name in enumerate(names):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']


            
            #axs[i].plot(nums, Xs[k], label=names[k],marker= nodes[k], color=colors[k])
            axs[i].plot(nums, Xs[k], label=names[k], color=colors[name], alpha=0.5)
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    fig.savefig(os.path.join('figs', 'current_format2.pdf'))


    fig, axs = plt.subplots(1, cols, figsize=(12,np.ceil(12/cols)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')
    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(names), len(nums)))
        for k, name in enumerate(names):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']

            axs[i].plot(nums, Xs[k], label=name,marker= nodes[name], color=colors[name], alpha=0.5)
            #axs[i].plot(nums, Xs[k], label=names[k], color=colors[name], alpha=0.5)
            axs[i].set_yscale('log')
            axs[i].set_yticks([0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    fig.savefig(os.path.join('figs', 'with_unique_dots_log_y2.pdf'))

    fig, axs = plt.subplots(1, cols, figsize=(12,np.ceil(12/cols)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')
    for i, eps in enumerate(epsilon):

        Xs = np.zeros((len(names), len(nums)))
        for k, name in enumerate(names):
            for j, n in enumerate(nums):
                Xs[k][j] = res[str(n)][str(eps)][name]['rmse']

            axs[i].plot(nums, Xs[k], label=name,marker= '.', color=colors[name], alpha=0.5)
            #axs[i].plot(nums, Xs[k], label=names[k], color=colors[name], alpha=0.5)
            axs[i].set_yscale('log')
            axs[i].set_yticks([0.025,0.05,0.1,0.25,0.5,1.0,2.0])
            axs[i].get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())

            axs[i].set_title(r"$\varepsilon$ = " + f'{eps}')

            axs[i].axhline(0, linestyle=':', color = 'grey')
        
    axs[0].legend()
    
    for ax in axs.flat:
        ax.set(xlabel='Number of Datapoints', ylabel='Root Mean Squared Error')

    fig.savefig(os.path.join('figs', 'with_dots_log_y2.pdf'))

def boxplots():
    with open(os.path.join('res', 'real_data.json'), 'r') as f:
        res = json.load(f)

    epsilon = [0.5, 1.0]


    fig, axs = plt.subplots(1, 2, figsize=(12,np.ceil(6)), sharex=True, gridspec_kw={'wspace': 0.1}, layout='constrained')
    algs = ['SeqIPW', 'DPBlocking', 'LGPM19']

    boxes1 = axs[0].boxplot(x = [res['0.5']['cps'][alg] for alg in algs], labels=algs, patch_artist=True, medianprops={'color': 'black'})

    box_colors = [colors['SeqIPW'], colors['DPBlocking'], colors['LGPM19']]

    for box, color in zip(boxes1['boxes'], box_colors):
        box.set_facecolor(color)


    boxes2 = axs[1].boxplot(x = [res['1.0']['cps'][alg] for alg in algs], labels=algs, patch_artist=True, medianprops={'color': 'black'})

    
    for box, color in zip(boxes2['boxes'], box_colors):
        box.set_facecolor(color)


    plt.show()


if __name__ == '__main__':

    pass