# copied directly from: https://github.com/sec-priv/PrivATE/blob/main/utils.py for the sake of comparison to their work.

import os

import numpy as np
import pandas as pd
import random

from scipy.spatial.distance import cdist
from scipy.optimize import linprog
from scipy.optimize import linear_sum_assignment

from scipy.optimize import linear_sum_assignment
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from collections import Counter

import copy, time, json




def load_dataset(root_path,dataset_name):
    data_path = root_path + dataset_name + '.csv'
    json_path = root_path + dataset_name + '.json'
    data = pd.read_csv(data_path)
    cov_ind = 1
    x_columns = [col for col in data.columns if col.startswith('x')]
    cov_len = len(x_columns)

    with open(json_path, 'r') as f:
        minmax_dict = json.load(f)
    x_minmax = {k: v for k, v in minmax_dict.items() if k.startswith('x')}
    minmax_df = pd.DataFrame(x_minmax).T
    data[list(x_minmax.keys())] = (data[list(x_minmax.keys())] - minmax_df['min']) / (minmax_df['max'] - minmax_df['min'])

    y_min = minmax_dict.get('y_factual', {}).get('min', None)
    y_max = minmax_dict.get('y_factual', {}).get('max', None)

    data['y_factual'] = data['y_factual'].clip(y_min,y_max)
    B = y_max - y_min

    return data, cov_ind, cov_len, B

def cal_dis_mat(covariates):
    num_samples = covariates.shape[0]
    distance_matrix = np.zeros((num_samples, num_samples))

    for i in range(num_samples):
        distance_matrix[i, i:num_samples] = np.sum(np.abs(covariates[i] - covariates[i:num_samples]), axis=1)

    i_lower = np.tril_indices(num_samples, -1)
    distance_matrix[i_lower] = distance_matrix.T[i_lower]

    return distance_matrix

def psm_match(df,n_neighbors):
    # Initialize potential outcome
    df['Y1'] = np.nan  # Y(1)
    df['Y0'] = np.nan  # Y(0)

    
    control_match_count = np.zeros(len(df[df['treatment'] == 0]))  
    treated_match_count = np.zeros(len(df[df['treatment'] == 1]))  

    # Treated group match
    nbrs_treated = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean').fit(df[df['treatment'] == 0][['propensity_score']])
    distances, indices = nbrs_treated.kneighbors(df[df['treatment'] == 1][['propensity_score']])
    
    df.loc[df['treatment'] == 1, 'Y0'] = [df[df['treatment'] == 0].iloc[indices[i]]['y_factual'].mean() for i in range(len(indices))]

    # Update the count
    for idx in indices.flatten():
        control_match_count[idx] += 1
        

    # Control group match
    nbrs_control = NearestNeighbors(n_neighbors=n_neighbors, metric='euclidean').fit(df[df['treatment'] == 1][['propensity_score']])
    distances, indices = nbrs_control.kneighbors(df[df['treatment'] == 0][['propensity_score']])
    
    df.loc[df['treatment'] == 0, 'Y1'] = [df[df['treatment'] == 1].iloc[indices[i]]['y_factual'].mean() for i in range(len(indices))]

    # Update the count
    for idx in indices.flatten():
        treated_match_count[idx] += 1

   
    df.loc[df['treatment'] == 1, 'Y1'] = df[df['treatment'] == 1]['y_factual']
    df.loc[df['treatment'] == 0, 'Y0'] = df[df['treatment'] == 0]['y_factual']

   
    return df, control_match_count, treated_match_count


def cal_M1(dis_mat,treat_ind,control_ind,n_neighbors):
    sel_dis_mat = dis_mat[np.ix_(treat_ind,control_ind)]
    if len(treat_ind) > len(control_ind):
        mat1 = np.argsort(sel_dis_mat,axis=1)
        sel_mat1 = mat1[:,:n_neighbors].flatten()
        
    else:
        mat1 = np.argsort(sel_dis_mat,axis=0)
        sel_mat1 = mat1[:n_neighbors,:].flatten()

    count_s1 = Counter(sel_mat1)
    top_1c = count_s1.most_common(1)
    freq = top_1c[0][1]
    M1 = np.round(freq/n_neighbors)
    return M1

def cal_k_label(epsilon,len_treat,len_control,M1,c):
    if len_treat <= len_control:
        k2 = int(np.sqrt(0.5*epsilon*len_control*M1*c))
        k2 = min(k2,M1)
        k2 = max(k2,1)
        k1 = int(np.around(k2*len_treat/len_control))
        k1 = max(k1,1)
    else:
        k2 = int(np.sqrt(0.5*epsilon*len_treat*M1*c))
        k2 = min(k2,M1)
        k2 = max(k2,1)
        k1 = int(np.around(k2*len_control/len_treat))
        k1 = max(k1,1)
    return k1, k2




def cal_ate(data,dis_mat,epsilon,B,n_neighbors,k1,k2):
    treated = data[data['treatment_dp']==1]
    control = data[data['treatment_dp']==0]

    if len(treated) <= len(control):
        reference_group = treated
        other_group = control
    else:
        reference_group = control
        other_group = treated

    reference_indices = reference_group.index
    other_indices = other_group.index
    
    dis_mat_sel = dis_mat[np.ix_(reference_indices, other_indices)]
    dis_mat_sel_argsort1 = np.argsort(dis_mat_sel,axis=1)

    available_counts = {idx: k1*n_neighbors for idx in other_indices}

    reference_indices_final = []
    other_indices_final = []
    
    for i, ref_idx in enumerate(reference_indices):
        
        sorted_indices = dis_mat_sel_argsort1[i,:]
        
        selected_indices_tmp = []
        for j in sorted_indices:
            candidate_idx = other_indices[j]
            if available_counts[candidate_idx] > 0:
                selected_indices_tmp.append(candidate_idx)
                available_counts[candidate_idx] -= 1
                
            if len(selected_indices_tmp) == n_neighbors:
                reference_indices_final.append(ref_idx)
                other_indices_final.append(selected_indices_tmp)
                break
            
    other_indices_final = np.array(other_indices_final,dtype=np.int32)
                
    if len(treated) <= len(control):
        outcome_treated = data.loc[reference_indices_final,'y_factual'].values
        outcome_control = 0
        for ni in range(n_neighbors):
            outcome_control = outcome_control + data.loc[other_indices_final[:,ni],'y_factual'].values
        outcome_control = outcome_control / n_neighbors
    else:
        outcome_control = data.loc[reference_indices_final,'y_factual'].values
        outcome_treated = 0
        for ni in range(n_neighbors):
            outcome_treated = outcome_treated + data.loc[other_indices_final[:,ni],'y_factual'].values
        outcome_treated = outcome_treated / n_neighbors

    # Flip the reference group
    flipped_available_counts = {idx: k2*n_neighbors for idx in reference_indices}  
    
    flipped_selected_indices_final = []
    flipped_selected_indices_2_final = []

    dis_mat_sel = dis_mat[np.ix_(other_indices, reference_indices)]
    dis_mat_sel_argsort1 = np.argsort(dis_mat_sel,axis=1)
      
    
    for i, other_idx in enumerate(other_indices):
        sorted_indices = dis_mat_sel_argsort1[i,:]
        flipped_selected_indices_tmp = []
        for j in sorted_indices:
            candidate_idx = reference_indices[j]
            if flipped_available_counts[candidate_idx] > 0:
                flipped_selected_indices_tmp.append(candidate_idx)
                # flipped_selected_indices_2.append(other_idx)
                flipped_available_counts[candidate_idx] -= 1
                # break
                
            if len(flipped_selected_indices_tmp) == n_neighbors:
                flipped_selected_indices_2_final.append(other_idx)
                flipped_selected_indices_final.append(flipped_selected_indices_tmp)
                break
            
    flipped_selected_indices_final = np.array(flipped_selected_indices_final,dtype=np.int32)
    
    if len(treated) <= len(control):
        flipped_outcome_control = data.loc[flipped_selected_indices_2_final, 'y_factual'].values
        flipped_outcome_treated = 0
        for ni in range(n_neighbors):
            flipped_outcome_treated = flipped_outcome_treated + data.loc[flipped_selected_indices_final[:,ni], 'y_factual'].values
        flipped_outcome_treated = flipped_outcome_treated / n_neighbors
    else:
        flipped_outcome_treated = data.loc[flipped_selected_indices_2_final, 'y_factual'].values
        flipped_outcome_control = 0
        for ni in range(n_neighbors):
            flipped_outcome_control = flipped_outcome_control + data.loc[flipped_selected_indices_final[:,ni], 'y_factual'].values
        flipped_outcome_control = flipped_outcome_control / n_neighbors

    if len(treated) <= len(control):
        sensitivity_treated = B  
        sensitivity_control = k1 * B  
        
        flipped_sensitivity_control = B  
        flipped_sensitivity_treated = k2 * B 
    else:
        sensitivity_treated = k1 * B  
        sensitivity_control = B   
        
        flipped_sensitivity_control = k2 * B  
        flipped_sensitivity_treated = B  

    treated_sum = outcome_treated.sum()
    control_sum = outcome_control.sum()
    
    flipped_treated_sum = flipped_outcome_treated.sum()
    flipped_control_sum = flipped_outcome_control.sum()

    overall_treated_sum = treated_sum + flipped_treated_sum
    overall_control_sum = control_sum + flipped_control_sum

    # Add Laplace noise
    
    overall_treated_sum_dp = overall_treated_sum + np.random.laplace(scale=(sensitivity_treated+flipped_sensitivity_treated) / epsilon)
    overall_control_sum_dp = overall_control_sum + np.random.laplace(scale=(sensitivity_control+flipped_sensitivity_control) / epsilon)


    num_samples1 = len(reference_indices_final)
    num_samples2 = len(flipped_selected_indices_2_final)
    
    ate = (overall_treated_sum_dp - overall_control_sum_dp) / (num_samples1 + num_samples2)

    return ate




def cal_k_sample(epsilon,len_treat,len_control,M1,h):
    if len_treat <= len_control:
        k2 = int(np.sqrt(0.5*epsilon*len_control*M1*h))
        k2 = max(k2,1)
        k1 = int(np.around(k2*len_treat/len_control))
        k1 = max(k1,1)
    else:
        k2 = int(np.sqrt(0.5*epsilon*len_treat*M1*h))
        k2 = max(k2,1)
        k1 = int(np.around(k2*len_control/len_treat))
        k1 = max(k1,1)
    return k1, k2



def random_response(value, epsilon):
    if epsilon > 100:
        p = 1
    else:
        p = np.exp(epsilon) / (1 + np.exp(epsilon))
    if np.random.rand() < p:
        return value
    else:
        return 1 - value