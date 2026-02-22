import math
import torch
from tqdm import tqdm
import time
import copy
import numpy as np
from torch.cuda.amp import autocast
import torch.nn.functional as F
from attributes import Configuration as hypm
import os

from helper_func import save_tensor, idsToDist


def predict(model, dataloader, verbose=True, dev=torch.device('cpu'), normalize_features=True, isQuery=True):
    

    model.eval()

    
    # wait before starting progress bar
    time.sleep(0.1)
    
    if verbose:
        bar = tqdm(dataloader, total=len(dataloader))
    else:
        bar = dataloader
        
    query_features_list = []
    ref_feature_list = []
    # angle_pred_list = []
    # angle_targ_list = []
    # stdnt_feature_list = []

    
    ids_list = []
    with torch.no_grad():
        
        # for img, ids, txt in bar:
        for anchor, positive, negative, txt, anchor_ang, idx in bar:
        
            ids_list.append(idx)
            # img = img.to(dev)

            anchor, positive, negative, anchor_ang = anchor.to(dev), positive.to(dev), negative.to(dev), anchor_ang.to(dev).float().view(-1, 1)
            # anchor, positive, negative, cp0, cp1 = anchor.to(dev), positive.to(dev), negative.to(dev), cp0.to(dev).float().view(-1, 1), cp1.to(dev).float()

            # if(isQuery):
            #     img_feature = model(q = img, r = img, t=txt, isTrain = False, isQuery = True)
            # else:
            #     img_feature = model(q = img, r = img, t=txt, isTrain = False, isQuery = False)

            query_feature,  ref_feature, stdnt_feature = model(q = anchor, r = positive, t=txt, isTrain = False, isQuery = True)
        

            # if(dev !='cpu'):    
            #     with autocast():
            #         img = img.to(dev)
            #         if(isQuery):
            #             img_feature = model(q = img, r = img, isTrain = False, isQuery = True)
            #         else:
            #             img_feature = model(q = img, r = img, isTrain = False, isQuery = False)
            # else:
            #     img = img.to(dev)
            #     if(isQuery):
            #         img_feature = model(q = img, r = img, isTrain = False, isQuery = True)
            #     else:
            #         img_feature = model(q = img, r = img, isTrain = False, isQuery = False)
        
            # normalize is calculated in fp32
            # if normalize_features:
            #     img_feature = F.normalize(img_feature, dim=-1)
            
            # save features in fp32 for sim calculation
            # img_features_list.append(img_feature.to(torch.float32))
            query_features_list.append(query_feature)
            ref_feature_list.append(ref_feature)
            # angle_pred_list.append(angle_pred)
            # angle_targ_list.append(anchor_ang)
            # stdnt_feature_list.append(stdnt_feature)



  



      
        # keep Features on GPU
        # img_features = torch.cat(img_features_list, dim=0) 

        query_features = torch.cat(query_features_list, dim=0) 
        ref_features = torch.cat(ref_feature_list, dim=0)
        # angle_preds = torch.cat(angle_pred_list, dim=0).squeeze()
        # angle_targs = torch.cat(angle_targ_list, dim=0)
        # stdnt_features = torch.cat(stdnt_feature_list, dim=0)

    

        # print(cps)

        ids_list = torch.cat(ids_list, dim=0).to(dev)

        # print(f'img_feature: {img_features.shape}')
        # print(f'ids: {ids_list.shape}')
      
    if verbose:
        bar.close()
        
    return query_features,  ref_features, -1, -1, ids_list



def compute_threshold_accuracy(angles, targ, threshold_deg=10):
    str_rng = 5
    stp_rng = 15
    
    sin_x = angles[:,0]
    cos_x = angles[:,1]
    theta_pred = torch.atan2(sin_x, cos_x)

    print(f'pred:\n {(theta_pred[str_rng:stp_rng]).squeeze()}')
    print(f'targ:\n {(targ[str_rng:stp_rng]).squeeze()}')




    # all_tensors = torch.stack([torch.squeeze(angles[0]), torch.squeeze(angles[1]),sides[0],sides[1]], dim=1)
    # # f_tensors = torch.stack(all_tensors, dim=1)
    # all_tensors[:, 2] = torch.where(all_tensors[:, 2] < 0.5, 0.0, 1.0) 

    # mask = all_tensors[:, 2] == all_tensors[:, 3]
    # filtered_tensors = all_tensors[mask]

    # preds= filtered_tensors[0]
    # targets= filtered_tensors[1]


    # # print(all_tensors.shape)
    # # print(filtered_tensors.shape)


    # # threshold = threshold_deg/180
    threshold = math.radians(threshold_deg)

    # Ensure correct shapes
    preds = theta_pred.view(-1)
    targets = targ.view(-1)

    # Avoid division by zero
    # non_zero_mask = targets != 0

    # Compute relative error where target is non-zero
    # relative_error = torch.zeros_like(targets)
    # relative_error[non_zero_mask] = torch.abs(preds[non_zero_mask] - targets[non_zero_mask]) / torch.abs(targets[non_zero_mask])
    
    relative_error= math.pi-torch.abs(torch.abs(preds - targets)-math.pi) # 180-abs(abs(theta0-theta1)-180)


    # Mark predictions within threshold
    correct = (relative_error <= threshold).float()
    # print(correct.shape)

    # zeros = torch.zeros(all_tensors.shape[0]-correct.shape[0]).to(hypm.device)
    # correct = torch.cat([correct, zeros])
    print(correct.shape)
    accuracy = correct.mean().item()
    return np.array([accuracy, 0, 0, 0])


def calculate_scores(query_features, reference_features, query_labels, reference_labels, step_size=1000, ranks=[1,5,10]):

    topk = copy.deepcopy(ranks)
    Q = len(query_features)
    R = len(reference_features)
    
    steps = Q // step_size + 1
    
    
    query_labels_np = query_labels.cpu().numpy()
    reference_labels_np = reference_labels.cpu().numpy()
    
    
    ref2index = dict()
    for i, idx in enumerate(reference_labels_np):
        ref2index[idx] = i
    
    
    similarity = []
    
    for i in range(steps):
        
        start = step_size * i
        
        end = start + step_size
          
        sim_tmp = query_features[start:end] @ reference_features.T
        
        similarity.append(sim_tmp.cpu())
     
    # matrix Q x R
    similarity = torch.cat(similarity, dim=0)
 
    

    topk.append(R//100)
    
    results = np.zeros([len(topk)])
    
    
    bar = tqdm(range(Q))
    
    for i in bar:
        # print(f'i={i}, query_labels_np={query_labels_np[i]}, ref2index={ref2index[query_labels_np[i]]}')
        # similiarity value of gt reference
        gt_sim = similarity[i, ref2index[query_labels_np[i]]]
        
        # number of references with higher similiarity as gt
        higher_sim = similarity[i,:] > gt_sim
        
         
        ranking = higher_sim.sum()
        for j, k in enumerate(topk):
            if ranking < k:
                results[j] += 1.
                        
        
    results = results/ Q * 100.
 
    
    bar.close()
    
    # wait to close pbar
    time.sleep(0.1)
    
    string = []
    for i in range(len(topk)-1):
        
        string.append('Recall@{}: {:.4f}'.format(topk[i], results[i]))
        
    string.append('Recall@top1: {:.4f}'.format(results[-1]))            
        
    print(' - '.join(string)) 

    return results


def accuracy(query_features, reference_features, query_labels, topk=[1,5,10], tv_all_reference_features = None):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    topk = copy.deepcopy(topk)
    # print(f'query labels {query_labels}')
    ts = time.time()
    N = query_features.shape[0]
    M = reference_features.shape[0]
    topk.append(N//100)
    results = np.zeros([len(topk)])
    # for CVUSA, CVACT
    query_features = query_features.cpu()
    reference_features = reference_features.cpu()
    query_labels = query_labels.cpu()

    # Build label-to-reference-index mapping so labels don't need to be
    # sequential or equal to row indices (fixes CVUSA non-sequential IDs).
    query_labels_np = query_labels.numpy()
    ref_labels_np = query_labels_np  # reference labels are the same ordered set
    label2ref = {int(lbl): idx for idx, lbl in enumerate(ref_labels_np)}

    if N < 80000:
        query_features_norm = np.sqrt(np.sum((query_features**2).numpy(), axis=1, keepdims=True))
        reference_features_norm = np.sqrt(np.sum((reference_features ** 2).numpy(), axis=1, keepdims=True))
        similarity = np.matmul(query_features/query_features_norm, (reference_features/reference_features_norm).T)
        similarity = similarity.numpy()

        for i in range(N):
            gt_ref_idx = label2ref[int(query_labels_np[i])]
            ranking = np.sum((similarity[i,:] > similarity[i, gt_ref_idx])*1.)

            for j, k in enumerate(topk):
                if ranking < k:
                    results[j] += 1.

    else:
        # split the queries if the matrix is too large, e.g. VIGOR
        assert N % 4 == 0
        N_4 = N // 4
        for split in range(4):
            query_features_i = query_features[(split*N_4):((split+1)*N_4), :]
            query_labels_i = query_labels_np[(split*N_4):((split+1)*N_4)]
            query_features_norm = np.sqrt(np.sum(query_features_i ** 2, axis=1, keepdims=True))
            reference_features_norm = np.sqrt(np.sum(reference_features ** 2, axis=1, keepdims=True))
            similarity = np.matmul(query_features_i / query_features_norm,
                                   (reference_features / reference_features_norm).transpose())
            for i in range(query_features_i.shape[0]):
                gt_ref_idx = label2ref[int(query_labels_i[i])]
                ranking = np.sum((similarity[i, :] > similarity[i, gt_ref_idx])*1.)
                for j, k in enumerate(topk):
                    if ranking < k:
                        results[j] += 1.

    results = results/ query_features.shape[0] * 100.
    print('Percentage-top1:{}, top5:{}, top10:{}, top1%:{}, time:{}'.format(results[0], results[1], results[2], results[-1], time.time() - ts))
    return results





def find_two_closest_indices(Ar, X):
    """
    Find the indices of the closest and second closest numbers to X in the list Ar.

    Parameters:
    Ar : list of float or int : The list of numbers
    X : float or int : The target number

    Returns:
    tuple : (int, int) : Indices of the closest and second closest numbers to X in Ar
    """
    # Create a list of (index, absolute difference) pairs
    differences = [num for i, num in enumerate(Ar) if num>X]
    distances = [num for i, num in enumerate(Ar)]

    # Sort by absolute difference
    # differences.sort(key=lambda pair: pair[1])
    # Return the indices of the closest and second closest
    return differences[0][0], differences[1][0]



#this is from Sample4Geo

def calculate_scores2(query_features, reference_features, query_labels, reference_labels, step_size=1000, ranks=[1,5,10]):

    topk = copy.deepcopy(ranks)
    Q = len(query_features)
    R = len(reference_features)

    steps = Q // step_size + 1


    query_labels_np = query_labels.cpu().numpy()
    reference_labels_np = reference_labels.cpu().numpy()

    ref2index = dict()
    for i, idx in enumerate(reference_labels_np):
        ref2index[idx] = i

    # Normalize features before computing similarity
    query_features = F.normalize(query_features, dim=-1)
    reference_features = F.normalize(reference_features, dim=-1)

    similarity = []


    for i in range(steps):

        start = step_size * i

        end = start + step_size

        sim_tmp = query_features[start:end] @ reference_features.T

        similarity.append(sim_tmp.cpu())
     
    # matrix Q x R
    similarity = torch.cat(similarity, dim=0)
    

    topk.append(R//100)
    
    results = np.zeros([len(topk)])
    
    
    bar = tqdm(range(Q))
    
    for i in bar:
        
        # similiarity value of gt reference
        gt_sim = similarity[i, ref2index[query_labels_np[i]]]
        
        # number of references with higher similiarity as gt
        higher_sim = similarity[i,:] > gt_sim
        
         
        ranking = higher_sim.sum()
        for j, k in enumerate(topk):
            if ranking < k:
                results[j] += 1.
                        
        
    results = results/ Q * 100.
 
    
    bar.close()
    
    # wait to close pbar
    time.sleep(0.1)
    
    string = []
    for i in range(len(topk)-1):
        
        string.append('Recall@{}: {:.4f}'.format(topk[i], results[i]))
        
    string.append('Recall@top1: {:.4f}'.format(results[-1]))            
        
    print(' - '.join(string)) 

    return results



# This is from transgeo
def accuracy2(query_features, reference_features, query_labels, topk=[1,5,10]):
    """Computes the accuracy over the k top predictions for the specified values of k"""
    topk = copy.deepcopy(topk)
    query_features = query_features.cpu().numpy()
    reference_features = reference_features.cpu().numpy()

    ts = time.time()
    N = query_features.shape[0]
    M = reference_features.shape[0]
    topk.append(M//100)
    results = np.zeros([len(topk)])
    print(N)
    print(M)
    print(query_labels.shape)
    # for CVUSA, CVACT
    if N < 80000:
        query_features_norm = np.sqrt(np.sum(query_features**2, axis=1, keepdims=True))
        reference_features_norm = np.sqrt(np.sum(reference_features ** 2, axis=1, keepdims=True))
        similarity = np.matmul(query_features/query_features_norm, (reference_features/reference_features_norm).transpose())

        for i in range(N):
            ranking = np.sum((similarity[i,:]>similarity[i,query_labels[i]])*1.)

            for j, k in enumerate(topk):
                if ranking < k:
                    results[j] += 1.
    else:
        # split the queries if the matrix is too large, e.g. VIGOR
        assert N % 4 == 0
        N_4 = N // 4
        for split in range(4):
            query_features_i = query_features[(split*N_4):((split+1)*N_4), :]
            query_labels_i = query_labels[(split*N_4):((split+1)*N_4)]
            query_features_norm = np.sqrt(np.sum(query_features_i ** 2, axis=1, keepdims=True))
            reference_features_norm = np.sqrt(np.sum(reference_features ** 2, axis=1, keepdims=True))
            similarity = np.matmul(query_features_i / query_features_norm,
                                   (reference_features / reference_features_norm).transpose())
            for i in range(query_features_i.shape[0]):
                ranking = np.sum((similarity[i, :] > similarity[i, query_labels_i[i]])*1.)
                for j, k in enumerate(topk):
                    if ranking < k:
                        results[j] += 1.

    results = results/ query_features.shape[0] * 100.
    print('Percentage-top1:{}, top5:{}, top10:{}, top1%:{}, time:{}'.format(results[0], results[1], results[2], results[-1], time.time() - ts))
    return results[:2]



# this is from chatGPT
def compute_topk(query_features, reference_features, query_labels=None, topk=(1, 5, 10)):
    # Normalize features before computing similarity
    query_features = F.normalize(query_features, dim=-1)
    reference_features = F.normalize(reference_features, dim=-1)

    similarity = torch.matmul(query_features, reference_features.T)

    if query_labels is not None:
        # Build label-to-reference-index mapping (handles non-sequential IDs)
        query_labels_np = query_labels.cpu().numpy()
        label2ref = {int(lbl): idx for idx, lbl in enumerate(query_labels_np)}
        correct = torch.tensor([label2ref[int(lbl)] for lbl in query_labels_np],
                               dtype=torch.long, device=similarity.device)
    else:
        correct = torch.arange(similarity.size(0), device=similarity.device)

    _, indices = similarity.topk(max(topk), dim=1, largest=True)

    topk_results = {}
    for k in topk:
        match = (indices[:, :k] == correct.unsqueeze(1)).any(dim=1)
        topk_results[f"Top-{k}"] = match.float().mean().item()

    return topk_results