import math
import pandas as pd
import torch
from tqdm import tqdm
import time
import copy
import numpy as np
from torch.cuda.amp import autocast
import torch.nn.functional as F
from OSV500k_dataset import OSV500k
from attributes import Configuration as hypm
import os

from helper_func import retrieval_metrics, save_tensor, idsToDist, write_to_file
from PIL import Image
# from transformers import AutoProcessor, AutoModelForVision2Seq
# from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
# import pycountry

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

    # *************************Success/Fail case index retrieval***************************************
        # metrics, correct_samples = retrieval_metrics(ref_features, query_features)
        # # write_correct_retv_metrics(metrics, correct_samples)
        # write_to_file(expID=hypm.expID, msg=f'Correct rows:: ', content='')
        # write_to_file(expID=hypm.expID, msg=f'metrics: ', content=metrics)
        # write_to_file(expID=hypm.expID, msg=f'Top1: ', content=correct_samples[1])
        # write_to_file(expID=hypm.expID, msg=f'Top5: ', content=correct_samples[5])
        # write_to_file(expID=hypm.expID, msg=f'Top10: ', content=correct_samples[10])
    # *************************************************************************************************
        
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

    if N < 80000:
        query_features_norm = np.sqrt(np.sum((query_features**2).numpy(), axis=1, keepdims=True))
        reference_features_norm = np.sqrt(np.sum((reference_features ** 2).numpy(), axis=1, keepdims=True))
        similarity = np.matmul(query_features/query_features_norm, (reference_features/reference_features_norm).T)
        similarity = similarity.numpy()
        # print(similarity.shape)
        # save_tensor(var_name='similarity', var=similarity)
        #----------------------------------------------------------------------
        for i in range(N):
            # ranking = np.sum((similarity[i,:]>similarity[i,query_labels[i]])*1.)
            ranking = np.sum((similarity[i,:]>similarity[i,i])*1.)
            # print(ranking)

            for j, k in enumerate(topk):
                if ranking < k:
                    results[j] += 1.
                # print(f'k: {k} == results: {results}')        
                  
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
    return results



# def accuracy_with_country(query_features, reference_features, topk=[1,5,10]):

#     #--------------------------------------------------------------------------------------------------------------------------


#     def country_to_alpha2(country_name: str):
#         try:
#             # Exact match
#             country = pycountry.countries.lookup(country_name)
#             return country.alpha_2
#         except LookupError:
#             # print(f'Country found None for {country_name}')
#             if(country_name=='Turkey'):
#                 return "TR"
#             if(country_name=='Russia'):
#                 return "RU"
#             return None
    

#     def load_qwen_model(model_name="Qwen/Qwen3-VL-4B-Instruct"):

#         model = Qwen3VLForConditionalGeneration.from_pretrained(
#             "Qwen/Qwen3-VL-4B-Instruct", dtype="auto", device_map="auto"
#         )
#         processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-4B-Instruct")

#         return processor, model


#     def predict_country(image_path, processor, model, max_new_tokens=50):

        
#         # Load image
#         image = Image.open(image_path).convert("RGB")

#         # Prompt engineering (important!)
#         prompt = (
#             "You are an expert in geo-localization.\n"
#             "Look at the street image and guess the country.\n"
#             "Only output the country name.\n"
#         )

#         messages = [
#             {
#                 "role": "user",
#                 "content": [
#                     {
#                         "type": "image",
#                         "image": image,
#                     },
#                     {"type": "text", "text": prompt},
#                 ],
#             }
#         ]

#         # Preparation for inference
#         inputs = processor.apply_chat_template(
#             messages,
#             tokenize=True,
#             add_generation_prompt=True,
#             return_dict=True,
#             return_tensors="pt"
#         )
#         inputs = inputs.to(model.device)

#         # Inference: Generation of the output
#         generated_ids = model.generate(**inputs, max_new_tokens=128)
#         generated_ids_trimmed = [
#             out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
#         ]
#         output_text = processor.batch_decode(
#             generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
#         )
#         return output_text
    
#     #--------------------------------------------------------------------------------------------------------------------------


#     data_path = '/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k' #don't include the / at the end

#     val_data= pd.read_csv(f'{data_path}/test.csv')

#     processor, model = load_qwen_model()

#     # image_path = os.path.join(data_path, val_data['gnd_image_path'].loc[0]) 
#     # # print(image_path)
#     # country = predict_country(image_path, processor, model)[0]
#     # country_code = country_to_alpha2(country)

#     # valid_index = val_data.index[val_data["unique_country"] == country_code].tolist()
#     # print(country_code)
#     # print(valid_index)
   
#     #--------------------------------------------------------------------------------------------------------------------------


#     N = query_features.shape[0]
#     M = reference_features.shape[0]
#     topk.append(N//100)
#     results = np.zeros([len(topk)])
#     # for CVUSA, CVACT
#     query_features = query_features.cpu()
#     reference_features = reference_features.cpu()


#     if N < 80000:
#         query_features_norm = np.sqrt(np.sum((query_features**2).numpy(), axis=1, keepdims=True))
#         reference_features_norm = np.sqrt(np.sum((reference_features ** 2).numpy(), axis=1, keepdims=True))
#         similarity = np.matmul(query_features/query_features_norm, (reference_features/reference_features_norm).T)
#         similarity = similarity.numpy()

#         #----------------------------------------------------------------------
#         for i in range(N):
#             image_path = os.path.join(data_path, val_data['gnd_image_path'].loc[i]) 
#             # print(image_path)
#             country = predict_country(image_path, processor, model)[0]
#             country_code = country_to_alpha2(country)

#             valid_index = val_data.index[val_data["unique_country"] == country_code].tolist()

#             ranking = (similarity[i,:]>similarity[i,i])*1.
#             ranking = ranking[valid_index]

#             for j, k in enumerate(topk):
#                 if ranking < k:
#                     results[j] += 1.
#     else:
#         print('out of range')

#     results = results/ query_features.shape[0] * 100.
#     print('CountryWise Percentage-top1:{}, top5:{}, top10:{}, top1%:{}, time:{}'.format(results[0], results[1], results[2], results[-1], time.time() - ts))
#     return results
    
#     #--------------------------------------------------------------------------------------------------------------------------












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
def compute_topk(query_features, reference_features, topk=(1, 5, 10)):

    similarity = torch.matmul(query_features, reference_features.T)

    correct = torch.arange(similarity.size(0)).to(hypm.device)   
    _, indices = similarity.topk(max(topk), dim=1, largest=True)

    topk_results = {}
    for k in topk:
        match = (indices[:, :k] == correct.unsqueeze(1)).any(dim=1)
        topk_results[f"Top-{k}"] = match.float().mean().item()
    
    return topk_results