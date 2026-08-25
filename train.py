import pandas as pd
import torch
from tqdm import tqdm
import numpy as np
import time
from datetime import datetime
from torch.utils.data import DataLoader
from CVACT_dataset import CVACT_dataset_cropped
from GAMa_dataset import GAMa_dataset_cropped
from OSV500k_dataset import OSV500k
from VIGOR_dataset import VIGOR_dataset_cropped
from VIGOR_drone import VIGOR_Drone, VIGOR_Drone_Gen
from eval import accuracy2, calculate_scores2, compute_topk, predict, accuracy
from torchvision import transforms
from CVUSA_dataset import CVUSA_Dataset_Eval, CVUSA_dataset_cropped
from eval import accuracy, predict, compute_threshold_accuracy
from attributes import Configuration as hypm
from helper_func import write_to_file, write_to_rank_file, create_neg_keys, create_neg_keys_2, create_neg_keys_3
from torch.profiler import profile, ProfilerActivity
from torch.optim.lr_scheduler import ReduceLROnPlateau, LambdaLR
from torch.amp import GradScaler, autocast

from losses import qf_ITC_ITM

def time_stamp():
    now = datetime.now()
    print(f'\nDate: {now}\n')



def train_step_eval(step=-1, mdl=None, dev='cpu' ):
    mdl.eval()
    print(f'\nTrain Step Eval: {step+1}\n')


    transform = transforms.Compose([
        # transforms.Resize((224, 224)),
        # transforms.RandomCrop(224),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], 
        #                     std=[0.229, 0.224, 0.225]),
    ])
    # val_que = CVUSA_Dataset_Eval(data_folder=data_path, split='train', img_type='query', transforms='Do Transform')
    # val_ref = CVUSA_Dataset_Eval(data_folder=data_path, split='train', img_type='reference', transforms='Do Transform')
    # val_loader_que = DataLoader(val_que, batch_size=64, shuffle=False)
    # val_loader_ref = DataLoader(val_ref, batch_size=64, shuffle=False)

# **************************************************OG****************************************************************************
    if(hypm.eval_db=="CVUSA"):
#--------------------------------CVUSA------------------------------------------
        data_path = '/data/Research/Dataset/CVUSA_Cropped/CVUSA' #don't include the / at the end


        if(hypm.use_polar_map):
            val_data= pd.read_csv(f'{data_path}/splits/val-19zl_polar.csv', header=None)
        else:
            if(hypm.eval_file=='og'):
                val_data= pd.read_csv(f'{data_path}/splits/val-19zl.csv', header=None)
                # val_data= pd.read_csv(f'{data_path}/splits/val-19zl_3.csv', header=None)
                # val_data= pd.read_csv(f'{data_path}/splits/val-19zl_panos.csv', header=None)

            else:
                val_data= pd.read_csv(f'{data_path}/splits/val-19zl_train.csv', header=None)
            

        val_ds = CVUSA_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)
        val_loader = DataLoader(val_ds, batch_size=hypm.batch_size, shuffle=False, num_workers=hypm.num_workers)
#--------------------------------CVACT------------------------------------------
    elif(hypm.eval_db=="CVACT"):
        data_path = '/home/fahimul/Documents/Research/Dataset/CVACT/ANU_data_small' #don't include the / at the end

        val_data= pd.read_csv(f'{data_path}/splits/CVACT_sm_val.csv')
        val_ds = CVACT_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=hypm.num_workers)
#--------------------------------VIGOR------------------------------------------
    elif(hypm.eval_db=="VIGOR"):
        data_path = '/home/fahimul/Documents/Research/Dataset/VIGOR' #don't include the / at the end

        val_data= pd.read_csv(f'{data_path}/splits/VIGOR_test.csv')
        val_ds = VIGOR_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=hypm.num_workers)
#--------------------------------GAMa------------------------------------------
    elif(hypm.eval_db=="GAMa"):
        data_path = '/home/fahimul/Documents/Research/Dataset/GAMa' #don't include the / at the end

        val_data= pd.read_csv(f'{data_path}/split/gama_test.csv')
        val_ds = GAMa_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=hypm.num_workers)


        print(f'\nNumber of Validation data: {val_data.shape[0]}')

#--------------------------------OSV500k------------------------------------------
    elif(hypm.eval_db=="OSV500k"):
        data_path = '/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k' #don't include the / at the end

        # val_data= pd.read_csv(f'{data_path}/test.csv')
        val_data= pd.read_csv(f'{data_path}/test_5k.csv')
        # val_data= pd.read_csv(f'{data_path}/split_countrywise/{hypm.osv_cntcode}/test.csv')
        # val_data = val_data.sample(frac=0.5, random_state=42).reset_index(drop=True)
        # keep_upto = int(len(val_data) * 0.5)
        # val_data = val_data.iloc[:keep_upto]
        
        val_ds = OSV500k(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=hypm.num_workers)

#--------------------------------VIGOR_drone------------------------------------------
    elif(hypm.eval_db=="VIGOR_drone"):
        # data_path = '/home/fahimul/Documents/Research/Dataset/University1651_vigor' #don't include the / at the end
        data_path = '/home/fahimul/Documents/Research/Dataset/VIGOR' #don't include the / at the end


        val_data= pd.read_csv(f'{data_path}/drone/VIGOR_test_v2.csv')

        # keep last hypm.eval_percentage % of the data
        # keep_upto = int(len(val_data) * hypm.eval_percentage)
        # val_data = val_data.iloc[:keep_upto]

        # val_ds = VIGOR_Drone(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)
        val_ds = VIGOR_Drone_Gen(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=hypm.num_workers)

        #--------------------------------VIGOR_drone------------------------------------------



# ***********************************************************************************************************************************




    print("\nExtract Features:")
    # query_features, query_labels = predict(model=mdl, dataloader=val_loader_que, dev=dev, isQuery=True)
    # reference_features, reference_labels = predict(model = mdl, dataloader=val_loader_ref, dev=dev, isQuery=False) 
    query_features, reference_features, stdnt_features, angle_targ, labels = predict(model=mdl, dataloader=val_loader, dev=dev, isQuery=True)


    # print(f'Difference: {torch.sum(query_features-reference_features)}')

    print("Compute Scores:")
    r0 =  accuracy(query_features=query_features, reference_features=reference_features, query_labels=labels, topk=[1, 5, 10])
    # r0 =  accuracy(query_features=stdnt_features, reference_features=reference_features, query_labels=labels, topk=[1, 5, 10])
    print(f'Mine: {r0}') 

    # r1 = compute_threshold_accuracy(angles=angle_preds, targ=angle_targ, threshold_deg=hypm.thr_deg)
    r1 =  calculate_scores2(query_features, reference_features, labels, labels, step_size=1000, ranks=[1, 5, 10])
    # r1 =  calculate_scores2(stdnt_features, reference_features, labels, labels, step_size=1000, ranks=[1, 5, 10])
    print(f'Sample4Geo: {r1}')

    # r2 =  accuracy2(query_features=query_features, reference_features=reference_features, query_labels=labels, topk=[1, 5, 10])
    # print(f'Transgeo: {r2}')

    r3 = compute_topk(query_features=query_features, reference_features=reference_features)
    # r3 = compute_topk(query_features=stdnt_features, reference_features=reference_features)
    print(f'ChatGPT: {r3}')
    
    write_to_file(expID=hypm.expID, msg=f'Train_eval_epoch(Mine): {step+1} => ', content=r0)
    write_to_file(expID=hypm.expID, msg=f'Train_eval_epoch(Sam4Geo): {step+1} => ', content=r1)
    write_to_rank_file(expID=hypm.expID, step=step, row=r0)

    mdl.train()



def train(model, criterion, optimizer, train_loader, num_epochs=10, dev='cpu'):
    model.train()
    # scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.01, patience=2)
    # scheduler = LambdaLR(optimizer, lr_lambda)
    
    # ====  Mixed precision ====
    scaler = GradScaler(device=hypm.device, enabled=hypm.use_mixed_precision)
  
    # ====  ITM ====
    # ITC_ITM_criterion = qf_ITC_ITM(num_rand_sample=(hypm.batch_size))
    epoch_loss = []

    time_stamp()
    for epoch in range(num_epochs):
        # total_loss = 0.0
        print(f'Epoch#{epoch+1}')
        running_loss = []

        # if(epoch%10==0):
        #     train_step_eval(step=epoch, mdl=model, dev=dev)
        

        for i, (anchor, positive, negative, txt, anchor_ang, idx) in enumerate(tqdm(train_loader)):


            anchor, positive, negative, anchor_ang = anchor.to(dev), positive.to(dev), negative.to(dev), anchor_ang.to(dev).float().view(-1, 1)
            # anchor, positive, negative, cp0, cp1 = anchor.to(dev), positive.to(dev), negative.to(dev), cp0.to(dev).float().view(-1, 1), cp1.to(dev).float()
            # anchor, positive, negative = anchor.to(torch.float16), positive.to(torch.float16), negative.to(torch.float16)
            # print(anchor)
            # print(positive)
            # print(txt)
            with autocast(device_type='cuda', enabled=hypm.use_mixed_precision):
                anchor_embedding, positive_embedding, stdnt_embedding = model(q = anchor, r = positive, t = txt, isTrain = True, isQuery = True)
                # loss  = criterion(anchor_embedding, positive_embedding)
                # loss  = ITC_ITM_criterion(gnd_feat = anchor_embedding, sat_feat = positive_embedding)
                loss = positive_embedding.loss

            # anchor_embedding, blip2_loss, stdnt_embedding = model(q = anchor, r = positive, t = txt, isTrain = True, isQuery = True)

            # sat_gnd_loss, gnd_sat_loss, stdnt_embedding = model(q = anchor, r = positive, t = txt, isTrain = True, isQuery = True)


            # sin_x = torch.sin(anchor_ang)
            # cos_x = torch.cos(anchor_ang) 
            # sincos_targ = torch.cat([sin_x, cos_x], dim=1)
            #---------------------------------------------InfoNCE og------------------------------------------------------
            
            # loss, mean_p, mean_n  = criterion(anchor_embedding, positive_embedding)
            # loss  = criterion(anchor_embedding, positive_embedding)
            # loss2  = criterion(anchor_embedding, stdnt_embedding)
            # loss3  = criterion(stdnt_embedding, positive_embedding)

            # loss = loss1+loss2+loss3
 
            #--------------------------------------------------angle---------------------------------------------------
 
            # print(sincos_targ.shape)
            # print(angle_pred.shape)

            # criterion1 = criterion[0]
            # criterion2 = criterion[1]


            # loss = criterion(angle_pred, sincos_targ)
       
            #----------------------------------------------InfoNCE_2----------------------------------------------

            # if(hypm.use_neg_text):
            #     negative_embedding = negative_embedding.unsqueeze(0).repeat(anchor_embedding.shape[0], 1, 1) 
            # else:
            #     # negative_embedding_combine = create_neg_keys(P=negative_embedding)
            #     negative_embedding_combine = create_neg_keys_2(A=anchor_embedding, P=positive_embedding)
            #     # negative_embedding_combine = create_neg_keys_3(A=anchor_embedding, P=positive_embedding, NN=negative_embedding)


            # loss  = criterion(query= anchor_embedding, positive_key = positive_embedding, negative_keys = negative_embedding_combine)
 


            # loss = loss1+loss2
            #-----------------------------------------------------------------------------------------------------
            
            # anchor_embedding, positive_embedding = model(q = anchor, r = positive, isTrain = True, isQuery = True)
            # _, negative_embedding = model(q = anchor, r = negative, isTrain = True, isQuery = True)
            # loss  = criterion(anchor_embedding, positive_embedding, negative_embedding)
            # -----------------------------------------------------------------------------------------------------------

            # criterion_info = criterion[0]
            # criterion_mse = criterion[1]

            # loss_info  = criterion_info(anchor_embedding, positive_embedding)
            # loss_mse = criterion_mse(angle_pred, sincos_targ)

            # loss = loss_info+loss_mse

            # loss = sat_gnd_loss.loss + gnd_sat_loss.loss
            # -----------------------------------------------------------------------------------------------------------
            # ======== Step optimizer + scheduler ========
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            # scheduler.step()

            # loss.backward()
            # optimizer.step()
            # total_loss += loss.item()
            running_loss.append(loss.cpu().detach().numpy())
            # running_loss.append((loss1.cpu().detach().numpy())+(loss2.cpu().detach().numpy()))

            # print(f"Epoch {epoch+1}, Loss: {loss.item()}")
            optimizer.zero_grad()
        print(f"Epoch: {epoch+1}/{num_epochs} Loss: {np.mean(running_loss)}")
        epoch_loss.append(np.mean(running_loss))

        write_to_file(expID=hypm.expID, msg=f'Loss_on_epoch:{epoch+1}=>', content=np.mean(epoch_loss[-1]))

        # df_loss[epoch, "Loss"] = loss.cpu().detach().numpy()

        if hypm.train_eval_per_epoch and ((epoch+1) % hypm.train_eval_per_epoch == 0):
            train_step_eval(step=epoch, mdl=model, dev=dev)
            model.train()
        # ------------------------------------------------------------------
        # info_filepath = f'info/info_{hypm.expID}.txt'
        # with open(info_filepath, 'a') as file:
        #     file.write(f'\n**************Epoch: {epoch+1}**************\n')


        # ------------------------------------------------------------------
        hypm.preEmbed_batch_num=0
        hypm.preEmbed=1
    
        if hypm.save_weights:
            torch.save(model, f'model_weights/{hypm.expID}/model_tr.pth')
    
    time_stamp()
    
    return epoch_loss




def lr_lambda(step):
    if step < hypm.warmup_steps:
        return float(step) / float(max(1, hypm.warmup_steps))
    progress = float(step - hypm.warmup_steps) / float(max(1, hypm.total_steps - hypm.warmup_steps))
    return 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535)))