from datetime import datetime
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import time
# from torch.cuda.amp import autocast
import numpy as np
from GAMa_dataset import GAMa_dataset_cropped
from OSV500k_dataset import OSV500k
from VIGOR_dataset import VIGOR_dataset_cropped
from CVACT_dataset import CVACT_dataset_cropped
from CVUSA_dataset import CVUSA_dataset_cropped, CVUSA_Dataset_Eval
# from CVUSA_dataset import CVUSA_Dataset_Eval
from VIGOR_drone import VIGOR_Drone, VIGOR_Drone_Gen
from custom_models import ResNet, CLIP_model, Blip2_model
from losses import Contrastive_loss, SoftTripletBiLoss, InfoNCE, InfoNCE_2
from measure_metadata import measure_efficiency_osv500k
from models.clip_b32 import add_adapterQF
from train import train
from eval import calculate_scores2, predict, accuracy, calculate_scores, compute_threshold_accuracy
import torch.nn.functional as F
import copy
import math
# from pytorch_metric_learning import losses as LS
from helper_func import create_folders, get_rand_id, hyparam_info, save_exp, write_to_file, write_to_rank_file
from transformers import CLIPProcessor
from attributes import Configuration as hypm



transform = transforms.Compose([
    # transforms.Resize((224, 240)),
    # transforms.RandomCrop(224),
    transforms.ToTensor(),
    # transforms.Normalize(mean=[0.485, 0.456, 0.406], 
    #                      std=[0.229, 0.224, 0.225]),
])

def maybe_sample_dataframe(df, frac):
    if frac < 1.0:
        return df.sample(frac=frac, random_state=42).reset_index(drop=True)
    return df

cvusa_pre_t_weight = 69746228 
cvact_pre_t_weight = 70009299 
vigor_pre_t_weight = 70230707 #70159992
osc500k_pre_t_weight = 80131826 #73050931 # 69929952 # (73454633 for 40k train without saving weights)
gama_pre_t_weight = 70756281

#--------------------------------CVUSA------------------------------------------

if(hypm.dataset_nm=="CVUSA"):
    # data_path = '/media/fahimul/2B721C03261BDC8D/Research/datasets/CVUSA' #don't include the / at the end
    # data_path = '/home/fa947945/datasets/CVUSA_Cropped/CVUSA' #don't include the / at the end
    data_path = '/data/Research/Dataset/CVUSA_Cropped/CVUSA' #don't include the / at the end

    if(hypm.use_polar_map):
        train_data= pd.read_csv(f'{data_path}/splits/train-19zl_polar.csv', header=None)
    else:
        train_data= pd.read_csv(f'{data_path}/splits/train-19zl.csv', header=None)
        # train_data= pd.read_csv(f'{data_path}/splits/train-19zl_5.csv', header=None)
        # train_data= pd.read_csv(f'{data_path}/splits/train-19zl_30.csv', header=None)
        # train_data= pd.read_csv(f'{data_path}/splits/train-19zl_panos.csv', header=None)

    

    if(hypm.use_polar_map):
        val_data= pd.read_csv(f'{data_path}/splits/val-19zl_polar.csv', header=None)
    else:
        if(hypm.eval_file=='og'):
            val_data= pd.read_csv(f'{data_path}/splits/val-19zl.csv', header=None)
            # val_data= pd.read_csv(f'{data_path}/splits/val-19zl_3.csv', header=None)
        else:
            val_data= pd.read_csv(f'{data_path}/splits/val-19zl_train.csv', header=None)



    df_loss = pd.DataFrame(columns=['Loss'])



    train_ds = CVUSA_dataset_cropped(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    val_ds = CVUSA_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

    # val_que = CVUSA_Dataset_Eval(data_folder=data_path, split='val', img_type='query', transforms=transform)
    # val_ref = CVUSA_Dataset_Eval(data_folder=data_path, split='val', img_type='reference', transforms=transform)

    # hypm.latlong_csv = pd.read_csv(f"{data_path}/split_locations/all.csv")

    # tv_all = pd.read_csv(f"{data_path}/split_locations/tv_all.csv", header=None)
    # tv_all_ds = CVUSA_dataset_cropped(df = tv_all, path=data_path, transform=transform, train=False, lang=hypm.lang, TV=True)




#--------------------------------CVACT------------------------------------------
elif(hypm.dataset_nm=="CVACT"):
    data_path = '/home/fahimul/Documents/Research/Dataset/CVACT/ANU_data_small' #don't include the / at the end

    train_data= pd.read_csv(f'{data_path}/splits/CVACT_sm_train.csv')
    val_data= pd.read_csv(f'{data_path}/splits/CVACT_sm_val.csv')

    # train_data= pd.read_csv(f'{data_path}/splits/CVACT_sm_train_temp.csv')
    # val_data= pd.read_csv(f'{data_path}/splits/CVACT_sm_val_temp.csv')

    train_data = maybe_sample_dataframe(train_data, hypm.train_percentage)
    val_data = maybe_sample_dataframe(val_data, hypm.eval_percentage)

    #--------------------------------CVACT------------------------------------------
    train_ds = CVACT_dataset_cropped(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    val_ds = CVACT_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

#--------------------------------VIGOR------------------------------------------
elif(hypm.dataset_nm=="VIGOR"):
    data_path = '/home/fahimul/Documents/Research/Dataset/VIGOR' #don't include the / at the end

    train_data= pd.read_csv(f'{data_path}/splits/VIGOR_train.csv')
    val_data= pd.read_csv(f'{data_path}/splits/VIGOR_test.csv')

    # train_data= pd.read_csv(f'{data_path}/splits/VIGOR_train_temp.csv')
    # val_data= pd.read_csv(f'{data_path}/splits/VIGOR_test_10.csv')

    train_data = maybe_sample_dataframe(train_data, hypm.train_percentage)
    val_data = maybe_sample_dataframe(val_data, hypm.eval_percentage)

    #--------------------------------VIGOR------------------------------------------
    train_ds = VIGOR_dataset_cropped(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    val_ds = VIGOR_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

#--------------------------------GAMa------------------------------------------
elif(hypm.dataset_nm=="GAMa"):
    data_path = '/home/fahimul/Documents/Research/Dataset/GAMa' #don't include the / at the end

    train_data= pd.read_csv(f'{data_path}/split/gama_train.csv')
    val_data= pd.read_csv(f'{data_path}/split/gama_test.csv')

    train_data = maybe_sample_dataframe(train_data, hypm.train_percentage)
    val_data = maybe_sample_dataframe(val_data, hypm.eval_percentage)

    #--------------------------------GAMa------------------------------------------
    train_ds = GAMa_dataset_cropped(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    val_ds = GAMa_dataset_cropped(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

#--------------------------------OSV500k------------------------------------------
elif(hypm.dataset_nm=="OSV500k"):
    data_path = '/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k' #don't include the / at the end #OG
    # data_path = '/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k/split_countrywise/ar' #don't include the / at the end
    

    # train_data = pd.read_csv(f'{data_path}/train.csv')
    train_data = pd.read_csv(f'{data_path}/train_40k.csv')
    # train_data = pd.read_csv(f'{data_path}/split_countrywise/{hypm.osv_cntcode}/train.csv')
    # train_data = train_data.sample(frac=0.15, random_state=42).reset_index(drop=True) #frac=0.15
    
    # keep_upto = int(len(train_data) * 0.2)
    # train_data = train_data.iloc[:keep_upto]

    # val_data = pd.read_csv(f'{data_path}/test.csv')
    val_data = pd.read_csv(f'{data_path}/test_5k.csv')

    train_data = maybe_sample_dataframe(train_data, hypm.train_percentage)
    val_data = maybe_sample_dataframe(val_data, hypm.eval_percentage)
    # val_data = pd.read_csv(f'{data_path}/split_combine_countries/subset_1_countries.csv')
    # val_data = pd.read_csv(f'/home/fahimul/Documents/Research/Proj_worldDataset/csv/combine_countries/subset_1_countries.csv')

    # val_data = pd.read_csv(f'{data_path}/split_countrywise/{hypm.osv_cntcode}/test.csv')
    # val_data = val_data.sample(frac=0.005, random_state=42).reset_index(drop=True) #frac=0.5

    # if(hypm.eval_db=="CVUSA"):
    #     data_path_val = '/data/Research/Dataset/CVUSA_Cropped/CVUSA' #don't include the / at the end
    #     val_data= pd.read_csv(f'{data_path_val}/splits/val-19zl.csv', header=None)
    # elif(hypm.eval_db=="CVACT"):
    #     data_path_val = '/home/fahimul/Documents/Research/Dataset/CVACT/ANU_data_small' #don't include the / at the end
    #     val_data= pd.read_csv(f'{data_path_val}/splits/CVACT_sm_val.csv', header=None)
    # elif(hypm.eval_db=="VIGOR"):
    #     data_path_val = '/home/fahimul/Documents/Research/Dataset/VIGOR' #don't include the / at the end
    #     val_data= pd.read_csv(f'{data_path_val}/splits/VIGOR_test.csv', header=None)
    # elif(hypm.eval_db=="GAMa"):
    #     data_path_val = '/home/fahimul/Documents/Research/Dataset/GAMa' #don't include the / at the end
    #     val_data= pd.read_csv(f'{data_path_val}/split/gama_test.csv', header=None)
    # else:
    #     val_data = pd.read_csv(f'{data_path}/test.csv')
    #     val_data = val_data.sample(frac=0.5, random_state=42).reset_index(drop=True)
    
    #-- For country-wise subset evaluation, filter the train and val dataframes to only include rows from the specified country code ---
    

    # CO     27750
    # CL     24997
    # US     21923
    # CA     
    # PE     16623
    # RU     13783
    # cntry = "BO"
    # train_data = train_data[train_data["country"] == cntry].reset_index(drop=True)
    # val_data = val_data[val_data["country"] == cntry].reset_index(drop=True)




    #--------------------------------OSV500k------------------------------------------
    train_ds = OSV500k(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    val_ds = OSV500k(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

#--------------------------------VIGOR_drone------------------------------------------
elif(hypm.dataset_nm=="VIGOR_drone"):
    # data_path = '/home/fahimul/Documents/Research/Dataset/University1651_vigor' #don't include the / at the end
    data_path = '/home/fahimul/Documents/Research/Dataset/VIGOR' #don't include the / at the end


    train_data= pd.read_csv(f'{data_path}/drone/VIGOR_train_v2.csv')

    # keep last hypm.train_percentage % of the data
    # keep_upto = int(len(train_data) * hypm.train_percentage)
    # train_data = train_data.iloc[:keep_upto]

    val_data= pd.read_csv(f'{data_path}/drone/VIGOR_test_v2.csv')

    train_data = maybe_sample_dataframe(train_data, hypm.train_percentage)
    val_data = maybe_sample_dataframe(val_data, hypm.eval_percentage)

    # keep last hypm.eval_percentage % of the data
    # keep_upto = int(len(val_data) * hypm.eval_percentage)
    # val_data = val_data.iloc[:keep_upto]


    #--------------------------------VIGOR_drone------------------------------------------
    # train_ds = VIGOR_Drone(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    # val_ds = VIGOR_Drone(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)

    train_ds = VIGOR_Drone_Gen(df = train_data, path=data_path, transform=transform, train=True, lang=hypm.lang)
    val_ds = VIGOR_Drone_Gen(df = val_data, path=data_path, transform=transform, train=False, lang=hypm.lang)    

else:
    raise Exception('Dataset not found!!!')

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.backends.cudnn.benchmark = True
    embed_dim = 512
    lr = 0.000007
    batch_size = 32
    epochs = 100
    expID = get_rand_id()
    loss_margin = 1

    hypm.expID = expID
    torch.cuda.set_device(hypm.cuda_set_device)





    create_folders()
    # print(f"Device: {device}")


    if hypm.fast_mode:
        hypm.train_eval_per_epoch = 0
        hypm.epochs = min(hypm.epochs, 5)
        hypm.batch_size = max(hypm.batch_size, 32)
        print("Fast mode enabled: fewer epochs, larger batch, no intermediate eval")

    train_loader = DataLoader(
        train_ds,
        batch_size=hypm.batch_size,
        shuffle=True,
        num_workers=hypm.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=(hypm.num_workers > 0)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=hypm.batch_size,
        shuffle=False,
        num_workers=hypm.num_workers,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=(hypm.num_workers > 0)
    )
    # val_loader_ref = DataLoader(val_ref, batch_size=hypm.batch_size, shuffle=False)

    # **********************************Only for CVUSA*****************************************
    # tv_all_loader = DataLoader(tv_all_ds, batch_size=hypm.batch_size, shuffle=False)
    # ******************************************************************************************

    if hypm.save_weights:
        os.mkdir(f'model_weights/{hypm.expID}')

    # model = ResNet(emb_dim=embed_dim).to(device)
    # model_r = ResNet(emb_dim=embed_dim).to(device)
    # model_q = ResNet(emb_dim=embed_dim).to(device)

    # model = ResNet().to(device)
    # model = VIT().to(device)
    # ---------------------------------------------------------------
    # model = CLIP_model(embed_dim=hypm.embed_dim)
    model = Blip2_model(embed_dim=hypm.embed_dim)
    model = model.float()
    # print(model)


    # -------------------------------EVAL--------------------------------
    # model = torch.load(f'model_weights/{cvusa_pre_t_weight}/model_tr.pth', weights_only=False).to(hypm.device) #for CVUSA
    # model = torch.load(f'model_weights/{cvact_pre_t_weight}/model_tr.pth',  weights_only=False).to(hypm.device) #for CVACT
    # model = torch.load(f'model_weights/{vigor_pre_t_weight}/model_tr.pth',  weights_only=False).to(hypm.device) #for VIGOR
    # model = torch.load(f'model_weights/{osc500k_pre_t_weight}/model_tr.pth', weights_only=False).to(hypm.device) #for osc500k
    # model = torch.load(f'model_weights/{gama_pre_t_weight}/model_tr.pth',  weights_only=False).to(hypm.device) #for GAMa

    # model = add_adapterQF(model)

    # model = torch.load(f'model_weights/71376167/model_tr.pth',  weights_only=False).to(hypm.device)




    # torch.save(model, f'model_weights/{expID}/model_st.pth')
    

    # ---------------------------------------------------------------
    # criterion = TripletLoss(margin=loss_margin)
    # criterion = nn.TripletMarginLoss(margin=0.5)
  
    # criterion = SoftTripletBiLoss()
    # ----------------------------LOSS_OG-----------------------------------

    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=hypm.label_smoothing)
    criterion = InfoNCE(loss_function=loss_fn,
                            device=hypm.device,
                            )


    parameters = list(filter(lambda p: p.requires_grad, model.parameters()))
    # ---------------------------------MSE-------------------------------------
    # # criterion = nn.MSELoss()
    # criterion = InfoNCE_2()
    # # criterion=[criterion1,criterion2]


    # parameters = list(filter(lambda p: p.requires_grad, model.parameters()))

    
    # ----------------------------LOSS_InfoNCE_2-------------------------------

    # criterion = InfoNCE_2()


    # parameters = list(filter(lambda p: p.requires_grad, model.parameters()))
    
    # --------------------------InfoNCE and MSE--------------------------------

    # loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=hypm.label_smoothing)
    # criterionInfoNCE = InfoNCE(loss_function=loss_fn, device=hypm.device,)
    # criterionMSE = nn.MSELoss()

    # criterion = [criterionInfoNCE, criterionMSE]
    
    # angEmbed_params = list(model.ref.angle_embedder.parameters())
    # base_params = [p for n, p in model.named_parameters() if not n.startswith("ref.angle_embedder")]


    # -----------------------Param info----------------------------------------
    # print('\nTrainable Parameter Names: \n')
    # for name, param in model.named_parameters():
    #     if param.requires_grad:
    #         print(name)


    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable Parameters: {trainable_params:,}")
    
    # ---------------------------------------------------------------


    # optimizer = optim.Adam(parameters, lr=hypm.lr)
    # optimizer = optim.AdamW(parameters, lr=lr)
    # optimizer = optim.SGD(parameters, lr=hypm.lr)


    # optimizer = torch.optim.Adam([
    #     {'params': angEmbed_params, 'lr': 1e-4},
    #     {'params': base_params, 'lr': 1e-5}
    # ])

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        weight_decay=hypm.weight_decay
    )
    # ---------------------------------------------------------------


    
    print(f"CUDA device: {hypm.cuda_set_device}")    
    hyparam_info(emb_dim = hypm.embed_dim, 
                 loss_id = hypm.expID, 
                 ln_rate = hypm.lr, 
                 batch = hypm.batch_size, 
                 epc = hypm.epochs, 
                 ls_mrgn = hypm.loss_margin, 
                 trn_sz = train_data.shape[0],
                 val_sz= val_data.shape[0],
                 mdl_nm = model.modelName)
    
    save_exp(emb_dim=hypm.embed_dim, 
                loss_id=hypm.expID, 
                ln_rate=hypm.lr, 
                batch=hypm.batch_size, 
                epc=hypm.epochs, 
                ls_mrgn=hypm.loss_margin,
                lbl_sm=hypm.label_smoothing,
                dt_nm=hypm.dataset_nm, 
                trn_sz=train_data.shape[0],
                val_sz= val_data.shape[0],
                mdl_nm=hypm.v_pretrain_weight,
                msg= hypm.msg,
                adp_nm=hypm.v_adapter_id)
    

    # for key, value in vars(hypm).items():
    #     if not key.startswith("__"):  # Exclude built-in attributes
    #         print(f"{key}: {value}")
    #         write_to_file(expID=hypm.expID, msg=f'{key}: ', content=f'{value}')
        # --------------------------------------------------Measure Computation Time-----------------------------------------------
    # results = measure_efficiency_osv500k(
    #     model=model,
    #     dataloader=val_loader,
    #     device="cuda",
    #     warmup_batches=10,
    #     measure_batches=50,
    # )

    # for k, v in results.items():
    #     print(f"{k}: {v:.4f}")

        
    # print(results)

# --------------------------------------------------------------------------------------------------------------------------
    
    # ***************************************Training************************************************
    if(hypm.test_only==False):
        write_to_file(expID=hypm.expID, msg=f'Hyperparameter info: ', content=datetime.now())
        write_to_file(expID=hypm.expID, msg="Trainable Parameters: ", content=f'{trainable_params:,}\n')
        write_to_file(expID=hypm.expID, msg="device ID: ", content=f'{hypm.cuda_set_device}\n')


        print("Training Start")
        all_loses = train(model, criterion, optimizer, train_loader, num_epochs=hypm.epochs, dev=hypm.device)
        df_loss = pd.DataFrame({'Loss': all_loses})
        df_loss.to_csv(f'losses/losses_{hypm.expID}.csv')

        write_to_file(expID=hypm.expID, msg=f'End of training: ', content=datetime.now())
    else:
        print("Test only mode enabled: skipping training")
    # ***********************************************************************************************


    print("\nExtract Features:")
    # query_features, reference_features, labels = predict(model=model, dataloader=val_loader, dev=hypm.device, isQuery=True)
    # reference_features, reference_labels = predict(model = model, dataloader=val_loader_ref, dev=hypm.device, isQuery=False)
    query_features, reference_features, angle_preds, angle_targ, labels = predict(model=model, dataloader=val_loader, dev=hypm.device, isQuery=True)
    # print('TV_all Extract Features')
    # tv_query_features, tv_reference_features, labels = predict(model=model, dataloader=tv_all_loader, dev=hypm.device, isQuery=True)
     
    # torch.save(query_features, "pre_comp_weights/query_features_5k.pt")
    # torch.save(reference_features, "pre_comp_weights/reference_features_5k.pt")

    # print(query_features.shape)

    print("Compute Scores:")
    # r1 =  calculate_scores(query_features, reference_features, query_labels, reference_labels, step_size=1000, ranks=[1, 5, 10])
    # r1 =  calculate_scores2(query_features, reference_features, labels, labels, step_size=1000, ranks=[1, 5, 10])
    r1 =  accuracy(query_features=query_features, reference_features=reference_features, query_labels=labels, topk=[1, 5, 10])
    # r1 = compute_threshold_accuracy(angles=angle_preds, targ=angle_targ, threshold_deg=hypm.thr_deg)
    # r5_country =  accuracy_with_country(query_features=query_features, reference_features=reference_features, query_labels=labels, topk=[1, 5, 10])
    # print(r5_country)


    # latlong distance_calculation
    # r1 =  accuracy(query_features=query_features, reference_features=reference_features, query_labels=labels, topk=[1, 5, 10], tv_all_reference_features=tv_reference_features)

    print(f'{r1}\n') 

    write_to_file(expID=hypm.expID, msg=f'Final eval: ', content=r1)
    # write_to_rank_file(expID=hypm.expID, step=hypm.epochs, row=r1)
    # write_to_rank_file(expID=hypm.expID, step=hypm.epochs, row=r1)




    if hypm.save_weights:
        torch.save(model, f'model_weights/{hypm.expID}/model_tr.pth')
    





    torch.cuda.empty_cache()
        






if __name__ == '__main__':
    main()
