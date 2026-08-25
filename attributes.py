import torch
from helper_func import get_rand_id

# openai/clip-vit-base-patch32
# openai/clip-vit-large-patch14
# microsoft/swin-base-patch4-window7-224
# Salesforce/blip2-opt-2.7b


class Configuration:
    # Model
    model_name: str = '--'
    v_pretrain_weight: str = 'openai/clip-vit-large-patch14'
    t_pretrain_weight: str = 'openai/clip-vit-large-patch14'

    expID = -1
    embed_dim: int = 256 #CLS:512 or 768, patch:1024, or 384
    save_weights = True
   
    # Adapters
    v_adapter_id = "ybelkada/opt-350m-lora"
    t_adapter_id = "ybelkada/opt-350m-lora"
    v_use_adapter = False
    t_use_adapter = False
    use_ptrain_adapter = False
    qf_adapter = False

    # Training
    epochs: int = 20
    lr = 0.0003
    weight_decay = 0.05
    warmup_steps = 1000
    total_steps = 200000 
    batch_size: int = 128
    lang_with: str = 'sat' # 'sat' or 'None'
    use_mixed_precision = True
    temperature = 0.07
    train_percentage = 1.0
    fast_mode = False


    #Eval
    eval_file = "og" #og or train
    train_eval_per_epoch = 6
    eval_percentage = 1.0
    test_only = False

    # Data
    dataset_nm = "OSV500k" #CVUSA or #CVACT or #VIGOR or #GAMa or #OSV500k or #VIGOR_drone
    eval_db = "OSV500k"
    lang = 'T1' # T1, T2 or T3
    use_neg_text = False
    thr_deg = 30
    use_polar_map = False
    num_workers = 8
    osv_cntcode = ""

    # Loss
    loss_margin = 1 # TripletMarginLoss
    label_smoothing=0.5 # Contrastive Loss

    # Device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cuda_set_device = 0
    #others
    msg: str = f'Test DB: {eval_db}, Polarmap: {use_polar_map}, v_adp: {v_use_adapter}, \n \
                t_adp: {t_use_adapter}, pretrn_adp: {use_ptrain_adapter} \n \
                osv_cntcode: {osv_cntcode}\n D10 Extended version: Filter Country'
    latlong_csv = ''

    preEmbed = 0 #0=no embeded exsist, 1=embeded exsist
    preEmbed_batch_num = 0
    # xq_list = []
    # xr_list = []







