import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Dataset
import numpy as np
from torchvision.models import resnet18, resnet50, ResNet18_Weights, ResNet50_Weights, vit_b_16, ViT_B_16_Weights
# from vit_pytorch import ViT
from models.clip_b32 import *
from models.custom_qformer import DualCrossQFormer
from transformers import AutoTokenizer, AutoProcessor
import clip
# from lavis.models import load_model_and_preprocess
import copy
from attributes import Configuration as hypm





# Define the ResNet model
class ResNet(nn.Module):
    def __init__(self, emb_dim = 512):
        super(ResNet, self).__init__()
        self.modelName = 'ResNet18'
        self.q_net = resnet18(ResNet18_Weights.IMAGENET1K_V1)
        self.ref_net = resnet18(ResNet18_Weights.IMAGENET1K_V1)
        # for param in self.q_net.parameters():
        #     param.requires_grad = False
        # for param in self.ref_net.parameters():
        #     param.requires_grad = False
        self.resnet_output = self.q_net.fc.out_features
        # self.fc_q = nn.Linear(self.resnet_output, emb_dim)
        # self.fc_r = nn.Linear(self.resnet_output, emb_dim)
        # self.sigmoid = nn.Sigmoid()





    def forward(self, q, r, isTrain = True, isQuery = True):
        xq = self.q_net(q)
        # xq = self.fc_q(xq)
        # xq = torch.sigmoid(xq)

        xr = self.ref_net(r)
        # xr = self.fc_r(xr)
        # xr = torch.sigmoid(xr)
        
        if isTrain:
            # print(f'dukse train')
            return xq, xr
            # return self.query.encode_image(q), self.ref.encode_image(r)
        else:
            if isQuery:
                # print(f'dukse query')
                return xq
                # return self.query.encode_image(q)
            else:
                # print(f'dukse ref')
                return xr
                # return self.ref.encode_image(r)

    



class ResNet2(nn.Module):
    def __init__(self, emb_dim):
        super(ResNet2, self).__init__()
        self.modelName = 'ResNet18'
        self.net = resnet18()



    def forward(self, img):
        return self.net(img)


# # Define the VIT model
# class VIT(nn.Module):
#     def __init__(self):
#         super(VIT, self).__init__()
#         self.modelName = 'VIT'
#         self.query = ViT(
#             image_size = 256,
#             patch_size = 32,
#             num_classes = 512,
#             dim = 1024,
#             depth = 6,
#             heads = 16,
#             mlp_dim = 2048,
#             dropout = 0.1,
#             emb_dropout = 0.1
#             )
#         self.ref = ViT(
#             image_size = 256,
#             patch_size = 32,
#             num_classes = 512,
#             dim = 1024,
#             depth = 6,
#             heads = 16,
#             mlp_dim = 2048,
#             dropout = 0.1,
#             emb_dropout = 0.1
#             )



#     def forward(self, q, r, isTrain = True, isQuery = True):
#         if isTrain:
#             return self.query(q), self.ref(r)
#         else:
#             if isQuery:
#                 return self.query(q)
#             else:
#                 return self.ref(r)




# Define the Hugging face CLIP model
class CLIP_model(nn.Module):
    def __init__(self, embed_dim):
        super(CLIP_model, self).__init__()
        self.modelName = 'CLIP'
        self.device = hypm.device
        self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
        self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)


#-----------------------OG-ViT--------------------------
        self.query = getClipVisionModel()
        # for param in self.query.parameters():
        #     param.requires_grad = False

        self.ref = getClipVisionModel()
        # for param in self.ref.parameters():
        #     param.requires_grad = False
        # self.angleFinder = getResnetModel()
        self.seqlayers = getSeqLinLayers(input_dim=(2*hypm.embed_dim), num_layers=5, output_dim=2)
        
        # self.text = getClipTextModel()
        # for param in self.text.parameters():
        #     param.requires_grad = False

#-----------------------Res50------------------------
        # self.query = getClipVisionModelRN()
        # self.ref = getClipVisionModelRN()
        # self.text = getClipTextModelRN()

#-----------------------OG-EVA--------------------------
        # self.query = getClipVisionModelEVA()
        # # for param in self.query.parameters():
        # #     param.requires_grad = False

        # self.ref = getClipVisionModelEVA()
        # # for param in self.ref.parameters():
        # #     param.requires_grad = False

        # self.text = getClipTextModel()
        # # for param in self.text.parameters():
        # #     param.requires_grad = False
#------------------------Swin---------------------------

        # self.query = getSwinModel()
        # # for param in self.query.parameters():
        # #     param.requires_grad = False

        # self.ref = getSwinModel()
        # # for param in self.ref.parameters():
        # #     param.requires_grad = False

        # self.text = getClipTextModel()
        # # for param in self.text.parameters():
        # #     param.requires_grad = False
#------------------------------------------------------




        # self.norm_shape = self.query.vision_model.post_layernorm.normalized_shape[0]
        

# -------------------------------------------og---------------------------------------------------------------------------       
        # self.vis_embed_shape = self.query.visual_projection.out_features #og
        # self.txt_embed_shape = self.text.text_projection.out_features

# -------------------------------------------Res50---------------------------------------------------------------------------
        # self.vis_embed_shape = 512
        # self.txt_embed_shape = 512

# -------------------------------------------og-EVA---------------------------------------------------------------------------       
        # self.vis_embed_shape = hypm.embed_dim
        # self.txt_embed_shape = self.text.text_projection.out_features

# --------------------------------------------Swin--------------------------------------------------------------------------
        # self.vis_embed_shape = hypm.embed_dim #og
        # self.txt_embed_shape = self.text.text_projection.out_features

# ----------------------------------------------------------------------------------------------------------------------


        # self.mlp_txt = nn.Linear(self.vis_embed_shape + self.txt_embed_shape, embed_dim).to(device=self.device) #concat

        # self.vis_sat_L1 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_gnd_L1 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.txt_gnd_L1 = nn.Linear(embed_dim, embed_dim).to(device=self.device)



        # self.vis_txt_L1 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L2 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L3 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L4 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L5 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L6 = nn.Linear(embed_dim, embed_dim).to(device=self.device)



        # self.vis_L1 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L2 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L3 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L4 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L5 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L6 = nn.Linear(embed_dim, embed_dim).to(device=self.device)

# ----------------------------------------------patch------------------------------------------------------------------------
        # self.patch_temp_q = nn.Linear(1792, embed_dim).to(device=self.device) #patch
        # self.patch_temp_r = nn.Linear(1792, embed_dim).to(device=self.device) #patch


# ----------------------------------------------Cross Attention------------------------------------------------------------------------
        
        # self.mlp_txt = getCrossAttention(dim_in=self.vis_embed_shape, d_out_v=self.vis_embed_shape).to(device=self.device) #cross-atten
# ----------------------------------------------encoder------------------------------------------------------------------------

        # self.trnfr_encoder_1 = torch.nn.TransformerEncoderLayer(embed_dim, 3, 2024, 0.1).to(device=self.device)
        # self.trnfr_encoder_2 = torch.nn.TransformerEncoderLayer(embed_dim, 3, 2024, 0.1).to(device=self.device)

        # self.trnfr_encoder_1 = getTransformerEncoder(dim_in = embed_dim).to(device=self.device)
        # self.trnfr_encoder_2 = getTransformerEncoder(dim_in = embed_dim).to(device=self.device)






    def get_vision_embeddings(self, imgs, isQ=True):
        # Preprocess the images
        temp_dic = {'pixel_values':imgs}
        # temp_dic = self.processor(images=imgs, return_tensors="pt")

        # Use the CLIP model to get vision embeddings
        
        # with torch.no_grad():
        # #------------------------og-------------------------------------
        if isQ:
            outputs = self.query(imgs)
        else:
            outputs = self.ref(imgs)
        image_embeds = outputs.image_embeds                           #returns (b, 512 or 768)

        # print(outputs.last_hidden_state.shape)
        # image_embeds=outputs.last_hidden_state.unsqueeze(1)             #returns (b,257,1024)
        # pooled_output = outputs.pooler_output  # pooled CLS states
        # #-------------------------patch + img_embeds------------------
        # if isQ:
        #     outputs = self.query(imgs)
        #     image_embeds = outputs.image_embeds

        #     outputs_patch = self.query.vision_model.embeddings(imgs)
        #     patch_only_embeddings = outputs_patch[:, 1:, :]
        #     average_patch_embedding = patch_only_embeddings.mean(dim=1)

        #     image_embeds = torch.cat((image_embeds, average_patch_embedding),1)
        #     image_embeds = self.patch_temp_q(image_embeds)
 
        # else:
        #     outputs = self.ref(imgs)
        #     image_embeds = outputs.image_embeds

        #     outputs_patch = self.ref.vision_model.embeddings(imgs)
        #     patch_only_embeddings = outputs_patch[:, 1:, :]
        #     average_patch_embedding = patch_only_embeddings.mean(dim=1)

        #     image_embeds = torch.cat((image_embeds, average_patch_embedding),1)
        #     image_embeds = self.patch_temp_r(image_embeds)

        #-------------------------patch------------------
        # if isQ:
        #     outputs = self.query(imgs)
        #     image_last_hidden_state = outputs.last_hidden_state
        #     image_embeds = image_last_hidden_state.mean(dim=1)

 
 
        # else:
        #     outputs = self.ref(imgs)
        #     image_last_hidden_state = outputs.last_hidden_state
        #     image_embeds = image_last_hidden_state.mean(dim=1)

        #--------------------------Res50----------------------------

        # if isQ:
        #     outputs = self.query(imgs)
 
        # else:
        #     outputs = self.ref(imgs)
        # image_embeds = outputs
        # image_embeds = image_embeds.to(torch.float32) 

        # #------------------------og-EVA-------------------------------------
        # if isQ:
        #     outputs = self.query(imgs)
 
        # else:
        #     outputs = self.ref(imgs)
        # image_embeds = outputs
          
        #---------------------------Swin--------------------------------
        # if isQ:
        #     outputs = self.query(imgs)
 
        # else:
        #     outputs = self.ref(imgs)
        # # last_hidden_state = outputs.last_hidden_state
        # # pooled_output = outputs.pooler_output  # pooled CLS states
        # image_embeds = outputs.logits
        
        
        
        return image_embeds
    
    def get_text_embeddings(self, txt):
        #--------------------------OG----------------------------
        txt = self.tokenizer(txt, padding=True, truncation=True, return_tensors="pt", max_length=77)
        txt.to(device=self.device)
        outputs = self.text(**txt)
        text_embeds = outputs.text_embeds
        #--------------------------Res50----------------------------
        # txt = clip.tokenize(txt, context_length=77, truncate=True)
        # txt = txt.to(device=self.device)
        # outputs = self.text(txt)
        # text_embeds = outputs
        # text_embeds = text_embeds.to(torch.float32)           
        #-----------------------------------------------------------

        return text_embeds


    def forward(self, q, r, t, isTrain = True, isQuery = True):
        xq = self.get_vision_embeddings(imgs = q, isQ = True )
        xr = self.get_vision_embeddings(imgs = r, isQ = False )
        
        # if(hypm.preEmbed==0 and isTrain):
        #     # print('save tensor')
        #     xq = self.get_vision_embeddings(imgs = q, isQ = True )
        #     xr = self.get_vision_embeddings(imgs = r, isQ = False )
        #     # -------------------------------version1---------------------------------------
        #     # preEmbed_path = 'preEmbed'
        #     # xq_fileName = f'xq_{hypm.preEmbed_batch_num}.pt'
        #     # xr_fileName = f'xr_{hypm.preEmbed_batch_num}.pt'

        #     # torch.save(xq, f'{preEmbed_path}/{xq_fileName}')
        #     # torch.save(xr, f'{preEmbed_path}/{xr_fileName}')
        #     # -------------------------------version2---------------------------------------
        #     hypm.xq_list.append(xq)
        #     hypm.xr_list.append(xr)

        #     hypm.preEmbed_batch_num=hypm.preEmbed_batch_num+1

        # elif(hypm.preEmbed==1 and isTrain):
        #     # print('load tensor')
        #     # -------------------------------version1---------------------------------------
        #     # preEmbed_path = 'preEmbed'
        #     # xq_fileName = f'xq_{hypm.preEmbed_batch_num}.pt'
        #     # xr_fileName = f'xr_{hypm.preEmbed_batch_num}.pt'
        #     # xq = torch.load(f'{preEmbed_path}/{xq_fileName}')
        #     # xr = torch.load(f'{preEmbed_path}/{xr_fileName}')
        #     # -------------------------------version2---------------------------------------
        #     xq = hypm.xq_list[hypm.preEmbed_batch_num]
        #     xr = hypm.xr_list[hypm.preEmbed_batch_num]

        #     hypm.preEmbed_batch_num=hypm.preEmbed_batch_num+1

        # else:
        #     # print('else tensor')
        #     xq = self.get_vision_embeddings(imgs = q, isQ = True )
        #     xr = self.get_vision_embeddings(imgs = r, isQ = False )




        if (hypm.lang_with=='sat'):
            # xlt = xq+xr
            xlt = torch.cat([xq, xr], dim=1)
            # xlt = xlt.view(hypm.batch_size, 1, 32, 32) 

            xlt = self.seqlayers(xlt)




# -----------------------Using angle -180 to 180 and side 0 or 1------------------------------------
            # xlt_raio = xlt[:,0]/(xlt[:,1]+1e-8)
            # xlt_side = xlt[:,2]
            # ##classic normalize
            # # XLT_min = xlt_raio.min()
            # # XLT_max = xlt_raio.max()
            # # XLT_norm = (xlt_raio - XLT_min) / (XLT_max - XLT_min + 1e-8)  # [0, 1]
            
            # # xlt = (XLT_norm * 2) - 1

            # ##sigmoid normalize
            # xlt = (2 * torch.sigmoid(xlt_raio)) - 1
            # xlt = torch.arccos(xlt)
            # # print(xlt)
            # xlt_side = torch.sigmoid(xlt_side).float()
# --------------------------Using sin cos ---------------------------------


# -----------------------------------------------------------
            # xlt = self.vis_txt_L1(xlt)
            # xlt = self.vis_txt_L2(xlt)
            # xlt = self.vis_txt_L3(xlt)
            # xlt = self.vis_txt_L4(xlt)
            # xlt = self.vis_txt_L5(xlt)
            # xlt = self.vis_txt_L6(xlt)



            # xq = self.vis_L1(xq)
            # xq = self.vis_L2(xq)
            # xq = self.vis_L3(xq)
            # xq = self.vis_L4(xq)
            # xq = self.vis_L5(xq)
            # xq = self.vis_L6(xq)


            # xlt_n = self.vis_txt_L1(xlt_n)
            # xlt_n = self.vis_txt_L2(xlt_n)
            # xlt_n = self.vis_txt_L3(xlt_n)





   
            if(hypm.use_neg_text):
                return xq, xr, xlt, 
            else:
                return xq, xr, xlt, 
        else:
            # xr = self.vis_txt_L1(xr)
            # xr = self.vis_txt_L2(xr)
            # xr = self.vis_txt_L3(xr)

            # xq = self.vis_L1(xq)
            # xq = self.vis_L2(xq)
            # xq = self.vis_L3(xq)

            return xq, xr, xlt
        

######################################################################################################################################################################
######################################################################################################################################################################
######################################################################################################################################################################
######################################################################################################################################################################
######################################################################################################################################################################
######################################################################################################################################################################
######################################################################################################################################################################



class Blip2_model(nn.Module):
    def __init__(self, embed_dim):
        super(Blip2_model, self).__init__()
        self.modelName = 'Blip2'
        self.device = hypm.device
        # self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
        # self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)


#-----------------------OG-ViT--------------------------
        # self.query = getBlip2Model()
        # for param in self.query.parameters():
        #     param.requires_grad = False

        # self.ref = getBlip2Model()
        # for param in self.ref.parameters():
        #     param.requires_grad = False
    


        self.query, self.ref = getBlip2Qformer()
        # self.resnetStdnt = getDualResNet50(pretrained=False, output_dim=hypm.embed_dim).to(hypm.device) 
 
        # self.sat_vis, self.sat_qf = getBlip2Qformer()
        # self.gnd_vis, self.gnd_qf = getBlip2Qformer()

        
# -------------------------------------------Custom Qformer---------------------------------------------------------------       
        # qf_num_heads=8
        # qf_num_layers=4
        # qf_num_queries_A=32
        # qf_num_queries_B=32
        # qf_input_dim = hypm.embed_dim

        # self.vis_model = getClipVisionModel()
        # self.lin_proj = EmbedBalancer(1024, hypm.embed_dim).to(device=hypm.device)


        # self.vis_model_gnd = getClipVisionModel()
        # self.vis_model_sat = getClipVisionModel()
        
        # self.c_qformer = DualCrossQFormer(dim=qf_input_dim, 
        #                                   num_heads=qf_num_heads, 
        #                                   num_layers=qf_num_layers, 
        #                                   num_queries_A=qf_num_queries_A, 
        #                                   num_queries_B=qf_num_queries_B,
        #                                   mlp_ratio=4.0,
        #                                   dropout=0.1).to(hypm.device) 


# -------------------------------------------og---------------------------------------------------------------------------       
        # self.vis_embed_shape = 1408
        qformer_embed_shape = 768

        # self.seqlayers = getSeqLinLayers(input_dim=qformer_embed_shape, num_layers=5, output_dim=2)
        self.emblnc_train = EmbedBalancer(1408, 256).to(device=hypm.device)
        self.emblnc_test = EmbedBalancer(1408, 768).to(device=hypm.device)


        # self.vis_txt_L1 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L2 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L3 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L4 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L5 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_txt_L6 = nn.Linear(embed_dim, embed_dim).to(device=self.device)



        # self.vis_L1 = nn.Linear(1408, 768).to(device=self.device)
        # self.vis_L2 = nn.Linear(1196, 984).to(device=self.device)
        # self.vis_L3 = nn.Linear(984, 768).to(device=self.device)
        # self.vis_L4 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L5 = nn.Linear(embed_dim, embed_dim).to(device=self.device)
        # self.vis_L6 = nn.Linear(embed_dim, embed_dim).to(device=self.device)





    def get_vision_embeddings(self, imgs):
  
        # #------------------------OG-------------------------------------
        # img_inputs = self.processor(images=imgs,do_rescale=False, return_tensors="pt").to(hypm.device)
        # outputs = self.query.get_image_features(**img_inputs)
 
        # last_hidden_state = outputs.last_hidden_state
        # pooled_output = outputs.pooler_output  # pooled CLS states
        # image_embeds = outputs.pooler_output

        # #------------------------OG-------------------------------------

        outputs = self.query(imgs)

        # #------------------------Blip img encoder-------------------------------------
        image_embeds = outputs
        # #------------------------With CLip-------------------------------------
        # image_embeds = outputs.last_hidden_state

        return image_embeds
    


    def get_qformer_embeddings(self, imgs, txt):
        #--------------------------OG----------------------------
        # inputs = self.processor(images=imgs, text=txt, padding=True, truncation=True, max_length=77, do_rescale=False, return_tensors="pt").to(hypm.device)
        # outputs = self.query(**inputs)
        # qformer_embeds = outputs.qformer_outputs.pooler_output
   

        # return qformer_embeds
        captions = list(txt)
     
        #----------------------Custom lavis lib--------------------------
        # img_inputs = self.processor(images=imgs,do_rescale=False, return_tensors="pt").to(hypm.device)
        # inputs = img_inputs.pixel_values
        imgs = imgs.half().to(hypm.device)
        qformer_inputs = {"image": imgs, "text_input": captions}

        qformer_output = self.ref.extract_features(qformer_inputs)

        # qformer_embeds = qformer_output.multimodal_embeds.mean(dim=1) 

        return qformer_output.multimodal_embeds



    def get_qformer_embeddings2(self, img1, img2):     
        #----------------------Custom lavis lib--------------------------
        # img_inputs = self.processor(images=imgs,do_rescale=False, return_tensors="pt").to(hypm.device)
        # inputs = img_inputs.pixel_values
        btch_size = img1.shape[0]
        captions = ['null' for i in range(btch_size)]
        img1 = img1.half().to(hypm.device)
        qformer_inputs = {"image": img1, "text_input": captions, "image2": img2}

        qformer_output, sinxcosx = self.ref.extract_features(qformer_inputs, mode="multimodal")

        # qformer_embeds = qformer_output.multimodal_embeds.mean(dim=1) 
        return qformer_output.multimodal_embeds, sinxcosx
    
    def get_qformer_embeddings3(self, img1, txt, img2, isTrain):     
        #----------------------Custom lavis lib--------------------------
        # img_inputs = self.processor(images=imgs,do_rescale=False, return_tensors="pt").to(hypm.device)
        # inputs = img_inputs.pixel_values
        captions = list(txt)
        # btch_size = img1.shape[0]
        # captions = ['null' for i in range(btch_size)]
        # img1 = img1.half().to(hypm.device)
        qformer_inputs = {"image": img1, "text_input": captions, "image2": img2}
        
        if isTrain:
            qformer_output = self.ref(qformer_inputs)
            return qformer_output
        else:
            qformer_output = self.ref.extract_features(qformer_inputs, mode="multimodal")
            return qformer_output.multimodal_embeds

        # qformer_embeds = qformer_output.multimodal_embeds.mean(dim=1) 


    def get_qformer_embeddings4(self, sat_img, txt, gnd_img, isTrain):     

        btch_size = sat_img.shape[0]
        captions = ['null' for i in range(btch_size)]
        # img1 = img1.half().to(hypm.device)
        # #------------------------Blip img encoder-------------------------------------
        sat_outputs = self.sat_vis(sat_img)
        gnd_outputs = self.gnd_vis(gnd_img)


        sat_image_embeds = sat_outputs
        gnd_image_embeds = gnd_outputs

        if isTrain:
            sat_image_embeds = self.emblnc_train(sat_image_embeds)
            gnd_image_embeds = self.emblnc_train(gnd_image_embeds)

            

        sat_gnd_qformer_inputs = {"image": sat_img, "text_input": captions, "image2": gnd_image_embeds}
        gnd_sat_qformer_inputs = {"image": gnd_img, "text_input": captions, "image2": sat_image_embeds}

        
        if isTrain:
            sat_gnd_qformer_output = self.sat_qf(sat_gnd_qformer_inputs)
            gnd_sat_qformer_output = self.gnd_qf(gnd_sat_qformer_inputs)
            return sat_gnd_qformer_output, gnd_sat_qformer_output
        else:
            sat_gnd_qformer_output = self.sat_qf.extract_features(sat_gnd_qformer_inputs, mode="multimodal")
            gnd_sat_qformer_output = self.gnd_qf.extract_features(gnd_sat_qformer_inputs, mode="multimodal")
            return sat_gnd_qformer_output.multimodal_embeds, gnd_sat_qformer_output.multimodal_embeds


    # def get_qformer_embeddings5(self, sat_img, gnd_img, isTrain):
        
        # gnd_vis_output = self.vis_model(gnd_img) 
        # sat_vis_output = self.vis_model(sat_img) 

        # gnd_vis_output = self.vis_model_gnd(gnd_img) 
        # sat_vis_output = self.vis_model_sat(sat_img) 

        # gnd_image_embeds = self.lin_proj(gnd_vis_output.last_hidden_state)
        # sat_image_embeds = self.lin_proj(sat_vis_output.last_hidden_state)

        # A == ground image
        # B == satellite image

        # qf_output = self.c_qformer(img_feats_A = gnd_image_embeds, img_feats_B = sat_image_embeds)
        
        # return qf_output
        # return gnd_vis_output, sat_vis_output 
        
    
    def get_qformer_embeddings6(self, img1, txt, img2, isTrain):     
        #----------------------Custom lavis lib--------------------------
        # img2_embed = self.query(img2)
        # img_inputs = self.processor(images=imgs,do_rescale=False, return_tensors="pt").to(hypm.device)
        # inputs = img_inputs.pixel_values
        # captions = list(txt)
        btch_size = img1.shape[0]
        captions = ['null' for i in range(btch_size)]
        # img1 = img1.half().to(hypm.device)
        qformer_inputs = {"image": img1, "text_input": captions, "image2": img2}
        
        if isTrain:
            qformer_output = self.ref(qformer_inputs)
            return qformer_output
        else:
            # qformer_output, qformer_output2 = self.ref.extract_features(qformer_inputs, mode="image")
            # return qformer_output.image_embeds_proj, qformer_output2.image_embeds_proj
            qformer_output, qformer_output2 = self.ref.extract_features(qformer_inputs, mode="image")
            return qformer_output.image_embeds, qformer_output2.image_embeds

        # qformer_embeds = qformer_output.multimodal_embeds.mean(dim=1) 


    def forward(self, q, r, t, isTrain = True, isQuery = True):
        # xq = self.get_vision_embeddings(imgs = q) #[32, 257, 1408]
        # xr = self.get_qformer_embeddings(imgs = r, txt = t) #[32, 32, 768]
        # xr, sinxcosx = self.get_qformer_embeddings2(img1 = r, img2 = xq) #[32, 32, 768]
        # if isTrain:
        #     xq = self.emblnc_train(xq)
        # else:
        #     xq = self.emblnc_test(xq)
        # xr = self.get_qformer_embeddings3(img1 = r, txt = t, img2 = xq, isTrain=isTrain) #[32, 32, 768]
        # x_sat_gnd, x_gnd_sat = self.get_qformer_embeddings4(sat_img = r, txt = t, gnd_img = q, isTrain=isTrain) 

        # x_qf_output = self.get_qformer_embeddings5(sat_img = r, gnd_img = q, isTrain=isTrain)

        # x_qf_output = self.get_qformer_embeddings5(sat_img = r, gnd_img = q, isTrain=isTrain) 


        xr, xq = self.get_qformer_embeddings6(img1 = r, txt = t, img2 = q, isTrain=isTrain) #[32, 32, 768]



        # xst = self.resnetStdnt(img1=q, img2=r)
        # if not isTrain:
        #     xq = self.emblnc_test(xq)
        #     xq = xq[:, 0, :]
        #     xr = xr[:, 0, :]


            # x_sat_gnd = self.emblnc_test(x_sat_gnd)
            # x_gnd_sat = self.emblnc_test(x_gnd_sat)

            # x_sat_gnd = x_sat_gnd[:, 0, :]
            # x_gnd_sat = x_gnd_sat[:, 0, :]

        if (hypm.lang_with=='sat'):
            # xlt = xr[:, 0, :]
            # xlt = xr.mean(dim=1)
            # xlt = torch.cat([xq.mean(dim=1), xr.mean(dim=1)], dim=1)
            # xlt = self.emblnc(xq, xr)
            # xlt = self.seqlayers(xlt)

            # xq = xq[:, 0, :]
            # xr = xr[:, 0, :]

            # xq = xq.mean(dim=1)
            # xr = xr.mean(dim=1)
            # sinxcosx = sinxcosx.mean(dim=1)

            # xlt = self.vis_txt_L1(xr)
            # xlt = self.vis_txt_L2(xlt)
            # xlt = self.vis_txt_L3(xlt)

            # xq = self.vis_L1(xq)
            # xq = self.vis_L2(xq)
            # xq = self.vis_L3(xq)

            # xq = x_qf_output['A']
            # xr = x_qf_output['B']
            
            
            if not isTrain:

                xq = xq.mean(dim=1)
                xr = xr.mean(dim=1)


      
# -----------------------------------------------------------

     

            return xq, xr, -1,

                
        else:
            # xr = self.vis_txt_L1(xr)
            # xr = self.vis_txt_L2(xr)
            # xr = self.vis_txt_L3(xr)

            # xq = self.vis_L1(xq)
            # xq = self.vis_L2(xq)
            # xq = self.vis_L3(xq)

            return xq, xr, -1
        







        
        # xr = self.ref_fc1(xr)
        # xr = torch.relu(xr)
        # xr = self.ref_fc2(xr)
        # xr = torch.sigmoid(xr)
        
        # if isTrain:
        #     # return xq, xr
        #     return xq, xlt
            # return self.query.encode_image(q), self.ref.encode_image(r)
        # else:
        #     return xq, xlt
            # if isQuery:
            #     return xq
            #     # return self.query.encode_image(q)
            # else:
            #     return xrt
            #     # return self.ref.encode_image(r)











