import os
import torch
import torchvision
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import json
from torchvision.transforms import transforms
import random
from transformers import CLIPProcessor, AutoProcessor, AutoTokenizer
from attributes import Configuration as hypm


# train-test version 1


# class VIGOR_Drone(Dataset):
#     def __init__(self, df, path, train=True, transform=None, lang='T1'):
#         self.data_csv = df
#         self.is_train = train
#         self.transform = transform
#         self.path = path
#         self.lang = lang
#         self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
#         self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)

#         # if self.is_train:
#         self.sat_images = df.iloc[:, 1].values
#         self.drn_images = df.iloc[:, 0].values
#         self.index = df.index.values
#         self.data_csv["idx"] = self.data_csv.index



#     def __len__(self):
#         return len(self.data_csv)
#     def __getitem__(self, item):
#         ###### Anchor Image #######
#         anchor_image_name = self.drn_images[item]
#         anchor_image_path = f"{self.path}/{anchor_image_name}"
#         anchor_files = sorted(
#             [f for f in os.listdir(anchor_image_path) if os.path.isfile(os.path.join(anchor_image_path, f))]
#         )

#         anchor_img = Image.open(f"{anchor_image_path}/{anchor_files[0]}").convert('RGB')

#         anchor_text = -1

#         positive_image_name = self.sat_images[item]
#         positive_image_path = f"{self.path}/{positive_image_name}"
#         positive_image_files = sorted(
#             [f for f in os.listdir(positive_image_path) if os.path.isfile(os.path.join(positive_image_path, f))]
#         )

#         positive_img = Image.open(f"{positive_image_path}/{positive_image_files[0]}").convert('RGB')
        
#         # negative_list = self.index[self.index!=item][self.sat_images[self.index!=item]!=positive_image_name]
#         # negative_item = random.choice(negative_list)
#         # negative_image_name = self.sat_images[negative_item]
#         # negative_image_path = f"{self.path}/{negative_image_name}"
#         # negative_img = Image.open(negative_image_path).convert('RGB')


#         if self.transform!=None:
#             # anchor_img = self.transform(anchor_img)
#             # positive_img = self.transform(positive_img)                   
#             # negative_img = self.transform(negative_img)

#             anchor_img = self.processor(images=anchor_img, return_tensors="pt")
#             positive_img = self.processor(images=positive_img, return_tensors="pt")
#             # negative_img = self.processor(images=negative_img, return_tensors="pt")
#             # anchor_text = self.tokenizer(anchor_text, padding=True, return_tensors="pt", max_length=77, truncation=True)
            

#             anchor_img = anchor_img.pixel_values
#             anchor_img = torch.squeeze(anchor_img)

#             positive_img = positive_img.pixel_values
#             positive_img = torch.squeeze(positive_img)

#             negative_img = -1






#         return anchor_img, positive_img, negative_img, anchor_text, -1, self.data_csv.idx[item]
    

# train-test version 2
# class VIGOR_Drone(Dataset):
#     def __init__(self, df, path, train=True, transform=None, lang='T1'):
#         self.data_csv = df
#         self.is_train = train
#         self.transform = transform
#         self.path = path
#         self.lang = lang
#         self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
#         self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)

#         # if self.is_train:
#         self.sat_images = df.iloc[:, 1].values
#         self.drn_images = df.iloc[:, 0].values
#         self.index = df.index.values
#         self.data_csv["idx"] = self.data_csv.index



#     def __len__(self):
#         return len(self.data_csv)
#     def __getitem__(self, item):
#         ###### Anchor Image #######
#         anchor_image_name = self.drn_images[item]
#         anchor_image_path = f"{self.path}/{anchor_image_name}"
#         anchor_img = Image.open(anchor_image_path).convert('RGB')

#         anchor_text = -1

#         positive_image_name = self.sat_images[item]
#         positive_image_path = f"{self.path}/{positive_image_name}"
#         positive_img = Image.open(positive_image_path).convert('RGB')
        
#         # negative_list = self.index[self.index!=item][self.sat_images[self.index!=item]!=positive_image_name]
#         # negative_item = random.choice(negative_list)
#         # negative_image_name = self.sat_images[negative_item]
#         # negative_image_path = f"{self.path}/{negative_image_name}"
#         # negative_img = Image.open(negative_image_path).convert('RGB')


#         if self.transform!=None:
#             # anchor_img = self.transform(anchor_img)
#             # positive_img = self.transform(positive_img)                   
#             # negative_img = self.transform(negative_img)

#             anchor_img = self.processor(images=anchor_img, return_tensors="pt")
#             positive_img = self.processor(images=positive_img, return_tensors="pt")
#             # negative_img = self.processor(images=negative_img, return_tensors="pt")
#             # anchor_text = self.tokenizer(anchor_text, padding=True, return_tensors="pt", max_length=77, truncation=True)
            

#             anchor_img = anchor_img.pixel_values
#             anchor_img = torch.squeeze(anchor_img)

#             positive_img = positive_img.pixel_values
#             positive_img = torch.squeeze(positive_img)

#             negative_img = -1






#         return anchor_img, positive_img, negative_img, anchor_text, -1, self.data_csv.idx[item]
    


# # train-test version 3/University-Vigor-drone

# class VIGOR_Drone(Dataset):
#     def __init__(self, df, path, train=True, transform=None, lang='T1'):
#         self.data_csv = df
#         self.is_train = train
#         self.transform = transform
#         self.path = path
#         self.lang = lang
#         self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
#         self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)

#         # if self.is_train:
#         self.sat_images = df.iloc[:, 1].values
#         self.drn_images = df.iloc[:, 0].values
#         self.index = df.index.values
#         self.data_csv["idx"] = self.data_csv.index
  



#     def __len__(self):
#         return len(self.data_csv)
#     def __getitem__(self, item):
#         ###### Anchor Image #######
#         anchor_image_name = self.drn_images[item]
#         anchor_image_path = f"{self.path}/{anchor_image_name}"
#         # anchor_files = sorted(
#         #     [f for f in os.listdir(anchor_image_path) if os.path.isfile(os.path.join(anchor_image_path, f))]
#         # )

#         anchor_img = Image.open(f"{anchor_image_path}").convert('RGB')

#         startA = int(self.data_csv.startA[item])
#         endA = int(self.data_csv.endA[item])

#         anchor_img = anchor_img.crop((startA, 0, endA, 756))

#         anchor_text = -1

#         positive_image_name = self.sat_images[item]
#         positive_image_path = f"{self.path}/{positive_image_name}"
#         # positive_image_files = sorted(
#         #     [f for f in os.listdir(positive_image_path) if os.path.isfile(os.path.join(positive_image_path, f))]
#         # )

#         positive_img = Image.open(f"{positive_image_path}").convert('RGB')
        
#         # negative_list = self.index[self.index!=item][self.sat_images[self.index!=item]!=positive_image_name]
#         # negative_item = random.choice(negative_list)
#         # negative_image_name = self.sat_images[negative_item]
#         # negative_image_path = f"{self.path}/{negative_image_name}"
#         # negative_img = Image.open(negative_image_path).convert('RGB')


#         if self.transform!=None:
#             # anchor_img = self.transform(anchor_img)
#             # positive_img = self.transform(positive_img)                   
#             # negative_img = self.transform(negative_img)

#             anchor_img = self.processor(images=anchor_img, return_tensors="pt")
#             positive_img = self.processor(images=positive_img, return_tensors="pt")
#             # negative_img = self.processor(images=negative_img, return_tensors="pt")
#             # anchor_text = self.tokenizer(anchor_text, padding=True, return_tensors="pt", max_length=77, truncation=True)
            

#             anchor_img = anchor_img.pixel_values
#             anchor_img = torch.squeeze(anchor_img)

#             positive_img = positive_img.pixel_values
#             positive_img = torch.squeeze(positive_img)

#             negative_img = -1


#         return anchor_img, positive_img, negative_img, anchor_text, -1, self.data_csv.idx[item]



# train-test version 4/ Vigor-drone-sat_large

class VIGOR_Drone(Dataset):
    def __init__(self, df, path, train=True, transform=None, lang='T1'):
        self.data_csv = df
        self.is_train = train
        self.transform = transform
        self.path = path
        self.lang = lang
        self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
        self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)

        # if self.is_train:
        self.sat_images = df.iloc[:, 3].values
        self.drn_images = df.iloc[:, 1].values
        self.index = df.index.values
        self.data_csv["idx"] = self.data_csv.index
  



    def __len__(self):
        return len(self.data_csv)
    def __getitem__(self, item):
        ###### Anchor Image #######
        anchor_image_name = self.drn_images[item]
        anchor_image_path = f"{self.path}/{anchor_image_name}"
        # anchor_files = sorted(
        #     [f for f in os.listdir(anchor_image_path) if os.path.isfile(os.path.join(anchor_image_path, f))]
        # )

        anchor_img = Image.open(f"{anchor_image_path}/0.jpeg").convert('RGB')

        anchor_text = -1

        positive_image_name = self.sat_images[item]
        positive_image_path = f"{self.path}/{positive_image_name}"

        positive_img = Image.open(f"{positive_image_path}/0.jpeg").convert('RGB')
        
 
        if self.transform!=None:


            anchor_img = self.processor(images=anchor_img, return_tensors="pt")
            positive_img = self.processor(images=positive_img, return_tensors="pt")
            

            anchor_img = anchor_img.pixel_values
            anchor_img = torch.squeeze(anchor_img)

            positive_img = positive_img.pixel_values
            positive_img = torch.squeeze(positive_img)

            negative_img = -1


        return anchor_img, positive_img, negative_img, anchor_text, -1, self.data_csv.idx[item]
    


    # train-test version 5/ Vigor-Genareted_sat-sat_large

class VIGOR_Drone_Gen(Dataset):
    def __init__(self, df, path, train=True, transform=None, lang='T1'):
        self.data_csv = df
        self.is_train = train
        self.transform = transform
        self.path = path
        self.lang = lang
        self.tokenizer = AutoTokenizer.from_pretrained(hypm.t_pretrain_weight)
        self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)

        # if self.is_train:
        self.sat_images = df.iloc[:, 0].values
        self.gen_sat_images = df.iloc[:, 0].values
        self.index = df.index.values
        self.data_csv["idx"] = self.data_csv.index
  



    def __len__(self):
        return len(self.data_csv)
    def __getitem__(self, item):
        ###### Anchor Image #######
        anchor_image_name = self.gen_sat_images[item]
        anchor_image_name = anchor_image_name.split('/')[-1]
        anchor_image_path = f"{self.path}/drone/temp/0000007/{anchor_image_name}"
        # anchor_files = sorted(
        #     [f for f in os.listdir(anchor_image_path) if os.path.isfile(os.path.join(anchor_image_path, f))]
        # )

        anchor_img = Image.open(f"{anchor_image_path}").convert('RGB')

        anchor_text = -1

        positive_image_name = self.sat_images[item]
        positive_image_path = f"{self.path}/{positive_image_name}"

        positive_img = Image.open(f"{positive_image_path}").convert('RGB')
        
 
        if self.transform!=None:


            anchor_img = self.processor(images=anchor_img, return_tensors="pt")
            positive_img = self.processor(images=positive_img, return_tensors="pt")
            

            anchor_img = anchor_img.pixel_values
            anchor_img = torch.squeeze(anchor_img)

            positive_img = positive_img.pixel_values
            positive_img = torch.squeeze(positive_img)

            negative_img = -1


        return anchor_img, positive_img, negative_img, anchor_text, -1, self.data_csv.idx[item]