import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import torch.distributed.nn

from helper_func import random_subset
from attributes import Configuration as hypm



# # Define Triplet Loss
# class TripletLoss(nn.Module):
#     def __init__(self, margin=0.2):
#         super(TripletLoss, self).__init__()
#         self.margin = margin

#     def forward(self, anchor, positive, negative):
#         distance_positive = torch.sum(torch.pow(anchor - positive, 2), dim=1)
#         distance_negative = torch.sum(torch.pow(anchor - negative, 2), dim=1)
#         losses = torch.relu(distance_positive - distance_negative + self.margin)
#         return torch.mean(losses)


class Contrastive_loss(nn.Module):

    def __init__(self, loss_function, device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        self.loss_function = loss_function
        self.device = device
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, image_features1, image_features2):
        image_features1 = F.normalize(image_features1, dim=-1)
        image_features2 = F.normalize(image_features2, dim=-1)
        
        logits_per_image1 = self.logit_scale * image_features1 @ image_features2.T
        
        logits_per_image2 = logits_per_image1.T
        
        labels = torch.arange(len(logits_per_image1), dtype=torch.long, device=self.device)
        
        loss = (self.loss_function(logits_per_image1, labels) + self.loss_function(logits_per_image2, labels))/2

        return loss  


class InfoNCE(nn.Module):

    def __init__(self, loss_function, device='cuda' if torch.cuda.is_available() else 'cpu'):
        super().__init__()
        
        self.loss_function = loss_function
        self.device = device
        self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def forward(self, image_features1, image_features2):
        image_features1 = F.normalize(image_features1, dim=-1)
        image_features2 = F.normalize(image_features2, dim=-1)
        
        logits_per_image1 = self.logit_scale * image_features1 @ image_features2.T
        
        logits_per_image2 = logits_per_image1.T
        
        labels = torch.arange(len(logits_per_image1), dtype=torch.long, device=self.device)
        
        loss = (self.loss_function(logits_per_image1, labels) + self.loss_function(logits_per_image2, labels))/2

        return loss
    

class InfoNCE_2(torch.nn.Module):
    def __init__(self, temperature=0.07):
        super(InfoNCE_2, self).__init__()
        self.temperature = temperature

    def forward(self, query, positive_key, negative_keys):
        """
        query: Tensor of shape (B, D) - batch of queries
        positive_key: Tensor of shape (B, D) - batch of positive keys (true matches)
        negative_keys: Tensor of shape (B, N, D) - batch of negative keys (distractors)
        """
        query = F.normalize(query, dim=-1)
        positive_key = F.normalize(positive_key, dim=-1)
        negative_keys = F.normalize(negative_keys, dim=-1)

        B, D = query.shape  # Batch size, embedding dimension
        N = negative_keys.shape[1]  # Number of negatives

        # Compute similarity between query and positive key
        pos_sim = F.cosine_similarity(query, positive_key, dim=-1)  # (B,)
        
        # Compute similarity between query and all negative keys
        neg_sim = torch.bmm(negative_keys, query.unsqueeze(-1)).squeeze(-1)  # (B, N, D)X(B, D, 1) = (B, N)

        # Stack positive similarity with negatives
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)  # (B, N+1)
        logits /= self.temperature  # Scale by temperature

        # Labels (0 because the first entry is always the positive)
        labels = torch.zeros(B, dtype=torch.long, device=query.device)

        # Compute cross-entropy loss
        loss = F.cross_entropy(logits, labels)

        return loss  

# class InfoNCE_3(nn.Module):

#     def __init__(self, loss_function, device='cuda' if torch.cuda.is_available() else 'cpu'):
#         super().__init__()
        
#         self.loss_function = loss_function
#         self.device = device
#         self.logit_scale = torch.nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

#     def forward(self, image_features1, image_features2):

#         sim_q2t = torch.matmul(
#             image_features1.unsqueeze(1), image_features2.unsqueeze(-1)
#         ).squeeze()
#         # [batch_size, batch_size*num_gpu, num_query_tokens]

#         # image-text similarity: aggregate across all query tokens
#         sim_i2t, _ = sim_q2t.max(-1)
#         sim_i2t = sim_i2t / self.temp

#         # text-query similarity: [batch_size, batch_size*num_gpu, num_query_tokens]
#         sim_t2q = torch.matmul(
#             text_feat.unsqueeze(1).unsqueeze(1), image_feats_all.permute(0, 2, 1)
#         ).squeeze()

#         # text-image similarity: aggregate across all query tokens
#         sim_t2i, _ = sim_t2q.max(-1)
#         sim_t2i = sim_t2i / self.temp  # [batch_size, batch_size*num_gpu]

#         rank = dist.get_rank()
#         bs = image.size(0)
#         targets = torch.linspace(rank * bs, rank * bs + bs - 1, bs, dtype=int).to(
#             image.device
#         )

#         if "image_id" in samples.keys(): #coco retrieval finetuning
#             image_ids = samples["image_id"].view(-1,1)
#             image_ids_all = concat_all_gather(image_ids)
#             pos_idx = torch.eq(image_ids, image_ids_all.t()).float()       
#             sim_targets = pos_idx / pos_idx.sum(1,keepdim=True)   
#             sim_targets = 0.9 * sim_targets + 0.1 * torch.ones_like(sim_targets) / sim_targets.size(1)

#             loss_t2i = -torch.sum(F.log_softmax(sim_t2i, dim=1)*sim_targets,dim=1).mean()
#             loss_i2t = -torch.sum(F.log_softmax(sim_i2t, dim=1)*sim_targets,dim=1).mean()     
#             loss_itc = (loss_t2i+loss_i2t)/2  
#         else:                     
#             loss_itc = (
#                 F.cross_entropy(sim_i2t, targets, label_smoothing=0.1)
#                 + F.cross_entropy(sim_t2i, targets, label_smoothing=0.1)
#             ) / 2

#         return loss

# this is equivalent to the loss function in CVMNet with alpha=10, here we simplify it with cosine similarity
class SoftTripletBiLoss(nn.Module):
    def __init__(self, margin=None, alpha=20, **kwargs):
        super(SoftTripletBiLoss, self).__init__()
        self.margin = margin
        self.alpha = alpha

    def forward(self, inputs_q, inputs_k):
        loss_1, mean_pos_sim_1, mean_neg_sim_1 = self.single_forward(inputs_q, inputs_k)
        loss_2, mean_pos_sim_2, mean_neg_sim_2 = self.single_forward(inputs_k, inputs_q)
        return (loss_1+loss_2)*0.5, (mean_pos_sim_1+mean_pos_sim_2)*0.5, (mean_neg_sim_1+mean_neg_sim_2)*0.5

    def single_forward(self, inputs_q, inputs_k):
        n = inputs_q.size(0)
        
        normalized_inputs_q = inputs_q / torch.norm(inputs_q, dim=1, keepdim=True)
        normalized_inputs_k = inputs_k / torch.norm(inputs_k, dim=1, keepdim=True)
        

        # Compute similarity matrix
        sim_mat = torch.matmul(normalized_inputs_q, normalized_inputs_k.t())
        # split the positive and negative pairs
        eyes_ = torch.eye(n).cuda()

        pos_mask = eyes_.eq(1)
        neg_mask = ~pos_mask
        
        # print(pos_mask.shape)

        pos_sim = torch.masked_select(sim_mat, pos_mask)
        neg_sim = torch.masked_select(sim_mat, neg_mask)

        pos_sim_ = pos_sim.unsqueeze(dim=1).expand(n, n-1)
        neg_sim_ = neg_sim.reshape(n, n-1)

        # print(f'after apply unsqueeze{pos_sim_}')
        # print(f'after apply unsqueeze{neg_sim_.shape}')



        loss_batch = torch.log(1 + torch.exp((neg_sim_ - pos_sim_) * self.alpha))
        if torch.isnan(loss_batch).any():
            print(inputs_q, inputs_k)
            raise Exception

        loss = loss_batch.mean()

        mean_pos_sim = pos_sim.mean().item()
        mean_neg_sim = neg_sim.mean().item()
        return loss, mean_pos_sim, mean_neg_sim
    



class qf_ITC_ITM(torch.nn.Module):
    def __init__(self, temperature=0.07, num_rand_sample=32):
        super(qf_ITC_ITM, self).__init__()
        
        # cache = torch.load("pre_comp_weights/clip_cached_gnd_sat_features.pt")
        # self.gnd_feats = cache["gnd_feats"]
        # self.sat_feats = cache["sat_feats"]
        self.num_rand_sample = num_rand_sample
        self.temp = temperature
    
    
    def forward(self, gnd_feat, sat_feat):
        ###============== Image-text Contrastive ===================###
        # gnd_feats_subset = random_subset(self.gnd_feats, self.num_rand_sample).to(hypm.device)
        # sat_feats_subset = random_subset(self.sat_feats, self.num_rand_sample).to(hypm.device)
        # gnd_feats_subset = random_subset(gnd_feat, self.num_rand_sample).to(hypm.device)
        # sat_feats_subset = random_subset(sat_feat, self.num_rand_sample).to(hypm.device)

        sim_q2t = torch.matmul(
            gnd_feat.unsqueeze(1), sat_feat.mean(dim=1).unsqueeze(-1)
      
        ).squeeze()
        # [batch_size, batch_size*num_gpu, num_query_tokens]

        # image-text similarity: aggregate across all query tokens
        sim_i2t, _ = sim_q2t.max(-1)
        sim_i2t = sim_i2t / self.temp

        # text-query similarity: [batch_size, batch_size*num_gpu, num_query_tokens]
        sim_t2q = torch.matmul(
            sat_feat.unsqueeze(1), gnd_feat.mean(dim=1).unsqueeze(-1)
       
        ).squeeze()

        # text-image similarity: aggregate across all query tokens
        sim_t2i, _ = sim_t2q.max(-1)
        sim_t2i = sim_t2i / self.temp  # [batch_size, batch_size*num_gpu]


        rank = 0 
  

        bs = gnd_feat.size(0)
        targets = torch.linspace(rank * bs, rank * bs + bs - 1, bs, dtype=int).to(
            "cuda"
        )         
        loss_itc = (
            F.cross_entropy(sim_i2t, targets, label_smoothing=0.1)
            + F.cross_entropy(sim_t2i, targets, label_smoothing=0.1)
        ) / 2

        # ##============== Image-text Matching ===================###
        # text_input_ids_world = concat_all_gather(text_tokens.input_ids)
        # text_attention_mask_world = concat_all_gather(text_tokens.attention_mask)
        # image_embeds_world = all_gather_with_grad(image_embeds)
        # with torch.no_grad():
        #     if "image_id" in samples.keys():
        #         mask = torch.eq(image_ids, image_ids_all.t())
        #         sim_t2i.masked_fill_(mask, -10000)
        #         sim_i2t.masked_fill_(mask, -10000)
        #     else:    
        #         sim_t2i[:, rank * bs : rank * bs + bs].fill_diagonal_(-10000)
        #         sim_i2t[:, rank * bs : rank * bs + bs].fill_diagonal_(-10000)            
                
        #     weights_t2i = F.softmax(sim_t2i, dim=1)
        #     weights_i2t = F.softmax(sim_i2t, dim=1)

        # # select a negative image for each text
        # image_embeds_neg = []
        # for b in range(bs):
        #     neg_idx = torch.multinomial(weights_t2i[b], 1).item()
        #     image_embeds_neg.append(image_embeds_world[neg_idx])
        # image_embeds_neg = torch.stack(image_embeds_neg, dim=0)

        # # select a negative text for each image
        # text_ids_neg = []
        # text_atts_neg = []
        # for b in range(bs):
        #     neg_idx = torch.multinomial(weights_i2t[b], 1).item()
        #     text_ids_neg.append(text_input_ids_world[neg_idx])
        #     text_atts_neg.append(text_attention_mask_world[neg_idx])

        # text_ids_neg = torch.stack(text_ids_neg, dim=0)
        # text_atts_neg = torch.stack(text_atts_neg, dim=0)

        # text_ids_all = torch.cat(
        #     [text_tokens.input_ids, text_tokens.input_ids, text_ids_neg], dim=0
        # )  # pos, pos, neg
        # text_atts_all = torch.cat(
        #     [text_tokens.attention_mask, text_tokens.attention_mask, text_atts_neg],
        #     dim=0,
        # )

        # query_tokens_itm = self.query_tokens.expand(text_ids_all.shape[0], -1, -1)
        # query_atts_itm = torch.ones(query_tokens_itm.size()[:-1], dtype=torch.long).to(
        #     image.device
        # )
        # attention_mask_all = torch.cat([query_atts_itm, text_atts_all], dim=1)

        # image_embeds_all = torch.cat(
        #     [image_embeds, image_embeds_neg, image_embeds], dim=0
        # )  # pos, neg, pos
        # image_atts_all = torch.ones(image_embeds_all.size()[:-1], dtype=torch.long).to(
        #     image.device
        # )

        # output_itm = self.Qformer.bert(
        #     text_ids_all,
        #     query_embeds=query_tokens_itm,
        #     attention_mask=attention_mask_all,
        #     encoder_hidden_states=image_embeds_all,
        #     encoder_attention_mask=image_atts_all,
        #     return_dict=True,
        # )

        # vl_embeddings = output_itm.last_hidden_state[:, : query_tokens_itm.size(1), :]
        # vl_output = self.itm_head(vl_embeddings)
        # logits = vl_output.mean(dim=1)

        # itm_labels = torch.cat(
        #     [torch.ones(bs, dtype=torch.long), torch.zeros(2 * bs, dtype=torch.long)],
        #     dim=0,
        # ).to(image.device)
        # loss_itm = F.cross_entropy(logits, itm_labels)

        return loss_itc

