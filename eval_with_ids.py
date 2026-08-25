# eval_with_ids.py - OSV500k Evaluation

import os
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from attributes import Configuration as hypm




# ============================================================
# 1. Dataset for evaluation
#    Ground image (from drone)
#    Satellite image
# ============================================================

class OSV500kEvalDataset(Dataset):
    """
    Dataset for OSV500k evaluation.
    Returns ground and satellite image pairs with img_id for tracking.
    """
    def __init__(
        self,
        df,
        data_dir,
        ground_col="gnd_image_path",
        sat_col="sat_image_path",
        img_id_col=None,
        is_polar=True,
    ):
        self.data_csv = df.reset_index(drop=True).copy()
        self.data_dir = Path(data_dir)

        self.ground_images = self.data_csv[ground_col].astype(str).values
        self.sat_images = self.data_csv[sat_col].astype(str).values

        # Use img_id if available, otherwise fall back to index
        if img_id_col is None:
            if "img_id" in self.data_csv.columns:
                img_id_col = "img_id"
            else:
                # Use index as img_id
                self.img_ids = np.arange(len(self.data_csv)).astype(str)
                img_id_col = None
        
        if img_id_col is not None:
            self.img_ids = self.data_csv[img_id_col].astype(str).values
        
        # Setup transforms
        street_img_width = 224
        street_img_height = 224

        if not is_polar:
            satellite_img_width = 256
            satellite_img_height = 256
        else:
            satellite_img_width = 224
            satellite_img_height = 224

        transforms_street = [transforms.Resize((street_img_height, street_img_width))]
        transforms_sat = [transforms.Resize((satellite_img_height, satellite_img_width))]

        # No augmentation for evaluation
        transforms_sat.append(transforms.ToTensor())
        transforms_sat.append(
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        )

        transforms_street.append(transforms.ToTensor())
        transforms_street.append(
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        )

        self.transforms_sat = transforms.Compose(transforms_sat)
        self.transforms_street = transforms.Compose(transforms_street)

    def __len__(self):
        return len(self.data_csv)

    def __getitem__(self, item):
        ground_path = str(self.data_dir / self.ground_images[item])
        sat_path = str(self.data_dir / self.sat_images[item])

        ground_img = Image.open(ground_path).convert("RGB")
        sat_img = Image.open(sat_path).convert("RGB")

        ground_img = self.transforms_street(ground_img)
        sat_img = self.transforms_sat(sat_img)

        img_id = self.img_ids[item]

        return ground_img, sat_img, img_id, item


# ============================================================
# 2. Model loading helper
# ============================================================

def load_checkpoint(model, checkpoint_path, device):
    """Load GeoDTR model checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")
    CHECKPOINT_PATH = checkpoint_path

    model = torch.load(f'model_weights/{CHECKPOINT_PATH}/model_tr.pth', weights_only=False).to(hypm.device) #for osc500k
    print(f"Loaded model from {CHECKPOINT_PATH}")
    
    # ckpt = torch.load(checkpoint_path, map_location=device)

    # # Handle different checkpoint formats
    # if isinstance(ckpt, dict):
    #     if "model_state_dict" in ckpt:
    #         state_dict = ckpt["model_state_dict"]
    #     elif "state_dict" in ckpt:
    #         state_dict = ckpt["state_dict"]
    #     else:
    #         state_dict = ckpt
    # else:
    #     state_dict = ckpt

    # # Remove DataParallel prefix if needed
    # new_state_dict = {}
    # for k, v in state_dict.items():
    #     new_k = k.replace("module.", "")
    #     new_state_dict[new_k] = v

    # missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

    print("Loaded checkpoint successfully.")
    # print(f"Missing keys: {len(missing)}")
    # print(f"Unexpected keys: {len(unexpected)}")

    return model

# ============================================================
# 3. Forward pass helper for GeoDTR
#    Model signature: model(sat, grd, is_cf)
#    Returns: (sat_global, grd_global) when is_cf=False
# ============================================================

def forward_get_features(model, ground, satellite):
    """
    Returns:
        query_feature: ground-view feature
        ref_feature: satellite-view feature
    """

    try:
        output = model(
            q=ground,
            r=satellite,
            t=None,
            isTrain=False,
            isQuery=True
        )
    except TypeError:
        output = model(
            q=ground,
            r=satellite,
            isTrain=False,
            isQuery=True
        )

    if isinstance(output, dict):
        possible_q_keys = [
            "query_feature", "q_feature", "query_feat", "q_feat", "ground_feature"
        ]
        possible_r_keys = [
            "ref_feature", "r_feature", "ref_feat", "r_feat", "sat_feature"
        ]

        query_feature = None
        ref_feature = None

        for key in possible_q_keys:
            if key in output:
                query_feature = output[key]
                break

        for key in possible_r_keys:
            if key in output:
                ref_feature = output[key]
                break

        if query_feature is None or ref_feature is None:
            raise ValueError(
                "Could not find query/ref features in model output dictionary."
            )

    elif isinstance(output, (tuple, list)):
        # Your model seems to return:
        # query_feature, ref_feature, _ = model(...)
        query_feature = output[0]
        ref_feature = output[1]

    else:
        raise ValueError("Unsupported model output format.")

    if query_feature.ndim > 2:
        query_feature = query_feature.flatten(start_dim=1)

    if ref_feature.ndim > 2:
        ref_feature = ref_feature.flatten(start_dim=1)

    return query_feature, ref_feature

# ============================================================
# 4. Extract all test-set embeddings
# ============================================================

@torch.no_grad()
def extract_test_embeddings(model, dataloader, device):
    model.eval()

    all_query_features = []
    all_ref_features = []
    all_img_ids = []
    all_row_indices = []

    for ground, satellite, img_id, row_idx in tqdm(dataloader, desc="Extracting embeddings"):
        ground = ground.to(device, non_blocking=True)
        satellite = satellite.to(device, non_blocking=True)

        query_feature, ref_feature = forward_get_features(
            model=model,
            ground=ground,
            satellite=satellite
        )

        # Features are already normalized by GeoDTR
        all_query_features.append(query_feature.cpu())
        all_ref_features.append(ref_feature.cpu())

        all_img_ids.extend(list(img_id))

        if torch.is_tensor(row_idx):
            all_row_indices.extend(row_idx.cpu().numpy().tolist())
        else:
            all_row_indices.extend(list(row_idx))

    all_query_features = torch.cat(all_query_features, dim=0)
    all_ref_features = torch.cat(all_ref_features, dim=0)

    return (
        all_query_features,
        all_ref_features,
        np.array(all_img_ids),
        np.array(all_row_indices),
    )


# ============================================================
# 5. Retrieval evaluation
# ============================================================

def evaluate_retrieval(
    query_features,
    ref_features,
    query_img_ids,
    ref_img_ids,
    row_indices,
    output_csv="qualitative_retrieval_results.csv",
    topk=(1, 5, 10),
    chunk_size=256,
    device="cuda"
):
    """
    For each ground query, retrieve satellite images.

    Saves a CSV with:
        query_img_id
        true_sat_img_id
        top1_sat_img_id
        top5_sat_img_ids
        top10_sat_img_ids
        correct_rank
        top1_correct
        top5_correct
        top10_correct
    """

    query_features = query_features.to(device)
    ref_features = ref_features.to(device)

    num_queries = query_features.shape[0]
    num_refs = ref_features.shape[0]

    max_k = min(max(topk), num_refs)

    # Map satellite img_id to gallery positions
    ref_id_to_indices = defaultdict(list)
    for i, sid in enumerate(ref_img_ids):
        ref_id_to_indices[str(sid)].append(i)

    results = []

    recall_counter = {k: 0 for k in topk}

    for start in tqdm(range(0, num_queries, chunk_size), desc="Computing retrieval"):
        end = min(start + chunk_size, num_queries)

        q_chunk = query_features[start:end]

        # cosine similarity because features are already L2-normalized
        sim = q_chunk @ ref_features.T

        top_scores, top_indices = torch.topk(sim, k=max_k, dim=1)

        top_indices = top_indices.cpu().numpy()
        top_scores = top_scores.cpu().numpy()

        for local_i in range(end - start):
            global_i = start + local_i

            query_id = str(query_img_ids[global_i])
            true_sat_id = query_id

            retrieved_indices = top_indices[local_i]
            retrieved_sat_ids = [str(ref_img_ids[j]) for j in retrieved_indices]

            # Exact rank of the correct satellite image
            true_positions = ref_id_to_indices.get(true_sat_id, [])

            if len(true_positions) == 0:
                correct_rank = np.inf
            else:
                true_positions_tensor = torch.tensor(
                    true_positions,
                    device=sim.device,
                    dtype=torch.long
                )

                true_score = sim[local_i, true_positions_tensor].max()
                correct_rank = int((sim[local_i] > true_score).sum().item() + 1)

            top1_correct = correct_rank <= 1
            top5_correct = correct_rank <= 5
            top10_correct = correct_rank <= 10

            if top1_correct:
                recall_counter[1] += 1
            if top5_correct:
                recall_counter[5] += 1
            if top10_correct:
                recall_counter[10] += 1

            results.append({
                "query_row_index": int(row_indices[global_i]),
                "query_ground_img_id": query_id,
                "true_sat_img_id": true_sat_id,

                "retrieved_top1_sat_img_id": retrieved_sat_ids[0],
                "retrieved_top5_sat_img_ids": "|".join(retrieved_sat_ids[:5]),
                "retrieved_top10_sat_img_ids": "|".join(retrieved_sat_ids[:10]),

                "top10_similarity_scores": "|".join(
                    [f"{s:.6f}" for s in top_scores[local_i][:10]]
                ),

                "correct_sat_rank": correct_rank,
                "top1_correct": bool(top1_correct),
                "top5_correct": bool(top5_correct),
                "top10_correct": bool(top10_correct),
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)

    metrics = {
        "Recall@1": recall_counter[1] / num_queries,
        "Recall@5": recall_counter[5] / num_queries,
        "Recall@10": recall_counter[10] / num_queries,
    }

    print("\n========== Retrieval Results ==========")
    for k, v in metrics.items():
        print(f"{k}: {v * 100:.2f}%")

    print(f"\nSaved qualitative retrieval results to: {output_csv}")

    return results_df, metrics


# ============================================================
# 6. Main
# ============================================================

def main():
    # --------------------------------------------------------
    # Configuration for OSV500k dataset
    # --------------------------------------------------------
    DATA_ROOT = "/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k"
    TEST_CSV = f"{DATA_ROOT}/test.csv"
    CHECKPOINT_DIR = "1779312438_OSV500k_True_True_test"
    CHECKPOINT_PATH = "80378011"
    OUTPUT_DIR = "./osv500k_retrieval_results/without_Lora"

    BATCH_SIZE = 32
    NUM_WORKERS = 4
    CUDA_DEVICE_ID = 1
    
    # Model hyperparameters (from 1779312438_parameter.json)
    N_DES = 8
    TR_HEADS = 4
    TR_LAYERS = 2
    TR_DIM = 2048
    DROPOUT = 0.3
    IS_POLAR = True

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.cuda.set_device(CUDA_DEVICE_ID)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --------------------------------------------------------
    # Load test CSV
    # --------------------------------------------------------
    print(f"Loading test CSV from: {TEST_CSV}")
    test_df = pd.read_csv(TEST_CSV)
    print(f"Test set size: {len(test_df)}")

    test_dataset = OSV500kEvalDataset(
        df=test_df,
        data_dir=DATA_ROOT,
        ground_col="gnd_image_path",
        sat_col="sat_image_path",
        img_id_col=None,
        is_polar=IS_POLAR,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # Create and load model
    # --------------------------------------------------------
    print("Initializing GeoDTR model...")
    # model = GeoDTR(
    #     n_des=N_DES,
    #     tr_heads=TR_HEADS,
    #     tr_layers=TR_LAYERS,
    #     dropout=DROPOUT,
    #     d_hid=TR_DIM,
    #     is_polar=IS_POLAR
    # )
    model = -1 
    model = load_checkpoint(model, CHECKPOINT_PATH, device)
    model = model.to(device)
    model.eval()

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------
    print("Extracting embeddings from test set...")
    query_features, ref_features, img_ids, row_indices = extract_test_embeddings(
        model=model,
        dataloader=test_loader,
        device=device
    )

    print(f"Query features shape: {query_features.shape}")
    print(f"Ref features shape: {ref_features.shape}")

    # Save embeddings if needed
    torch.save(query_features, os.path.join(OUTPUT_DIR, "ground_query_features.pt"))
    torch.save(ref_features, os.path.join(OUTPUT_DIR, "satellite_ref_features.pt"))
    np.save(os.path.join(OUTPUT_DIR, "img_ids.npy"), img_ids)

    # --------------------------------------------------------
    # Retrieval evaluation
    # --------------------------------------------------------
    print("Computing retrieval metrics...")
    results_df, metrics = evaluate_retrieval(
        query_features=query_features,
        ref_features=ref_features,
        query_img_ids=img_ids,
        ref_img_ids=img_ids,
        row_indices=row_indices,
        output_csv=os.path.join(OUTPUT_DIR, "qualitative_retrieval_results.csv"),
        topk=(1, 5, 10),
        chunk_size=256,
        device=device
    )

    # --------------------------------------------------------
    # Save separate qualitative files
    # --------------------------------------------------------
    results_df[results_df["top1_correct"]].to_csv(
        os.path.join(OUTPUT_DIR, "top1_correct_queries.csv"),
        index=False
    )

    results_df[
        (~results_df["top1_correct"]) & (results_df["top5_correct"])
    ].to_csv(
        os.path.join(OUTPUT_DIR, "top5_correct_but_not_top1.csv"),
        index=False
    )

    results_df[
        (~results_df["top5_correct"]) & (results_df["top10_correct"])
    ].to_csv(
        os.path.join(OUTPUT_DIR, "top10_correct_but_not_top5.csv"),
        index=False
    )

    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, "retrieval_metrics.csv"), index=False)

    print("\n========== Evaluation Complete ==========")
    print("Saved results to:")
    print(f"  - {os.path.join(OUTPUT_DIR, 'qualitative_retrieval_results.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'top1_correct_queries.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'top5_correct_but_not_top1.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'top10_correct_but_not_top5.csv')}")
    print(f"  - {os.path.join(OUTPUT_DIR, 'retrieval_metrics.csv')}")


if __name__ == "__main__":
    main()


# import os
# import torch
# import torch.nn.functional as F
# import pandas as pd
# from torch.utils.data import DataLoader
# from tqdm import tqdm
# from attributes import Configuration as hypm

# from OSV500k_dataset import OSV500k

# # import your dataset class
# # from dataset import OSV500k


# # =========================
# # Configuration
# # =========================

# DATA_ROOT = '/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k'
# TEST_CSV = f"{DATA_ROOT}/test.csv"
# CHECKPOINT_PATH = "80131826"

# SAVE_DIR = "retrieval_results"
# BATCH_SIZE = 64
# NUM_WORKERS = 4
# TOP_K = 10

# GROUND_COL_INDEX = 13
# SAT_COL_INDEX = 14

# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# # =========================
# # Utility functions
# # =========================

# def get_image_id(path):
#     """
#     Converts image path to image ID.
#     Example:
#         images/sat/abc123.jpg -> abc123
#     """
#     return os.path.splitext(os.path.basename(str(path)))[0]


# def encode_image(model, images):
#     """
#     This function supports common CLIP-like and custom model structures.

#     Modify this function if your model uses a different image-forward method.
#     """

#     if hasattr(model, "get_image_features"):
#         feats = model.get_image_features(pixel_values=images)

#     elif hasattr(model, "encode_image"):
#         feats = model.encode_image(images)

#     else:
#         output = model(images)

#         if isinstance(output, torch.Tensor):
#             feats = output

#         elif isinstance(output, (tuple, list)):
#             feats = output[0]

#         elif isinstance(output, dict):
#             if "image_embeds" in output:
#                 feats = output["image_embeds"]
#             elif "embeds" in output:
#                 feats = output["embeds"]
#             elif "features" in output:
#                 feats = output["features"]
#             else:
#                 raise ValueError("Could not find image embeddings in model output dictionary.")

#         elif hasattr(output, "image_embeds"):
#             feats = output.image_embeds

#         elif hasattr(output, "pooler_output"):
#             feats = output.pooler_output

#         else:
#             raise ValueError("Unsupported model output format.")

#     feats = F.normalize(feats, dim=1)
#     return feats


# @torch.inference_mode()
# def extract_features(model, dataloader, device):
#     model.eval()

#     ground_features = []
#     satellite_features = []
#     row_indices = []

#     for batch in tqdm(dataloader, desc="Extracting features"):
#         ground_img, sat_img, _, _, _, idx = batch

#         ground_img = ground_img.to(device, non_blocking=True)
#         sat_img = sat_img.to(device, non_blocking=True)

#         ground_emb = encode_image(model, ground_img)
#         sat_emb = encode_image(model, sat_img)

#         ground_features.append(ground_emb.cpu())
#         satellite_features.append(sat_emb.cpu())

#         row_indices.extend(idx.cpu().numpy().tolist())

#     ground_features = torch.cat(ground_features, dim=0)
#     satellite_features = torch.cat(satellite_features, dim=0)

#     return ground_features, satellite_features, row_indices


# def compute_topk_retrieval(
#     ground_features,
#     satellite_features,
#     ground_ids,
#     satellite_ids,
#     ground_paths,
#     satellite_paths,
#     top_k=10,
#     query_chunk_size=512
# ):
#     """
#     Computes Top-K retrieval in chunks to avoid storing a huge similarity matrix.
#     """

#     results = []

#     num_queries = ground_features.shape[0]
#     satellite_features = satellite_features.T  # [D, N]

#     recall_1 = 0
#     recall_5 = 0
#     recall_10 = 0

#     for start in tqdm(range(0, num_queries, query_chunk_size), desc="Computing retrieval"):
#         end = min(start + query_chunk_size, num_queries)

#         q_feats = ground_features[start:end]  # [B, D]
#         sim = q_feats @ satellite_features   # [B, N]

#         top_scores, top_indices = torch.topk(sim, k=top_k, dim=1)

#         top_scores = top_scores.cpu().numpy()
#         top_indices = top_indices.cpu().numpy()

#         for local_i in range(end - start):
#             query_i = start + local_i

#             gt_sat_id = satellite_ids[query_i]
#             retrieved_indices = top_indices[local_i].tolist()
#             retrieved_scores = top_scores[local_i].tolist()

#             retrieved_sat_ids = [satellite_ids[j] for j in retrieved_indices]
#             retrieved_sat_paths = [satellite_paths[j] for j in retrieved_indices]

#             top1_correct = retrieved_sat_ids[0] == gt_sat_id
#             top5_correct = gt_sat_id in retrieved_sat_ids[:5]
#             top10_correct = gt_sat_id in retrieved_sat_ids[:10]

#             if top1_correct:
#                 recall_1 += 1
#             if top5_correct:
#                 recall_5 += 1
#             if top10_correct:
#                 recall_10 += 1

#             correct_rank = -1
#             for rank, sat_id in enumerate(retrieved_sat_ids, start=1):
#                 if sat_id == gt_sat_id:
#                     correct_rank = rank
#                     break

#             row = {
#                 "query_index": query_i,
#                 "ground_image_id": ground_ids[query_i],
#                 "ground_image_path": ground_paths[query_i],
#                 "gt_satellite_id": gt_sat_id,
#                 "gt_satellite_path": satellite_paths[query_i],
#                 "top1_correct": top1_correct,
#                 "top5_correct": top5_correct,
#                 "top10_correct": top10_correct,
#                 "correct_rank_within_top10": correct_rank,
#             }

#             for rank in range(top_k):
#                 row[f"retrieved_sat_id_top{rank+1}"] = retrieved_sat_ids[rank]
#                 row[f"retrieved_sat_path_top{rank+1}"] = retrieved_sat_paths[rank]
#                 row[f"similarity_top{rank+1}"] = retrieved_scores[rank]

#             results.append(row)

#     recall_1 = recall_1 / num_queries
#     recall_5 = recall_5 / num_queries
#     recall_10 = recall_10 / num_queries

#     metrics = {
#         "Recall@1": recall_1,
#         "Recall@5": recall_5,
#         "Recall@10": recall_10,
#     }

#     return pd.DataFrame(results), metrics


# # =========================
# # Main evaluation
# # =========================

# def main():
#     os.makedirs(SAVE_DIR, exist_ok=True)
#     torch.cuda.set_device(hypm.cuda_set_device)

#     test_df = pd.read_csv(TEST_CSV)
#     test_df = test_df.reset_index(drop=True)

#     ground_paths = test_df.iloc[:, GROUND_COL_INDEX].astype(str).tolist()
#     satellite_paths = test_df.iloc[:, SAT_COL_INDEX].astype(str).tolist()

#     ground_ids = [get_image_id(p) for p in ground_paths]
#     satellite_ids = [get_image_id(p) for p in satellite_paths]

#     test_dataset = OSV500k(
#         df=test_df,
#         path=DATA_ROOT,
#         train=False,
#         transform=True
#     )

#     test_loader = DataLoader(
#         test_dataset,
#         batch_size=BATCH_SIZE,
#         shuffle=False,
#         num_workers=NUM_WORKERS,
#         pin_memory=True
#     )

#     # =========================
#     # Load your fine-tuned model
#     # =========================
    
#     model = torch.load(f'model_weights/{CHECKPOINT_PATH}/model_tr.pth', weights_only=False).to(hypm.device) #for osc500k
#     print(f"Loaded model from {CHECKPOINT_PATH}")
  
    
#     # Example:
#     # from model import YourModel
#     # model = YourModel(...)
    
#     # checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
#     # model.load_state_dict(checkpoint["model_state_dict"])
    
#     # If your checkpoint directly contains the state_dict:
#     # model.load_state_dict(checkpoint)
    

#     # raise NotImplementedError(
#     #     "Load your fine-tuned model here before running evaluation."
#     # )

#     model = model.to(DEVICE)
#     model.eval()

#     ground_features, satellite_features, row_indices = extract_features(
#         model=model,
#         dataloader=test_loader,
#         device=DEVICE
#     )

#     results_df, metrics = compute_topk_retrieval(
#         ground_features=ground_features,
#         satellite_features=satellite_features,
#         ground_ids=ground_ids,
#         satellite_ids=satellite_ids,
#         ground_paths=ground_paths,
#         satellite_paths=satellite_paths,
#         top_k=TOP_K
#     )

#     all_results_path = os.path.join(SAVE_DIR, "all_top10_retrieval_results.csv")
#     top1_correct_path = os.path.join(SAVE_DIR, "correct_top1_ground_queries.csv")
#     top5_correct_path = os.path.join(SAVE_DIR, "correct_top5_ground_queries.csv")
#     top10_correct_path = os.path.join(SAVE_DIR, "correct_top10_ground_queries.csv")
#     metrics_path = os.path.join(SAVE_DIR, "retrieval_metrics.csv")

#     results_df.to_csv(all_results_path, index=False)

#     results_df[results_df["top1_correct"] == True].to_csv(
#         top1_correct_path, index=False
#     )

#     results_df[results_df["top5_correct"] == True].to_csv(
#         top5_correct_path, index=False
#     )

#     results_df[results_df["top10_correct"] == True].to_csv(
#         top10_correct_path, index=False
#     )

#     metrics_df = pd.DataFrame([metrics])
#     metrics_df.to_csv(metrics_path, index=False)

#     print("\nEvaluation complete.")
#     print(f"Recall@1  : {metrics['Recall@1']:.4f}")
#     print(f"Recall@5  : {metrics['Recall@5']:.4f}")
#     print(f"Recall@10 : {metrics['Recall@10']:.4f}")

#     print("\nSaved files:")
#     print(all_results_path)
#     print(top1_correct_path)
#     print(top5_correct_path)
#     print(top10_correct_path)
#     print(metrics_path)


# if __name__ == "__main__":
#     main()