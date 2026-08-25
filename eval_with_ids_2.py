# eval_cross_view_retrieval.py

import os
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor

from attributes import Configuration as hypm


# ============================================================
# 1. Dataset for evaluation
#    Anchor  = ground image
#    Positive = satellite image
#    negative and anchor_ang are ignored
# ============================================================

class OSV500kEval(Dataset):
    def __init__(
        self,
        df,
        path,
        ground_col_index=13,
        sat_col_index=14,
        img_id_col=None,
    ):
        self.data_csv = df.reset_index(drop=True).copy()
        self.path = path

        self.ground_images = self.data_csv.iloc[:, ground_col_index].astype(str).values
        self.sat_images = self.data_csv.iloc[:, sat_col_index].astype(str).values

        # Use img_id if available, otherwise fall back to id
        if img_id_col is None:
            if "img_id" in self.data_csv.columns:
                img_id_col = "img_id"
            elif "id" in self.data_csv.columns:
                img_id_col = "id"
            else:
                raise ValueError("CSV must contain either 'img_id' or 'id' column.")

        self.img_ids = self.data_csv[img_id_col].astype(str).values

        self.processor = AutoProcessor.from_pretrained(hypm.v_pretrain_weight)

    def __len__(self):
        return len(self.data_csv)

    def _resolve_path(self, image_name):
        if os.path.isabs(image_name):
            return image_name
        return os.path.join(self.path, image_name)

    def __getitem__(self, item):
        ground_path = self._resolve_path(self.ground_images[item])
        sat_path = self._resolve_path(self.sat_images[item])

        ground_img = Image.open(ground_path).convert("RGB")
        sat_img = Image.open(sat_path).convert("RGB")

        ground_img = self.processor(
            images=ground_img,
            return_tensors="pt"
        ).pixel_values.squeeze(0)

        sat_img = self.processor(
            images=sat_img,
            return_tensors="pt"
        ).pixel_values.squeeze(0)

        img_id = self.img_ids[item]

        return ground_img, sat_img, img_id, item


# ============================================================
# 2. Model loading helper
# ============================================================

def load_checkpoint(model, checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device)

    if isinstance(ckpt, dict):
        if "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "state_dict" in ckpt:
            state_dict = ckpt["state_dict"]
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt

    # remove DataParallel prefix if needed
    new_state_dict = {}
    for k, v in state_dict.items():
        new_k = k.replace("module.", "")
        new_state_dict[new_k] = v

    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)

    print("Loaded checkpoint.")
    print("Missing keys:", len(missing))
    print("Unexpected keys:", len(unexpected))

    return model


# ============================================================
# 3. Forward pass helper
#    This handles models that use:
#    model(q=anchor, r=positive, t=None, isTrain=False, isQuery=True)
# ============================================================

def forward_get_features(model, anchor, positive):
    """
    Returns:
        query_feature: ground-view feature
        ref_feature: satellite-view feature
    """

    try:
        output = model(
            q=anchor,
            r=positive,
            t=None,
            isTrain=False,
            isQuery=True
        )
    except TypeError:
        output = model(
            q=anchor,
            r=positive,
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

    for anchor, positive, img_id, row_idx in tqdm(dataloader, desc="Extracting embeddings"):
        anchor = anchor.to(device, non_blocking=True)
        positive = positive.to(device, non_blocking=True)

        query_feature, ref_feature = forward_get_features(
            model=model,
            anchor=anchor,
            positive=positive
        )

        query_feature = F.normalize(query_feature.float(), p=2, dim=1)
        ref_feature = F.normalize(ref_feature.float(), p=2, dim=1)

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
    # Change these paths
    # --------------------------------------------------------
    DATA_ROOT = "/home/fahimul/Documents/Research/Proj_worldDataset/datasets/osv500k"
    TEST_CSV = f"{DATA_ROOT}/test.csv"
    CHECKPOINT_PATH = "80131826"
    OUTPUT_DIR = "./retrieval_results"

    BATCH_SIZE = 64
    NUM_WORKERS = 4
    CUDA_DEVICE_ID = 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.cuda.set_device(CUDA_DEVICE_ID)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # --------------------------------------------------------
    # Load test CSV
    # --------------------------------------------------------
    test_df = pd.read_csv(TEST_CSV)

    test_dataset = OSV500kEval(
        df=test_df,
        path=DATA_ROOT,
        ground_col_index=13,
        sat_col_index=14,
        img_id_col=None,   # automatically uses img_id or id
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    # --------------------------------------------------------
    # Load your trained model
    # --------------------------------------------------------
    # Replace this import and model creation with your own model.
    #
    # Example:
    # from model import YourModel
    # model = YourModel(...)
    #
    # Then load checkpoint.

    # from model import YourModel   # CHANGE THIS
    # model = YourModel()           # CHANGE THIS

    # model = load_checkpoint(model, CHECKPOINT_PATH, device)
    model = torch.load(f'model_weights/{CHECKPOINT_PATH}/model_tr.pth', weights_only=False).to(hypm.device) #for osc500k
    print(f"Loaded model from {CHECKPOINT_PATH}")
    model = model.to(device)
    model.eval()

    # --------------------------------------------------------
    # Extract embeddings
    # --------------------------------------------------------
    query_features, ref_features, img_ids, row_indices = extract_test_embeddings(
        model=model,
        dataloader=test_loader,
        device=device
    )

    # Save embeddings if needed
    torch.save(query_features, os.path.join(OUTPUT_DIR, "ground_query_features.pt"))
    torch.save(ref_features, os.path.join(OUTPUT_DIR, "satellite_ref_features.pt"))
    np.save(os.path.join(OUTPUT_DIR, "img_ids.npy"), img_ids)

    # --------------------------------------------------------
    # Retrieval evaluation
    # --------------------------------------------------------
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

    print("\nSaved:")
    print(os.path.join(OUTPUT_DIR, "qualitative_retrieval_results.csv"))
    print(os.path.join(OUTPUT_DIR, "top1_correct_queries.csv"))
    print(os.path.join(OUTPUT_DIR, "top5_correct_but_not_top1.csv"))
    print(os.path.join(OUTPUT_DIR, "top10_correct_but_not_top5.csv"))
    print(os.path.join(OUTPUT_DIR, "retrieval_metrics.csv"))


if __name__ == "__main__":
    main()