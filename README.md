# GeoQueryNet

GeoQueryNet is a query-based cross-view fusion transformer for cross-view geolocalization. Given a limited-field-of-view ground image, it retrieves the matching satellite image from a gallery by learning geographically consistent representations across the two viewpoints.

## Architecture

![Overview of the GeoQueryNet model](GeoQueryNet_b.png)

*Overview of the GeoQueryNet architecture.*

GeoQueryNet has three main components:

1. **Shared vision encoder.** Ground and satellite images are processed by a shared, pretrained CLIP visual encoder, mapping both views into a common feature space. LoRA adapters in the attention layers provide parameter-efficient task adaptation while preserving the encoder's pretrained knowledge.
2. **Cross-View Alignment Module (CVAM).** Learnable query tokens act as latent geographic anchors. Through query-driven attention, they extract and reconcile structural cues—such as roads, buildings, and vegetation—that remain useful despite the viewpoint gap and partial scene overlap.
3. **Retrieval head.** The aligned ground and satellite embeddings are compared against the satellite gallery to rank the most likely locations.

<!-- For ground and satellite features \(v_g\) and \(v_s\), the alignment process is summarized as:

\[
Q \in \mathbb{R}^{K \times d}, \qquad
Q^{(1)} = \operatorname{CrossAttn}(Q, v_g), \qquad
Q^{(2)} = \operatorname{CrossAttn}(Q^{(1)}, v_s),
\] -->

where \(K\) is the number of learnable queries and \(d\) is the embedding dimension. Stacked transformer layers progressively refine the cross-view representation. The framework uses the BLIP-2 Q-Former with a 768-dimensional embedding space.

## Training objective

The model is trained with an InfoNCE contrastive objective. Matching ground-satellite pairs are pulled together in the embedding space, while non-matching pairs within the batch are pushed apart. The paper reports training with Adam at a learning rate of \(10^{-5}\), selecting the checkpoint with the best validation accuracy. The final reported configuration uses LoRA rank 32, scaling factor 32, and dropout 0.1, with no bias parameters adapted.

## Results on CVW500k

| Model | R@1 | R@5 | R@10 | R@1% |
|---|---:|---:|---:|---:|
| QDFL (strongest baseline at R@1) | 8.19 | 19.75 | 26.82 | 38.32 |
| **GeoQueryNet** | **15.19** | **42.10** | **54.04** | **90.87** |

GeoQueryNet achieves the best reported performance across all retrieval metrics. Qualitative results in the paper also show that it more consistently preserves query-specific spatial and contextual information than the compared methods.

## Ablation findings

Both encoder adaptation and explicit cross-view alignment are important:

| Configuration | R@1 | R@5 | R@10 | R@1% |
|---|---:|---:|---:|---:|
| Without LoRA | 11.36 | 37.11 | 51.33 | 89.40 |
| Without CVAM | 3.27 | 10.15 | 15.48 | 65.04 |
| **Full GeoQueryNet** | **15.19** | **42.10** | **54.04** | **90.87** |

The LoRA-rank study finds rank 32 gives the strongest Top-1, Top-5, and Top-10 retrieval performance. Increasing the rank to 64 raises R@1% to 96.06 but reduces the stricter top-k scores, suggesting that additional adapter capacity does not improve precise retrieval.

## Computational profile

The reported model has 2,188.08M total parameters, of which 216.29M are trainable. It requires 527.38 GFLOPs and approximately 22.04 ms of inference time per image pair on the evaluated setup. GeoQueryNet therefore prioritizes retrieval accuracy and representational capacity over lightweight deployment.

## Reference

This summary is based on *Seeing Less in a Sparse World: Cross-View Geolocalization from Limited Field-of-View Observations* (ACM SIGSPATIAL 2026 manuscript), specifically its GeoQueryNet methodology and experimental analysis.
