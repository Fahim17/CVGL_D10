import time
import torch
from fvcore.nn import FlopCountAnalysis


# ============================================================
# 1. Trace-safe model wrapper
# ============================================================

class TraceSafeGeoWrapper(torch.nn.Module):
    """
    Wrapper for your geo-localization model.

    Your original model call:
        anchor_embedding, positive_embedding, stdnt_embedding = model(
            q=anchor,
            r=positive,
            t=-1,
            isTrain=True,
            isQuery=True
        )

    The wrapper removes non-tensor outputs such as -1 because fvcore
    cannot trace constant outputs.
    """

    def __init__(
        self,
        model,
        isTrain=False,
        isQuery=True,
        return_mode="first_tensor"
    ):
        super().__init__()
        self.model = model
        self.isTrain = isTrain
        self.isQuery = isQuery
        self.return_mode = return_mode

    def forward(self, anchor, positive):
        outputs = self.model(
            q=anchor,
            r=positive,
            t=-1,
            isTrain=self.isTrain,
            isQuery=self.isQuery
        )

        # Case 1: model directly returns one tensor
        if torch.is_tensor(outputs):
            return outputs

        # Case 2: model returns tuple/list
        if isinstance(outputs, (tuple, list)):
            tensor_outputs = [x for x in outputs if torch.is_tensor(x)]

            if len(tensor_outputs) == 0:
                raise RuntimeError(
                    "The model output does not contain any tensor. "
                    "fvcore cannot trace non-tensor outputs such as -1."
                )

            # Usually for query-branch measurement
            if self.return_mode == "first_tensor":
                return tensor_outputs[0]

            # Useful if multiple tensor embeddings are returned
            elif self.return_mode == "all_tensors":
                return sum(x.float().sum() for x in tensor_outputs)

            else:
                raise ValueError(
                    "return_mode must be either 'first_tensor' or 'all_tensors'"
                )

        raise TypeError(f"Unsupported model output type: {type(outputs)}")


# ============================================================
# 2. Extract anchor and satellite images from your OSV500k batch
# ============================================================

def get_inputs_from_osv500k_batch(batch, device):
    """
    Your OSV500k Dataset returns:

        return anchor_img, positive_img, negative_img, anchor_text, -1, self.data_csv.idx[item]

    Therefore, after DataLoader batching:

        batch[0] = anchor_img / street-view query image
        batch[1] = positive_img / satellite image
        batch[2] = negative_img
        batch[3] = anchor_text
        batch[4] = -1
        batch[5] = idx
    """

    anchor = batch[0].to(device, non_blocking=True)
    positive = batch[1].to(device, non_blocking=True)

    return anchor, positive


# ============================================================
# 3. Main efficiency measurement function
# ============================================================

def measure_efficiency_osv500k(
    model,
    dataloader,
    device="cuda",
    warmup_batches=10,
    measure_batches=50,
    isTrain=False,
    isQuery=True,
    return_mode="first_tensor",
    print_unsupported_ops=True,
):
    """
    Measures:
        - Total parameters
        - Trainable parameters
        - Model size
        - GFLOPs per batch
        - GFLOPs per image pair
        - Inference time per batch
        - Inference time per image pair

    For your model, the forward call is:

        model(q=anchor, r=positive, t=-1, isTrain=True, isQuery=True)

    Parameters
    ----------
    model : torch.nn.Module
        Your geo-localization model.

    dataloader : torch.utils.data.DataLoader
        DataLoader created from your OSV500k dataset.

    device : str
        "cuda" or "cpu".

    warmup_batches : int
        Number of batches used for GPU warm-up.

    measure_batches : int
        Number of batches used for inference-time measurement.

    isTrain : bool
        Passed directly to your model forward function.

    isQuery : bool
        Passed directly to your model forward function.

    return_mode : str
        "first_tensor": use only the first tensor output for tracing.
        "all_tensors": use all tensor outputs for tracing.

    print_unsupported_ops : bool
        Whether to print unsupported operators from fvcore.
    """

    device = torch.device(device if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    wrapped_model = TraceSafeGeoWrapper(
        model=model,
        isTrain=isTrain,
        isQuery=isQuery,
        return_mode=return_mode
    ).to(device)

    wrapped_model.eval()

    # --------------------------------------------------------
    # Parameter count
    # --------------------------------------------------------
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # --------------------------------------------------------
    # Model size
    # --------------------------------------------------------
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    model_size_mb = (param_size + buffer_size) / (1024 ** 2)

    # --------------------------------------------------------
    # GFLOPs calculation using one real batch
    # --------------------------------------------------------
    first_batch = next(iter(dataloader))
    anchor, positive = get_inputs_from_osv500k_batch(first_batch, device)

    with torch.no_grad():
        flops = FlopCountAnalysis(wrapped_model, (anchor, positive))
        gflops_per_batch = flops.total() / 1e9

    batch_size = anchor.shape[0]
    gflops_per_image_pair = gflops_per_batch / batch_size

    if print_unsupported_ops:
        unsupported = flops.unsupported_ops()
        if len(unsupported) > 0:
            print("\nUnsupported operators in fvcore FLOPs calculation:")
            print(unsupported)
            print(
                "Note: GFLOPs may be slightly underestimated if important ops are unsupported.\n"
            )

    # --------------------------------------------------------
    # Warm-up
    # --------------------------------------------------------
    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= warmup_batches:
                break

            anchor, positive = get_inputs_from_osv500k_batch(batch, device)
            _ = wrapped_model(anchor, positive)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # --------------------------------------------------------
    # Inference-time measurement
    # --------------------------------------------------------
    total_time_ms = 0.0
    total_samples = 0
    total_batches = 0

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            if i >= measure_batches:
                break

            anchor, positive = get_inputs_from_osv500k_batch(batch, device)

            if device.type == "cuda":
                starter = torch.cuda.Event(enable_timing=True)
                ender = torch.cuda.Event(enable_timing=True)

                torch.cuda.synchronize()
                starter.record()

                _ = wrapped_model(anchor, positive)

                ender.record()
                torch.cuda.synchronize()

                elapsed_ms = starter.elapsed_time(ender)

            else:
                start = time.perf_counter()
                _ = wrapped_model(anchor, positive)
                end = time.perf_counter()

                elapsed_ms = (end - start) * 1000

            total_time_ms += elapsed_ms
            total_samples += anchor.shape[0]
            total_batches += 1

    if total_batches == 0:
        raise RuntimeError(
            "No batches were measured. Check that your dataloader is not empty."
        )

    avg_time_per_batch_ms = total_time_ms / total_batches
    avg_time_per_image_pair_ms = total_time_ms / total_samples

    results = {
        "Total Params (M)": total_params / 1e6,
        "Trainable Params (M)": trainable_params / 1e6,
        "Model Size (MB)": model_size_mb,
        "GFLOPs / Batch": gflops_per_batch,
        "GFLOPs / Image Pair": gflops_per_image_pair,
        "Inference Time / Batch (ms)": avg_time_per_batch_ms,
        "Inference Time / Image Pair (ms)": avg_time_per_image_pair_ms,
        "Measured Batches": total_batches,
        "Measured Samples": total_samples,
        "Batch Size": batch_size,
    }

    return results


# ============================================================
# 4. Example usage inside your main.py
# ============================================================

"""
from measure_metadata import measure_efficiency_osv500k

results = measure_efficiency_osv500k(
    model=model,
    dataloader=test_loader,
    device="cuda",
    warmup_batches=10,
    measure_batches=50,
    isTrain=True,
    isQuery=True,
    return_mode="first_tensor"
)

print("\nEfficiency Results")
print("=" * 50)
for k, v in results.items():
    if isinstance(v, float):
        print(f"{k}: {v:.4f}")
    else:
        print(f"{k}: {v}")
"""