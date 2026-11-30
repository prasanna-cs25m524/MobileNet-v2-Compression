import os
import random
import numpy as np
import torch
import torch.nn as nn


# setting random seeds across python numpy and torch so all runs give exact same results
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)


# Used PyTorch register_forward_hook logic to track each layer output size dynamically during inference
# Needed to measure activation memory and compression ratio
def measure_activation_memory(model, input_shape=(1, 3, 32, 32), act_bits=8, device='cpu'):
    activation_elements = []
    hooks = []

    # hook function that captures output shape of each layer during forward pass
    def hook_fn(module, input_val, output_val):
        if isinstance(output_val, torch.Tensor):
            activation_elements.append((module.__class__.__name__, output_val.numel()))
        elif isinstance(output_val, (tuple, list)):
            for item in output_val:
                if isinstance(item, torch.Tensor):
                    activation_elements.append((module.__class__.__name__, item.numel()))

    # register forward hooks on all leaf layers of model
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(hook_fn))

    model.eval()
    dummy_input = torch.zeros(input_shape, device=device)

    # run 1 test image through model to trigger hooks
    with torch.no_grad():
        _ = model(dummy_input)

    # remove hooks after forward pass is done
    for h in hooks:
        h.remove()

    # calculate total activation elements and compression ratio
    total_elements = sum(count for _, count in activation_elements)
    fp32_bytes = total_elements * 4.0
    quant_bytes = total_elements * (act_bits / 8.0)
    cr_activations = fp32_bytes / max(quant_bytes, 1.0)

    results = {
        "batch_size": input_shape[0],
        "total_elements": total_elements,
        "fp32_kb": fp32_bytes / 1024.0,
        "fp32_mb": fp32_bytes / (1024.0 * 1024.0),
        "quant_kb": quant_bytes / 1024.0,
        "quant_mb": quant_bytes / (1024.0 * 1024.0),
        "act_bits": act_bits,
        "compression_ratio": cr_activations,
        "layer_breakdown": activation_elements
    }

    return results


# counts total parameters in model by summing numel of each tensor
def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total_params, "trainable": trainable_params}
