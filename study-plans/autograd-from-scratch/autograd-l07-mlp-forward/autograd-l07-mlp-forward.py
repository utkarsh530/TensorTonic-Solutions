import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    h = inputs

    n = len(weights)

    outputs = []

    for i in range(n):
        h = torch.tanh(weights[i] @ h + biases[i])
        outputs.append(h)

    return (h, outputs)

    
        
