import torch

def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    top_p: float,
    uniform_draws: torch.Tensor,
) -> torch.Tensor:

    if temperature == 0:
        return torch.argmax(logits, dim=-1)

    logits = logits / temperature
    probs = torch.softmax(logits, dim=-1)

    vals, indices = torch.sort(probs, dim=-1, descending=True, stable=True)

    # Top-k filtering
    if top_k > 0:
        vals = vals[:, :top_k]
        indices = indices[:, :top_k]

    vals = vals / vals.sum(dim=-1, keepdim=True)

    # Top-p filtering
    cumsum = torch.cumsum(vals, dim=-1)
    mask = (cumsum - vals) >= top_p
    mask[:, 0] = False
    vals[mask] = 0

    # Renormalize
    vals = vals / vals.sum(dim=-1, keepdim=True)

    # Inverse CDF sampling
    # Restore original vocabulary order
    probs = torch.zeros_like(probs)
    probs.scatter_(1, indices, vals)
    
    # Inverse CDF sampling
    cdf = torch.cumsum(probs, dim=-1)
    cdf = cdf / cdf[:, -1:]
    
    pos = torch.searchsorted(cdf, uniform_draws[:, None], right=True)
    
    return pos.squeeze(1)
