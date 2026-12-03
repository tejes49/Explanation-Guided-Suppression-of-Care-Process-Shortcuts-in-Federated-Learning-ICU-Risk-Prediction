# Explanation-guided FL: penalize features whose importance DISAGREES across hospitals
import numpy as np, torch

def client_importance(model, X, n=512, seed=0):
    """Run at each client: mean |gradient x input| attribution per feature (local data only)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), min(n, len(X)), replace=False)
    x = torch.tensor(X[idx], requires_grad=True)
    model.eval()
    model(x).sum().backward()
    imp = (x.grad * x).abs().mean(0).detach().numpy()
    return imp / (imp.sum() + 1e-12)            # normalize: importances sum to 1

def topk_sparsify(v, k):
    """Privacy + communication: a client shares only its top-k feature importances."""
    out = np.zeros_like(v)
    top = np.argsort(v)[-k:]
    out[top] = v[top]
    return out

def disagreement(imps):
    """Server: per-feature coefficient of variation across clients."""
    M = np.vstack(imps)
    return M.std(0) / (M.mean(0) + 1.0 / M.shape[1])

def make_hook(client_data, lam, k=30, warmup=5, noise=0.0, log=None):
    """Called by the server after each FedAvg round. Returns per-feature penalties."""
    def hook(r, gm):
        if r + 1 < warmup:                      # let the model learn something first
            return None
        imps = []
        for i, (X, y) in enumerate(client_data):
            v = topk_sparsify(client_importance(gm, X, seed=r * 100 + i), k)
            if noise > 0:                       # optional extra privacy noise
                v = np.clip(v + np.random.normal(0, noise * v.max(), v.shape), 0, None)
            imps.append(v)
        s = disagreement(imps)
        s = s / (s.max() + 1e-12)               # scale to [0, 1]
        if log is not None:
            log.append(s)
        return torch.tensor(lam * s, dtype=torch.float32)
    return hook
