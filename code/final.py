# Final experiment code: FedAvg / FedProx / Ours / Random-feature ablation
import copy, numpy as np, torch, torch.nn as nn
from helpers import MLP
from fl import average
from xfl import client_importance, topk_sparsify, disagreement

def local_train(model, X, y, epochs=1, lr=1e-3, penalty=None, prox_mu=0.0):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    pos_w = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    Xt, yt = torch.tensor(X), torch.tensor(y, dtype=torch.float32)
    g0 = [p.detach().clone() for p in model.parameters()]   # global weights (for FedProx)
    W1 = model.net[0].weight
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt)).split(128):
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx])
            if penalty is not None:                           # Ours / random ablation
                loss = loss + (penalty * (W1 ** 2).sum(0)).sum()
            if prox_mu > 0:                                   # FedProx proximal term
                loss = loss + prox_mu / 2 * sum(((p - q) ** 2).sum() for p, q in zip(model.parameters(), g0))
            loss.backward(); opt.step()
    return model

def make_hook(client_data, lam=20.0, k=60, warmup=5, ema=0.7, shuffle_seed=None, log=None):
    """Ours (soft penalty). If shuffle_seed is set -> RANDOM ABLATION: identical penalty
    values, but assigned to randomly permuted features (fixed permutation per run)."""
    d = client_data[0][0].shape[1]
    perm = np.random.default_rng(shuffle_seed).permutation(d) if shuffle_seed is not None else None
    state = {"avg": None}
    def hook(r, gm):
        if r + 1 < warmup:
            return None
        imps = [topk_sparsify(client_importance(gm, X, seed=r * 100 + i), k)
                for i, (X, y) in enumerate(client_data)]
        s = disagreement(imps); s = s / (s.max() + 1e-12)
        state["avg"] = s if state["avg"] is None else ema * state["avg"] + (1 - ema) * s
        s = state["avg"] if perm is None else state["avg"][perm]
        if log is not None:
            log.append(s.copy())
        return torch.tensor(lam * s ** 2, dtype=torch.float32)
    return hook

def run_fl(client_data, n_features, rounds=30, seed=0, hook=None, prox_mu=0.0):
    torch.manual_seed(seed); np.random.seed(seed)
    gm = MLP(n_features); penalty = None
    for r in range(rounds):
        states, sizes = [], []
        for X, y in client_data:
            m = local_train(copy.deepcopy(gm), X, y, penalty=penalty, prox_mu=prox_mu)
            states.append(m.state_dict()); sizes.append(len(y))
        gm.load_state_dict(average(states, sizes))
        if hook is not None:
            penalty = hook(r, gm)
    return gm
