# Version 2: smoother disagreement scores (bigger top-k + averaging over rounds)
#            and two ways to act on them: soft penalty or hard masking
import numpy as np, torch
from xfl import client_importance, topk_sparsify, disagreement

def make_hook2(client_data, mode="mask", lam=5.0, q=0.85, k=60, warmup=5, ema=0.7, log=None):
    state = {"avg": None}
    def hook(r, gm):
        if r + 1 < warmup:
            return None
        imps = [topk_sparsify(client_importance(gm, X, seed=r * 100 + i), k)
                for i, (X, y) in enumerate(client_data)]
        s = disagreement(imps)
        s = s / (s.max() + 1e-12)
        # running average over rounds -> stable scores
        state["avg"] = s if state["avg"] is None else ema * state["avg"] + (1 - ema) * s
        s = state["avg"]
        if log is not None:
            log.append(s.copy())
        if mode == "soft":
            pen = lam * s ** 2                      # squaring sharpens the scores
        else:                                       # "mask": switch off the top (1-q) features
            n_mask = int(round((1 - q) * len(s)))
            flagged = np.zeros(len(s), dtype=bool)
            flagged[np.argsort(s)[::-1][:n_mask]] = True
            flagged &= s > 0                        # never mask features nobody relies on
            with torch.no_grad():
                gm.net[0].weight[:, torch.tensor(flagged)] = 0.0
            pen = np.where(flagged, 100.0, 0.0)     # keep them switched off
        return torch.tensor(pen, dtype=torch.float32)
    return hook
