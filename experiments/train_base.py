"""Быстрое обучение крошечного базового трансформера на синтетическом корпусе.

Базовая модель — это замороженный prior для ΔMEM-GEN. Обучаем её несколько
эпох, чтобы она выучила мотивы (рутину). Сохраняем веса в base_model.pt.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from deltamem.config import DeltaMemConfig
from deltamem.base_model import TinyTransformer
from deltamem.data import build_corpus, batchify


def main():
    cfg = DeltaMemConfig()
    torch.manual_seed(cfg.seed)
    model = TinyTransformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    corpus = build_corpus(cfg.vocab_size, length=20000, repeat_ratio=0.7, seed=1)
    block = 64
    x, y = batchify(corpus, block)

    steps = 400
    bs = 32
    model.train()
    for step in range(steps):
        i = torch.randint(0, x.shape[0], (bs,))
        xb, yb = x[i], y[i]
        logits, _ = model(xb)
        T = logits.shape[1]
        loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), yb[:, -T:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"step {step:4d}  loss {loss.item():.4f}")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base_model.pt")
    torch.save(model.state_dict(), out)
    print("saved ->", os.path.normpath(out))


if __name__ == "__main__":
    main()
