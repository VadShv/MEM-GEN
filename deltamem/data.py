"""Синтетические данные для проверки центральной гипотезы ΔMEM-GEN.

Гипотеза: на РУТИННОМ (повторяющемся) тексте cache-hit-rate высок и генерация
почти бесплатна, а на НОВОМ тексте система тратит полный compute (delta).

Мы строим корпус из "шаблонных фраз" (мотивы, которые повторяются — имитация
рутины: типовые ответы, служебные части, повторяющиеся резюме) вперемешку со
случайными "новыми" вставками.
"""
from __future__ import annotations

import torch


def make_motifs(vocab_size: int, n_motifs: int = 8, motif_len: int = 6, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    lo, hi = 3, vocab_size  # 0=pad,1,2 служебные
    return [torch.randint(lo, hi, (motif_len,), generator=g) for _ in range(n_motifs)]


def build_corpus(vocab_size: int, length: int, repeat_ratio: float = 0.7, seed: int = 0):
    """Возвращает 1D тензор токенов.

    repeat_ratio — доля позиций, занятых повторяющимися мотивами (рутина).
    Остальное — случайные новые токены.
    """
    g = torch.Generator().manual_seed(seed)
    motifs = make_motifs(vocab_size, seed=seed)
    out = []
    while len(out) < length:
        if torch.rand(1, generator=g).item() < repeat_ratio:
            m = motifs[int(torch.randint(0, len(motifs), (1,), generator=g).item())]
            out.extend(m.tolist())
        else:
            k = int(torch.randint(2, 6, (1,), generator=g).item())
            out.extend(torch.randint(3, vocab_size, (k,), generator=g).tolist())
    return torch.tensor(out[:length], dtype=torch.long)


def batchify(seq: torch.Tensor, block: int):
    n = (seq.numel() - 1) // block
    x = seq[: n * block].view(n, block)
    y = seq[1: n * block + 1].view(n, block)
    return x, y
