"""Слой 1 — Fast Buffer (рабочая память).

Держит скользящее окно скрытых состояний последних токенов. Ключевая функция —
novelty-фильтр: если новое состояние по косинусной близости почти совпадает с
чем-то уже в буфере (sim > theta), токен считается "предсказанным" и помечается
как кандидат на cache-hit (генерировать полноценно не нужно).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import DeltaMemConfig


class FastBuffer:
    def __init__(self, cfg: DeltaMemConfig):
        self.cfg = cfg
        self.buf = torch.zeros(0, cfg.d_model, device=cfg.device)

    def reset(self) -> None:
        self.buf = torch.zeros(0, self.cfg.d_model, device=self.cfg.device)

    def novelty(self, h: torch.Tensor) -> float:
        """Возвращает max косинусную близость h к буферу (1.0 = точный повтор)."""
        if self.buf.shape[0] == 0:
            return 0.0
        sims = F.cosine_similarity(self.buf, h[None], dim=-1)
        return float(sims.max().item())

    def is_predicted(self, h: torch.Tensor) -> bool:
        """Токен считается предсказанным (cache-hit кандидат), если он не нов."""
        return self.novelty(h) >= self.cfg.novelty_threshold

    def push(self, h: torch.Tensor) -> None:
        h = h.detach().view(1, -1)
        self.buf = torch.cat([self.buf, h], dim=0)[-self.cfg.buffer_size:]

    def context_summary(self) -> torch.Tensor:
        """Сжатое представление рабочей памяти (среднее по буферу)."""
        if self.buf.shape[0] == 0:
            return torch.zeros(self.cfg.d_model, device=self.cfg.device)
        return self.buf.mean(dim=0)
