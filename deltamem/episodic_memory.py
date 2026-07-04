"""Слой 2 — Episodic Slot Memory (эпизодическая память).

Фиксированный набор из K слотов. Каждый слот хранит латентный вектор эпизода,
его "важность" и счётчик обращений. Запись — конкурентная: новый достаточно
новый эпизод вытесняет слот с наименьшей важностью.

Помимо retrieval слои непрерывно отдают "фоновое предсказание" — взвешенную
по близости смесь value-векторов слотов, которая идёт в prior delta-генератора.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import DeltaMemConfig


class EpisodicSlotMemory:
    def __init__(self, cfg: DeltaMemConfig):
        self.cfg = cfg
        K, D = cfg.n_slots, cfg.slot_dim
        self.keys = torch.zeros(K, D, device=cfg.device)
        self.vals = torch.zeros(K, D, device=cfg.device)
        self.next_token = torch.full((K,), -1, dtype=torch.long, device=cfg.device)  # какой токен реально следовал
        self.importance = torch.zeros(K, device=cfg.device)
        self.hits = torch.zeros(K, device=cfg.device)
        self.filled = torch.zeros(K, dtype=torch.bool, device=cfg.device)

    def reset(self) -> None:
        self.__init__(self.cfg)

    # --- Чтение ---
    def retrieve(self, query: torch.Tensor, topk: int = 4):
        """Возвращает (смесь value, вес совпадения, recalled_token). Обновляет важность."""
        if not self.filled.any():
            return torch.zeros(self.cfg.slot_dim, device=self.cfg.device), 0.0, -1
        mask = self.filled
        sims = F.cosine_similarity(self.keys[mask], query[None], dim=-1)
        k = min(topk, sims.shape[0])
        top_sims, top_idx = sims.topk(k)
        weights = top_sims.clamp(min=0).softmax(dim=0)
        idx_global = torch.nonzero(mask).squeeze(-1)[top_idx]
        mixed = (weights[:, None] * self.vals[idx_global]).sum(dim=0)
        # токен, который РЕАЛЬНО следовал за ближайшим эпизодом (associative recall)
        best_local = int(top_sims.argmax())
        recalled_token = int(self.next_token[idx_global[best_local]].item())
        # апдейт важности/обращений
        self.hits[idx_global] += 1
        self.importance[idx_global] += top_sims.clamp(min=0)
        match_conf = float(top_sims.max().clamp(min=0).item())
        return mixed, match_conf, recalled_token

    # --- Запись (конкурентная) ---
    def write(self, key: torch.Tensor, val: torch.Tensor, next_token: int = -1) -> bool:
        """Пишем эпизод (контекст->следующий токен). Если похожий есть — обновляем его."""
        self.importance *= self.cfg.write_decay  # общее затухание
        if self.filled.any():
            sims = F.cosine_similarity(self.keys[self.filled], key[None], dim=-1)
            if float(sims.max().item()) > self.cfg.novelty_write_gate:
                # уже есть похожий эпизод — ОБНОВЛЯЕМ его next_token (учёт свежего факта)
                gi = torch.nonzero(self.filled).squeeze(-1)[int(sims.argmax())]
                self.next_token[gi] = next_token
                self.importance[gi] += 1.0
                return False
        # выбираем слот: пустой, иначе наименее важный
        if (~self.filled).any():
            slot = int(torch.nonzero(~self.filled)[0].item())
        else:
            slot = int(self.importance.argmin().item())
        self.keys[slot] = key.detach()
        self.vals[slot] = val.detach()
        self.next_token[slot] = next_token
        self.importance[slot] = 1.0
        self.hits[slot] = 0
        self.filled[slot] = True
        return True

    def stats(self) -> dict:
        return {
            "filled_slots": int(self.filled.sum().item()),
            "mean_importance": float(self.importance[self.filled].mean().item())
            if self.filled.any() else 0.0,
        }
