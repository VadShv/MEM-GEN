"""Слой 3 — Semantic Core: НАШ путь (не TTT-E2E).

Отличие от TTT-E2E (NVIDIA): мы НЕ делаем градиентных апдейтов весов базовой
модели во время инференса. Базовая модель заморожена. Вместо этого рядом с ней
живёт внешняя ассоциативная матрица fast-weights W (key->value), которая:

  1) обновляется gradient-free правилом Хебба на каждом шаге:
         W <- W + hebb_lr * (v - W k) k^T        (delta-rule / Oja-подобное)
     то есть "запоминает" ассоциацию контекст->желаемая коррекция мгновенно;

  2) удерживается упругим EWC-якорем к КОНСОЛИДИРОВАННОМУ состоянию W_star:
         W <- W - ewc_lambda * (W - W_star)
     что гасит catastrophic forgetting без переобучения;

  3) во время "сна" (replay) абстрагирует часто повторяющиеся ассоциации в W_star
     (долгосрочная семантика), а редкие — забывает.

Semantic Core отдаёт prior-коррекцию pred = W @ context, которая складывается с
предсказанием базовой модели и эпизодической памяти в delta-генераторе.

Такой fast-weight/Hebbian путь принципиально дешевле TTT-E2E (нет backprop на
тесте), локально-объясним (одна матрица ассоциаций) и допускает мгновенную
персонализацию + управляемое забывание.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import DeltaMemConfig


class SemanticCore:
    def __init__(self, cfg: DeltaMemConfig):
        self.cfg = cfg
        D = cfg.semantic_dim
        self.W = torch.zeros(D, D, device=cfg.device)        # текущие fast-weights
        self.W_star = torch.zeros(D, D, device=cfg.device)   # консолидированное состояние
        self.assoc_count = torch.zeros(D, device=cfg.device) # грубый счётчик активности каналов
        self.step = 0

    def reset(self) -> None:
        self.__init__(self.cfg)

    def predict(self, context: torch.Tensor) -> torch.Tensor:
        """Prior-коррекция от долгосрочной семантики."""
        c = F.normalize(context, dim=-1)
        return self.W @ c

    def hebb_update(self, context: torch.Tensor, target: torch.Tensor) -> None:
        """Мгновенная ассоциация контекст->цель (без градиента базовой модели)."""
        k = F.normalize(context, dim=-1)
        v = target
        pred = self.W @ k
        # delta-rule: тянем предсказание к цели вдоль направления k
        self.W = self.W + self.cfg.hebb_lr * torch.outer(v - pred, k)
        # EWC-якорь к консолидированному состоянию
        self.W = self.W - self.cfg.ewc_lambda * (self.W - self.W_star)
        self.assoc_count += k.abs()
        self.step += 1
        if self.step % self.cfg.consolidation_period == 0:
            self.consolidate()

    def consolidate(self) -> None:
        """'Сон': часто активные ассоциации перетекают в W_star, редкие затухают."""
        activity = (self.assoc_count / (self.assoc_count.max() + 1e-8)).clamp(0, 1)
        gate = activity[None, :]                       # 1 x D по каналам-ключам
        # переносим устойчивую часть W в долгосрочное W_star
        self.W_star = self.W_star + 0.5 * gate * (self.W - self.W_star)
        # забывание редкого в рабочих fast-weights
        self.W = self.W * (0.5 + 0.5 * gate)
        self.assoc_count *= 0.5

    def stats(self) -> dict:
        return {
            "W_norm": float(self.W.norm().item()),
            "W_star_norm": float(self.W_star.norm().item()),
            "consolidations": self.step // self.cfg.consolidation_period,
        }
