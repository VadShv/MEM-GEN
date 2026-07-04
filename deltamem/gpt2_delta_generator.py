"""ΔMEM-GEN поверх реального GPT-2 с НАСТОЯЩИМ compute-skip (early-exit).

Идея импакта: cache-hit решается по ДЕШЁВОМУ раннему предсказанию (первые K
блоков). Если память/ранний prior уверены — мы НЕ гоняем оставшиеся (N-K)
блоков вообще и берём токен из early-exit головы. Иначе — полный проход.

Экономия compute (proxy на FLOPs) считается честно как доля пропущенных
блоков: на cache-hit тратим K/N вычислений блоков вместо N/N.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .gpt2_adapter import GPT2Adapter
from .fast_buffer import FastBuffer
from .episodic_memory import EpisodicSlotMemory
from .semantic_core import SemanticCore
from .config import DeltaMemConfig


@dataclass
class GPT2Config:
    k_blocks_earlyexit: int = 2      # сколько блоков считаем на дешёвом пути (из n_layer)
    # cache-hit теперь управляется associative recall эпизодической памяти:
    # берём токен из памяти, только если контекст ОЧЕНЬ похож на виденный.
    recall_sim_threshold: float = 0.92   # консервативный безопасный порог (почти без потери качества)
    novelty_threshold: float = 0.85
    n_slots: int = 512
    hebb_lr: float = 0.05
    ewc_lambda: float = 0.03
    consolidation_period: int = 128


@dataclass
class GPT2Trace:
    token: int
    cache_hit: bool
    confidence: float
    blocks_used: int
    full_token: int          # что дал бы ПОЛНЫЙ GPT-2 (ground truth)
    agrees_full: bool


class GPT2DeltaGenerator:
    def __init__(self, adapter: GPT2Adapter, cfg: GPT2Config):
        self.a = adapter
        self.cfg = cfg
        D = adapter.d_model
        mem_cfg = DeltaMemConfig(
            d_model=D, semantic_dim=D, slot_dim=D,
            n_slots=cfg.n_slots, buffer_size=128,
            novelty_threshold=cfg.novelty_threshold,
            hebb_lr=cfg.hebb_lr, ewc_lambda=cfg.ewc_lambda,
            consolidation_period=cfg.consolidation_period, device=adapter.device,
        )
        self.buffer = FastBuffer(mem_cfg)
        self.episodic = EpisodicSlotMemory(mem_cfg)
        self.semantic = SemanticCore(mem_cfg)
        self.n_steps = 0
        self.n_cache_hits = 0
        self.blocks_used_total = 0
        self.blocks_full_total = 0

    def reset(self):
        self.buffer.reset(); self.episodic.reset(); self.semantic.reset()
        self.n_steps = 0; self.n_cache_hits = 0
        self.blocks_used_total = 0; self.blocks_full_total = 0

    @torch.no_grad()
    def step(self, ids: torch.Tensor, teacher_next: int | None = None) -> GPT2Trace:
        idx = ids.view(1, -1)
        N = self.a.n_layer
        K = self.cfg.k_blocks_earlyexit
        self.blocks_full_total += N  # эталон: полный GPT-2 всегда тратит N блоков

        # --- Дешёвый путь: K блоков -> скрытое состояние для запроса памяти ---
        _, h_early = self.a.partial_forward(idx, K)
        h = h_early[0]

        # associative recall: насколько похож контекст на виденный + какой токен следовал
        ep_mix, ep_conf, recalled_token = self.episodic.retrieve(h)

        strong_recall = (ep_conf >= self.cfg.recall_sim_threshold
                         and recalled_token >= 0 and self.n_steps > 0)

        if strong_recall:
            # --- CACHE-HIT: токен из памяти, НЕ гоняем оставшиеся (N-K) блоков ---
            token = recalled_token
            blocks_used = K
            cache_hit = True
            confidence = ep_conf
            self.n_cache_hits += 1
            # полный токен — только для метрики качества (в проде не считается)
            full_logits, _ = self.a.full_forward(idx)
            full_token = int(full_logits[0].argmax().item())
        else:
            # --- MISS: полный проход GPT-2, память лишь сдвигает логиты ---
            full_logits, h_full = self.a.full_forward(idx)
            full_logits = full_logits[0]; h = h_full[0]
            sem_pred = self.semantic.predict(h)
            delta = self.a.lm_head(F.normalize(ep_mix + sem_pred, dim=-1))
            token = int((full_logits + delta).argmax().item())
            blocks_used = N
            cache_hit = False
            confidence = ep_conf
            full_token = int(full_logits.argmax().item())

        self.blocks_used_total += blocks_used

        # обновление памяти по факту (teacher-forcing использует реальный следующий токен)
        commit = teacher_next if teacher_next is not None else token
        tgt = self.a._t.wte(torch.tensor(commit, device=self.a.device))
        # ключ эпизода = раннее скрытое состояние (доступно дешёво), commit = что реально следовало
        self.episodic.write(key=h_early[0], val=tgt, next_token=commit)
        self.semantic.hebb_update(context=h_early[0], target=tgt)
        self.buffer.push(h_early[0])

        self.n_steps += 1
        return GPT2Trace(token, cache_hit, confidence, blocks_used,
                         full_token, token == full_token)

    def compute_saved(self) -> float:
        """Доля сэкономленных блок-вычислений относительно полного GPT-2."""
        if self.blocks_full_total == 0:
            return 0.0
        return 1.0 - self.blocks_used_total / self.blocks_full_total

    def cache_hit_rate(self) -> float:
        return self.n_cache_hits / max(1, self.n_steps)
