"""Адаптер реального GPT-2 (distilgpt2) под ΔMEM-GEN.

Замороженный prior. Ключевая возможность — ЧАСТИЧНЫЙ проход:
можно прогнать только первые K из N трансформер-блоков и спроецировать
результат через финальный LayerNorm + lm_head. Это даёт настоящий compute-skip
(early-exit) при cache-hit: пропускаем (N-K) блоков.

Экспонируем:
  full_forward(ids)         -> logits, hidden (все N блоков)  [полный compute]
  partial_forward(ids, K)   -> logits, hidden (только K блоков) [дешёвый путь]
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2TokenizerFast


class GPT2Adapter(nn.Module):
    def __init__(self, name: str = "distilgpt2", device: str = "cpu"):
        super().__init__()
        self.device = device
        self.tok = GPT2TokenizerFast.from_pretrained(name)
        self.model = GPT2LMHeadModel.from_pretrained(name).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_layer = self.model.config.n_layer
        self.d_model = self.model.config.n_embd
        self.vocab_size = self.model.config.vocab_size
        self._t = self.model.transformer  # wte, wpe, h[], ln_f
        self.lm_head = self.model.lm_head

    def _embed(self, ids: torch.Tensor) -> torch.Tensor:
        B, T = ids.shape
        pos = torch.arange(T, device=ids.device).unsqueeze(0)
        return self._t.wte(ids) + self._t.wpe(pos)

    def _run_blocks(self, x: torch.Tensor, upto: int) -> torch.Tensor:
        for i in range(upto):
            out = self._t.h[i](x)
            x = out[0] if isinstance(out, tuple) else out
        return x

    @torch.no_grad()
    def _project(self, x: torch.Tensor):
        x = self._t.ln_f(x)
        logits = self.lm_head(x)
        return logits[:, -1, :], x[:, -1, :]

    @torch.no_grad()
    def full_forward(self, ids: torch.Tensor):
        x = self._embed(ids)
        x = self._run_blocks(x, self.n_layer)
        return self._project(x)

    @torch.no_grad()
    def partial_forward(self, ids: torch.Tensor, k_blocks: int):
        """Только первые k_blocks блоков -> проекция. Дешёвый путь для cache-hit."""
        k = max(1, min(k_blocks, self.n_layer))
        x = self._embed(ids)
        x = self._run_blocks(x, k)
        return self._project(x)
