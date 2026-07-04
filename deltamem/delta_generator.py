"""Ядро ΔMEM-GEN: delta-генерация токена.

Принцип: токен рождается НЕ как "следующий вероятный из нуля", а как
минимальная поправка (delta) к тому, что память уже ОЖИДАЕТ.

Пошагово (Шаг A -> Шаг B):

  A. Собираем предсказание памяти:
       h        = скрытое состояние базовой модели (последняя позиция)
       ep_mix   = фоновое предсказание эпизодической памяти (Слой 2)
       sem_pred = prior-коррекция семантики (Слой 3)
       expected = проекция (h + ep_mix + sem_pred) в пространство логитов
       -> это "ожидание" памяти о следующем токене.

  B. Решаем cache-hit или delta:
     - novelty из Fast Buffer + уверенность памяти дают confidence.
     - Если confidence > alpha  -> CACHE-HIT: берём argmax ожидания памяти
       БЕЗ полного forward базовой головы (экономия вычислений). Дельта = 0.
     - Иначе -> DELTA: базовая модель даёт свои логиты, а память лишь
       СДВИГАЕТ их (delta в logit-пространстве). Генерируем полноценно.

После шага пишем эпизод (Слой 2) и обновляем семантику (Слой 3, Хебб).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .config import DeltaMemConfig
from .base_model import TinyTransformer
from .fast_buffer import FastBuffer
from .episodic_memory import EpisodicSlotMemory
from .semantic_core import SemanticCore


@dataclass
class StepTrace:
    token: int
    cache_hit: bool
    confidence: float
    novelty: float
    delta_norm: float
    base_token: int          # что бы выдала чистая базовая модель (ground-truth prior)
    agrees_with_base: bool   # совпал ли выбранный токен с базовым


class DeltaMemGenerator:
    def __init__(self, cfg: DeltaMemConfig, model: TinyTransformer):
        self.cfg = cfg
        self.model = model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.buffer = FastBuffer(cfg)
        self.episodic = EpisodicSlotMemory(cfg)
        self.semantic = SemanticCore(cfg)
        # проекция скрытого пространства памяти -> логиты (используем tied-веса головы)
        self.mem_to_logits = self.model.head  # переиспользуем, чтобы жить в одном базисе
        # счётчики для метрик
        self.n_steps = 0
        self.n_cache_hits = 0

    def reset(self) -> None:
        self.buffer.reset()
        self.episodic.reset()
        self.semantic.reset()
        self.n_steps = 0
        self.n_cache_hits = 0

    def _memory_expectation(self, h: torch.Tensor):
        """Шаг A: собираем ожидание памяти и её уверенность."""
        ep_mix, ep_conf, _ = self.episodic.retrieve(h)
        sem_pred = self.semantic.predict(h)
        expected_hidden = h + ep_mix + sem_pred
        expected_logits = self.mem_to_logits(expected_hidden)
        return expected_logits, ep_conf

    def step(self, context_ids: torch.Tensor) -> StepTrace:
        """Один шаг генерации. context_ids: 1D тензор уже сгенерированных токенов."""
        idx = context_ids.view(1, -1)
        base_logits_seq, h = self.model(idx)      # forward базовой модели
        base_logits = base_logits_seq[0, -1]      # логиты последней позиции
        h = h[0]

        expected_logits, ep_conf = self._memory_expectation(h)

        novelty = self.buffer.novelty(h)
        # Уверенность cache-hit должна отражать ИМЕННО повторяемость контекста,
        # а не общую самоуверенность базовой модели (она высока везде).
        # Поэтому ведущий сигнал = novelty (повтор рабочей памяти) и ep_conf
        # (совпадение эпизода). mem_conf используется лишь как мягкий гейт:
        # cache-hit разрешён, только если ожидание памяти согласуется с базовой
        # моделью (иначе рискуем испортить качество).
        exp_prob = expected_logits.softmax(dim=-1)
        base_prob = base_logits.softmax(dim=-1)
        mem_conf = float(exp_prob.max().item())
        # согласие памяти и базовой модели: совпадает ли argmax
        agree = 1.0 if int(exp_prob.argmax()) == int(base_prob.argmax()) else 0.0
        # repetition-driven confidence
        confidence = 0.6 * novelty + 0.25 * ep_conf + 0.15 * agree * mem_conf

        base_token = int(base_logits.argmax().item())
        if confidence >= self.cfg.confidence_alpha and self.n_steps > 0:
            # --- CACHE-HIT: токен из памяти, дельта не генерируется ---
            token = int(expected_logits.argmax().item())
            cache_hit = True
            delta_norm = 0.0
            self.n_cache_hits += 1
        else:
            # --- DELTA: память сдвигает базовые логиты ---
            delta = (expected_logits - base_logits) / self.cfg.delta_temperature
            final_logits = base_logits + delta
            token = int(final_logits.argmax().item())
            cache_hit = False
            delta_norm = float(delta.norm().item())

        # обновление памяти по факту выбранного токена
        target_vec = self.model.tok(torch.tensor(token, device=self.cfg.device))
        self.episodic.write(key=h, val=target_vec, next_token=token)
        self.semantic.hebb_update(context=h, target=target_vec)
        self.buffer.push(h)

        self.n_steps += 1
        return StepTrace(token, cache_hit, confidence, novelty, delta_norm,
                         base_token, token == base_token)

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor, max_new_tokens: int):
        seq = prompt_ids.clone().view(-1)
        traces = []
        for _ in range(max_new_tokens):
            tr = self.step(seq)
            traces.append(tr)
            seq = torch.cat([seq, torch.tensor([tr.token], device=self.cfg.device)])
        return seq, traces

    def cache_hit_rate(self) -> float:
        return self.n_cache_hits / max(1, self.n_steps)
