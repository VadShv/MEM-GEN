"""Конфигурация ΔMEM-GEN.

Все гиперпараметры прототипа собраны в одном dataclass, чтобы эксперименты
были воспроизводимы и легко варьировались.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DeltaMemConfig:
    # --- Токенайзер / словарь ---
    vocab_size: int = 512          # маленький словарь для игрушечного прототипа
    pad_id: int = 0

    # --- Базовая модель (крошечный трансформер-предсказатель) ---
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 256
    dropout: float = 0.0

    # --- Слой 1: Fast Buffer (рабочая память) ---
    buffer_size: int = 128         # окно рабочей памяти в токенах
    novelty_threshold: float = 0.90  # theta: если cos-sim с буфером выше -> "предсказано"

    # --- Слой 2: Episodic Slot Memory ---
    n_slots: int = 64              # число эпизодических слотов
    slot_dim: int = 128            # размерность латентного вектора эпизода
    write_decay: float = 0.99      # затухание важности слотов со временем
    novelty_write_gate: float = 0.60  # писать эпизод только если он достаточно нов

    # --- Слой 3: Semantic Core (наш online-механизм, НЕ TTT-E2E) ---
    # Мы НЕ обновляем веса модели градиентом на тесте (как TTT-E2E).
    # Вместо этого держим быстрый "ассоциативный" fast-weight слой
    # (внешняя key->value матрица, обновляемая правилом Хебба + EWC-якорем),
    # который живёт РЯДОМ с замороженной моделью и корректирует её prior.
    semantic_dim: int = 128
    hebb_lr: float = 0.10          # скорость хеббовского обновления fast-weights
    ewc_lambda: float = 0.05       # сила упругого якоря к консолидированному состоянию
    consolidation_period: int = 50   # раз в N токенов запускаем "сон" (replay)

    # --- Delta-генерация ---
    confidence_alpha: float = 0.75  # если уверенность предсказания памяти > alpha -> cache-hit
    delta_temperature: float = 1.0

    # --- Прочее ---
    seed: int = 42
    device: str = "cpu"

    def __post_init__(self) -> None:
        assert self.d_model % self.n_heads == 0, "d_model должно делиться на n_heads"
