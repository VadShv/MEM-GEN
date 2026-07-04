"""Дымовые тесты: компоненты не падают и соблюдают базовые инварианты."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from deltamem import (DeltaMemConfig, TinyTransformer, FastBuffer,
                      EpisodicSlotMemory, SemanticCore, DeltaMemGenerator)


def test_fast_buffer_novelty():
    cfg = DeltaMemConfig()
    b = FastBuffer(cfg)
    h = torch.randn(cfg.d_model)
    assert b.novelty(h) == 0.0            # пустой буфер
    b.push(h)
    assert b.novelty(h) > 0.99            # точный повтор -> высокая близость


def test_episodic_write_dedup():
    cfg = DeltaMemConfig()
    m = EpisodicSlotMemory(cfg)
    k = torch.randn(cfg.slot_dim); v = torch.randn(cfg.slot_dim)
    assert m.write(k, v, next_token=7) is True
    assert m.write(k, v, next_token=7) is False   # дубликат не пишется
    assert m.stats()["filled_slots"] == 1
    _, _, recalled = m.retrieve(k)
    assert recalled == 7                           # associative recall возвращает токен


def test_semantic_consolidation_moves_wstar():
    cfg = DeltaMemConfig(consolidation_period=5)
    s = SemanticCore(cfg)
    before = s.W_star.norm().item()
    for _ in range(5):
        s.hebb_update(torch.randn(cfg.semantic_dim), torch.randn(cfg.semantic_dim))
    assert s.W_star.norm().item() >= before   # консолидация наполнила W_star


def test_generator_runs_and_fidelity():
    cfg = DeltaMemConfig()
    torch.manual_seed(0)
    gen = DeltaMemGenerator(cfg, TinyTransformer(cfg))
    seq, traces = gen.generate(torch.tensor([3, 4, 5]), max_new_tokens=20)
    assert seq.numel() == 23
    # cache-hit токены обязаны иметь корректно заполненный base_token
    for t in traces:
        assert 0 <= t.base_token < cfg.vocab_size


if __name__ == "__main__":
    test_fast_buffer_novelty()
    test_episodic_write_dedup()
    test_semantic_consolidation_moves_wstar()
    test_generator_runs_and_fidelity()
    print("OK: все дымовые тесты прошли")
