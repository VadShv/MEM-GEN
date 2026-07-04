"""Главный эксперимент ΔMEM-GEN.

Проверяем центральную гипотезу:
  - на РУТИННОМ (повторяющемся) тексте cache-hit-rate высок и вычислений тратится
    мало (много токенов берётся из памяти без полного decode);
  - на НОВОМ тексте cache-hit падает, система работает как полноценный декодер.

Мы измеряем:
  1) cache-hit-rate на рутинном vs новом промптах;
  2) экономию "полных decode-шагов" (proxy на compute);
  3) согласованность токенов ΔMEM-GEN с базовым argmax (чтобы cache-hit не ломал качество);
  4) поведение эпизодической и семантической памяти.
"""
from __future__ import annotations

import sys, os, time, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from deltamem.config import DeltaMemConfig
from deltamem.base_model import TinyTransformer
from deltamem.delta_generator import DeltaMemGenerator
from deltamem.data import build_corpus


def load_model(cfg):
    model = TinyTransformer(cfg)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "base_model.pt")
    model.load_state_dict(torch.load(path, map_location=cfg.device))
    return model


def run_on(gen: DeltaMemGenerator, prompt: torch.Tensor, n_new: int):
    gen.reset()
    t0 = time.perf_counter()
    seq, traces = gen.generate(prompt, n_new)
    dt = time.perf_counter() - t0
    hits = sum(t.cache_hit for t in traces)
    avg_conf = sum(t.confidence for t in traces) / len(traces)
    avg_delta = sum(t.delta_norm for t in traces if not t.cache_hit)
    n_delta = sum(1 for t in traces if not t.cache_hit)
    avg_delta = avg_delta / max(1, n_delta)
    # качество: доля cache-hit токенов, совпавших с чистым базовым argmax
    hit_traces = [t for t in traces if t.cache_hit]
    hit_fidelity = (sum(t.agrees_with_base for t in hit_traces) / len(hit_traces)) if hit_traces else None
    return {
        "n_new": n_new,
        "cache_hits": hits,
        "cache_hit_rate": round(hits / n_new, 3),
        "cache_hit_fidelity_vs_base": round(hit_fidelity, 3) if hit_fidelity is not None else None,
        "avg_confidence": round(avg_conf, 3),
        "avg_delta_norm_on_miss": round(avg_delta, 3),
        "wall_time_s": round(dt, 3),
        "episodic": gen.episodic.stats(),
        "semantic": gen.semantic.stats(),
    }


def main():
    cfg = DeltaMemConfig()
    torch.manual_seed(cfg.seed)
    model = load_model(cfg)
    gen = DeltaMemGenerator(cfg, model)

    # рутинный промпт: почти сплошные повторяющиеся мотивы
    routine = build_corpus(cfg.vocab_size, length=200, repeat_ratio=0.95, seed=1)[:16]
    # новый промпт: почти сплошь случайные токены
    novel = build_corpus(cfg.vocab_size, length=200, repeat_ratio=0.05, seed=7)[:16]

    results = {
        "config": {
            "novelty_threshold": cfg.novelty_threshold,
            "confidence_alpha": cfg.confidence_alpha,
            "n_slots": cfg.n_slots,
            "hebb_lr": cfg.hebb_lr,
            "ewc_lambda": cfg.ewc_lambda,
        },
        "routine_text": run_on(gen, routine, n_new=120),
        "novel_text": run_on(gen, novel, n_new=120),
    }

    print(json.dumps(results, ensure_ascii=False, indent=2))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results.json")
    with open(out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nsaved ->", os.path.normpath(out))

    r, n = results["routine_text"], results["novel_text"]
    print("\n=== ВЫВОД ===")
    print(f"cache-hit на рутине: {r['cache_hit_rate']*100:.1f}%  |  на новом: {n['cache_hit_rate']*100:.1f}%")
    saved = r["cache_hits"]
    print(f"на рутинном тексте {saved}/{r['n_new']} токенов взяты из памяти без полного decode")


if __name__ == "__main__":
    main()
