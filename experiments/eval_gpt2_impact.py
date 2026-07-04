"""Замер ИМПАКТА ΔMEM-GEN на реальном GPT-2 (distilgpt2).

Метрики (teacher-forcing на реальном тексте):
  - cache_hit_rate         : доля токенов, взятых из памяти (early-exit, K блоков)
  - compute_saved_frac     : доля сэкономленных трансформер-блоков (proxy на FLOPs)
  - next_token_acc_delta   : точность предсказания РЕАЛЬНОГО следующего токена (ΔMEM-GEN)
  - next_token_acc_full    : та же точность для чистого полного GPT-2 (референс качества)
  - fidelity_vs_full       : доля токенов, совпавших с полным GPT-2
  - cache_hit_precision    : из cache-hit — доля, совпавшая с полным GPT-2

Идея: ΔMEM-GEN должен экономить compute, НЕ роняя next-token accuracy ниже полного GPT-2.
"""
from __future__ import annotations

import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from deltamem.gpt2_adapter import GPT2Adapter
from deltamem.gpt2_delta_generator import GPT2DeltaGenerator, GPT2Config


# рутинный корпус: сильно повторяющийся шаблон (типовые ответы рекрутёра/поддержки)
ROUTINE = (
    "Thank you for your application. We have received your application and will review it shortly. "
) * 8

# разнообразный корпус: естественная проза без повторов
DIVERSE = (
    "The economic implications of quantum computing remain deeply uncertain, yet several venture "
    "funds have begun allocating capital toward error-correction startups. Meanwhile, marine "
    "biologists discovered an unusual bioluminescent squid near the Mariana Trench, prompting fresh "
    "debate about deep-sea metabolism and the limits of chemosynthetic energy production worldwide."
)


def run_stream(gen: GPT2DeltaGenerator, ids: torch.Tensor):
    gen.reset()
    traces = []
    correct_delta = 0
    correct_full = 0
    for t in range(1, ids.numel()):
        ref = int(ids[t].item())
        tr = gen.step(ids[:t].view(1, -1), teacher_next=ref)
        traces.append(tr)
        if tr.token == ref:
            correct_delta += 1
        if tr.full_token == ref:
            correct_full += 1
    n = len(traces)
    hits = [tr for tr in traces if tr.cache_hit]
    hit_prec = (sum(tr.agrees_full for tr in hits) / len(hits)) if hits else None
    return {
        "n_tokens": n,
        "cache_hit_rate": round(gen.cache_hit_rate(), 3),
        "compute_saved_frac": round(gen.compute_saved(), 3),
        "next_token_acc_delta": round(correct_delta / n, 3),
        "next_token_acc_full": round(correct_full / n, 3),
        "fidelity_vs_full": round(sum(tr.agrees_full for tr in traces) / n, 3),
        "cache_hit_precision_vs_full": round(hit_prec, 3) if hit_prec is not None else None,
        "cache_hits": len(hits),
    }


def main():
    torch.manual_seed(0)
    adapter = GPT2Adapter("distilgpt2", device="cpu")
    cfg = GPT2Config(k_blocks_earlyexit=2, recall_sim_threshold=0.85)
    gen = GPT2DeltaGenerator(adapter, cfg)

    results = {
        "model": "distilgpt2", "n_layer": adapter.n_layer,
        "k_blocks_earlyexit": cfg.k_blocks_earlyexit,
        "recall_sim_threshold": cfg.recall_sim_threshold,
        "streams": {},
    }
    for name, text in [("routine", ROUTINE), ("diverse", DIVERSE)]:
        ids = torch.tensor(adapter.tok(text)["input_ids"], device=adapter.device)
        results["streams"][name] = run_stream(gen, ids)

    print(json.dumps(results, ensure_ascii=False, indent=2))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_gpt2.json")
    with open(out, "w") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("\nsaved ->", os.path.normpath(out))

    r, d = results["streams"]["routine"], results["streams"]["diverse"]
    print("\n=== ИМПАКТ (distilgpt2, 6 блоков, cache-hit = 2 блока) ===")
    for tag, s in [("РУТИНА  ", r), ("РАЗНООБР", d)]:
        print(f"{tag}: cache-hit {s['cache_hit_rate']*100:4.0f}% | compute -{s['compute_saved_frac']*100:2.0f}% | "
              f"acc ΔMEM {s['next_token_acc_delta']*100:4.0f}% vs full {s['next_token_acc_full']*100:4.0f}% | "
              f"hit-precision {(s['cache_hit_precision_vs_full'] or 0)*100:3.0f}%")


if __name__ == "__main__":
    main()
