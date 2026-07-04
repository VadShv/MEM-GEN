"""Кривая импакта: compute-экономия против качества по порогу recall.

Показывает честный фронт «сколько compute можно сэкономить и какой ценой
по next-token accuracy» на реальном distilgpt2, рутинном тексте.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from deltamem.gpt2_adapter import GPT2Adapter
from deltamem.gpt2_delta_generator import GPT2DeltaGenerator, GPT2Config
from experiments.eval_gpt2_impact import ROUTINE, run_stream


def main():
    a = GPT2Adapter("distilgpt2", device="cpu")
    ids = torch.tensor(a.tok(ROUTINE)["input_ids"])
    rows = []
    for thr in [0.85, 0.88, 0.90, 0.92, 0.95]:
        g = GPT2DeltaGenerator(a, GPT2Config(k_blocks_earlyexit=2, recall_sim_threshold=thr))
        r = run_stream(g, ids)
        rows.append({"threshold": thr, **r})
        print(f"thr={thr}: cache-hit {r['cache_hit_rate']*100:4.0f}%  "
              f"compute -{r['compute_saved_frac']*100:2.0f}%  "
              f"acc ΔMEM {r['next_token_acc_delta']*100:4.0f}% vs full {r['next_token_acc_full']*100:4.0f}%")
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_frontier.json")
    with open(out, "w") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)
    print("saved ->", os.path.normpath(out))


if __name__ == "__main__":
    main()
