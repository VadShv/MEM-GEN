"""\u041a\u0430\u043b\u0438\u0431\u0440\u043e\u0432\u043a\u0430 recall: \u043f\u0440\u0438 \u043a\u0430\u043a\u043e\u043c \u043f\u043e\u0440\u043e\u0433\u0435 cos-sim recall-\u0442\u043e\u043a\u0435\u043d \u0432\u0435\u0440\u043d\u044b\u0439.

\u0414\u043b\u044f \u043a\u0430\u0436\u0434\u043e\u0439 \u043f\u043e\u0437\u0438\u0446\u0438\u0438 \u0441\u0447\u0438\u0442\u0430\u0435\u043c: max cos-sim \u043a \u044d\u043f\u0438\u0437\u043e\u0434\u0430\u043c, recall-\u0442\u043e\u043a\u0435\u043d, \u0438 \u0441\u043e\u0432\u043f\u0430\u043b \u043b\u0438
\u043e\u043d \u0441 \u043f\u043e\u043b\u043d\u044b\u043c GPT-2. \u0421\u0442\u0440\u043e\u0438\u043c \u043a\u0440\u0438\u0432\u0443\u044e precision/coverage \u043f\u043e \u043f\u043e\u0440\u043e\u0433\u0430\u043c \u0438 \u043f\u043e K.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from deltamem.gpt2_adapter import GPT2Adapter
from deltamem.gpt2_delta_generator import GPT2DeltaGenerator, GPT2Config

ROUTINE = ("Dear hiring manager, thank you for your application. We have received your "
           "application and will review it shortly. Thank you for your application. We have "
           "received your application and will review it shortly. Thank you for your application. "
           "We have received your application and will review it shortly. Thank you for your "
           "application. We have received your application and will review it shortly.")


def sweep(K):
    a = GPT2Adapter("distilgpt2", device="cpu")
    gen = GPT2DeltaGenerator(a, GPT2Config(k_blocks_earlyexit=K, recall_sim_threshold=2.0))  # 2.0 => \u043d\u0438\u043a\u043e\u0433\u0434\u0430 \u043d\u0435 hit, \u0442\u043e\u043b\u044c\u043a\u043e \u0441\u0431\u043e\u0440 \u0441\u0442\u0430\u0442\u044b
    ids = torch.tensor(a.tok(ROUTINE)["input_ids"])
    rows = []
    gen.reset()
    for t in range(1, ids.numel()):
        ctx = ids[:t].view(1, -1)
        _, h_early = a.partial_forward(ctx, K)
        h = h_early[0]
        _, ep_conf, recalled = gen.episodic.retrieve(h)
        full_logits, _ = a.full_forward(ctx)
        full_tok = int(full_logits[0].argmax())
        rows.append((ep_conf, recalled, full_tok))
        tgt = a._t.wte(ids[t])
        gen.episodic.write(key=h, val=tgt, next_token=int(ids[t].item()))
    return rows


def main():
    for K in [1, 2, 3, 4]:
        rows = sweep(K)
        print(f"\n=== K={K} \u0431\u043b\u043e\u043a\u043e\u0432 ===")
        for thr in [0.80, 0.85, 0.90, 0.95, 0.98]:
            fired = [(r, ft) for (c, r, ft) in rows if c >= thr and r >= 0]
            n = len(fired)
            correct = sum(1 for (r, ft) in fired if r == ft)
            cov = n / len(rows)
            prec = correct / n if n else 0.0
            print(f"  thr={thr:.2f}: coverage={cov*100:4.0f}%  precision(vs full)={prec*100:4.0f}%  (fired {n}/{len(rows)})")


if __name__ == "__main__":
    main()
