"""Диагностика: насколько ранний early-exit (K блоков) согласуется с полным GPT-2.

Отвечает на вопрос: с какого K предсказание уже совпадает с финальным?
Это определяет, где вообще возможен честный cache-hit без потери качества.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from deltamem.gpt2_adapter import GPT2Adapter

TEXT = ("Dear hiring manager, thank you for your application. We have received your "
        "application and will review it shortly. Thank you for your application. "
        "The economic implications of quantum computing remain uncertain, yet several "
        "venture funds allocate capital toward error-correction startups.")


def main():
    a = GPT2Adapter("distilgpt2", device="cpu")
    ids = torch.tensor(a.tok(TEXT)["input_ids"])
    N = a.n_layer
    agree = {k: 0 for k in range(1, N + 1)}
    total = 0
    with torch.no_grad():
        for t in range(2, ids.numel()):
            ctx = ids[:t].view(1, -1)
            full_logits, _ = a.full_forward(ctx)
            full_tok = int(full_logits[0].argmax())
            for k in range(1, N + 1):
                el, _ = a.partial_forward(ctx, k)
                if int(el[0].argmax()) == full_tok:
                    agree[k] += 1
            total += 1
    print(f"positions: {total}")
    for k in range(1, N + 1):
        print(f"  K={k}/{N} блоков -> совпадение с полным GPT-2: {agree[k]/total*100:5.1f}%")


if __name__ == "__main__":
    main()
