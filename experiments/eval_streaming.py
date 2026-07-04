"""Строгая проверка гипотезы: cache-hit на ЗАДАННОМ потоке (teacher-forcing).

Проблема свободной генерации: обученная на мотивах модель сама сваливается в
повтор, поэтому и рутинный, и "новый" промпты дают одинаково повторяющиеся
продолжения. Чтобы честно проверить "рутина -> дёшево, новое -> дорого", мы
НЕ даём модели генерировать свободно, а ПРОГОНЯЕМ через неё фиксированный поток
токенов и на каждом шаге спрашиваем: "этот следующий токен память ожидала?"

Метрика cache-hit тут = доля позиций, где confidence памяти превысил alpha,
то есть где токен был бы взят из памяти без полного decode.
"""
from __future__ import annotations

import sys, os, json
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


def stream_eval(gen: DeltaMemGenerator, stream: torch.Tensor):
    """Teacher-forcing прогон: контекст растёт реальными токенами потока."""
    gen.reset()
    hits = 0
    steps = 0
    ctx = stream[:1].clone()
    for t in range(1, stream.numel()):
        tr = gen.step(ctx)             # память оценивает следующий токен
        if tr.cache_hit:
            hits += 1
        steps += 1
        ctx = torch.cat([ctx, stream[t:t + 1]])   # форсим настоящий токен потока
        ctx = ctx[-gen.cfg.buffer_size:]
    return hits / max(1, steps), hits, steps


def main():
    cfg = DeltaMemConfig()
    torch.manual_seed(cfg.seed)
    model = load_model(cfg)
    gen = DeltaMemGenerator(cfg, model)

    # рутинный поток: 95% повторяющихся мотивов
    routine = build_corpus(cfg.vocab_size, length=300, repeat_ratio=0.95, seed=1)
    # новый поток: 5% повторов, почти сплошь случайные токены
    novel = build_corpus(cfg.vocab_size, length=300, repeat_ratio=0.05, seed=7)

    r_rate, r_hits, r_steps = stream_eval(gen, routine)
    n_rate, n_hits, n_steps = stream_eval(gen, novel)

    res = {
        "routine_stream": {"cache_hit_rate": round(r_rate, 3), "hits": r_hits, "steps": r_steps},
        "novel_stream": {"cache_hit_rate": round(n_rate, 3), "hits": n_hits, "steps": n_steps},
        "gap": round(r_rate - n_rate, 3),
    }
    print(json.dumps(res, ensure_ascii=False, indent=2))
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results_streaming.json")
    with open(out, "w") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("\nsaved ->", os.path.normpath(out))
    print("\n=== ВЫВОД ===")
    print(f"cache-hit рутина: {r_rate*100:.1f}%  |  новое: {n_rate*100:.1f}%  |  разрыв: {(r_rate-n_rate)*100:.1f} п.п.")
    if r_rate - n_rate > 0.15:
        print("Гипотеза подтверждена: рутина существенно дешевле нового текста.")
    else:
        print("Разрыв мал — нужна калибровка порогов (см. README, раздел 'Тюнинг').")


if __name__ == "__main__":
    main()
