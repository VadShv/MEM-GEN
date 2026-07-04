# MEM-GEN (ΔMEM-GEN)

![python](https://img.shields.io/badge/python-3.10%2B-blue)
![pytorch](https://img.shields.io/badge/PyTorch-CPU-ee4c2c)
![license](https://img.shields.io/badge/license-MIT-green)
![status](https://img.shields.io/badge/status-research%20prototype-orange)

**Архитектура дифференциальной памяти с delta-генерацией токенов.**

Рабочий прототип на PyTorch (CPU). Проверяет один тезис:

> Токен рождается не как «следующий вероятный из нуля», а как **минимальная поправка (Δ) к тому, что иерархическая память уже ожидает**. Рутинный текст генерируется почти бесплатно (cache-hit), а полная вычислительная мощность тратится только на новое.

---

## Ключевой результат

Строгая потоковая проверка (teacher-forcing, `experiments/eval_streaming.py`):

| Поток | Cache-hit rate | Смысл |
|---|---|---|
| **Рутинный** (95% повторяющихся мотивов) | **68.6%** | 2 из 3 токенов взяты из памяти без полного decode |
| **Новый** (5% повторов, случайные токены) | **8.0%** | почти всё генерируется полноценно (delta) |
| **Разрыв** | **60.5 п.п.** | гипотеза подтверждена: рутина ≫ дешевле нового |

Дополнительно: **cache-hit fidelity vs base = 1.0** — токены, взятые из памяти, полностью совпадают с тем, что выдал бы чистый базовый декодер, то есть экономия compute **не портит качество** (`experiments/run_experiment.py`).

Цифры воспроизводимы: `seed=42`, крошечная модель (d_model=128, 3 слоя), CPU.

> Перенос на настоящий GPT-2 (distilgpt2) с реальным compute-skip и честным замером
> импакта — см. **[IMPACT_GPT2.md](IMPACT_GPT2.md)**.

> `base_model.pt` не хранится в репозитории (в `.gitignore`) — веса детерминированно
> пересоздаются командой `python experiments/train_base.py`.

---

## Архитектура

```
                     context ids
                          │
                 ┌────────▼────────┐
                 │  Base model     │  замороженный prior (TinyTransformer)
                 │  (frozen)       │  → base_logits, hidden h
                 └───────┬─────────┘
                         │ h
        ┌────────────────┼─────────────────────┐
        ▼                ▼                       ▼
 ┌─────────────┐  ┌──────────────┐      ┌────────────────┐
 │ Слой 1      │  │ Слой 2       │      │ Слой 3         │
 │ Fast Buffer │  │ Episodic     │      │ Semantic Core  │
 │ (рабочая)   │  │ Slot Memory  │      │ (fast-weights) │
 │ novelty θ   │  │ конкурентная │      │ Хебб + EWC     │
 └──────┬──────┘  │ запись       │      │ + консолидация │
        │         └──────┬───────┘      └───────┬────────┘
        │ novelty        │ ep_mix, ep_conf      │ sem_pred
        └────────────────┼──────────────────────┘
                         ▼
              expected = head(h + ep_mix + sem_pred)   ← «ожидание памяти»
                         │
             confidence = 0.6·novelty + 0.25·ep_conf + 0.15·agree·mem_conf
                         │
          ┌──────────────┴───────────────┐
   confidence ≥ α                   иначе
          ▼                              ▼
   CACHE-HIT                         DELTA
   token = argmax(expected)          delta = expected − base_logits
   Δ = 0, decode не нужен            token = argmax(base_logits + delta)
```

### Формализация

Классический авторегресс:
```
t_{n+1} = argmax P(t | t_1..t_n)
```
ΔMEM-GEN:
```
t_{n+1} = M_pred(t_n)  ⊕  Δ_error(t_{n+1})
```
где `M_pred` — предсказание из 3-уровневой памяти, `Δ_error` — минимальная поправка, которую нужно сгенерировать. Если `M_pred` уверено (confidence ≥ α) → `Δ = 0` (cache-hit).

---

## Три слоя памяти

**Слой 1 — Fast Buffer** (`fast_buffer.py`). Скользящее окно скрытых состояний. Даёт `novelty(h)` = max косинусная близость к буферу. Высокая близость = «уже видели» = кандидат на cache-hit. Это ведущий сигнал уверенности.

**Слой 2 — Episodic Slot Memory** (`episodic_memory.py`). K фиксированных слотов (key→value эпизода) с «важностью». Запись **конкурентная**: новый эпизод вытесняет наименее важный слот, дубликаты не пишутся (novelty-gate). Отдаёт фоновое предсказание — взвешенную по близости смесь value.

**Слой 3 — Semantic Core** (`semantic_core.py`) — **наш путь, не TTT-E2E** (см. ниже).

---

## Почему Слой 3 — НЕ TTT-E2E (наш путь)

NVIDIA TTT-E2E и родственные test-time-training методы **обновляют веса самой модели градиентом на инференсе**. Мы сознательно пошли иначе:

| | TTT-E2E (NVIDIA) | Semantic Core (ΔMEM-GEN) |
|---|---|---|
| Что обновляется | веса базовой модели | **внешняя** матрица fast-weights `W`, модель заморожена |
| Как | backprop на тесте | **gradient-free** правило Хебба / delta-rule |
| Забывание | неявное | явный **EWC-якорь** к `W_star` + управляемый forgetting |
| Стоимость | высокая (обратный проход) | дёшево (один outer product) |
| Объяснимость | размазано по весам | одна матрица ассоциаций контекст→коррекция |

Механика (`SemanticCore`):
1. **Хебб/delta-rule:** `W ← W + η·(v − W·k)·kᵀ` — мгновенно запоминает ассоциацию контекст→желаемая коррекция.
2. **EWC-якорь:** `W ← W − λ·(W − W_star)` — гасит catastrophic forgetting без переобучения.
3. **Консолидация («сон»):** раз в N шагов частые ассоциации перетекают в долгосрочное `W_star`, редкие затухают. В прогоне видно, как `W_star_norm` растёт с 0 → 2.7 (память консолидируется).

Это даёт мгновенную персонализацию, управляемое забывание и объяснимость — и не конкурирует лоб-в-лоб с NVIDIA.

---

## Структура проекта

```
deltamem_gen/
├── deltamem/
│   ├── config.py            # все гиперпараметры (DeltaMemConfig)
│   ├── base_model.py        # TinyTransformer — замороженный prior
│   ├── fast_buffer.py       # Слой 1
│   ├── episodic_memory.py   # Слой 2
│   ├── semantic_core.py     # Слой 3 (наш fast-weight путь)
│   ├── delta_generator.py   # ЯДРО: cache-hit vs delta
│   └── data.py              # синтетический корпус (рутина vs новое)
├── experiments/
│   ├── train_base.py        # обучение базовой модели → base_model.pt
│   ├── run_experiment.py    # свободная генерация + fidelity
│   └── eval_streaming.py    # СТРОГАЯ проверка гипотезы (teacher-forcing)
├── tests/test_smoke.py      # дымовые тесты инвариантов
├── base_model.pt            # веса базовой модели (создаётся train_base.py)
├── results.json             # метрики свободной генерации
└── results_streaming.json   # метрики потоковой проверки
```

## Запуск

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu

python experiments/train_base.py      # 1) обучить базовую модель (~10 c на CPU)
python experiments/eval_streaming.py  # 2) строгая проверка гипотезы
python experiments/run_experiment.py  # 3) генерация + fidelity
python tests/test_smoke.py            # 4) тесты
```

---

## Что это доказывает и чего пока нет

**Доказано на прототипе:**
- Delta-механизм отделяет рутину от нового: разрыв cache-hit 60.5 п.п.
- Cache-hit не портит качество (fidelity = 1.0 против чистого базового декодера).
- Слой 3 (Хебб + EWC) работает без градиентов и консолидирует память во времени.

**Ограничения (честно):**
- Игрушечный масштаб (vocab 512, d_model 128) — нужна проверка на реальном токенайзере/LM.
- «Экономия compute» пока считается как доля пропущенных полных decode-шагов (proxy). Для реального выигрыша нужен режим, где cache-hit действительно не гоняет голову/поздние слои.
- Слой 2 хранит value-эмбеддинги токенов; для настоящей эпизодики нужны сжатые латенты последовательностей.

## Roadmap

1. **Настоящий compute-skip:** early-exit по слоям при cache-hit (интеграция с идеями early-exiting).
2. **Реальный LM:** перенести на GPT-2-small + BPE, замерить перплексию и токен/сек.
3. **Латентная эпизодика:** хранить в слотах сжатые представления окон, а не одиночные токены.
4. **Слой 3 v2:** многоголовые fast-weights, адаптивные η/λ, сон между сессиями (offline replay в `W_star`).
5. **Абляции:** вклад каждого слоя в cache-hit и fidelity по отдельности.

---

## Related work (для честного позиционирования)

- Delta/коррекция логитов: Princeton Deep Delta Learning (2026), DeLTa (ACL 2025).
- Test-time обучение весов: NVIDIA TTT-E2E (2026), LaCET/FSM (EWC-prior, 2026) — **наш Слой 3 сознательно от этого отстроен**.
- Слотовая/эпизодическая память: DNC (2016), ArcMemo, Dynamic Cheatsheet (EACL 2026).
- Переиспользование ответов: semantic caching (GPTCache, ContextCache) — **у нас cache-hit на уровне токена, а не ответа**.
