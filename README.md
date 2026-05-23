# Routing in Small Satellite Networks: GLR Research Project

Этот проект реализует воспроизводимый экспериментальный стенд по мотивам статьи
Mengjie Liu, Jian Li, Hancheng Lu, **"Routing in Small Satellite Networks: A GNN-based Learning Approach"**, arXiv:2108.08523v1.

Цель: сравнить GNN-based Learning Routing (GLR) с TBR, TSR и CGR на LEO-подобных топологиях, а не на случайных Erdős-Rényi графах.

## Что реализовано

- Walker-like LEO constellation generator для круговых орбит.
- Масштабы, близкие к статье: 132, 198, 264, 330, 396 спутников; 12, 18, 24, 30, 36 плоскостей.
- Высота орбиты 1050 км, наклонение 53 градуса, eccentricity 0.
- ISL-граф с задержками: propagation delay = distance / c, transmission delay = packet_size_bits / transmission_rate_bps.
- Случайные link interruptions с вероятностями 0%, 1%, 2%, 3%, 4%, 5%, 6%.
- Train/test split по snapshot times: train и test используют разные моменты времени.
- GLR как регрессия communication distance до destination, а не one-hot классификация next-hop.
- Baselines: TBR, TSR, simplified CGR.
- Метрики: successful-packet delay, effective delay with drop timeout, packet drop rate, wall-clock routing time, hop count, path stretch vs TBR.
- Автоматическое сохранение CSV и графиков PNG/PDF.

## Структура

```text
project/
  README.md
  requirements.txt
  config.yaml
  main.py
  train_glr.py
  evaluate.py
  src/
    constellation.py
    graph_builder.py
    dataset.py
    models/
      glr.py
    routing/
      glr_router.py
      tbr.py
      tsr.py
      cgr.py
    metrics.py
    plots.py
    utils.py
  results/
    figures/
    tables/
    checkpoints/
  experiments/
    run_all.py
```

## GLR architecture

Модель находится в `src/models/glr.py`.

Она предсказывает для каждого узла скалярную communication distance до заданного destination. Во время маршрутизации рассматриваются только соседи текущего узла:

```text
next_hop = argmin predicted_distance(neighbor, destination, G)
```

Архитектура:

1. **Low-order branch**: destination-aware node features проходят через GCN feature extractor.
2. **High-order branch**: топологический сигнал относительно destination:
   - destination и 1-hop neighbors: `1.0`;
   - 2-hop neighbors: `0.5`;
   - остальные: `0.0`.
   Затем этот сигнал проходит через отдельный GCN extractor.
3. **Feature cross**: concatenation low/high-order embeddings.
4. **Prediction head**: dense layers с non-negative output через `softplus`.

Loss:

```text
MSE(predicted_distance, shortest_path_hop_distance) + L2 regularization
```

Для устойчивого обучения hop-distance labels нормируются на `training.unreachable_distance`. Это не меняет greedy choice внутри одного graph/destination, потому что все candidate distances имеют один и тот же scale. L2 задается через `training.l2_lambda`; также используется `weight_decay` в Adam.

## Данные и топология

По умолчанию используется собственный Walker-like generator, а не Hypatia. Причина практическая: проект запускается без внешних TLE/catalogue dependencies и остается воспроизводимым в обычной Python-среде.

Реализация не является полной физической SGP4-симуляцией. Это приближение:

- circular orbit;
- равномерные orbital planes;
- Walker phasing;
- ECI-позиции спутников;
- ISL строятся по евклидовому расстоянию между спутниками.

Ребро добавляется только если расстояние не превышает `communication_range_km`. Важно: при 1050 км, 11 спутниках на плоскость и range 3500 км intra-plane сосед иногда оказывается дальше радиуса связи. Код не подделывает такие ребра; он пытается добавить intra-plane link, но оставляет его только если физический range check пройден. Для связной LEO-сетки дополнительно берутся два ближайших inter-plane кандидата (`inter_plane_links_per_sat: 2`), также со строгой проверкой 3500 км.

## Baselines

### TBR

В статье TBR описан как temporal graph based brute-force routing. Полный exhaustive brute-force на графах 132-396 узлов вычислительно непрактичен, поэтому здесь TBR реализован как repeated shortest-path oracle:

- на каждом hop пересчитывается Dijkstra/shortest path по observed graph;
- observed graph уже включает текущие link interruptions;
- это сильный oracle baseline, но не буквальный exhaustive brute-force.

Следствие: в этой реализации TBR является нижней границей по delay на текущем observed graph. GLR не должен систематически выигрывать у такого oracle по pure transmission delay; он может выигрывать у TSR/CGR по robustness/effective delay и у TBR по computational cost.

### TSR

TSR реализован как source routing:

- путь считается один раз на nominal topology;
- затем пакет идет по заранее рассчитанному пути;
- если очередной planned link отсутствует в observed graph, пакет dropped.

### CGR

CGR реализован как simplified contact graph approximation:

- contact plan = nominal topology без случайных interruptions;
- маршрут считается Dijkstra по delay;
- реальная передача проверяется на observed graph.

Это не полноценный Bundle Protocol CGR с временными окнами контактов, очередями и custody transfer.

## Запуск

Установить зависимости:

```bash
pip install -r requirements.txt
```

Быстрый smoke-test:

```bash
python experiments/run_all.py --config config.yaml --debug
```

Полный эксперимент:

```bash
python experiments/run_all.py --config config.yaml
```

Отдельное обучение:

```bash
python train_glr.py --config config.yaml
```

Отдельная оценка по сохраненному checkpoint:

```bash
python evaluate.py --config config.yaml --checkpoint results/checkpoints/glr_model.pt
```

## Результаты

Таблицы:

- `results/tables/metrics_by_interruption.csv`
- `results/tables/metrics_by_scale.csv`
- `results/tables/computational_cost.csv`
- `results/tables/packet_level_interruption.csv`
- `results/tables/packet_level_scale.csv`

Графики:

- `results/figures/fig3a_delay_vs_interruption.png/.pdf`
- `results/figures/fig3b_drop_vs_interruption.png/.pdf`
- `results/figures/fig4_delay_vs_scale.png/.pdf`
- `results/figures/fig5_computational_cost_vs_scale.png/.pdf`
Если включить `plots.save_diagnostic_figures: true`, дополнительно сохраняются:

- `results/figures/diagnostic_effective_delay_vs_scale.png/.pdf`
- `results/figures/diagnostic_wall_clock_vs_scale.png/.pdf`

Fig. 4 использует `avg_delay_s`, то есть среднюю end-to-end transmission delay только по успешно доставленным пакетам. Это ближе к формулировке графика из статьи. Дополнительный граф `diagnostic_effective_delay_vs_scale` использует `avg_effective_delay_s` и показывает влияние dropped packets через timeout penalty.

Fig. 5 использует `avg_cost_proxy_units`, а не raw Python wall-clock. Это implementation-independent proxy на основе грубой сложности поиска:

- GLR: число GNN forward passes плюс малая стоимость hop decisions;
- TBR: repeated Dijkstra proxy, `shortest_path_calls * E log2(V)`;
- TSR: one-shot Dijkstra proxy on nominal graph;
- CGR: Dijkstra/contact-plan proxy, `E_nominal log2(V)` with optional multiplier.

Raw wall-clock сохраняется в `computational_cost.csv` и дополнительно выводится в `diagnostic_wall_clock_vs_scale`. Его нельзя напрямую считать графиком из статьи: в этом проекте GLR вызывает PyTorch dense inference, а TBR/CGR/TSR используют быстрый NetworkX на малом sparse graph. Это измеряет конкретную Python-реализацию, а не алгоритмическую computational cost из статьи.

В таблицах есть две delay-метрики:

- `avg_delay_s` / `avg_successful_delay_s`: средняя задержка только по доставленным пакетам. При больших drop rates эта величина может уменьшаться из-за survivor bias: сложные длинные пары выпадают из успешной выборки.
- `avg_effective_delay_s`: задержка с timeout penalty для dropped packets. По умолчанию именно она используется для графиков delay, потому что лучше отражает деградацию качества при росте interruption probability.

Demand pairs для графиков interruption probability фиксируются на nominal topology и переиспользуются для всех p. Link failures генерируются как nested trials: если ребро отказало при меньшем p, оно также отказало при большем p внутри того же trial. Это уменьшает sampling noise и делает сравнение по p корректнее.

## Debug mode

`--debug` уменьшает:

- число масштабов;
- число snapshots;
- число destination labels;
- число source-destination pairs;
- число epochs.

Debug mode нужен для проверки корректности pipeline, а не для научных выводов.

Текущий debug mode использует реальные масштабы 132 и 198 спутников, но уменьшает число snapshots/trials/pairs относительно полного эксперимента.

## Научная честность и ограничения

Проект не подгоняет численные результаты под статью. Все таблицы и графики строятся по фактическому запуску.

Основные допущения:

- используется Walker-like generator вместо Hypatia/SGP4;
- communication distance labels = shortest-path hop distance до destination;
- high-order branch получает destination-relative 1-hop/2-hop сигнал;
- TBR = repeated shortest-path oracle, а не exhaustive brute-force;
- CGR = simplified contact-plan Dijkstra approximation;
- link interruptions статичны внутри одного snapshot/packet experiment;
- all-pairs shortest paths не считаются полностью: обучение сэмплирует destinations, но для каждого destination получает labels для всех узлов через single-source shortest path.

## Windows/Anaconda note

В некоторых Anaconda-средах PyTorch, NumPy, SciPy и Matplotlib могут конфликтовать из-за `libiomp5md.dll`. Entry points проекта выставляют:

```text
KMP_DUPLICATE_LIB_OK=TRUE
```

Это практический workaround для запуска эксперимента на Windows. Для строгих performance measurements лучше использовать чистое virtualenv/conda environment без дублирующихся OpenMP runtime.

## Возможные улучшения

- Подключить Hypatia или TLE/SGP4 pipeline для более физически точных snapshots.
- Добавить временную contact-plan модель с окнами доступности для полноценного CGR.
- Использовать PyTorch Geometric batching для ускорения обучения.
- Разделить train/test не только по snapshot times, но и по constellation scales.
- Добавить weighted communication distance labels вместо hop distance.
- Провести hyperparameter search по hidden_dim, dropout, learning rate и interruption mix.
