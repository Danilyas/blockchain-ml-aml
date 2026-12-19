# blockchain-ml-aml

[![CI](https://github.com/Danilyas/blockchain-ml-aml/actions/workflows/ci.yml/badge.svg)](https://github.com/Danilyas/blockchain-ml-aml/actions/workflows/ci.yml)

Воспроизводимый исследовательский конвейер и системный бенчмарк для проекта
**«Исследование и разработка AI-модели для анализа блокчейн-транзакций на основе методов машинного обучения»**
(Satbayev University, CSE7942 Research Project).

**Исследовательский вопрос (RQ).** Повышает ли добавление графовых признаков окрестности (G)
к агрегированным признакам транзакций и адресов (A) качество обнаружения нелегитимных транзакций
(F1-мера по нелегитимному классу, PR-AUC) относительно базовой модели только на агрегированных
признаках при оценке на отложенных данных сетей Bitcoin и Ethereum?

## Структура репозитория

```
blockchain-ml-aml/
├── .github/workflows/ci.yml        конвейер CI (ruff, pytest, воспроизведение, Docker)
├── configs/experiment.json         единая конфигурация параметров эксперимента
├── src/blockchain_aml/
│   ├── data.py                     генерация/загрузка графа и хронологический сплит
│   ├── features.py                 извлечение графовых признаков G с контролем утечки меток
│   ├── experiment.py               сравнение моделей A vs A+G (LR, RF, GB)
│   ├── stats.py                    критерий Уилкоксона, поправка Холма, 95 % ДИ, rank-biserial r
│   ├── real_data.py                загрузка Elliptic и Ethereum с проверкой SHA-256
│   ├── download.py                 скачивание исходных наборов данных из первоисточников
│   └── real_experiment.py          эксперимент на реальных данных (Elliptic, Ethereum)
├── configs/real_experiment.json    конфигурация эксперимента на реальных данных
├── tests/                          16 модульных тестов (test_pipeline.py, test_real_pipeline.py)
├── bench/                          HTTP-бенчмарк (ПЗ 8) и микробенчмарк на графе Elliptic
├── analysis/real_figures.py        рисунки статьи из опубликованных CSV
├── results/                        контрольный прогон (синтетика) и SHA256SUMS
├── results/real/                   результаты на реальных данных, рисунки, SHA256SUMS
├── docs/DMP.md                     план управления данными
├── pyproject.toml                  метаданные пакета, настройки pytest и ruff
├── requirements.txt                точные версии зависимостей
├── environment.yml                 окружение Conda
├── Dockerfile                      изолированный контейнер воспроизведения
├── Makefile                        команды быстрого запуска
├── .gitignore / .gitattributes     правила Git и фиксация LF
├── LICENSE                         лицензия MIT
└── CITATION.cff                    метаданные цитирования
```

## Требования

- Python 3.10+ (в CI используется Python 3.11);
- зависимости из `requirements.txt` (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `pytest`);
- контрольный эксперимент и все 16 тестов выполняются за < 15 секунд на обычном ПК без GPU;
- эксперимент на реальных данных: ~25 минут на 6 ядрах (AMD Ryzen, 16 ГБ ОЗУ), ~153 МБ данных Elliptic.

## Настройка окружения

```bash
git clone https://github.com/Danilyas/blockchain-ml-aml.git
cd blockchain-ml-aml
```

**Вариант 1. Виртуальное окружение Python (venv)**
```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

**Вариант 2. Conda**
```bash
conda env create -f environment.yml
conda activate blockchain-ml-aml
```

**Вариант 3. Docker (полностью изолированное окружение)**
```bash
docker build -t blockchain-ml-aml .
docker run --rm blockchain-ml-aml
```

## Воспроизведение результатов

```bash
pytest -v                                                                  # 1. 16 модульных тестов
python -m blockchain_aml.experiment --config configs/experiment.json       # 2. контрольный прогон A vs A+G (синтетика)
python bench/run_bench.py                                                  # 3. системный HTTP-бенчмарк (ПЗ 8)
```

## Эксперимент на реальных данных (Elliptic и Ethereum)

```bash
python -m blockchain_aml.download --dataset all          # скачивание и проверка SHA-256 (data/raw/, не в Git)
python -m blockchain_aml.real_experiment --config configs/real_experiment.json --out results/real
python bench/real_graph_microbench.py --out results/real/microbench.json
python analysis/real_figures.py --real results/real --smoke results --out results/real/figures
```

Те же шаги: `make real microbench figures`. Рисунки строятся из опубликованных CSV и без загрузки данных.

**Протокол.** Elliptic (203 769 транзакций, 234 355 рёбер, 46 564 размеченных): обучение на шагах 1–29,
выбор порога по F1 на шагах 30–34, переобучение на 1–34, тест на шагах 35–49. Признаки G (25 шт.)
вычисляются по графу, метки для `dist_illicit` берутся только из обучающего периода. Ethereum
(4 681 аккаунт, Farrugia et al., 2020): стратифицированная 5-кратная кросс-валидация, порог выбирается
на внутренних 20 % обучающего фолда; G — 10 столбцов степеней и числа уникальных контрагентов.
10 зёрен, алгоритмы LR, RF, GB. Основное сравнение A vs A+G: двусторонний парный критерий Уилкоксона
(Elliptic — по 15 тестовым шагам, Ethereum — по 10 повторам), поправка Холма на 6 сравнений.

**Основные результаты (F1 нелегитимного класса, среднее по 10 зёрнам).**

| Набор | Алгоритм | A | A+G | ΔF1 (парная) | p (Холм) |
|---|---|---|---|---|---|
| Elliptic | LR | 0.502 | 0.412 | −0.076 | 0.111 |
| Elliptic | RF | 0.777 | 0.763 | −0.004 | 0.347 |
| Elliptic | GB | 0.766 | 0.654 | −0.044 | 0.056 |
| Ethereum | LR | 0.853 | 0.894 | +0.041 | 0.012 |
| Ethereum | RF | 0.938 | 0.949 | +0.011 | 0.012 |
| Ethereum | GB | 0.933 | 0.947 | +0.014 | 0.012 |

Гипотеза H1 (значимый прирост для ≥ 2 из 3 алгоритмов на обоих наборах) **отвергнута**: на Ethereum
прирост значим для всех алгоритмов, на Elliptic — отсутствует. Диагностика объясняет причину: в Elliptic
ни одно ребро не соединяет разные временные шаги, поэтому признак `dist_illicit` в тесте равен 3 для 100 %
узлов, тогда как в обучении `dist_illicit < 3` у 79,7 % нелегитимных и 8,1 % легитимных узлов
(сдвиг распределения признака между обучением и тестом). Подробности — `results/real/stats.json`.

Синтетический контрольный прогон (`results/smoke_runs.csv`) показывает ΔF1 от +0.44 до +0.61, но его
генератор связывает нелегитимные узлы между собой с вероятностью 0,55 через любые временные шаги, т. е.
закладывает гомофилию, которой нет в реальных данных; он служит только для проверки конвейера.

При наличии `make` полный цикл тестов и эксперимента запускается командой `make all`.

## Непрерывная интеграция (GitHub Actions)

При каждом `push` в ветку `main` и каждом `pull_request` автоматически выполняются 5 заданий:
1. **Проверка стиля (`ruff`)** — проверка синтаксиса, импортов и стиля (правила `E, F, W, I, B, UP`).
2. **Модульные тесты (`pytest`)** — 16 тестов, включая тест на отсутствие утечки меток тестового периода и проверку поправки Холма.
3. **Воспроизведение эксперимента** — повторный прогон `A vs A+G` на чистой машине и проверка побайтной детерминированности (`diff`).
4. **Проверка результатов на реальных данных** — сверка `results/real/SHA256SUMS` и построение рисунков из CSV.
5. **Сборка контейнера (`Docker`)** — сборка образа и прогон тестов + эксперимента внутри контейнера.

## Ограничения и этика

- Прототип предназначен исключительно для исследовательских целей и не должен применяться для автоматической блокировки транзакций без экспертной проверки.
- Исходные данные набора Elliptic (лицензия CC BY-NC-ND 4.0) не хранятся в репозитории; `blockchain_aml.download` скачивает их с зеркала PyTorch Geometric (оригинал — Kaggle) и проверяет SHA-256.
- Набор Ethereum (CC0, DOI 10.34894/GKAQYN) также не копируется в репозиторий и загружается из DataverseNL.

## Лицензия и цитирование

Исходный код распространяется по лицензии **MIT** (`LICENSE`), документация и результаты — **CC BY 4.0**. Данные для цитирования приведены в `CITATION.cff`.
