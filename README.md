# blockchain-ml-aml

[![CI](https://github.com/<USERNAME>/blockchain-ml-aml/actions/workflows/ci.yml/badge.svg)](https://github.com/<USERNAME>/blockchain-ml-aml/actions/workflows/ci.yml)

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
│   └── stats.py                    критерий Уилкоксона, поправка Холма, 95 % ДИ
├── tests/test_pipeline.py          12 модульных тестов (pytest / unittest)
├── bench/                          системный HTTP-бенчмарк AML Scoring Service (ПЗ 8)
├── results/                        артефакты контрольного прогона и SHA256SUMS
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
- зависимости из `requirements.txt` (`numpy`, `scipy`, `scikit-learn`, `matplotlib`, `pytest`);
- контрольный эксперимент и все 12 тестов выполняются за < 15 секунд на обычном ПК без GPU.

## Настройка окружения

```bash
git clone https://github.com/<USERNAME>/blockchain-ml-aml.git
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
pytest -v                                                                  # 1. 12 модульных тестов
python -m blockchain_aml.experiment --config configs/experiment.json       # 2. контрольный прогон A vs A+G
python bench/run_bench.py                                                  # 3. системный HTTP-бенчмарк (ПЗ 8)
```

При наличии `make` полный цикл тестов и эксперимента запускается командой `make all`.

## Непрерывная интеграция (GitHub Actions)

При каждом `push` в ветку `main` и каждом `pull_request` автоматически выполняются 4 задания:
1. **Проверка стиля (`ruff`)** — проверка синтаксиса, импортов и стиля (правила `E, F, W, I, B, UP`).
2. **Модульные тесты (`pytest`)** — 12 тестов, включая тест на отсутствие утечки меток тестового периода и проверку поправки Холма.
3. **Воспроизведение эксперимента** — повторный прогон `A vs A+G` на чистой машине и проверка побайтной детерминированности (`diff`).
4. **Сборка контейнера (`Docker`)** — сборка образа и прогон тестов + эксперимента внутри контейнера.

## Ограничения и этика

- Прототип предназначен исключительно для исследовательских целей и не должен применяться для автоматической блокировки транзакций без экспертной проверки.
- Исходные данные набора Elliptic (лицензия CC BY-NC-ND 4.0) не хранятся в репозитории и загружаются пользователем напрямую из первоисточника (Kaggle).

## Лицензия и цитирование

Исходный код распространяется по лицензии **MIT** (`LICENSE`), документация и результаты — **CC BY 4.0**. Данные для цитирования приведены в `CITATION.cff`.
