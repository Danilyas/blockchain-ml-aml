# План управления данными (DMP)

Подробный план управления данными представлен в Практическом задании 6.
- Исходные данные Elliptic (CC BY-NC-ND 4.0) не перераспределяются и исключены в `.gitignore`.
- Исходный набор Ethereum распространяется по лицензии CC0 (DOI: 10.34894/GKAQYN).
- Воспроизводимость кода и тестов гарантируется через GitHub Actions, Docker и фиксацию версий в `requirements.txt`.

## Обновление v1.1.0 (19.12.2026): реальные данные

| Набор | Источник | Лицензия | Хранение | Контрольная сумма SHA-256 |
|---|---|---|---|---|
| Elliptic, `elliptic_txs_classes.csv.zip` | https://data.pyg.org/datasets/elliptic (зеркало Kaggle) | CC BY-NC-ND 4.0 | только локально, `data/raw/elliptic/` | `4ca957f0ceffd5dd164e255c7d5ad9ee69a6fa64ae1dd94d6f113e5ebf3b07ba` |
| Elliptic, `elliptic_txs_edgelist.csv.zip` | то же | CC BY-NC-ND 4.0 | только локально | `a2f9f6b67a39da2d8cf87fe77b9db89571ba6d880e5dd5b5991dc45c80fa34ec` |
| Elliptic, `elliptic_txs_features.csv.zip` | то же | CC BY-NC-ND 4.0 | только локально | `d33d62159e64b5e889f1a7ea880227c612775b58d409598855e0c4400fa52b3e` |
| Ethereum, `Complete.csv` | DataverseNL, DOI 10.34894/GKAQYN | CC0 1.0 | только локально, `data/raw/ethereum/` | `6ce0a3f2053e1724bdc64c37b731302602f0e4761a3478a46f2d1841c3ddf40a` |

Производные результаты (`results/real/*.csv`, `stats.json`, рисунки) содержат только агрегированные метрики
и публикуются по лицензии CC BY 4.0; идентификаторы транзакций и адресов в них отсутствуют.
Кэш `data/interim/elliptic.npz` пересоздаётся автоматически и исключён из Git.
