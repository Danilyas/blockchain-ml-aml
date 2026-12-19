"""Загрузка исходных наборов данных из первоисточников с проверкой SHA-256.

Запуск: python -m blockchain_aml.download [--dataset elliptic|ethereum|all]
Файлы сохраняются в data/raw/ (каталог исключён из Git).
"""
from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from .real_data import ELLIPTIC_SHA256, ELLIPTIC_URL, ETHEREUM_SHA256, ETHEREUM_URL, verify_checksums


def _fetch(url: str, target: Path) -> None:
    if target.exists():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Загрузка {url} -> {target}")
    urllib.request.urlretrieve(url, target)  # noqa: S310 (фиксированные https-адреса)


def download_elliptic(root: Path) -> None:
    for name in ELLIPTIC_SHA256:
        _fetch(f"{ELLIPTIC_URL}/{name}", root / "elliptic" / name)
    verify_checksums(root / "elliptic", ELLIPTIC_SHA256)


def download_ethereum(root: Path) -> None:
    _fetch(ETHEREUM_URL, root / "ethereum" / "Complete.csv")
    verify_checksums(root / "ethereum", ETHEREUM_SHA256)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("elliptic", "ethereum", "all"), default="all")
    parser.add_argument("--root", default="data/raw")
    args = parser.parse_args()
    root = Path(args.root)
    if args.dataset in ("elliptic", "all"):
        download_elliptic(root)
    if args.dataset in ("ethereum", "all"):
        download_ethereum(root)
    print("Контрольные суммы SHA-256 совпадают.")
