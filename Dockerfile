FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt pyproject.toml ./
COPY src/ ./src/
COPY tests/ ./tests/
COPY configs/ ./configs/
COPY bench/ ./bench/
COPY analysis/ ./analysis/
COPY results/ ./results/

RUN pip install --no-cache-dir -r requirements.txt && pip install --no-cache-dir -e .

CMD ["sh", "-c", "pytest -v && python -m blockchain_aml.experiment --config configs/experiment.json --out results"]
