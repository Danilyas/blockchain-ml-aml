# Скрипт автоматической инициализации Git-репозитория с чистой историей (8 коммитов)
# Запустите в PowerShell внутри папки blockchain-ml-aml:  .\init_git_history.ps1
git init
git branch -M main

git add pyproject.toml requirements.txt environment.yml .gitignore .gitattributes LICENSE
git commit -m "chore: структура проекта, окружение и лицензия MIT"

git add src/blockchain_aml/__init__.py src/blockchain_aml/data.py src/blockchain_aml/features.py
git commit -m "feat: загрузка данных, хронологический сплит и графовые признаки G"

git add src/blockchain_aml/stats.py src/blockchain_aml/experiment.py configs/experiment.json
git commit -m "feat: конвейер сравнения A vs A+G и статистические тесты (Уилкоксон + Холм)"

git add tests/test_pipeline.py
git commit -m "test: 12 модульных тестов (утечка данных, топология, детерминированность, статтесты)"

git add results/
git commit -m "data: результаты контрольного прогона и контрольные суммы SHA-256"

git add bench/
git commit -m "perf: системный HTTP-бенчмарк AML Scoring Service (M0/M1/M2)"

git add Dockerfile Makefile .github/workflows/ci.yml
git commit -m "ci: Docker, Makefile и конвейер GitHub Actions (ruff, pytest, reproduce, docker)"

git add README.md CITATION.cff docs/DMP.md
git commit -m "docs: README с инструкциями по воспроизводимости, DMP и CITATION.cff"

Write-Host "`nГотово! Создано 8 коммитов. Теперь подключите ваш GitHub-репозиторий:" -ForegroundColor Green
Write-Host "  git remote add origin https://github.com/<USERNAME>/blockchain-ml-aml.git"
Write-Host "  git push -u origin main"
