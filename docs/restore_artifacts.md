# Восстановление данных и артефактов после клонирования

Выполняйте команды из корня репозитория. Понадобятся Python 3.12, `uv` и доступ к Zenodo, GitHub и Hugging Face. Для компактного набора и весов потребуется около 4 ГБ, плюс место для окружения, временных файлов и результатов экспериментов.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

## Данные PI-CAI

```bash
.venv/bin/python -u -m scripts.prepare_picai --workers 4
.venv/bin/python -u -m scripts.verify_picai
```

Скрипт подготовки загружает клиническую таблицу из закреплённого коммита `picai_labels` и читает нужные тома закреплённого релиза PI-CAI v2.0 HTTP-диапазонами. При прерывании повторите ту же команду, чтобы продолжить с проверенных файлов пациентов. Источник, атрибуция и условия CC BY-NC 4.0 приведены в [отчёте подготовки](picai_preparation.md) и на [странице релиза](https://zenodo.org/records/6624726).

Готовый набор лежит в `data/processed/picai/`. Успешная проверка подтверждает 1 476 пациентов, 22 140 срезов и разбиение 885/295/296. Метаданные сохраняются в `data/picai_metadata/`.

## Веса ProViCNet

```bash
.venv/bin/python -u -m scripts.download_provicnet
.venv/bin/python -u -m scripts.verify_provicnet
```

Загрузчик сохраняет три checkpoint T2W, DWI/HBV и ADC в `data/models/provicnet/`, сверяет размер и SHA256 и пропускает уже проверенные веса. `verify_provicnet` выполняет офлайн-проверку на одном пациенте из подготовленного набора. Ревизия и лицензии указаны в [руководстве по энкодерам](provicnet_encoders.md).

Чтобы запустить интеграционные тесты, сначала подготовьте данные и дождитесь завершения загрузки всех трёх весов, затем выполните `.venv/bin/python -m pytest -q`.

## Признаки и результаты экспериментов

```bash
.venv/bin/python -u -m scripts.extract_picai_features --device cpu
```

Для ускорения можно выбрать `--device mps` на совместимом Mac или `--device cuda` при доступной CUDA. Команда создаёт в `outputs/features/` два кеша признаков с позиционными токенами и без них, а также отчёт проверки полного набора.

Исторические метрики и сравнительные таблицы доступны в [сводном отчёте](all_experiments_results.md) и [полном отчёте](all_experiments_results_full.md). Чтобы пересчитать результаты, используйте `scripts.run_experiments`, `scripts.run_neural_experiments` и `scripts.run_experiment_extensions` для основного цикла и `scripts.run_practical_experiments` для [экспериментов подключения энкодера](practical_experiments_protocol.md). Соблюдайте зафиксированные конфигурации и порядок стадий с выбором моделей и фиксацией протокола до тестовой оценки.

Локальные `data/` и `outputs/` исключены из Git. Если нужна точная копия файлов прежнего запуска, включая его прогнозы, модели и логи, перенесите её из исходной рабочей копии с сохранением путей. Новый запуск создаёт собственные артефакты.
