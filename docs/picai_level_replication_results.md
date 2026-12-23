# Согласование Т2 и ADC и выбор уровней МРТ

[Готовый отчёт для статьи](../article/level-study.pdf) · [Основной протокол](picai_level_replication.md) · [Проверка размерности](picai_level_dimensions.md) · [Модель полного объёма](picai_full_head_protocol.md)

## Воспроизведение

Из каталога MedicalProhrust с закреплёнными весами ProViCNet и локальными данными предыдущих опытов выполнить по порядку

```sh
.venv/bin/python -m scripts.picai_level_replication_extract
.venv/bin/python -m scripts.run_picai_level_replication
.venv/bin/python -m scripts.run_picai_level_dimensions
.venv/bin/python -m scripts.run_picai_full_head
.venv/bin/python -m scripts.picai_native_breakdown
.venv/bin/python -m scripts.verify_picai_level_replication
```

Первый скрипт обращается к томам из outputs/picai_combined/volumes. Вторая команда сверяет все восемь исходных вариантов с прогнозами из outputs/picai_adc_level_head. Дополнительные признаки кэшируются отдельно. При замене весов или способа извлечения признаков требуется новый кэш. Воспроизведение проверки полного объёма использует сохранённые оценки picai_second_read и picai_combined.

Сравнение голов и декодеров (локальный файл `outputs/picai_level_replication/report.json`) · Размерность и поиск пар (локальный файл `outputs/picai_level_replication/dimensions.json`) · Оценка полного объёма (локальный файл `outputs/picai_level_replication/full_head.json`)

В файле report.json поля gpa_top2_minus дают разность между GPA с выбором двух уровней и указанным методом. Отдельная запись native_top2_minus_max сравнивает два способа агрегации предобученных карт. В каждой тройке чисел приведены оценка, нижняя и верхняя границы парного 95%-го интервала. Данные прогноза по каждому пациенту остаются в локальной папке outputs.
