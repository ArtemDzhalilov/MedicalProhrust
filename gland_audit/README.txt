Проверка отбора фрагментов в PI-CAI

Скрипты запускаются из MedicalProhrust в окружении проекта. Нужны исходные результаты single_center_comparison и single_center_gcpa, каталоги с признаками five_hypotheses/volume и t2_six/volume, модели ProViCNet и индексы PI-CAI. В архиве нет снимков, весов и индивидуальных данных.

Использованы снимки из https://zenodo.org/records/6624726 и автоматические маски из https://github.com/DIAGNijmegen/picai_labels/tree/ce4a4723d7c46d882a6cbaacb40ed6c4be86282f/anatomical_delineations/whole_gland/AI
Задайте в audit.py путь root к распакованному picai_labels и путь к JSON-дереву Git из https://api.github.com/repos/DIAGNijmegen/picai_labels/git/trees/ce4a4723d7c46d882a6cbaacb40ed6c4be86282f?recursive=1
В paths.py указаны каталоги со снимками. При отсутствии файлов fetch.py получает недостающие серии с Zenodo. Для повторной загрузки после обрыва есть retry.py 1476. Перед запуском с другими масками используйте отдельный пустой каталог cache.

export PYTHONPATH=.
.venv/bin/python ../gland_audit/audit.py
.venv/bin/python ../gland_audit/fetch.py
.venv/bin/python ../gland_audit/extent.py
.venv/bin/python ../gland_audit/extract.py
.venv/bin/python ../gland_audit/verify.py
.venv/bin/python ../gland_audit/repeat.py --control
.venv/bin/python ../gland_audit/repeat.py
.venv/bin/python ../gland_audit/tables.py
cd ../gland_audit && tectonic report.tex

Вычисления выполнялись на CPU и Apple MPS. Для повторения достаточно CPU. При смене устройства допустимы небольшие численные расхождения. Первые три этапа не требуют обучения. Повторный запуск классификаторов использует исходные разбиения. Для пересборки отчёта после изменения эксперимента обновите текстовые выводы вручную.

locations.csv — попадания центров в каждую маску, их пересечение (both) и объединение (either).
area.csv — пересечения на сетке 16 × 16 точек каждого фрагмента.
verification.csv — сохранение ранее попадавших в обе маски фрагментов при повторном отборе.
counts.csv — число участков после отбора по центрам и сериям.
transfer.csv — AUROC с маской в исходном и новом центрах. Потеря равна первой оценке минус вторая.
change.csv — парные изменения внешней AUROC после добавления масок.
paired.csv — сравнения с GCPA при отборе по маске. Положительные значения loss_advantage означают меньшую потерю у GCPA. Интервалы в таблицах рассчитаны по 5000 стратифицированным бутстреп-выборкам с фиксированными прогнозами.
