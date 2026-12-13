# Сборка рукописи по PI-CAI

Основной файл — [manuscript.tex](manuscript.tex). Используйте XeLaTeX (два прохода) или Tectonic:

```sh
cd article
tectonic --keep-logs manuscript.tex
```

Для Overleaf загрузите содержимое `article/`, выберите XeLaTeX и `manuscript.tex`. Таблицы и рисунки лежат в `results/`. Данные пациентов для сборки не требуются.
