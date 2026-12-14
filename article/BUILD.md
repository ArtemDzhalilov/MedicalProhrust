# Сборка итоговой рукописи по PI-CAI

Основной файл — `manuscript.tex`. Статья написана на русском языке и использует
только PI-CAI; в тексте отдельно помечены locked и exploratory результаты.

```sh
cd article
xelatex -interaction=nonstopmode manuscript.tex
xelatex -interaction=nonstopmode manuscript.tex
```

При наличии Tectonic:

```sh
cd article
tectonic --keep-logs manuscript.tex
```

Для Overleaf загрузите каталог `article/`, выберите XeLaTeX и `manuscript.tex`.
Данные пациентов для сборки не требуются. PDF статьи не следует трактовать как
клиническую валидацию: test PI-CAI повторно использовался в exploratory-анализах,
а пересечение frozen checkpoint с пациентами предобучения не исключено.
