# Энкодеры ProViCNet

Подготовлены три независимо специализированных энкодера: **T2W, DWI/HBV, ADC**.
Веса находятся в `data/models/provicnet/`, суммарно **539 497 201 байт (~540 MB)**.
Это последовательностно-специфичные веса ProViCNet на архитектуре DINOv2 ViT-S/14,
а не общий DINOv2 checkpoint. Диагностическая и контрастивная головы не используются.

## Установка и воспроизведение

Из корня проекта, Python 3.12:

```bash
uv pip install --python .venv/bin/python -e '.[models]'
.venv/bin/python -m scripts.download_provicnet
.venv/bin/python -m scripts.verify_provicnet
.venv/bin/python -m pytest -q
```

В текущем окружении установка и скачивание уже выполнены. Загрузчик проверяет
размер и SHA256 каждого checkpoint и повторно не скачивает проверенные файлы.
Модели загружаются полностью локально: `torch.hub`, дополнительные базовые веса
и сетевое подключение для создания энкодеров не нужны. Укажите `weights_dir=...`
или переменную `MEDICALPROHRUST_WEIGHTS_DIR`, если перенесёте веса.

## Готовые patient bags

```python
from medicalprohrust.models import load_provicnet_encoders

encoders = load_provicnet_encoders(device="cpu")  # t2w, hbv, adc
patient = "data/processed/picai/patients/10000_1000000.npz"
embeddings = {
    sequence: model.encode_patient(patient, mode="repeat_2d")
    for sequence, model in encoders.items()
}
# Каждый embeddings[sequence]: torch.Tensor [384], на устройстве модели.
# return_slices=True возвращает [5,384] до среднего по пяти срезам.
```

Также доступны отдельные классы `ProViCNetT2WEncoder`, `ProViCNetDWIEncoder`,
`ProViCNetADCEncoder` и общий `ProViCNetEncoder("t2w" | "hbv" | "adc")`.
По умолчанию параметры заморожены и модель остаётся в eval даже после `.train()`.
Для отдельного эксперимента с дообучением задайте `frozen=False` и используйте
обычный `forward`: методы `encode_*` предназначены для inference без градиентов.
Все три пространства имеют размерность 384; alignment между ними ещё не обучен.

## Предобработка и выходы

Текущие пять геометрических уровней **не соседние**. Обязательный аргумент
`mode="repeat_2d"` повторяет каждый отдельный срез в трёх каналах, затем увеличивает
его с 256×256 до 448×448. Z-нормализация вычисляется отдельно для одной
последовательности одного пациента по пикселям геометрического покрытия.
Ни диагнозы, ни простатические/опухолевые маски, ни статистики всей когорты не нужны.
По умолчанию receipt предоставляет исходный индекс центральной плоскости и
глубину сетки T2W для двух позиционных токенов. `use_positions=False` отключает их
для явной абляции. Это индексы общей сетки после ресэмплинга, не исходных HBV/ADC.

Патч-признаки усредняются с весами геометрического покрытия; затем пять векторов
усредняются в вектор пациента. Это агрегация для нашего эксперимента, не исходная
диагностическая голова. `pooling="cls"` включает альтернативный CLS-вектор.

Для настоящих трёх соседних срезов предусмотрен отдельный путь:

```python
from medicalprohrust.models import ProViCNetPreprocessor, ProViCNetT2WEncoder
import torch

model = ProViCNetT2WEncoder()
# triplets: [N,3,H,W], индексы на исходной общей равномерной сетке;
# например, для одного triplet original_indices = [[8,9,10]].
x, valid = ProViCNetPreprocessor().consecutive_triplets(
    triplets, slice_indices=original_indices,
)
# positions: [N,2] = (индекс центрального среза, глубина стека).
with torch.inference_mode():
    vectors = model(x, positions=positions, valid=valid)  # [N,384]
    tokens = model.forward_tokens(x, positions=positions)  # [N,1024,384]
```

В этот путь нельзя передавать три из пяти разнесённых уровней под видом соседних.
Проверка индексов отклоняет такие входы. Используйте данные и индексы одной сетки.
Image-only нормализация отличается от исходной простатической нормализации даже
для соседних срезов. Наш 2D-вариант и его качество нужно оценить самостоятельно;
он не воспроизводит опубликованные клинические показатели ProViCNet.

## Проверки и происхождение

Проверены SHA256 всех трёх файлов, строгое совпадение **180 тензоров энкодера**
на модель и пропуск только **24 тензоров диагностической/контрастивной головы**.
Хеши трёх backbone различаются. Проверка без доступа к сети на одном реальном
пациенте получила конечные векторы `[5,384]` для всех трёх последовательностей.
Результаты: `data/models/provicnet/{download_report,verification_report}.json`;
небольшой пример признаков: `outputs/provicnet_smoke_features.npz`.
Численное совпадение позиционных токенов и patch-признаков с закреплённым исходным
кодом проверяется тестом. Это проверка реализации, не качества на всей когорте.

- Веса: [pimed/ProViCNet](https://huggingface.co/pimed/ProViCNet), revision
  `f9702f7cdb95eb43e2edb1b90148f0c0358a7757`; хеши в `medicalprohrust/models/checkpoints.json`.
- [ProViCNet](https://github.com/pimed/ProViCNet), revision
  `1b016ac90e4eb57f34114b33914f21ff079894f9`, MIT; лицензия сохранена в пакете.
- Локальная архитектура [DINOv2](https://github.com/facebookresearch/dinov2),
  revision `85a24602099d397264d5b30461ad7f3bfd726ca1`, Apache-2.0;
  лицензия, список изменений и хеши в `medicalprohrust/models/_dinov2/`.

`xFormers is not available` — ожидаемое сообщение исходного DINOv2: используется
PyTorch attention. xFormers для работы не требуется. CPU проверен для всех трёх
моделей, Apple MPS — отдельно для одного среза ADC. `device="mps"` или `"cuda"`
выбирает соответствующее доступное устройство явно; CUDA здесь не проверялась.

Все три checkpoint уже используют внешнюю медицинскую разметку. Утверждение
«без целевых меток» относится только к дополнительным меткам нашей PI-CAI когорты.
Авторы описывают Stanford как обучение и PI-CAI как внешнюю оценку; независимый
аудит обучающих списков именно опубликованных весов пока не завершён.
