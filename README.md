# Pneumonia Detection with ResNet18

Усі 4 завдання виконані в одному Python-файлі:

```bash
pneumonia_resnet18_homework.py
```

## Запуск

Для стабільної роботи PyTorch використовується Python 3.10:

```bash
/Library/Frameworks/Python.framework/Versions/3.10/bin/python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python pneumonia_resnet18_homework.py
```

## Дані

Скрипт спочатку шукає реальний датасет у форматі `ImageFolder`:

```text
data/chest_xray/NORMAL
data/chest_xray/PNEUMONIA
```

Якщо такого датасету немає, автоматично створюється невеликий локальний демо-датасет:

```text
data/chest_xray_demo/NORMAL
data/chest_xray_demo/PNEUMONIA
```

Це дозволяє перевірити весь pipeline без ручного завантаження великого датасету.

## Що створюється

- `pneumonia_resnet18.pth` — навчена модель;
- `pneumonia_confusion_matrix.png` — confusion matrix;
- `pneumonia_predictions.png` — 8 випадкових зображень з реальним і передбаченим класом.
