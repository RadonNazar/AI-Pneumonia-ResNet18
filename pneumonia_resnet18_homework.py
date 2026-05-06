import random
import ssl
from pathlib import Path

import certifi
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageFilter
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms
from torchvision.models import ResNet18_Weights


RANDOM_STATE = 42
EPOCHS = 5
BATCH_SIZE = 16
REAL_DATA_ROOT = Path('data/chest_xray')
DEMO_DATA_ROOT = Path('data/chest_xray_demo')
CLASS_NAMES = ['NORMAL', 'PNEUMONIA']


def print_section(title):
    print('\n' + '=' * 90)
    print(title)
    print('=' * 90)


def set_seed():
    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    torch.manual_seed(RANDOM_STATE)


def configure_ssl_certificates():
    ssl._create_default_https_context = lambda: ssl.create_default_context(cafile=certifi.where())


def create_demo_xray_image(label, index, size=96):
    rng = np.random.default_rng(RANDOM_STATE + index + (1000 if label == 'PNEUMONIA' else 0))
    base_level = 48 if label == 'NORMAL' else 62
    base = rng.normal(base_level, 9, (size, size)).clip(0, 255)

    image = Image.fromarray(base.astype(np.uint8), mode='L')
    draw = ImageDraw.Draw(image)

    draw.ellipse((14, 14, 46, 84), outline=118, width=2)
    draw.ellipse((50, 14, 82, 84), outline=118, width=2)
    draw.line((48, 8, 48, 90), fill=130, width=2)

    for rib in range(18, 78, 10):
        draw.arc((8, rib - 18, 88, rib + 16), 200, 340, fill=95, width=1)

    if label == 'PNEUMONIA':
        for _ in range(3):
            x0 = int(rng.integers(18, 58))
            y0 = int(rng.integers(28, 64))
            patch = (x0, y0, x0 + int(rng.integers(18, 34)), y0 + int(rng.integers(14, 28)))
            draw.ellipse(patch, fill=int(rng.integers(175, 230)))
        draw.rectangle((24, 34, 74, 72), outline=185, width=1)
        image = image.filter(ImageFilter.GaussianBlur(radius=1.4))
    else:
        image = image.filter(ImageFilter.GaussianBlur(radius=0.7))

    return image.convert('RGB')


def create_demo_dataset(root=DEMO_DATA_ROOT, images_per_class=80):
    for class_name in CLASS_NAMES:
        class_dir = root / class_name
        class_dir.mkdir(parents=True, exist_ok=True)

        for generated_image in class_dir.glob(f'{class_name.lower()}_*.png'):
            generated_image.unlink()

        for index in range(images_per_class):
            image_path = class_dir / f'{class_name.lower()}_{index:03d}.png'
            image = create_demo_xray_image(class_name, index)
            image.save(image_path)


def get_dataset_root():
    if all((REAL_DATA_ROOT / class_name).exists() for class_name in CLASS_NAMES):
        return REAL_DATA_ROOT, 'real Chest X-Ray Pneumonia dataset'

    create_demo_dataset()
    return DEMO_DATA_ROOT, 'local demo Chest X-Ray-style dataset'


def prepare_data():
    print_section('Завдання 1. Підготовка датасету Chest X-Ray Pneumonia')

    dataset_root, dataset_note = get_dataset_root()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    dataset = datasets.ImageFolder(dataset_root, transform=transform)
    targets = np.array(dataset.targets)

    train_indices, test_indices = train_test_split(
        np.arange(len(dataset)),
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=targets,
    )

    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_indices), batch_size=BATCH_SIZE, shuffle=False)

    class_counts = pd.Series(targets).map({0: dataset.classes[0], 1: dataset.classes[1]}).value_counts().sort_index()
    print(f'Джерело даних: {dataset_note}')
    print(f'Папка датасету: {dataset_root}')
    print(f'Кількість зображень: {len(dataset)}')
    print('Класи:')
    print(class_counts.to_string())
    print('Зображення приводяться до 224x224 та нормалізуються ImageNet mean/std.')
    print('Дані розділено на train/test зі stratify.')

    return dataset, train_loader, test_loader


def build_resnet18_model():
    print_section('Завдання 2. Переднавчена ResNet18')

    configure_ssl_certificates()
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.fc = nn.Linear(512, 2)

    trainable_parameters = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    frozen_parameters = sum(parameter.numel() for parameter in model.parameters() if not parameter.requires_grad)

    print('Використано ResNet18 з pretrained ImageNet weights.')
    print('Згорткові шари заморожено.')
    print('Класифікатор замінено на Linear(512, 2).')
    print(f'Заморожених параметрів: {frozen_parameters}')
    print(f'Навчальних параметрів: {trainable_parameters}')

    return model


def train_model(model, train_loader):
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.0001)
    history = []

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        for images, labels in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_function(logits, labels)
            loss.backward()
            optimizer.step()

            predictions = torch.argmax(logits, dim=1)
            total_correct += (predictions == labels).sum().item()
            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

        epoch_loss = total_loss / total_samples
        epoch_accuracy = total_correct / total_samples
        history.append({'epoch': epoch, 'loss': epoch_loss, 'accuracy': epoch_accuracy})

        print(f'Епоха {epoch:02d}/{EPOCHS} | Train Loss: {epoch_loss:.4f} | Train Accuracy: {epoch_accuracy:.4f}')

    return pd.DataFrame(history)


def evaluate_model(model, test_loader, class_names):
    print_section('Завдання 3. Оцінка якості моделі')

    model.eval()
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images)
            predictions = torch.argmax(logits, dim=1)
            all_labels.extend(labels.numpy())
            all_predictions.extend(predictions.numpy())

    metrics = pd.DataFrame([
        {
            'Accuracy': round(accuracy_score(all_labels, all_predictions), 4),
            'Precision': round(precision_score(all_labels, all_predictions, zero_division=0), 4),
            'Recall': round(recall_score(all_labels, all_predictions, zero_division=0), 4),
            'F1-score': round(f1_score(all_labels, all_predictions, zero_division=0), 4),
        }
    ])

    print(metrics.to_string(index=False))

    display = ConfusionMatrixDisplay.from_predictions(
        all_labels,
        all_predictions,
        display_labels=class_names,
        cmap='Blues',
        colorbar=False,
    )
    display.ax_.set_title('Confusion Matrix: Pneumonia ResNet18')
    plt.tight_layout()
    plt.savefig('pneumonia_confusion_matrix.png', dpi=160)

    torch.save(model.state_dict(), 'pneumonia_resnet18.pth')
    print('\nМодель збережено у файл: pneumonia_resnet18.pth')
    print('Confusion matrix збережено у файл: pneumonia_confusion_matrix.png')

    return metrics


def denormalize(image_tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = image_tensor.cpu() * std + mean
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def visualize_predictions(model, test_loader, class_names):
    print_section('Завдання 4. Візуалізація прогнозів')

    model.eval()
    images_to_show = []

    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images)
            predictions = torch.argmax(logits, dim=1)

            for image, label, prediction in zip(images, labels, predictions):
                images_to_show.append((image, int(label), int(prediction)))
                if len(images_to_show) == 8:
                    break
            if len(images_to_show) == 8:
                break

    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for axis, (image, label, prediction) in zip(axes.flat, images_to_show):
        axis.imshow(denormalize(image))
        axis.axis('off')
        axis.set_title(f'Pred: {class_names[prediction]}\nReal: {class_names[label]}', fontsize=9)

    fig.suptitle('Pneumonia predictions: predicted vs real class')
    fig.tight_layout()
    plt.savefig('pneumonia_predictions.png', dpi=160)

    print('Графік прогнозів збережено у файл: pneumonia_predictions.png')
    print('Висновок: модель готова як навчальний прототип; для реального впровадження потрібні справжні медичні дані, валідація лікарем і тестування на більшій вибірці.')


def main():
    set_seed()
    dataset, train_loader, test_loader = prepare_data()
    model = build_resnet18_model()
    train_model(model, train_loader)
    evaluate_model(model, test_loader, dataset.classes)
    visualize_predictions(model, test_loader, dataset.classes)
    plt.show()


if __name__ == '__main__':
    main()
