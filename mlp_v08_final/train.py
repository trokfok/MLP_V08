import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
import psutil
from threading import Thread, Event
from time import perf_counter

SETTINGS = {
    "hidden_layers": (192, 112, 48),
    "learning_rate": 0.23342775257631512,
    "batch_size": 60,
    "epochs": 246,
    "seed": 42,
}

ROOT = Path(__file__).resolve().parent # получение пути к текущему файлу
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CHECKPOINT = RESULTS / "checkpoint.json"

FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
PRODUCT_TYPES = ["L", "M", "H"]
LABELS = ["HDF", "PWF", "OSF"]

def read_split(split):
    return pd.read_csv(DATA / f"{split}.csv", usecols=["Type", *FEATURES, *LABELS])

def make_tensors(table, mean, std):

    numbers = (table[FEATURES].to_numpy(dtype=np.float32) - mean) / std # на сколько std отличается от среднего
   
    types = table["Type"].to_numpy()[:, None] == PRODUCT_TYPES
    features = np.column_stack((numbers, types)).astype(np.float32)
    targets = table[LABELS].to_numpy(dtype=np.float32)
    return torch.from_numpy(features), torch.from_numpy(targets)

def make_model(hidden_layers):
    layers = []
    input_size = len(FEATURES) + len(PRODUCT_TYPES)
    for hidden_size in hidden_layers:
       
        layers.extend([nn.Linear(input_size, hidden_size), nn.ReLU()]) # взвешенная сумма с рандомными данными + ReLU
        input_size = hidden_size
    layers.append(nn.Linear(input_size, len(LABELS)))
    return nn.Sequential(*layers) #вывод в виде последовательности слоев

def save_checkpoint(checkpoint):

    data = checkpoint.copy()
    data["weights"] = {
        name: tensor.tolist() for name, tensor in checkpoint["weights"].items()
    }

    #замена старого checkpoint
    RESULTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as folder:
        temporary_file = Path(folder) / CHECKPOINT.name
        with temporary_file.open("w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)
        temporary_file.replace(CHECKPOINT)

def load_model(): #weights.json -> weights tensor

    if not CHECKPOINT.exists():
        raise SystemExit("Сначала запустите train.py для обучения модели.")

    with CHECKPOINT.open(encoding="utf-8-sig") as file:
        checkpoint = json.load(file)

    checkpoint["weights"] = {
        name: torch.tensor(values, dtype=torch.float32)
        for name, values in checkpoint["weights"].items()
    }
    model = make_model(checkpoint["settings"]["hidden_layers"])
    model.load_state_dict(checkpoint["weights"])
    return model.eval(), checkpoint

def save_plot(figure, name): #сохранение графиков
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.png"
    figure.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")

def plot_training_data(table, features):

    fig = plt.figure(figsize=(11, 5.4), layout="constrained")
    grid = fig.add_gridspec(2, 2, width_ratios=[1, 1.3])
    bars_ax = fig.add_subplot(grid[:, 0])
    before = fig.add_subplot(grid[0, 1])
    after = fig.add_subplot(grid[1, 1], sharey=before)
    fig.suptitle(f"Обучающая выборка · {len(table)} строк", fontsize=15, weight="bold")

    counts = table[LABELS].sum().astype(int) #колво отказов по видам
    bars = bars_ax.bar(LABELS, counts, width=0.59, color=["#2364a4", "#008377", "#b86426"])
    bars_ax.bar_label(bars, padding=5, fontsize=12)
    bars_ax.set(title="Отказы по видам", ylabel="Количество случаев",
                ylim=(0, max(1, counts.max()) * 1.18))
    bars_ax.set_xlabel("Вид отказа")

    column = "Rotational speed [rpm]"
    speed = table[column].to_numpy()
    scaled_speed = features[:, FEATURES.index(column)].numpy()
    for ax, values, title, unit, color in [
        (before, speed, "До стандартизации", "Частота вращения, об/мин", "#2364a4"),
        (after, scaled_speed, "После стандартизации", "Частота вращения, стандартных отклонений", "#008377"),
    ]:
        ax.hist(values, bins=32, color=color, edgecolor="white", linewidth=0.5)
        ax.set(title=title, xlabel=unit, ylabel="Число строк")
        ax.axvline(values.mean(), color="#263645", ls="--", lw=1.3)
        ax.text(0.97, 0.9, f"Среднее {values.mean():.2f}\nСт. отклонение {values.std():.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9)
    for ax in (bars_ax, before, after):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    return fig

def plot_losses(train_losses, val_losses):
    epochs = range(1, len(train_losses) + 1)
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.plot(epochs, train_losses, label="Обучение (train loss)", color="#2364a4")
    ax.plot(epochs, val_losses, label="Валидация (val loss)", color="#c7591c")
    ax.set(title="Потери по эпохам", xlabel="Эпоха", ylabel="Значение BCE loss")
    ax.grid(alpha=0.25)
    ax.legend()
    return fig

def monitor_memory():
    process = psutil.Process() # получение текущего процесса
    stop = Event() # сигнал остановки измерения памяти

    def get_memory():
        total = 0
        # Суммирование памяти основного и дочерних процессов
        for p in [process] + process.children(recursive=True):
            try:
                total += p.memory_info().rss # физическая память в байтах
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue # пропуск завершённых или недоступных процессов

        return total / 1024**2 # перевод байтов в МБ
    initial = get_memory() # начальное потребление памяти
    peak = initial # максимальное потребление памяти
    def track_memory():
        nonlocal peak # изменение переменной из внешней функции
        # Проверка потребления памяти каждые 0,1 секунды
        while not stop.wait(0.1):
            peak = max(peak, get_memory()) # обновление максимума
    # Запуск измерения памяти в отдельном потоке
    thread = Thread(target=track_memory, daemon=True)
    thread.start()
    def finish():
        stop.set() # сигнал завершения измерения
        thread.join() # ожидание завершения потока
        print(f"Начальная RAM: {initial:.2f} МБ")
        print(f"Пиковая RAM: {max(peak, get_memory()):.2f} МБ")
    return finish # возврат функции остановки измерения

def main():
    stop_monitor = monitor_memory()
    print("Начало обучения.", flush=True)
    print(SETTINGS, flush=True)
    torch.manual_seed(SETTINGS["seed"])

    preparation_start = perf_counter() #запуск отчета времени подготовки данных

    training_table = read_split("train")
    numbers = training_table[FEATURES].to_numpy(dtype=np.float32)
    mean = numbers.mean(axis=0).tolist() 
    std = numbers.std(axis=0).tolist()
    x_train, y_train = make_tensors(training_table, mean, std)
    x_val, y_val = make_tensors(read_split("validation"), mean, std)
    batches = DataLoader( #последовательная выдача сформированных батчей
        TensorDataset(x_train, y_train), #сопоставление признаков и правильных ответов
        batch_size=SETTINGS["batch_size"],
        shuffle=True,
    )
    preparation_time = perf_counter() - preparation_start
    model = make_model(SETTINGS["hidden_layers"])
    optimizer = torch.optim.SGD(model.parameters(), lr=SETTINGS["learning_rate"])
    # BCEWithLogitsLoss уже учитывает sigmoid внутри функции потерь.
    loss_function = nn.BCEWithLogitsLoss()

    train_losses, val_losses = [], []
    print("Метрики по эпохам считаются при пороге 0,5 для всех меток.")
    training_start = perf_counter()
    for epoch in range(1, SETTINGS["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for x_batch, y_batch in batches:
            optimizer.zero_grad() #очистка градиентов
            loss = loss_function(model(x_batch), y_batch)
            
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x_batch) #loss.item-средняя ошибка батча

        train_loss = total_loss / len(y_train)
        model.eval()
        with torch.no_grad():
            # 0 логита - 0.5  сигмоиды
            train_predictions = model(x_train) >= 0 #повторный проход с итоговыми весами
            train_correct = (train_predictions == y_train).all(dim=1).sum().item()

            val_logits = model(x_val)
            val_loss = loss_function(val_logits, y_val).item()
            val_predictions = val_logits >= 0
            val_correct = (val_predictions == y_val).all(dim=1).sum().item()  #для accuracy

        train_accuracy = train_correct / len(y_train)
        val_accuracy = val_correct / len(y_val)
        actual = y_val.numpy()
        predictions = val_predictions.numpy()
        val_macro_f1 = f1_score(actual, predictions, average="macro", zero_division=0)
        val_micro_f1 = f1_score(actual, predictions, average="micro", zero_division=0)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        print(
            f"Эпоха {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f}"
            f" | train accuracy {train_accuracy:.2%} ({train_correct}/{len(y_train)})"
            f" | val accuracy {val_accuracy:.2%} ({val_correct}/{len(y_val)})"
            f" | val Macro-F1 {val_macro_f1:.4f}"
            f" | val Micro-F1 {val_micro_f1:.4f}"
        )
    training_time = perf_counter() - training_start
    epoch_time = training_time / SETTINGS["epochs"]
    save_checkpoint({
        "settings": SETTINGS,
        "weights": model.state_dict(),
        "labels": LABELS,
        "mean": mean,
        "std": std,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "saved_epoch": SETTINGS["epochs"],
    })
    print(f"Сохранена модель с последней эпохи {SETTINGS['epochs']}")
    print(f"Количество объектов: {len(x_train)}")
    print(f"Время подготовки: {preparation_time:.4f} с")
    print(f"Среднее время эпохи: {epoch_time:.4f} с")
    print(f"Общее время обучения: {training_time:.2f} с")
    stop_monitor()
    loss_figure = plot_losses(train_losses, val_losses)
    data_figure = plot_training_data(training_table, x_train)
    save_plot(loss_figure, "loss")
    save_plot(data_figure, "training_data")
    plt.show()
    plt.close("all")

if __name__ == "__main__":
    main()
