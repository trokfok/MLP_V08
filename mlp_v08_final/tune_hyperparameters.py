from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import multiprocessing

import numpy as np
import optuna
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from train import FEATURES, LABELS, SETTINGS, make_model, make_tensors, read_split, monitor_memory
from tune_thresholds import select_thresholds

N_TRIALS = 200
WORKERS = 4
PROPOSAL_BATCH_SIZE = 8

F1_WEIGHT = 1.0  # Направляет поиск Optuna.
F1_WEIGHTS = (1.0, 0.75, 0.5, 0.25, 0.0) # после поиска выбираем лучшую попытку для каждого веса Macro-F1.

def suggest_settings(trial):
    n_layers = trial.suggest_int("n_layers", 3, 6)
    widths = [
        trial.suggest_int("width_1", 32, 192, step=16),
        trial.suggest_int("width_2", 24, 128, step=8),
        trial.suggest_int("width_3", 16, 96, step=8),
    ]
    for layer in range(4, n_layers + 1):
        widths.append(trial.suggest_int(f"width_{layer}", 8, 64, step=8))
    return {
        "hidden_layers": tuple(widths),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.25, log=True),
        "batch_size": trial.suggest_categorical(
            "batch_size", [16, 24, 32, 48, 60, 64, 80, 96, 100, 128, 160, 192, 256]
        ),
        "epochs": trial.suggest_int("epochs", 60, 250),
        "seed": SETTINGS["seed"],
    }

@lru_cache(maxsize=1)
def get_splits():
    training = read_split("train")
    validation = read_split("validation")
    numbers = training[FEATURES].to_numpy(dtype=np.float32)
    mean = numbers.mean(axis=0).tolist()
    std = numbers.std(axis=0).tolist()
    x_train, y_train = make_tensors(training, mean, std)
    x_val, y_val = make_tensors(validation, mean, std)
    splitter = KFold(n_splits=3, shuffle=True, random_state=SETTINGS["seed"]) #разбиение на 3 части для подбора порогов по 2 частям
    validation_folds = list(splitter.split(validation)) #сохранение splitter 
    return x_train, y_train, x_val, y_val, validation_folds

def train_and_score(settings):
    torch.manual_seed(settings["seed"])
    x_train, y_train, x_val, y_val, validation_folds = get_splits()
    batches = DataLoader( #последовательная выдача сформированных батчей
        TensorDataset(x_train, y_train), #сопоставление признаков и правильных ответов
        batch_size=settings["batch_size"],
        shuffle=True,
    )
    model = make_model(settings["hidden_layers"])
    optimizer = torch.optim.SGD(model.parameters(), lr=settings["learning_rate"])
    loss_function = nn.BCEWithLogitsLoss()

    model.train()
    for _ in range(settings["epochs"]):
        for x_batch, y_batch in batches:
            optimizer.zero_grad()
            loss = loss_function(model(x_batch), y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad(): #отсутствие записи операций для обратного распространения 
        val_logits = model(x_val)
        val_bce = loss_function(val_logits, y_val).item()
    if not torch.isfinite(val_logits).all() or not np.isfinite(val_bce): #проверка на корректность значений
        return None

    actual = y_val.bool().numpy() #1/0->True/False
    scores = torch.sigmoid(val_logits).numpy()
    predictions = np.empty_like(actual) #выделение памяти под массив actual

    for calibration_rows, evaluation_rows in validation_folds: # 3 итерации, чтобы каждая часть была и для подбора порогов, и для оценки метрик
        thresholds = select_thresholds(actual[calibration_rows], scores[calibration_rows]) #подбор порогов по 2 частям
        predictions[evaluation_rows] = scores[evaluation_rows] >= np.asarray(thresholds, dtype=scores.dtype)  # применение порогов к оставшейся части
    macro_f1 = float(f1_score(actual, predictions, average="macro", zero_division=0))
    return {
        "macro_f1": macro_f1,
        "micro_f1": float(f1_score(actual, predictions, average="micro", zero_division=0)),
        "accuracy": float((actual == predictions).all(axis=1).mean()),
        "val_bce": val_bce,
        "true_positives": (actual & predictions).sum(axis=0).tolist(),
        "support": actual.sum(axis=0).tolist(),
    }

def selection_score(metrics, weight): #для выбора по F1 и BCE
    return weight * metrics["macro_f1"] + (1 - weight) / (1 + metrics["val_bce"])

def print_best(completed):
    results = []
    print("\nВес F1 | Вес BCE | Попытка | Macro-F1 | val BCE  | Micro-F1")
    for weight in F1_WEIGHTS:
        # ! При равных оценках выбираем попытку с меньшим номером.
        winner = max(completed, key=lambda item: (
            selection_score(item["metrics"], weight), -item["number"]
        ))
        results.append((weight, winner))
        metrics = winner["metrics"]
        print(f"{weight:6.2f} | {1 - weight:7.2f} | {winner['number']:7d} | "
              f"{metrics['macro_f1']:8.5f} | {metrics['val_bce']:8.6f} | {metrics['micro_f1']:8.5f}")

    for weight, winner in results:
        metrics = winner["metrics"]
        score = selection_score(metrics, weight)
        print(f"\nВес F1 {weight:g} | оценка {score:.6f} | val Accuracy {metrics['accuracy']:.2%}")
        for label, tp, support in zip(LABELS, metrics["true_positives"], metrics["support"]):
            print(f"  {label}: {tp} из {support}")
        print("Настройки для SETTINGS:")
        for key, value in winner["settings"].items():
            print(f'    "{key}": {value!r},')

def main():
    print("Начало подбора гиперпараметров (Optuna).", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING) #колво сообщений Optuna в консоль
    sampler = optuna.samplers.TPESampler(seed=SETTINGS["seed"], n_startup_trials=24) #рандомизирование первых 24 попыток 
    study = optuna.create_study(direction="maximize", sampler=sampler)

    completed = []
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=WORKERS, mp_context=context) as pool:
        for start in range(0, N_TRIALS, PROPOSAL_BATCH_SIZE):
            count = min(PROPOSAL_BATCH_SIZE, N_TRIALS - start)
            trials = [study.ask() for _ in range(count)] #создание списка 
            settings = [suggest_settings(trial) for trial in trials]
            for trial, config, metrics in zip(trials, settings, pool.map(train_and_score, settings)):
                if metrics is None:
                    study.tell(trial, state=optuna.trial.TrialState.FAIL)
                    print(f"Попытка {trial.number + 1}/{N_TRIALS}: нечисловая потеря.", flush=True)
                    continue
                score = selection_score(metrics, F1_WEIGHT)
                study.tell(trial, score)
                completed.append({"number": trial.number + 1, "settings": config, "metrics": metrics})
                print(f"Попытка {trial.number + 1}/{N_TRIALS} | "
                      f"Оценка {score:.4f} | Macro-F1 {metrics['macro_f1']:.4f} | "
                      f"val BCE {metrics['val_bce']:.4f} | "
                      f"Micro-F1 {metrics['micro_f1']:.4f}", flush=True)

    print_best(completed)

if __name__ == "__main__":
    stop_monitor = monitor_memory()
    main()
    stop_monitor()
