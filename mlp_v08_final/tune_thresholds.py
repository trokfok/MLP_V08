import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score, f1_score, multilabel_confusion_matrix, precision_recall_fscore_support,)
from train import (
    CHECKPOINT, LABELS, load_model, make_tensors,
    read_split, save_checkpoint, save_plot,)

@torch.no_grad() #отсутствие записи операций для обратного распространения 
def evaluate_split(split, model, checkpoint):
    table = read_split(split)
    features, targets = make_tensors(table, checkpoint["mean"], checkpoint["std"])
    scores = torch.sigmoid(model(features))
    return targets.bool().numpy(), scores.numpy()

def threshold_curves(target1, scores):
    """Точные значения метрик в точках, где меняется решение модели."""
    points = np.unique(np.append(scores, [0.0, 1.0]).astype(scores.dtype)) #уникальные значения по возрастанию
    #все значения >=  равные порогу, считаем отказом.
    all_scores = np.sort(scores)
    positive_scores = np.sort(scores[target1 == 1])
    predicted = len(all_scores) - np.searchsorted(all_scores, points) # колво прогнозов отказа при каждом пороге
    tp = len(positive_scores) - np.searchsorted(positive_scores, points)
    precision = tp / np.maximum(predicted, 1)
    recall = tp / max(len(positive_scores), 1)
    f1 = 2 * tp / np.maximum(predicted + len(positive_scores), 1)
    return points, precision, recall, f1

def select_thresholds(targets, scores, return_curves=False):
    selected = []
    curves = []
    for label_targets, label_scores in zip(targets.T, scores.T):
        points, precision, recall, f1 = threshold_curves(label_targets, label_scores)
        #при равном F1 выбираем больший порог, чтобы сократить ложные тревоги.
        best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=0, atol=1e-12))[-1] #индекс порога с максимальным F1
        selected.append(float(points[best]))
        if return_curves:
            curves.append((points, precision, recall, f1, best))

    if return_curves:
        return selected, curves
    return selected

def metrics(targets, predictions):
    correct = int(accuracy_score(targets, predictions, normalize=False)) #колво верных строк
    incorrect = len(targets) - correct
    return {
        "Accuracy": correct / len(targets),
        "Правильных": correct,
        "Неправильных": incorrect,
        "Macro-F1": f1_score(targets, predictions, average="macro", zero_division=0),
        "Micro-F1": f1_score(targets, predictions, average="micro", zero_division=0),
    }

def metrics_by_label(targets, predictions, thresholds):
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, zero_division=0,
    )
    return pd.DataFrame({ #преобразование в таблицу 
        "Метка": LABELS,
        "Порог": thresholds,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "Число отказов": support,
    })

def plot_thresholds(curves):
    fig, axes = plt.subplots(1, len(LABELS), figsize=(12, 4.7), sharey=True)
    fig.suptitle("Метрики на валидации · максимум F1", fontsize=15, weight="bold")
    for i, ax in enumerate(axes):
        points, precision, recall, f1, index = curves[i]
        value = points[index]
        ax.step(points, precision, where="pre", color="#2364a4", label="Precision", lw=1.6)
        ax.step(points, recall, where="pre", color="#c7591c", label="Recall", lw=1.6)
        ax.step(points, f1, where="pre", color="#008377", label="F1", lw=2.1)
        ax.axvline(value, ls="--", color="#37434f", lw=1.3, label="Выбранный порог")
        ax.scatter(value, f1[index], color="#008377", edgecolor="white", s=58, zorder=5)
        ax.set(title=f"{LABELS[i]}   ·   порог {value:.5g}   ·   F1 {f1[index]:.4f}",
               xlabel="Порог", xlim=(-0.015, 1.015), ylim=(-0.03, 1.04))
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Значение метрики")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    return fig

def run_validation():
    model, checkpoint = load_model()
    targets, scores = evaluate_split("validation", model, checkpoint)
    thresholds, curves = select_thresholds(targets, scores, return_curves=True)
    predictions = scores >= np.array(thresholds, dtype=scores.dtype) #применение порогов к предсказаниям

    summary = pd.DataFrame([metrics(targets, predictions)])
    by_label = metrics_by_label(targets, predictions, thresholds)
    matrices = multilabel_confusion_matrix(targets, predictions) #построение 3 матриц 2х2
    tn, fp, fn, tp = matrices.reshape(len(LABELS), 4).T
    by_label["Найдено (TP)"] = tp
    by_label["Ложные тревоги (FP)"] = fp
    by_label["Пропуски (FN)"] = fn
    by_label["Верный прогноз «Нет отказа» (TN)"] = tn

    checkpoint["thresholds"] = thresholds
    save_checkpoint(checkpoint)
    print("Параметры обученной модели:", checkpoint["settings"])
    print("Сохранённая эпоха:", checkpoint["saved_epoch"])
    print(summary.round(4).to_string(index=False))
    print(by_label.round({"Precision": 4, "Recall": 4, "F1": 4}).to_string(
        index=False, formatters={"Порог": "{:.9g}".format},
    ))
    print(f"Пороги сохранены в {CHECKPOINT.name}. Можно запускать test.py.")

    figure = plot_thresholds(curves)
    save_plot(figure, "thresholds")
    plt.show()
    plt.close(figure)

if __name__ == "__main__":
    run_validation()
