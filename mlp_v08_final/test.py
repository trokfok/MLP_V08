import numpy as np
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix
from train import LABELS, load_model, save_plot
from tune_thresholds import evaluate_split, metrics, metrics_by_label
import matplotlib.pyplot as plt


def plot_confusion(matrices, thresholds):
    
    fig, axes = plt.subplots(1, len(LABELS), figsize=(11.5, 4.4), layout="constrained")
    fig.suptitle("Матрицы ошибок на тестовой выборке", fontsize=15, weight="bold")
    codes = [["TN", "FP"], ["FN", "TP"]]
    for ax, label, matrix, threshold in zip(axes, LABELS, matrices, thresholds):
        
        totals = matrix.sum(axis=1, keepdims=True)
        fractions = matrix / np.maximum(totals, 1)
        ax.imshow(fractions, vmin=0, vmax=1, cmap="Blues")
        for row in range(2):
            for col in range(2):
                count = matrix[row, col]
                share = fractions[row, col]
                percent = f"{share:.1%}" if totals[row, 0] else "—"
                ax.text(col, row, f"{codes[row][col]}   {count}\n{percent}",
                        ha="center", va="center", fontsize=12,
                        color="white" if share > 0.55 else "#12304a")
        ax.set_xticks([0, 1], ["Нет отказа", "Отказ"])
        ax.set_yticks([0, 1], ["Нет отказа", "Отказ"])
        ax.set(title=f"{label}   ·   порог {threshold:.5g}", xlabel="Прогноз")
        ax.tick_params(length=0, pad=6)
    axes[0].set_ylabel("Фактическое состояние")
    fig.supxlabel("Проценты рассчитаны внутри каждой строки", fontsize=10)
    return fig

def main():

    model, checkpoint = load_model()
    if "thresholds" not in checkpoint:
        raise SystemExit("Сначала запустите tune_thresholds.py")

    thresholds = checkpoint["thresholds"]
    targets, scores = evaluate_split("test", model, checkpoint)
    predictions = scores >= np.array(thresholds, dtype=scores.dtype)

    summary = pd.DataFrame([{"Модель": "MLP", **metrics(targets, predictions)}]) #таблица для вывода
    matrices = multilabel_confusion_matrix(targets, predictions)
    by_label = metrics_by_label(targets, predictions, thresholds)
    by_label[["TN", "FP", "FN", "TP"]] = matrices.reshape(len(LABELS), 4)

    print(summary.round(4).to_string(index=False, na_rep="—"))
    print(by_label.round(4).to_string(index=False))

    figure = plot_confusion(matrices, thresholds)
    save_plot(figure, "test_confusion")
    plt.show()
    plt.close(figure)

if __name__ == "__main__":
    main()
