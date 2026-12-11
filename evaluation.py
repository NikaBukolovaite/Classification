import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.metrics import (accuracy_score, auc, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_recall_fscore_support, roc_curve)

from config import CLASS_COLORS, CLASSES

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": REFERENCE, "axes.labelcolor": TEXT,
    "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def lt(value, digits=3):
    return f"{value:.{digits}f}".replace(".", ",")


COMMA_TICKS = FuncFormatter(lambda value, _: lt(value, 1))


def summary_metrics(y_true, y_pred):
    return {
        "bendras_tikslumas": accuracy_score(y_true, y_pred),
        "subalansuotas_tikslumas": balanced_accuracy_score(y_true, y_pred),
        "makro_F1": f1_score(y_true, y_pred, average="macro"),
    }


def class_metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASSES, zero_division=0)
    return pd.DataFrame({"klase": CLASSES, "preciziskumas": precision,
                         "jautrumas": recall, "F1": f1, "objektu_sk": support})


def confusion_table(y_true, y_pred):
    matrix = confusion_matrix(y_true, y_pred, labels=CLASSES)
    return pd.DataFrame(matrix, index=pd.Index(CLASSES, name="tikra"),
                        columns=pd.Index(CLASSES, name="prognozuota"))


def one_vs_rest_curves(y_true, proba, model_classes):
    y_true = np.asarray(y_true)
    model_classes = list(model_classes)
    curves, rows = {}, []
    for c in CLASSES:
        score = proba[:, model_classes.index(c)]
        positive = (y_true == c).astype(int)
        fpr, tpr, _ = roc_curve(positive, score)
        precision, recall, _ = precision_recall_curve(positive, score)
        curves[c] = {"fpr": fpr, "tpr": tpr, "precision": precision, "recall": recall}
        rows.append({"klase": c, "ROC_AUC": auc(fpr, tpr), "PR_AUC": auc(recall, precision),
                     "PR_bazine_linija": positive.mean()})
    table = pd.DataFrame(rows)
    mean_row = pd.DataFrame([{"klase": "vidurkis", "ROC_AUC": table["ROC_AUC"].mean(),
                              "PR_AUC": table["PR_AUC"].mean(), "PR_bazine_linija": np.nan}])
    return curves, pd.concat([table, mean_row], ignore_index=True)


def save_test_predictions(output_dir, test, y_pred, proba, model_classes, fit_seconds,
                          predict_seconds):
    """Kiekvieno testo dūžio prognozė ir klasių tikimybės (grupės palyginimui, palyginimas.py).
    Tikimybės saugomos nesuapvalintos, kad ROC ir PR plotai sutaptų su metodo rezultatais."""
    model_classes = list(model_classes)
    table = test[["id", "irasas", "pacientas", "klase"]].copy()
    table["prognoze"] = y_pred
    for c in CLASSES:
        table[f"P_{c}"] = proba[:, model_classes.index(c)]
    table.to_csv(output_dir / "test_prognozes.csv", index=False, lineterminator="\n")
    pd.DataFrame([{"mokymo_laikas_s": fit_seconds, "prognozes_laikas_s": predict_seconds}]).round(4) \
        .to_csv(output_dir / "test_laikas.csv", index=False, lineterminator="\n")


def plot_curves(curves, auc_table, path):
    aucs = auc_table.set_index("klase")
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10, 5.4))

    for c in CLASSES:
        color = CLASS_COLORS[c]
        ax_roc.plot(curves[c]["fpr"], curves[c]["tpr"], color=color, lw=1.6,
                    label=f"{c} (AUC = {lt(aucs.loc[c, 'ROC_AUC'])})")
        ax_pr.plot(curves[c]["recall"], curves[c]["precision"], color=color, lw=1.6,
                   label=f"{c} (AUC = {lt(aucs.loc[c, 'PR_AUC'])})")

    ax_roc.plot([0, 1], [0, 1], ls="--", lw=1, color=REFERENCE, label="atsitiktinis")
    baseline = aucs.loc[CLASSES, "PR_bazine_linija"].mean()
    ax_pr.axhline(baseline, ls="--", lw=1, color=REFERENCE, label="atsitiktinis")

    ax_roc.set(xlabel="Klaidingai teigiamų dalis (1 − specifiškumas)", ylabel="Jautrumas",
               title="ROC kreivės")
    ax_pr.set(xlabel="Jautrumas", ylabel="Preciziškumas", title="PR kreivės")
    for ax in (ax_roc, ax_pr):
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.xaxis.set_major_formatter(COMMA_TICKS)
        ax.yaxis.set_major_formatter(COMMA_TICKS)
        ax.title.set_color(TEXT)
        # Legenda žemiau kreivių
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=9)

    fig.savefig(path)
    plt.close(fig)


def plot_confusion(table, path):
    values = table.to_numpy()
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(values, cmap="Blues")
    ax.grid(False)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            dark = values[i, j] > values.max() * 0.55
            ax.text(j, i, values[i, j], ha="center", va="center",
                    color="white" if dark else TEXT, fontsize=10)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set(xlabel="Prognozuota klasė", ylabel="Tikra klasė")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.savefig(path)
    plt.close(fig)
