import numpy as np
import pandas as pd

from common import train_test_data
from config import CLASSES, FEATURES, N_FOLDS, RESULTS_DIR
from evaluation import (REFERENCE, TEXT, class_metrics, confusion_table, lt,
                        one_vs_rest_curves, plt, summary_metrics)

METHODS = {"RF": "rf", "kNN": "knn", "NB": "nb"}  
METHOD_COLORS = {"RF": "#1b9e77", "kNN": "#d95f02", "NB": "#7570b3"}
OUTPUT_DIR = RESULTS_DIR / "palyginimas"
PROBA_COLUMNS = [f"P_{c}" for c in CLASSES]
TOLERANCE = 5e-5  


def chosen_cv_row(folder):
    table = pd.read_csv(folder / "cv_palyginimas.csv")
    row = table[table["nustatymai"].str.startswith("parinkti")]
    assert len(row) == 1, f"{folder.name}: cv_palyginimas.csv neturi eilutės „parinkti“"
    return row.iloc[0]


def parameters_text(folder):
    row = pd.read_csv(folder / "pasirinkti_parametrai.csv", dtype=str).iloc[0]
    return "; ".join(f"{name} = {value}" for name, value in row.items())


def load_method(name, folder, test):
    predictions = pd.read_csv(folder / "test_prognozes.csv")
    assert len(predictions) == len(test) and set(predictions["id"]) == set(test["id"]), \
        f"{name}: testo dūžiai nesutampa su bendru padalijimu (perleiskite *_final.py --testas)"
    predictions = predictions.set_index("id").loc[test["id"]].reset_index()
    assert (predictions["klase"].to_numpy() == test["klase"].to_numpy()).all(), \
        f"{name}: nesutampa tikrosios klasės"

    y_true, y_pred = predictions["klase"], predictions["prognoze"]
    proba = predictions[PROBA_COLUMNS].to_numpy()
    summary = summary_metrics(y_true, y_pred)
    curves, aucs = one_vs_rest_curves(y_true, proba, CLASSES)

    saved = pd.read_csv(folder / "test_rodikliai.csv").iloc[0]
    for metric, value in summary.items():
        assert abs(value - saved[metric]) < TOLERANCE, \
            f"{name}: {metric} {value:.4f} ≠ {saved[metric]:.4f} (test_rodikliai.csv)"
    saved_aucs = pd.read_csv(folder / "test_auc.csv").set_index("klase")
    assert np.allclose(aucs.set_index("klase")[["ROC_AUC", "PR_AUC"]],
                       saved_aucs[["ROC_AUC", "PR_AUC"]], atol=TOLERANCE), \
        f"{name}: AUC nesutampa su test_auc.csv"
    return predictions, summary, curves, aucs


def summary_row(name, folder, summary, aucs, predictions):
    cv = chosen_cv_row(folder)
    mean_aucs = aucs.set_index("klase").loc["vidurkis"]
    timing_file = folder / "test_laikas.csv"
    timing = pd.read_csv(timing_file).iloc[0] if timing_file.exists() else {}
    return {
        "klasifikatorius": name,
        "parinkti_parametrai": parameters_text(folder),
        "CV_makro_F1_vid": cv["makro_F1_vid"],
        "CV_makro_F1_SD": cv["makro_F1_SD"],
        "CV_makro_F1_vid_minus_SD": cv["makro_F1_vid_minus_SD"],
        "CV_subalansuotas_tikslumas_vid": cv["subalansuotas_tikslumas_vid"],
        "test_bendras_tikslumas": summary["bendras_tikslumas"],
        "test_makro_F1": summary["makro_F1"],
        "test_subalansuotas_tikslumas": summary["subalansuotas_tikslumas"],
        "test_ROC_AUC_vid": mean_aucs["ROC_AUC"],
        "test_PR_AUC_vid": mean_aucs["PR_AUC"],
        "klaidu_sk": int((predictions["klase"] != predictions["prognoze"]).sum()),
        "mokymo_laikas_s": timing.get("mokymo_laikas_s", np.nan),
        "prognozes_laikas_s": timing.get("prognozes_laikas_s", np.nan),
    }


def class_rows(name, predictions, aucs):
    table = class_metrics(predictions["klase"], predictions["prognoze"])
    table = table.merge(aucs[["klase", "ROC_AUC", "PR_AUC"]], on="klase")
    table.insert(0, "klasifikatorius", name)
    return table


def fold_scores(folder):
    cv = chosen_cv_row(folder)
    return np.array([cv[f"makro_F1_dalis_{i}"] for i in range(N_FOLDS)], dtype=float)


def common_errors(all_predictions, test):
    """Testo dūžiai, kuriuos klaidingai klasifikavo visi metodai."""
    table = test[["id", "irasas", "pacientas", "R", "ritmas", "klase"] + FEATURES].copy()
    wrong_everywhere = np.ones(len(test), dtype=bool)
    for name, predictions in all_predictions.items():
        table[f"prognoze_{name}"] = predictions["prognoze"].to_numpy()
        wrong_everywhere &= predictions["prognoze"].to_numpy() != predictions["klase"].to_numpy()
    table["uzpildyta"] = test[FEATURES].isna().any(axis=1)
    return table[wrong_everywhere]


def plot_group_curves(all_curves, all_aucs, kind, path):
    x_key, y_key, auc_column = {"ROC": ("fpr", "tpr", "ROC_AUC"),
                                "PR": ("recall", "precision", "PR_AUC")}[kind]
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(4.4 * len(CLASSES), 4.8), sharey=True)
    for ax, c in zip(axes, CLASSES):
        for name, curves in all_curves.items():
            value = all_aucs[name].set_index("klase").loc[c, auc_column]
            ax.plot(curves[c][x_key], curves[c][y_key], color=METHOD_COLORS[name], lw=1.6,
                    label=f"{name} (AUC = {lt(value)})")
        if kind == "ROC":
            ax.plot([0, 1], [0, 1], ls="--", lw=1, color=REFERENCE, label="atsitiktinis")
            ax.set_xlabel("Klaidingai teigiamų dalis (1 − specifiškumas)")
        else:
            share = next(iter(all_aucs.values())).set_index("klase").loc[c, "PR_bazine_linija"]
            ax.axhline(share, ls="--", lw=1, color=REFERENCE, label=f"atsitiktinis ({lt(share, 2)})")
            ax.set_xlabel("Jautrumas")
        ax.set_title(f"{c} prieš likusias", fontsize=10, color=TEXT)
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 1)))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 1)))
        ax.legend(loc="lower right" if kind == "ROC" else "lower left", fontsize=8)
    axes[0].set_ylabel("Jautrumas" if kind == "ROC" else "Preciziškumas")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_fold_scores(all_folds, path):
    names = list(all_folds)
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(names), 4.2))
    ax.boxplot([all_folds[n] for n in names], widths=0.5, showmeans=True, showfliers=False,
               medianprops={"color": TEXT}, meanprops={"marker": "D", "markerfacecolor": "white",
                                                       "markeredgecolor": TEXT, "markersize": 5})
    for i, name in enumerate(names, start=1):
        ax.scatter(np.full(N_FOLDS, i), all_folds[name], color=METHOD_COLORS[name], zorder=3, s=22)
    ax.set_xticks(range(1, len(names) + 1), names)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: lt(v, 1)))
    ax.set(ylabel="Makro F1 validavimo dalyje", title=f"{N_FOLDS} CV dalys, parinkti nustatymai")
    ax.title.set_fontsize(10)
    ax.grid(axis="x", visible=False)
    fig.savefig(path)
    plt.close(fig)


def plot_group_confusion(all_predictions, path):
    """Visų metodų klaidų matricos greta, viena spalvų skalė; langelyje skaičius ir dalis eilutėje."""
    names = list(all_predictions)
    tables = {n: confusion_table(p["klase"], p["prognoze"]) for n, p in all_predictions.items()}
    vmax = max(t.to_numpy().max() for t in tables.values())
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.7))
    for ax, name in zip(np.atleast_1d(axes), names):
        values = tables[name].to_numpy()
        shares = values / values.sum(axis=1, keepdims=True)
        ax.imshow(values, cmap="Blues", vmin=0, vmax=vmax)
        ax.grid(False)
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                dark = values[i, j] > vmax * 0.55
                ax.text(j, i, f"{values[i, j]}\n({lt(shares[i, j] * 100, 0)} %)", ha="center",
                        va="center", color="white" if dark else TEXT, fontsize=9)
        ax.set_xticks(range(len(CLASSES)), CLASSES)
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        errors = int(values.sum() - np.trace(values))
        ax.set(xlabel="Prognozuota klasė", title=f"{name}: {errors} klaidos")
        ax.title.set_fontsize(10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Tikra klasė")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    _, test, _ = train_test_data()

    rows, per_class, all_predictions, all_curves, all_aucs, all_folds = [], [], {}, {}, {}, {}
    for name, folder_name in METHODS.items():
        folder = RESULTS_DIR / folder_name
        if not (folder / "test_prognozes.csv").exists():
            print(f"ĮSPĖJIMAS: {name} praleistas – nėra {folder / 'test_prognozes.csv'} "
                  f"(paleiskite {folder_name}/{folder_name}_final.py --testas)")
            continue
        predictions, summary, curves, aucs = load_method(name, folder, test)
        rows.append(summary_row(name, folder, summary, aucs, predictions))
        per_class.append(class_rows(name, predictions, aucs))
        all_predictions[name], all_curves[name], all_aucs[name] = predictions, curves, aucs
        all_folds[name] = fold_scores(folder)
    assert rows, "Nė vienas metodas neturi test_prognozes.csv"

    table = pd.DataFrame(rows)
    table["rangas_pagal_CV"] = table["CV_makro_F1_vid_minus_SD"].rank(ascending=False,
                                                                      method="min").astype(int)
    per_class = pd.concat(per_class, ignore_index=True)
    errors = common_errors(all_predictions, test)

    table.round(4).to_csv(OUTPUT_DIR / "suvestine.csv", index=False, encoding="utf-8-sig",
                          lineterminator="\n")
    per_class.round(4).to_csv(OUTPUT_DIR / "klasiu_rodikliai.csv", index=False,
                              encoding="utf-8-sig", lineterminator="\n")
    errors.round(4).to_csv(OUTPUT_DIR / "bendros_klaidos.csv", index=False, encoding="utf-8-sig",
                           lineterminator="\n")
    plot_group_curves(all_curves, all_aucs, "ROC", OUTPUT_DIR / "roc_kreives.png")
    plot_group_curves(all_curves, all_aucs, "PR", OUTPUT_DIR / "pr_kreives.png")
    plot_fold_scores(all_folds, OUTPUT_DIR / "cv_dalys.png")
    plot_group_confusion(all_predictions, OUTPUT_DIR / "klaidu_matricos.png")

    print(f"Palyginti metodai: {', '.join(all_predictions)} (testo dūžių: {len(test)})")
    columns = ["klasifikatorius", "CV_makro_F1_vid", "CV_makro_F1_SD", "CV_makro_F1_vid_minus_SD",
               "test_makro_F1", "test_subalansuotas_tikslumas", "test_ROC_AUC_vid",
               "test_PR_AUC_vid", "klaidu_sk", "mokymo_laikas_s", "prognozes_laikas_s",
               "rangas_pagal_CV"]
    print("\nSuvestinė (rangas – pagal CV vidurkį − SD):")
    print(table[columns].round(4).to_string(index=False))
    print("\nParinkti parametrai:")
    for _, row in table.iterrows():
        print(f"  {row['klasifikatorius']}: {row['parinkti_parametrai']}")
    print("\nKlasių rodikliai (testas):")
    print(per_class.round(3).to_string(index=False))
    print(f"\nVisų metodų bendros klaidos: {len(errors)}")
    if len(errors):
        print(errors.groupby(["klase", "pacientas"]).size().sort_values(ascending=False)
              .head(8).to_string())
    print(f"\nIšsaugota: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
