from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"

TEAL = "#064A56"
SLATE_TEAL = "#2E6F7E"
CORAL = "#C05A3C"
AMBER = "#D9822B"
MUTED = "#5C6F73"
GRID = "#E1E8EA"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#8FA1A6")
    ax.spines["bottom"].set_color("#8FA1A6")
    ax.grid(axis="y", color=GRID, linewidth=0.7, zorder=0)


def plot_benchmark_summary() -> None:
    comp = pd.read_csv(ROOT / "outputs" / "model_comparison.csv")

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), dpi=200)

    # Panel A: Loss comparison (Shared schema, rate_per_mile & log_rate_per_mile)
    ax = axes[0]
    sub = comp[(comp["feature_config"] == "shared") & (comp["target_formulation"] == "log_rate_per_mile")]
    models = ["XGBoost", "HistGradientBoosting", "LightGBM"]
    losses = ["absolute_error", "huber", "squared_error"]
    loss_labels = {"absolute_error": "L1 (MAE)", "huber": "Huber", "squared_error": "L2 (MSE)"}
    colors = [TEAL, CORAL, SLATE_TEAL]
    x = np.arange(len(models))
    w = 0.25

    for idx, loss in enumerate(losses):
        vals = []
        for m in models:
            r = sub[(sub["model_name"] == m) & (sub["loss_function"] == loss)]
            vals.append(float(r["mean_rate_mae"].iloc[0]) if len(r) else np.nan)
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=loss_labels[loss], color=colors[idx], zorder=3)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 2.5, f"${v:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(["XGBoost", "HistGB", "LightGBM"], fontsize=9)
    ax.set_ylabel("Mean Rate MAE ($)")
    ax.set_ylim(0, 220)
    ax.set_title("Loss Function Impact (Shared, log-RPM)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper left", ncol=2)
    _style_ax(ax)

    # Panel B: Shared vs Full Schema (Best L1 per model)
    ax = axes[1]
    l1 = comp[comp["loss_function"] == "absolute_error"]
    shared_vals = [float(l1[(l1["model_name"] == m) & (l1["feature_config"] == "shared")]["mean_rate_mae"].min()) for m in models]
    full_vals = [float(l1[(l1["model_name"] == m) & (l1["feature_config"] == "full")]["mean_rate_mae"].min()) for m in models]
    w2 = 0.34
    b1 = ax.bar(x - w2 / 2, shared_vals, width=w2, label="Shared Schema (42 feat.)", color=TEAL, zorder=3)
    b2 = ax.bar(x + w2 / 2, full_vals, width=w2, label="Full Schema (45 feat.)", color=CORAL, zorder=3)
    for b, v in list(zip(b1, shared_vals)) + list(zip(b2, full_vals)):
        ax.text(b.get_x() + b.get_width() / 2, v + 2.0, f"${v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(["XGBoost", "HistGB", "LightGBM"], fontsize=9)
    ax.set_ylabel("Mean Rate MAE ($)")
    ax.set_ylim(0, 165)
    ax.set_title("Schema Comparison (Best L1 per Family)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper left")
    _style_ax(ax)

    # Panel C: Target formulation (Shared, L1)
    ax = axes[2]
    targets = ["log_rate_per_mile", "rate_per_mile", "posted_rate"]
    t_labels = {"log_rate_per_mile": "log(RPM)", "rate_per_mile": "RPM", "posted_rate": "Direct Rate"}
    t_colors = [TEAL, SLATE_TEAL, MUTED]
    for idx, tf in enumerate(targets):
        vals = [float(l1[(l1["model_name"] == m) & (l1["feature_config"] == "shared") & (l1["target_formulation"] == tf)]["mean_rate_mae"].iloc[0]) for m in models]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, label=t_labels[tf], color=t_colors[idx], zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.2)

    ax.set_xticks(x)
    ax.set_xticklabels(["XGBoost", "HistGB", "LightGBM"], fontsize=9)
    ax.set_ylabel("Mean Rate MAE ($)")
    ax.set_ylim(95, 116)
    ax.set_title("Target Formulation (Shared, L1 Loss)", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper left", ncol=2)
    _style_ax(ax)

    fig.tight_layout(pad=1.4)
    fig.savefig(FIG_DIR / "fig_benchmark_comparison.png", bbox_inches="tight")
    plt.close(fig)


def plot_validation_diagnostics(split_id: str, split_title: str, out_name: str) -> None:
    pred_path = ROOT / "outputs" / "predictions" / f"{split_id}__shared__log_rate_per_mile__XGBoost__absolute_error.csv"
    df = pd.read_csv(pred_path)
    df["residual"] = df["predicted_rate"] - df["actual_rate"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=200)

    # Panel 1: Actual vs Predicted Rate (clipped at $7,500 for visual clarity; annotate outliers)
    ax = axes[0]
    in_bounds = df["actual_rate"] <= 7500
    ax.scatter(
        df.loc[in_bounds, "actual_rate"],
        df.loc[in_bounds, "predicted_rate"],
        s=9, alpha=0.28, color=TEAL, edgecolors="none", zorder=3,
    )
    ax.plot([0, 7500], [0, 7500], "--", color=CORAL, linewidth=1.3, label="Ideal (y = x)", zorder=4)
    n_ext = int((~in_bounds).sum())
    ax.set_xlim(0, 7500)
    ax.set_ylim(0, 7500)
    ax.set_xlabel("Actual posted_rate ($)")
    ax.set_ylabel("Predicted rate ($)")
    ax.set_title(f"{split_title}: Actual vs Predicted ($)\n({n_ext} extreme rows > $7.5k omitted from zoom)", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper left")
    _style_ax(ax)

    # Panel 2: Actual vs Predicted RPM
    ax = axes[1]
    ax.scatter(
        np.clip(df["actual_rpm"], 0, 6.0),
        df["predicted_rpm"],
        s=9, alpha=0.28, color=SLATE_TEAL, edgecolors="none", zorder=3,
    )
    ax.plot([0, 6], [0, 6], "--", color=CORAL, linewidth=1.3, label="Ideal (y = x)", zorder=4)
    ax.set_xlim(0, 6.2)
    ax.set_ylim(0, 4.2)
    ax.set_xlabel("Actual RPM (USD/mi, clipped at 6/mi)")
    ax.set_ylabel("Predicted RPM ($/mi)")
    ax.set_title(f"{split_title}: Actual vs Predicted RPM", fontsize=9.8, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper left")
    _style_ax(ax)

    # Panel 3: Residual distribution (clipped to [-600, 600] + callout)
    ax = axes[2]
    clipped_res = np.clip(df["residual"], -600, 600)
    ax.hist(clipped_res, bins=45, color=TEAL, alpha=0.88, edgecolor="white", linewidth=0.4, zorder=3)
    ax.axvline(0.0, color=CORAL, linestyle="--", linewidth=1.3, zorder=4)
    med_res = float(df["residual"].median())
    ax.set_xlabel("Residual: Predicted - Actual ($)\n(tail clipped at +/- $600)")
    ax.set_ylabel("Load Count")
    ax.set_title(f"{split_title}: Residual Distribution\n(Median bias = ${med_res:+.2f})", fontsize=9.8, fontweight="bold", pad=8)
    _style_ax(ax)

    fig.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / out_name, bbox_inches="tight")
    plt.close(fig)


def plot_external_predictions() -> None:
    tr = pd.read_csv(ROOT / "train-test.csv")
    val = pd.read_csv(ROOT / "validation.csv")
    preds = pd.read_csv(ROOT / "validation_predictions.csv")
    merged = val.merge(preds, on="load_id", how="inner")
    assert len(merged) == 12_000
    merged["pred_rpm"] = merged["predicted_rate"] / merged["distance"]
    merged["date_dt"] = pd.to_datetime(merged["date"])
    tr["rpm"] = tr["posted_rate"] / tr["distance"]

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0), dpi=200)

    # Panel 1: Rate distribution (Train actual clipped <= 7500 vs External predicted)
    ax = axes[0]
    bins_rate = np.linspace(0, 7200, 38)
    ax.hist(tr.loc[tr["posted_rate"] <= 7200, "posted_rate"], bins=bins_rate, density=True,
            alpha=0.45, color=SLATE_TEAL, label="Train Actual (<= $7.2k)", zorder=3)
    ax.hist(merged["predicted_rate"], bins=bins_rate, density=True,
            histtype="step", linewidth=2.0, color=CORAL, label="Val Predicted (n=12,000)", zorder=4)
    ax.set_xlabel("Load Rate ($)")
    ax.set_ylabel("Density")
    ax.set_title("Rate Distribution: Train vs External Val", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper right")
    _style_ax(ax)

    # Panel 2: Implied RPM distribution
    ax = axes[1]
    bins_rpm = np.linspace(1.4, 3.6, 36)
    ax.hist(tr.loc[(tr["rpm"] >= 1.4) & (tr["rpm"] <= 3.6), "rpm"], bins=bins_rpm, density=True,
            alpha=0.45, color=SLATE_TEAL, label="Train Actual (1.4-3.6 $/mi)", zorder=3)
    ax.hist(merged["pred_rpm"], bins=bins_rpm, density=True,
            histtype="step", linewidth=2.0, color=CORAL, label="Val Predicted RPM", zorder=4)
    ax.set_xlabel("Rate per Mile ($/mi)")
    ax.set_ylabel("Density")
    ax.set_title("Implied RPM: Train vs External Val", fontsize=10, fontweight="bold", pad=8)
    ax.legend(frameon=True, facecolor="white", edgecolor="#D0DADC", fontsize=8, loc="upper right")
    _style_ax(ax)

    # Panel 3: External predicted RPM by Equipment (box/median comparison)
    ax = axes[2]
    equips = ["Dry Van", "Flatbed", "Reefer"]
    data_box = [merged.loc[merged["equipment"] == eq, "pred_rpm"].to_numpy() for eq in equips]
    bp = ax.boxplot(data_box, tick_labels=equips, patch_artist=True, showfliers=False, widths=0.48)
    for patch, col in zip(bp["boxes"], [TEAL, CORAL, SLATE_TEAL]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("white")
        med.set_linewidth(1.8)
    ax.set_ylabel("Predicted RPM ($/mi)")
    ax.set_title("External Val Predicted RPM by Equipment", fontsize=10, fontweight="bold", pad=8)
    _style_ax(ax)

    fig.tight_layout(pad=1.3)
    fig.savefig(FIG_DIR / "fig_external_predictions_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # Print exact verification stats
    print("External val count:", len(merged))
    print("External val Nov/Dec counts:", merged["date_dt"].dt.month.value_counts().sort_index().to_dict())
    print("External val unseen-city load count:", int(merged["pickup"].isin(["Allentown","Charlotte","Chicago","Jackson","Knoxville","Laredo","Norfolk","San Diego"]).sum() + merged["delivery"].isin(["Allentown","Charlotte","Chicago","Jackson","Knoxville","Laredo","Norfolk","San Diego"]).sum()))
    for eq in equips:
        sub = merged[merged["equipment"] == eq]
        print(f"Ext Val {eq}: n={len(sub)}, median_rate=${sub['predicted_rate'].median():.2f}, median_rpm=${sub['pred_rpm'].median():.3f}/mi")


if __name__ == "__main__":
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_benchmark_summary()
    plot_validation_diagnostics("sep_2025", "Sep 2025", "fig_sep_diagnostics.png")
    plot_validation_diagnostics("oct_2025", "Oct 2025", "fig_oct_diagnostics.png")
    plot_external_predictions()
    print("All report figures generated successfully.")
