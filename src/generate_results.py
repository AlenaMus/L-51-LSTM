"""
Generate static plots + comparison tables for the L=10 vs L=1 LSTM band-pass filter
into the results/ folder. Run with:  python -m src.generate_results
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.signal_generator import SignalGenerator
from src.inference import load_model, predict_signal
from src.train import calculate_snr


RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CYBER_BG = "#0b0f19"
PANEL_BG = "#121826"
TEXT_COLOR = "#e0e0e0"
GRID_COLOR = "#334155"
L10_COLOR = "#00f0ff"
L1_COLOR = "#ff0055"
TARGET_COLOR = "#ffffff"
NOISE_COLOR = "#8892a6"


def _style_axes(ax, title=None, xlabel=None, ylabel=None):
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(True, color=GRID_COLOR, alpha=0.35)
    if title:
        ax.set_title(title, color=TEXT_COLOR, fontsize=12)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_COLOR)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_COLOR)


def _new_fig(width=10, height=4.5):
    fig, ax = plt.subplots(figsize=(width, height))
    fig.patch.set_facecolor(CYBER_BG)
    return fig, ax


def plot_loss_curves(h10, h1, path):
    fig, ax = _new_fig()
    epochs10 = range(1, len(h10["train_loss"]) + 1)
    epochs1 = range(1, len(h1["train_loss"]) + 1)
    ax.plot(epochs10, h10["train_loss"], color=L10_COLOR, label="L=10 train", linewidth=2)
    ax.plot(epochs10, h10["test_loss"], color=L10_COLOR, linestyle="--", label="L=10 test", linewidth=2)
    ax.plot(epochs1, h1["train_loss"], color=L1_COLOR, label="L=1 train", linewidth=2)
    ax.plot(epochs1, h1["test_loss"], color=L1_COLOR, linestyle="--", label="L=1 test", linewidth=2)
    _style_axes(ax, "LSTM Training Loss — L=10 vs L=1", "epoch", "MSE")
    leg = ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=CYBER_BG)
    plt.close(fig)


def plot_snr_curves(h10, h1, path):
    fig, ax = _new_fig()
    ax.plot(range(1, len(h10["test_snr_gain"]) + 1), h10["test_snr_gain"], color=L10_COLOR, label="L=10 SNR gain (test)", linewidth=2)
    ax.plot(range(1, len(h1["test_snr_gain"]) + 1), h1["test_snr_gain"], color=L1_COLOR, label="L=1 SNR gain (test)", linewidth=2)
    ax.axhline(0, color=GRID_COLOR, linestyle=":", linewidth=1)
    _style_axes(ax, "SNR Improvement Over Epochs (dB)", "epoch", "SNR gain (dB)")
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=CYBER_BG)
    plt.close(fig)


def plot_metric_bars(metrics, path):
    labels = ["Final Train MSE", "Final Test MSE", "Best Test MSE", "Mean SNR Gain (dB)"]
    l10_vals = [metrics["L10"][k] for k in ("final_train_mse", "final_test_mse", "best_test_mse", "mean_snr_gain")]
    l1_vals = [metrics["L1"][k] for k in ("final_train_mse", "final_test_mse", "best_test_mse", "mean_snr_gain")]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.patch.set_facecolor(CYBER_BG)

    mse_labels = labels[:3]
    x = np.arange(len(mse_labels))
    w = 0.35
    axes[0].bar(x - w / 2, l10_vals[:3], w, color=L10_COLOR, label="L=10")
    axes[0].bar(x + w / 2, l1_vals[:3], w, color=L1_COLOR, label="L=1")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mse_labels, rotation=15, ha="right", color=TEXT_COLOR)
    _style_axes(axes[0], "MSE — lower is better", ylabel="MSE")
    axes[0].legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR)
    for xi, v in zip(x - w / 2, l10_vals[:3]):
        axes[0].text(xi, v, f"{v:.4f}", ha="center", va="bottom", color=L10_COLOR, fontsize=9)
    for xi, v in zip(x + w / 2, l1_vals[:3]):
        axes[0].text(xi, v, f"{v:.4f}", ha="center", va="bottom", color=L1_COLOR, fontsize=9)

    snr_labels = ["L=10", "L=1"]
    snr_vals = [metrics["L10"]["mean_snr_gain"], metrics["L1"]["mean_snr_gain"]]
    axes[1].bar(snr_labels, snr_vals, color=[L10_COLOR, L1_COLOR])
    for xi, v in zip(snr_labels, snr_vals):
        axes[1].text(xi, v, f"{v:+.2f} dB", ha="center", va="bottom", color=TEXT_COLOR, fontsize=10, fontweight="bold")
    _style_axes(axes[1], "SNR Gain — higher is better", ylabel="dB")

    fig.suptitle("L=10 vs L=1 — Final Metrics", color=TEXT_COLOR, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=CYBER_BG)
    plt.close(fig)


def plot_time_domain_reconstruction(t, clean, noisy, pred10, pred1, path, title_suffix=""):
    fig, ax = _new_fig(width=12, height=5)
    ax.plot(t, noisy, color=NOISE_COLOR, label="Noisy composite input", alpha=0.55, linewidth=1)
    ax.plot(t, clean, color=TARGET_COLOR, label="Target (clean sine)", linestyle="--", linewidth=1.5)
    ax.plot(t, pred10, color=L10_COLOR, label="LSTM L=10 output", linewidth=2)
    ax.plot(t, pred1, color=L1_COLOR, label="LSTM L=1 output", linewidth=1.5, alpha=0.9)
    _style_axes(ax, f"Time-Domain Reconstruction {title_suffix}".strip(), "t (s)", "amplitude")
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=CYBER_BG)
    plt.close(fig)


def plot_fft_comparison(clean, noisy, pred10, pred1, fs, path, f_max=25.0, title_suffix=""):
    def mag(sig):
        n = len(sig)
        return np.fft.rfftfreq(n, d=1.0 / fs), np.abs(np.fft.rfft(sig)) * 2.0 / n

    fig, ax = _new_fig(width=11, height=5)
    for sig, color, lbl, ls, lw in [
        (noisy, NOISE_COLOR, "Noisy input", "-", 1),
        (clean, TARGET_COLOR, "Target (clean)", "--", 1.4),
        (pred10, L10_COLOR, "L=10 output", "-", 2),
        (pred1, L1_COLOR, "L=1 output", "-", 1.6),
    ]:
        f, m = mag(sig)
        ax.plot(f, m, color=color, label=lbl, linestyle=ls, linewidth=lw, alpha=0.9)
    ax.set_xlim(0, f_max)
    _style_axes(ax, f"FFT Magnitude Spectrum {title_suffix}".strip(), "frequency (Hz)", "|X(f)|")
    ax.legend(facecolor=PANEL_BG, edgecolor=GRID_COLOR, labelcolor=TEXT_COLOR, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120, facecolor=CYBER_BG)
    plt.close(fig)


def build_inference_example(model_l10, L10, model_l1, L1, seed=42):
    """Build a deterministic noisy composite (randomized amp/phase), run both filters, return everything needed for plots."""
    rng = np.random.default_rng(seed)
    gen = SignalGenerator(fs=1000, n_cycles=5, lowest_freq=1.0)
    base_freqs = [1.0, 3.0, 5.0, 7.0]
    amps = rng.uniform(0.5, 1.5, size=4)
    phases = rng.uniform(0.0, 2 * np.pi, size=4)
    noise_stds = rng.uniform(0.05, 0.4, size=4)

    clean_components = [a * np.sin(2 * np.pi * f * gen.t + p) for a, p, f in zip(amps, phases, base_freqs)]
    noisy_components = [c + rng.normal(0.0, s, size=len(gen.t)) for c, s in zip(clean_components, noise_stds)]
    mixture = np.sum(noisy_components, axis=0)

    target_idx = 1  # 3 Hz — index 1 in CONFIGS
    target_id = target_idx + 1
    clean_target = clean_components[target_idx]

    pred10 = predict_signal(model_l10, mixture, target_id, L10)
    pred1 = predict_signal(model_l1, mixture, target_id, L1)

    info = {
        "t": gen.t,
        "fs": 1000.0,
        "clean_target": clean_target,
        "mixture": mixture,
        "pred10": pred10,
        "pred1": pred1,
        "amps": amps,
        "phases": phases,
        "noise_stds": noise_stds,
        "target_freq": base_freqs[target_idx],
    }
    return info


def summarize_history(history):
    train_mse = history["train_loss"]
    test_mse = history["test_loss"]
    snr_gain = history["test_snr_gain"]
    snr_in = history.get("test_snr_in", [])
    snr_out = history.get("test_snr_out", [])
    return {
        "epochs": len(train_mse),
        "final_train_mse": float(train_mse[-1]),
        "final_test_mse": float(test_mse[-1]),
        "best_test_mse": float(min(test_mse)),
        "mean_snr_gain": float(np.mean(snr_gain)),
        "final_snr_gain": float(snr_gain[-1]),
        "final_snr_in": float(snr_in[-1]) if snr_in else None,
        "final_snr_out": float(snr_out[-1]) if snr_out else None,
    }


def write_csv_table(metrics, path):
    rows = [
        ("metric", "L=10", "L=1"),
        ("epochs", metrics["L10"]["epochs"], metrics["L1"]["epochs"]),
        ("final_train_mse", f"{metrics['L10']['final_train_mse']:.6f}", f"{metrics['L1']['final_train_mse']:.6f}"),
        ("final_test_mse", f"{metrics['L10']['final_test_mse']:.6f}", f"{metrics['L1']['final_test_mse']:.6f}"),
        ("best_test_mse", f"{metrics['L10']['best_test_mse']:.6f}", f"{metrics['L1']['best_test_mse']:.6f}"),
        ("final_snr_in_db", f"{metrics['L10']['final_snr_in']:+.3f}", f"{metrics['L1']['final_snr_in']:+.3f}"),
        ("final_snr_out_db", f"{metrics['L10']['final_snr_out']:+.3f}", f"{metrics['L1']['final_snr_out']:+.3f}"),
        ("final_snr_gain_db", f"{metrics['L10']['final_snr_gain']:+.3f}", f"{metrics['L1']['final_snr_gain']:+.3f}"),
        ("mean_snr_gain_db", f"{metrics['L10']['mean_snr_gain']:+.3f}", f"{metrics['L1']['mean_snr_gain']:+.3f}"),
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)


def write_markdown_table(metrics, inference_mse, path):
    def pct(new, ref):
        if ref == 0:
            return "n/a"
        return f"{100.0 * (ref - new) / ref:+.1f} %"

    l10 = metrics["L10"]
    l1 = metrics["L1"]
    md = [
        "# L=10 vs L=1 — Results Table",
        "",
        "_Auto-generated by `src/generate_results.py` from the two trained checkpoints._",
        "",
        "## Training-time metrics (50 epochs each)",
        "",
        "| Metric | L=10 (Memory) | L=1 (Point) | L=10 advantage |",
        "| :--- | ---: | ---: | :---: |",
        f"| Final Train MSE | {l10['final_train_mse']:.4f} | {l1['final_train_mse']:.4f} | **{pct(l10['final_train_mse'], l1['final_train_mse'])}** lower |",
        f"| Final Test  MSE | {l10['final_test_mse']:.4f} | {l1['final_test_mse']:.4f} | **{pct(l10['final_test_mse'], l1['final_test_mse'])}** lower |",
        f"| Best Test   MSE | {l10['best_test_mse']:.4f} | {l1['best_test_mse']:.4f} | **{pct(l10['best_test_mse'], l1['best_test_mse'])}** lower |",
        f"| Final SNR in  (dB) | {l10['final_snr_in']:+.2f} | {l1['final_snr_in']:+.2f} | — |",
        f"| Final SNR out (dB) | {l10['final_snr_out']:+.2f} | {l1['final_snr_out']:+.2f} | {l10['final_snr_out']-l1['final_snr_out']:+.2f} dB |",
        f"| Final SNR gain (dB) | **{l10['final_snr_gain']:+.2f}** | **{l1['final_snr_gain']:+.2f}** | **{l10['final_snr_gain']-l1['final_snr_gain']:+.2f} dB** |",
        f"| Mean Test SNR gain over 50 epochs (dB) | **{l10['mean_snr_gain']:+.2f}** | **{l1['mean_snr_gain']:+.2f}** | **{l10['mean_snr_gain']-l1['mean_snr_gain']:+.2f} dB** |",
        "",
        "## Single-example inference (target = 3 Hz, randomized amp/phase/noise, seed=42)",
        "",
        "| Metric | L=10 | L=1 |",
        "| :--- | ---: | ---: |",
        f"| Reconstruction MSE | {inference_mse['L10']['mse']:.4f} | {inference_mse['L1']['mse']:.4f} |",
        f"| SNR in  (dB) | {inference_mse['L10']['snr_in']:+.2f} | {inference_mse['L1']['snr_in']:+.2f} |",
        f"| SNR out (dB) | {inference_mse['L10']['snr_out']:+.2f} | {inference_mse['L1']['snr_out']:+.2f} |",
        f"| SNR gain (dB) | **{inference_mse['L10']['snr_gain']:+.2f}** | **{inference_mse['L1']['snr_gain']:+.2f}** |",
        "",
        "## Visualizations",
        "",
        "| File | Description |",
        "| :--- | :--- |",
        "| `loss_curves.png` | Train/test MSE over 50 epochs for both models |",
        "| `snr_gain_curves.png` | Test-set SNR gain over 50 epochs |",
        "| `final_metrics_bars.png` | Side-by-side bar comparison of final MSE + SNR gain |",
        "| `inference_time_domain.png` | One noisy-composite example reconstructed by both models |",
        "| `inference_fft.png` | FFT magnitude spectrum of the same example |",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md))


def main():
    print(f"Writing results into: {RESULTS_DIR}")

    model10, h10, L10 = load_model("lstm_filter_L10.pth")
    model1, h1, L1 = load_model("lstm_filter_L1.pth")
    print(f"Loaded L10 ckpt (L={L10}, epochs={len(h10['train_loss'])})")
    print(f"Loaded L1  ckpt (L={L1}, epochs={len(h1['train_loss'])})")

    metrics = {"L10": summarize_history(h10), "L1": summarize_history(h1)}

    plot_loss_curves(h10, h1, RESULTS_DIR / "loss_curves.png")
    plot_snr_curves(h10, h1, RESULTS_DIR / "snr_gain_curves.png")
    plot_metric_bars(metrics, RESULTS_DIR / "final_metrics_bars.png")

    info = build_inference_example(model10, L10, model1, L1, seed=42)
    clean = info["clean_target"]
    mix = info["mixture"]
    p10 = info["pred10"]
    p1 = info["pred1"]

    snr_in = calculate_snr(clean, mix - clean)
    snr_out10 = calculate_snr(clean, p10 - clean)
    snr_out1 = calculate_snr(clean, p1 - clean)
    inference_mse = {
        "L10": {"mse": float(np.mean((clean - p10) ** 2)), "snr_in": float(snr_in), "snr_out": float(snr_out10), "snr_gain": float(snr_out10 - snr_in)},
        "L1": {"mse": float(np.mean((clean - p1) ** 2)), "snr_in": float(snr_in), "snr_out": float(snr_out1), "snr_gain": float(snr_out1 - snr_in)},
    }

    plot_time_domain_reconstruction(
        info["t"], clean, mix, p10, p1,
        RESULTS_DIR / "inference_time_domain.png",
        title_suffix=f"(target {info['target_freq']:.0f} Hz)",
    )
    plot_fft_comparison(
        clean, mix, p10, p1, info["fs"],
        RESULTS_DIR / "inference_fft.png",
        f_max=25.0,
        title_suffix=f"(target {info['target_freq']:.0f} Hz)",
    )

    write_csv_table(metrics, RESULTS_DIR / "comparison_table.csv")
    write_markdown_table(metrics, inference_mse, RESULTS_DIR / "comparison_table.md")

    print("\n=== Summary ===")
    print(f"L=10: train MSE {metrics['L10']['final_train_mse']:.4f}, test MSE {metrics['L10']['final_test_mse']:.4f}, SNR gain {metrics['L10']['mean_snr_gain']:+.2f} dB (mean)")
    print(f"L=1 : train MSE {metrics['L1']['final_train_mse']:.4f}, test MSE {metrics['L1']['final_test_mse']:.4f}, SNR gain {metrics['L1']['mean_snr_gain']:+.2f} dB (mean)")
    print(f"Inference example (3 Hz target): L=10 gain {inference_mse['L10']['snr_gain']:+.2f} dB, L=1 gain {inference_mse['L1']['snr_gain']:+.2f} dB")
    print("Results written:")
    for p in sorted(RESULTS_DIR.iterdir()):
        print(" -", p.name)


if __name__ == "__main__":
    main()
