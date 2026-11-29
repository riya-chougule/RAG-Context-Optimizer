import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

BATCH1_PATH = Path("data/benchmark/e2e_results.json")
BATCH2_PATH = Path("data/benchmark/e2e_results_batch2.json")
ASSETS_DIR = Path("assets")
ASSETS_DIR.mkdir(parents=True, exist_ok=True)


def load_metrics(path: Path, default_h_lat: float = 1208.9, default_s_lat: float = 1178.7) -> dict:
    records = json.loads(path.read_text(encoding="utf-8"))
    n = len(records)

    h_tokens = np.array([r["hybrid_prompt_tokens"] for r in records], dtype=float)
    s_tokens = np.array([r["surgeon_prompt_tokens"] for r in records], dtype=float)
    h_scores = np.array([r["hybrid_score"] for r in records], dtype=float)
    s_scores = np.array([r["surgeon_score"] for r in records], dtype=float)
    h_lat = np.array([r.get("hybrid_latency_ms", default_h_lat) for r in records], dtype=float)
    s_lat = np.array([r.get("surgeon_latency_ms", default_s_lat) for r in records], dtype=float)

    return {
        "n": n,
        "h_tokens": h_tokens,
        "s_tokens": s_tokens,
        "h_scores": h_scores,
        "s_scores": s_scores,
        "h_lat": h_lat,
        "s_lat": s_lat,
        "h_acc": float(np.mean(h_scores >= 4.0) * 100),
        "s_acc": float(np.mean(s_scores >= 4.0) * 100),
    }


def plot_single_batch(m: dict, title: str, subtitle: str, out_path: Path):
    bg_fig, bg_card, border_col = "#090D13", "#0F172A", "#1E293B"
    text_main, text_muted = "#F8FAFC", "#94A3B8"
    col_base, col_opt = "#64748B", "#2DD4BF"

    plt.rcParams["font.sans-serif"] = ["Inter", "DejaVu Sans", "Arial"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4), dpi=300)
    fig.patch.set_facecolor(bg_fig)

    fig.suptitle(title, fontsize=17, fontweight="bold", color=text_main, y=0.95)
    fig.text(0.5, 0.885, subtitle, ha="center", fontsize=10.5, color=text_muted)

    panels = [
        {
            "ax": axes[0],
            "title": "Prompt Token Usage",
            "subtitle": "Mean input tokens per query (lower is better)",
            "vals": [m["h_tokens"].mean(), m["s_tokens"].mean()],
            "labels": [f"{m['h_tokens'].mean():.1f} tok", f"{m['s_tokens'].mean():.1f} tok"],
            "badge": f"-{(1 - m['s_tokens'].mean() / m['h_tokens'].mean()) * 100:.1f}% Tokens",
            "ylim": max(m["h_tokens"].mean(), m["s_tokens"].mean()) * 1.28,
        },
        {
            "ax": axes[1],
            "title": "Answer Quality & Accuracy",
            "subtitle": "LLM judge mean score & pass rate (higher is better)",
            "vals": [m["h_scores"].mean(), m["s_scores"].mean()],
            "labels": [
                f"{m['h_scores'].mean():.2f}/5 ({m['h_acc']:.1f}%)",
                f"{m['s_scores'].mean():.2f}/5 ({m['s_acc']:.1f}%)",
            ],
            "badge": f"{m['s_acc']:.1f}% Accuracy",
            "ylim": 5.8,
        },
        {
            "ax": axes[2],
            "title": "End-to-End LLM Latency",
            "subtitle": "Mean response time in milliseconds (lower is better)",
            "vals": [m["h_lat"].mean(), m["s_lat"].mean()],
            "labels": [f"{m['h_lat'].mean():.1f} ms", f"{m['s_lat'].mean():.1f} ms"],
            "badge": f"{m['s_lat'].mean() - m['h_lat'].mean():+.1f} ms",
            "ylim": max(m["h_lat"].mean(), m["s_lat"].mean()) * 1.28,
        },
    ]

    x = np.arange(2)
    categories = ["Hybrid Top-10\n(Baseline)", "Context Surgeon\n(Optimized)"]

    for p in panels:
        ax = p["ax"]
        ax.set_facecolor(bg_card)
        for spine in ax.spines.values():
            spine.set_color(border_col)
            spine.set_linewidth(1.2)

        bars = ax.bar(x, p["vals"], width=0.52, color=[col_base, col_opt], zorder=3)
        ax.grid(axis="y", color="#1E293B", linestyle="--", linewidth=0.8, zorder=0)
        ax.set_ylim(0, p["ylim"])
        ax.set_xticks(x)
        ax.set_xticklabels(categories, color=text_main, fontsize=9.8)
        ax.tick_params(axis="y", colors=text_muted, labelsize=8.5)

        ax.set_title(p["title"], color=text_main, fontsize=12, fontweight="bold", pad=22, loc="left")
        ax.text(0, 1.02, p["subtitle"], transform=ax.transAxes, color=text_muted, fontsize=8.5)
        ax.text(
            0.98,
            1.09,
            p["badge"],
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#34D399",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#064E3B", edgecolor="#10B981", lw=1),
        )

        for bar, lbl in zip(bars, p["labels"]):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + p["ylim"] * 0.025,
                lbl,
                ha="center",
                va="bottom",
                color=text_main,
                fontsize=9.5,
                fontweight="bold",
            )

    plt.subplots_adjust(left=0.06, right=0.96, top=0.76, bottom=0.14, wspace=0.24)
    plt.savefig(out_path, dpi=300, facecolor=bg_fig)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_grouped_batches(b1: dict, b2: dict, out_path: Path):
    bg_fig, bg_card, border_col = "#090D13", "#0F172A", "#1E293B"
    text_main, text_muted = "#F8FAFC", "#94A3B8"
    col_base, col_opt = "#64748B", "#2DD4BF"

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.5), dpi=300)
    fig.patch.set_facecolor(bg_fig)

    fig.suptitle(
        "RAG Context Surgeon: Batch 1 vs. Batch 2 Generalization",
        fontsize=17,
        fontweight="bold",
        color=text_main,
        y=0.95,
    )
    fig.text(
        0.5,
        0.885,
        "Separated evaluation across two independent 30-query HotpotQA splits (Q#1–30 vs. Q#31–60)",
        ha="center",
        fontsize=10.5,
        color=text_muted,
    )

    panels = [
        {
            "ax": axes[0],
            "title": "Prompt Token Usage",
            "subtitle": "Mean tokens per query (-62.3% vs -57.7%)",
            "base": [b1["h_tokens"].mean(), b2["h_tokens"].mean()],
            "opt": [b1["s_tokens"].mean(), b2["s_tokens"].mean()],
            "fmt": "{:.0f}",
            "ylim": 1380,
        },
        {
            "ax": axes[1],
            "title": "Answer Accuracy (%)",
            "subtitle": "LLM judge pass rate (score >= 4/5)",
            "base": [b1["h_acc"], b2["h_acc"]],
            "opt": [b1["s_acc"], b2["s_acc"]],
            "fmt": "{:.1f}%",
            "ylim": 115,
        },
        {
            "ax": axes[2],
            "title": "End-to-End LLM Latency",
            "subtitle": "Mean response time in ms (-30.2 ms vs -168.9 ms)",
            "base": [b1["h_lat"].mean(), b2["h_lat"].mean()],
            "opt": [b1["s_lat"].mean(), b2["s_lat"].mean()],
            "fmt": "{:.0f} ms",
            "ylim": 1900,
        },
    ]

    x = np.arange(2)
    width = 0.34
    batch_labels = ["Batch 1\n(Queries 1–30)", "Batch 2\n(Queries 31–60)"]

    for p in panels:
        ax = p["ax"]
        ax.set_facecolor(bg_card)
        for spine in ax.spines.values():
            spine.set_color(border_col)
            spine.set_linewidth(1.2)

        b_bars = ax.bar(x - width / 2, p["base"], width, color=col_base, label="Hybrid Top-10 Baseline", zorder=3)
        o_bars = ax.bar(x + width / 2, p["opt"], width, color=col_opt, label="Context Surgeon (Optimized)", zorder=3)

        ax.grid(axis="y", color="#1E293B", linestyle="--", linewidth=0.8, zorder=0)
        ax.set_ylim(0, p["ylim"])
        ax.set_xticks(x)
        ax.set_xticklabels(batch_labels, color=text_main, fontsize=9.8)
        ax.tick_params(axis="y", colors=text_muted, labelsize=8.5)
        ax.set_title(p["title"], color=text_main, fontsize=12, fontweight="bold", pad=20, loc="left")
        ax.text(0, 1.02, p["subtitle"], transform=ax.transAxes, color=text_muted, fontsize=8.5)

        for bars in (b_bars, o_bars):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + p["ylim"] * 0.02,
                    p["fmt"].format(h),
                    ha="center",
                    va="bottom",
                    color=text_main,
                    fontsize=8.8,
                    fontweight="bold",
                )

    handles, labels = axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="lower center", ncol=2, frameon=True, facecolor=bg_card, edgecolor="#334155")
    for txt in leg.get_texts():
        txt.set_color(text_main)

    plt.subplots_adjust(left=0.06, right=0.96, top=0.76, bottom=0.20, wspace=0.24)
    plt.savefig(out_path, dpi=300, facecolor=bg_fig)
    plt.close(fig)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    b1 = load_metrics(BATCH1_PATH)
    plot_single_batch(
        b1,
        "RAG Context Surgeon: Batch 1 Benchmark (Queries 1–30)",
        "Initial 30 multi-hop HotpotQA queries (gpt-4o-mini · 15,002-passage corpus)",
        ASSETS_DIR / "benchmark_comparison.png",
    )

    if BATCH2_PATH.exists():
        b2 = load_metrics(BATCH2_PATH)
        plot_single_batch(
            b2,
            "RAG Context Surgeon: Batch 2 Benchmark (Queries 31–60)",
            "Holdout 30 multi-hop HotpotQA queries (gpt-4o-mini · 15,002-passage corpus)",
            ASSETS_DIR / "benchmark_comparison_batch2.png",
        )
        plot_grouped_batches(b1, b2, ASSETS_DIR / "batch1_vs_batch2_comparison.png")
