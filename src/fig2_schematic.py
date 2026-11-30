"""Fig 2: model schematic (generative model, model ladder, and the two evaluation metrics)."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from .plotting import fs, save

INK, SOFT = "#14213D", "#4A5568"
BLUE, RED, GRAY = "#1f5fa8", "#d1495b", "#9e9e9e"
PAPER = "#F1F0EA"


def _box(ax, x, y, w, h, title, lines, edge=GRAY, lw=1.5, ls="-", title_color=BLUE, fill="white"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=fill, ec=edge, lw=lw, ls=ls))
    ax.text(x + 0.02, y + h - 0.03, title, color=title_color, fontsize=fs(11.5), weight="bold", va="top")
    for i, ln in enumerate(lines):
        ax.text(x + 0.02, y + h - 0.12 - i * 0.085, ln, color=INK, fontsize=fs(12), va="top")


def _arrow(ax, x0, y0, x1, y1, color=SOFT, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=16,
                                 color=color, lw=1.8, ls=ls))


def fig2():
    fig = plt.figure(figsize=(16, 8.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.8, 1.05], width_ratios=[1.15, 1], hspace=0.12, wspace=0.08)

    # ---------------- A: generative model ----------------
    ax = fig.add_subplot(gs[0, :]); ax.set_xlim(0, 1); ax.set_ylim(0.04, 1.0); ax.axis("off")
    ax.text(0.0, 1.0, "A", fontsize=fs(18), weight="bold", va="top")
    _box(ax, 0.03, 0.08, 0.26, 0.5, r"INPUTS  $u_t$",
         [r"bump onset $\delta_t$ × (1, cos θ, sin θ)",
          r"move onset $\delta_t$ × (1, cos θ, sin θ)",
          r"measured force $f_x(t),\ f_y(t)$",
          "(onsets: M1–M3; force: M2–M3)"])
    _box(ax, 0.37, 0.08, 0.33, 0.5, r"LATENT DYNAMICS  $x_t \in \mathbb{R}^6$",
         [r"$x_t = A_{z_t}\,x_{t-1} + B_{z_t}\,u_t + b_{z_t} + \varepsilon_t$",
          r"$\varepsilon_t \sim \mathcal{N}(0, Q_{z_t})$",
          "LDS (M0–M2): one regime, $z_t \\equiv 1$",
          "SLDS (M3): K = 2 or 3 regimes"], edge=BLUE, lw=2.5)
    _box(ax, 0.78, 0.08, 0.21, 0.5, "49 NEURONS",
         [r"$\sqrt{y_t} = C\,x_t + d + \eta_t$",
          r"$\eta_t \sim \mathcal{N}(0, \mathrm{diag}(\sigma^2))$",
          "20 ms bins",
          "no direct $u_t \\to y_t$ term"])
    _box(ax, 0.40, 0.7, 0.27, 0.25, "", [], edge=RED, ls="--", lw=2)
    ax.text(0.415, 0.91, r"REGIME  $z_t \in \{1..K\}$  (SLDS only)", color=RED, fontsize=fs(11.5), weight="bold", va="top")
    ax.text(0.415, 0.81, r"Markov chain, $P(z_t \mid z_{t-1})$ fixed", color=INK, fontsize=fs(12), va="top")
    _arrow(ax, 0.29, 0.33, 0.37, 0.33)
    _arrow(ax, 0.70, 0.33, 0.78, 0.33)
    _arrow(ax, 0.535, 0.7, 0.535, 0.58, color=RED, ls="--")

    # ---------------- B: model ladder ----------------
    ax = fig.add_subplot(gs[1, 0]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.0, 1.0, "B", fontsize=fs(18), weight="bold", va="top")
    cols = [("Model", 0.04), ("Onsets", 0.36), ("Force", 0.52), ("Regimes", 0.65), ("Params", 0.84)]
    rows = [("M0  LDS", "–", "–", "1", "482", None),
            ("M1  LDS", "✓", "–", "1", "518", None),
            ("M2  LDS (baseline)", "✓", "✓", "1", "530", "#E4ECF6"),
            ("M3  SLDS", "✓", "✓", "2 (3)", "671 (814)", "#F6E5E7")]
    y0, dy = 0.84, 0.15
    ax.add_patch(Rectangle((0.02, y0 - 0.06), 0.96, 0.12, fc=PAPER, ec="none"))
    for name, x in cols:
        ax.text(x, y0, name, fontsize=fs(12.5), weight="bold", color=INK, va="center")
    for i, (m, on, fo, k, p, bg) in enumerate(rows):
        y = y0 - (i + 1) * dy
        if bg:
            ax.add_patch(Rectangle((0.02, y - 0.06), 0.96, 0.12, fc=bg, ec="none"))
        for (txt, (_, x)) in zip((m, on, fo, k, p), cols):
            ax.text(x, y, txt, fontsize=fs(12.5), color=INK, va="center")
    ax.text(0.04, y0 - 5 * dy + 0.02, "Each regime has its own A, B, b and Q. Fit by Laplace-EM (ssm), 150 iterations.",
            fontsize=fs(11), color=SOFT, va="center")

    # ---------------- C: metrics ----------------
    ax = fig.add_subplot(gs[1, 1]); ax.set_xlim(-0.05, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(-0.05, 1.0, "C", fontsize=fs(18), weight="bold", va="top")
    t0, t1, ton = 0.22, 0.98, 0.22 + (0.98 - 0.22) / 3   # window −200..+400 ms, onset at 1/3

    def bar(y, h, x0, x1, color, alpha, label=None):
        ax.add_patch(Rectangle((x0, y), x1 - x0, h, fc=color, alpha=alpha, ec="none"))
        if label:
            ax.text((x0 + x1) / 2, y + h / 2, label, ha="center", va="center", fontsize=fs(10.5), color=INK)

    # co-smoothing
    ax.text(-0.04, 0.86, "Co-smoothing", fontsize=fs(12.5), weight="bold", color=INK, va="center")
    ax.text(0.0, 0.72, "35 held-in", fontsize=fs(10.5), color=SOFT, va="center")
    ax.text(0.0, 0.62, "14 held-out", fontsize=fs(10.5), color=SOFT, va="center")
    bar(0.68, 0.08, t0, t1, BLUE, 0.55, "observed: infer latents")
    bar(0.58, 0.08, t0, t1, RED, 0.35, "predicted, scored")
    # forecast
    ax.text(-0.04, 0.42, "Onset forecast", fontsize=fs(12.5), weight="bold", color=INK, va="center")
    ax.text(0.0, 0.25, "all 49", fontsize=fs(10.5), color=SOFT, va="center")
    bar(0.21, 0.08, t0, ton, BLUE, 0.55, "observed")
    bar(0.21, 0.08, ton, t1, RED, 0.35, "rolled forward on A, B, u; scored")
    ax.plot([ton, ton], [0.13, 0.33], color=INK, lw=1.2, ls=":")
    ax.text(ton, 0.08, "onset", ha="center", fontsize=fs(10.5), color=INK)
    ax.text(t0, 0.08, "−200", ha="center", fontsize=fs(10.5), color=SOFT)
    ax.text(t1, 0.08, "+400 ms", ha="center", fontsize=fs(10.5), color=SOFT)
    ax.text(0.98, 0.86, "test trials only; Poisson bits/spike", ha="right", fontsize=fs(10.5), color=SOFT, va="center")

    save(fig, "fig2_models")
