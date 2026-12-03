import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_MP4 = os.path.join(BASE_DIR, "3b1b_quant_explainer.mp4")

# 3Blue1Brown dark palette
BG = "#0d1117"
CYAN = "#58c4dd"
GOLD = "#f4d03f"
CORAL = "#ff6b6b"
GREEN = "#2ecc71"
WHITE = "#e6edf3"
GRID = "#1f2937"

def main():
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    fps = 30
    total_frames = 24 * fps  # 24 seconds

    np.random.seed(42)
    # Generate synthetic manifold points
    n_pts = 35
    u = np.random.uniform(-2.2, 2.2, n_pts)
    v = np.random.uniform(-2.2, 2.2, n_pts)
    w = 0.25 * u - 0.15 * v + np.random.normal(0, 0.12, n_pts)

    # Outlier stock
    out_u, out_v, out_w = 1.4, -1.2, 1.8

    # TimesFM synthetic series
    t_ctx = np.arange(64)
    y_ctx = 100 + np.cumsum(np.random.normal(0.15, 1.1, 64))
    t_hor = np.arange(63, 64 + 21)
    y_med = y_ctx[-1] + np.linspace(0, 8.5, 22)
    y_q90 = y_med + np.linspace(0.5, 6.0, 22)
    y_q10 = y_med - np.linspace(0.5, 4.5, 22)

    def update(frame):
        fig.clear()
        fig.patch.set_facecolor(BG)

        if frame < 12 * fps:
            # SCENE 1: 10D Geometric Manifold
            prog = frame / (12 * fps)
            ax = fig.add_subplot(111, projection="3d", facecolor=BG)
            ax.set_facecolor(BG)
            for axis in [ax.xaxis, ax.yaxis, ax.zaxis]:
                axis.pane.fill = False
                axis.pane.set_edgecolor(GRID)
            ax.grid(True, color=GRID, alpha=0.4)

            # Manifold plane
            gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 12), np.linspace(-2.5, 2.5, 12))
            gz = 0.25 * gx - 0.15 * gy
            ax.plot_surface(gx, gy, gz, color=CYAN, alpha=0.18, edgecolor=CYAN, linewidth=0.3)

            # In-manifold stocks
            ax.scatter(u, v, w, color=CYAN, s=45, alpha=0.85, label="In-Manifold Stocks")

            # Outlier stock moving back toward manifold after prog > 0.5
            pull = max(0.0, (prog - 0.5) * 2.0)
            cur_w = out_w * (1 - pull) + (0.25 * out_u - 0.15 * out_v) * pull
            proj_w = 0.25 * out_u - 0.15 * out_v

            ax.scatter([out_u], [out_v], [cur_w], color=CORAL if pull < 0.5 else GREEN, s=120, zorder=10)
            ax.plot([out_u, out_u], [out_v, out_v], [proj_w, cur_w], color=GOLD, linewidth=2.5, linestyle="--")

            ax.set_xlim(-2.6, 2.6)
            ax.set_ylim(-2.6, 2.6)
            ax.set_zlim(-2.0, 2.2)
            ax.view_init(elev=22, azim=30 + prog * 70)
            ax.set_xticklabels([])
            ax.set_yticklabels([])
            ax.set_zticklabels([])

            fig.text(0.05, 0.92, "1. 10D Geometric Manifold (Simons-Inspired)", color=CYAN, fontsize=20, fontweight="bold")
            fig.text(0.05, 0.87, r"Residual $r_t = z_t - (z_t V_{10}^T) V_{10}$  |  Out-of-bounds $\rightarrow$ Mean-Revert", color=WHITE, fontsize=13)
            fig.text(0.05, 0.06, "5-Year Backtest (2021-2026): +149.82% Return  |  20.11% CAGR  |  -19.05% Max DD", color=GOLD, fontsize=13, fontweight="bold")
        else:
            # SCENE 2: TimesFM 3.0 Optimized
            prog = (frame - 12 * fps) / (12 * fps)
            ax = fig.add_subplot(111, facecolor=BG)
            ax.set_facecolor(BG)
            for sp in ax.spines.values():
                sp.set_color(GRID)
            ax.tick_params(colors=WHITE)
            ax.grid(True, color=GRID, alpha=0.35)

            # Reveal context then forecast cone
            ctx_end = int(min(64, 20 + prog * 120))
            ax.plot(t_ctx[:ctx_end], y_ctx[:ctx_end], color=CYAN, linewidth=2.5, label="64-Day Context (ZNorm)")

            if prog > 0.35:
                f_len = int(min(22, (prog - 0.35) / 0.5 * 22))
                if f_len > 1:
                    ax.plot(t_hor[:f_len], y_med[:f_len], color=GOLD, linewidth=2.8, label="21-Day Zero-Shot Forecast")
                    ax.fill_between(t_hor[:f_len], y_q10[:f_len], y_q90[:f_len], color=GOLD, alpha=0.20, label="q10 - q90 Uncertainty Cone")

            ax.set_xlim(0, 88)
            ax.set_ylim(92, 125)
            ax.set_xlabel("Trading Days", color=WHITE, fontsize=12)
            ax.set_ylabel("Normalized Price", color=WHITE, fontsize=12)
            ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=WHITE, fontsize=11)

            fig.text(0.05, 0.92, "2. TimesFM 3.0 Optimized (C=64, H=21, Top-15, RiskAdj)", color=GOLD, fontsize=20, fontweight="bold")
            fig.text(0.05, 0.87, r"Score $= \frac{\mathrm{Predicted\ Return}}{(q_{90} - q_{10}) / \mathrm{Price}}$  |  Penalizes high uncertainty", color=WHITE, fontsize=13)
            fig.text(0.05, 0.03, "5-Year Backtest (2021-2026): +183.96% Return  |  23.23% CAGR  |  1.07 Sharpe", color=GREEN, fontsize=13, fontweight="bold")

    anim = FuncAnimation(fig, update, frames=total_frames, interval=1000 / fps)
    writer = FFMpegWriter(fps=fps, bitrate=2500)
    anim.save(OUT_MP4, writer=writer)
    print(f"Saved 3b1b-style explainer video to {OUT_MP4}")

if __name__ == "__main__":
    main()
