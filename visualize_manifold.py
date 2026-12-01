import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from research_loop import load_halal_prices

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_HTML = os.path.join(BASE_DIR, "geometric_manifold_viz.html")

def main():
    meta, prices = load_halal_prices()
    rets = prices.pct_change().dropna()
    # Standardize returns
    Z = ((rets - rets.mean()) / rets.std().replace(0, 1e-6)).values
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    var_exp = (S ** 2) / np.sum(S ** 2)
    cum_var = np.cumsum(var_exp)
    print("Explained Variance by Dimension (PC1..PC10):")
    for k in range(10):
        print(f"  Dim {k+1}: {var_exp[k]*100:.2f}% (Cumulative: {cum_var[k]*100:.2f}%)")

    # Project each stock's rolling 60-day state onto top 3 manifold axes (monthly snapshots)
    lookback = 60
    rebal_dates = rets.resample("ME").last().index
    frames_data = []
    date_labels = []

    for dt in rebal_dates:
        idx = rets.index.searchsorted(dt)
        if idx < lookback or idx >= len(rets):
            continue
        win = rets.iloc[idx - lookback:idx]
        Zw = ((win - win.mean()) / win.std().replace(0, 1e-6)).values
        _, _, Vtw = np.linalg.svd(Zw, full_matrices=False)
        # Stock coordinates in 3D manifold space (loadings on PC1, PC2, PC3)
        coords = Vtw[:3, :].T * 10.0  # (46, 3)
        dist = np.linalg.norm(coords, axis=1)
        frames_data.append((coords, dist))
        date_labels.append(str(prices.index[idx].date()))

    # Build animated 3D scatter + translucent Convex Hull / Manifold Shape
    c0, d0 = frames_data[0]
    fig = go.Figure(
        data=[
            go.Mesh3d(
                x=c0[:, 0], y=c0[:, 1], z=c0[:, 2],
                alphahull=0,
                opacity=0.18,
                color="cyan",
                name="Manifold Shape (Convex Hull)",
            ),
            go.Scatter3d(
                x=c0[:, 0], y=c0[:, 1], z=c0[:, 2],
                mode="markers+text",
                text=prices.columns,
                textposition="top center",
                textfont=dict(size=9),
                marker=dict(
                    size=6,
                    color=d0,
                    colorscale="Turbo",
                    showscale=True,
                    colorbar=dict(title="Manifold<br>Radius"),
                ),
                name="Stocks",
            ),
        ],
        layout=go.Layout(
            title="Halal-Buffet Stocks Moving in 3D Geometric Manifold (PC1, PC2, PC3)",
            scene=dict(
                xaxis_title="PC1 (Market Mode)",
                yaxis_title="PC2 (Sector / Value-Growth)",
                zaxis_title="PC3 (Macro / Commodity)",
                xaxis=dict(range=[-5, 5]),
                yaxis=dict(range=[-5, 5]),
                zaxis=dict(range=[-5, 5]),
            ),
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    buttons=[
                        dict(label="Play", method="animate", args=[None, {"frame": {"duration": 350, "redraw": True}, "fromcurrent": True}]),
                        dict(label="Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                    ],
                )
            ],
            sliders=[
                dict(
                    steps=[
                        dict(method="animate", args=[[lbl], {"mode": "immediate", "frame": {"duration": 0, "redraw": True}}], label=lbl)
                        for lbl in date_labels
                    ],
                    currentvalue={"prefix": "Date: "},
                )
            ],
        ),
        frames=[
            go.Frame(
                data=[
                    go.Mesh3d(
                        x=c[:, 0], y=c[:, 1], z=c[:, 2],
                        alphahull=0,
                        opacity=0.18,
                        color="cyan",
                    ),
                    go.Scatter3d(
                        x=c[:, 0], y=c[:, 1], z=c[:, 2],
                        mode="markers+text",
                        text=prices.columns,
                        marker=dict(size=6, color=d, colorscale="Turbo"),
                    ),
                ],
                name=lbl,
            )
            for (c, d), lbl in zip(frames_data, date_labels)
        ],
    )
    fig.write_html(OUT_HTML)
    print(f"\nSaved 3D interactive manifold visualization to {OUT_HTML}")

if __name__ == "__main__":
    main()
