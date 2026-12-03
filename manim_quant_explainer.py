from manim import *
import numpy as np

class QuantManifoldAndTimesFM(ThreeDScene):
    def construct(self):
        self.camera.background_color = "#0d1117"

        # --- SCENE 1: 10D Geometric Manifold + Math + Code (~19s) ---
        title1 = Text("1. 10D Geometric Manifold (Simons-Inspired)", font_size=32, color=BLUE_C).to_edge(UP, buff=0.25)
        self.add_fixed_in_frame_mobjects(title1)
        self.play(Write(title1), run_time=1.0)

        self.set_camera_orientation(phi=68 * DEGREES, theta=35 * DEGREES)

        # 3D Manifold on the left
        plane = Surface(
            lambda u, v: np.array([u - 2.2, v, 0.25 * u - 0.15 * v]),
            u_range=[-1.8, 1.8],
            v_range=[-1.8, 1.8],
            resolution=(8, 8),
            fill_opacity=0.22,
            stroke_color=BLUE_C,
            stroke_width=1.0,
        )
        self.play(Create(plane), run_time=1.2)

        np.random.seed(42)
        dots = VGroup()
        for _ in range(16):
            x, y = np.random.uniform(-1.5, 1.5, 2)
            z = 0.25 * x - 0.15 * y + np.random.normal(0, 0.06)
            dots.add(Dot3D(point=[x - 2.2, y, z], color=BLUE_B, radius=0.05))
        self.play(FadeIn(dots), run_time=0.8)

        ox, oy, oz = 0.8, -0.8, 1.5
        proj_z = 0.25 * ox - 0.15 * oy
        outlier = Dot3D(point=[ox - 2.2, oy, oz], color=RED_C, radius=0.10)
        res_line = DashedLine([ox - 2.2, oy, proj_z], [ox - 2.2, oy, oz], color=YELLOW, stroke_width=4)
        self.play(FadeIn(outlier), Create(res_line), run_time=0.8)

        # Math & Code panel on the right (fixed in frame)
        math1 = Text(
            "Math:\n"
            "  Z = (R - mu) / sigma\n"
            "  Z = U * S * V^T  (keep V_10)\n"
            "  proj = (z_t @ V_10^T) @ V_10\n"
            "  r_t = z_t - proj   (out-of-bounds)",
            font="Monospace", font_size=17, color=YELLOW, line_spacing=1.2,
        ).to_corner(UR, buff=0.4).shift(DOWN * 0.7)

        code1 = Text(
            "Code:\n"
            "  U, S, Vt = np.linalg.svd(Z)\n"
            "  V_k = Vt[:10, :]\n"
            "  res = z_today - (z_today @ V_k.T) @ V_k\n"
            "  tilt = np.clip(-res / (std * 1.5), -1, 1)",
            font="Monospace", font_size=16, color=GREEN_B, line_spacing=1.2,
        ).next_to(math1, DOWN, aligned_edge=LEFT, buff=0.35)

        stat1 = Text("5-Yr: +149.82%  |  20.11% CAGR  |  -19.05% Max DD", font_size=22, color=YELLOW).to_edge(DOWN, buff=0.25)
        self.add_fixed_in_frame_mobjects(math1, code1, stat1)
        self.play(FadeIn(math1), run_time=1.5)
        self.play(FadeIn(code1), run_time=1.5)

        self.play(
            outlier.animate.move_to([ox - 2.2, oy, proj_z]).set_color(GREEN_C),
            FadeOut(res_line),
            run_time=2.0,
        )
        self.play(FadeIn(stat1), run_time=1.0)
        self.wait(7.5)

        self.play(
            FadeOut(plane), FadeOut(dots), FadeOut(outlier),
            FadeOut(title1), FadeOut(math1), FadeOut(code1), FadeOut(stat1),
            run_time=0.8,
        )

        # --- SCENE 2: TimesFM 3.0 Optimized + Math + Code (~19s) ---
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)
        title2 = Text("2. TimesFM 3.0 Optimized (C=64, H=21, Top-15, RiskAdj)", font_size=30, color=YELLOW).to_edge(UP, buff=0.25)
        self.add_fixed_in_frame_mobjects(title2)
        self.play(Write(title2), run_time=1.0)

        axes = Axes(
            x_range=[0, 86, 20],
            y_range=[90, 125, 10],
            x_length=5.8,
            y_length=3.8,
            axis_config={"color": GREY_B},
        ).to_edge(LEFT, buff=0.4).shift(DOWN * 0.2)
        self.play(Create(axes), run_time=1.0)

        t_ctx = np.arange(64)
        y_ctx = 100 + np.cumsum(np.random.normal(0.15, 0.9, 64))
        ctx_line = axes.plot_line_graph(t_ctx, y_ctx, line_color=BLUE_C, add_vertex_dots=False, stroke_width=3.5)
        self.play(Create(ctx_line), run_time=1.5)

        t_hor = np.arange(63, 85)
        y_med = y_ctx[-1] + np.linspace(0, 8.5, 22)
        y_q90 = y_med + np.linspace(0.5, 6.0, 22)
        y_q10 = y_med - np.linspace(0.5, 4.5, 22)

        med_line = axes.plot_line_graph(t_hor, y_med, line_color=YELLOW, add_vertex_dots=False, stroke_width=4)
        q90_line = axes.plot_line_graph(t_hor, y_q90, line_color=YELLOW_A, add_vertex_dots=False, stroke_width=1.5)
        q10_line = axes.plot_line_graph(t_hor, y_q10, line_color=YELLOW_A, add_vertex_dots=False, stroke_width=1.5)
        self.play(Create(med_line), Create(q90_line), Create(q10_line), run_time=1.5)

        math2 = Text(
            "Math:\n"
            "  y_hat, q10, q90 = TimesFM3(x[t-64:t])\n"
            "  pred_ret = (y_hat[t+21] / y_t) - 1\n"
            "  spread   = (q90 - q10) / y_t\n"
            "  Score    = pred_ret / spread",
            font="Monospace", font_size=17, color=YELLOW, line_spacing=1.2,
        ).to_corner(UR, buff=0.4).shift(DOWN * 0.7)

        code2 = Text(
            "Code:\n"
            "  out = model.predict_batch(ctx, 21,\n"
            "    use_znorm=True, return_quantiles=True)\n"
            "  ret = (preds / last_prices) - 1.0\n"
            "  top15 = np.argsort(ret / spread)[-15:]",
            font="Monospace", font_size=16, color=GREEN_B, line_spacing=1.2,
        ).next_to(math2, DOWN, aligned_edge=LEFT, buff=0.35)

        stat2 = Text("5-Yr: +183.96%  |  23.23% CAGR  |  1.07 Sharpe", font_size=22, color=GREEN_C).to_edge(DOWN, buff=0.25)
        self.add_fixed_in_frame_mobjects(math2, code2, stat2)
        self.play(FadeIn(math2), run_time=1.5)
        self.play(FadeIn(code2), run_time=1.5)
        self.play(FadeIn(stat2), run_time=1.0)
        self.wait(8.0)
