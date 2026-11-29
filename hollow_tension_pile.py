import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pile Geomechanical Model - Hollow Tension / Uplift Pile", layout="wide")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

st.markdown(
    """
    <style>
    h1, h2, h3, .stSubheader, .prof-header {
        font-family: 'Times New Roman', Times, serif !important;
    }
    .prof-header {
        color: #2e86c1;
        font-size: 32px;
        font-weight: bold;
        text-align: center;
        margin-bottom: 6px;
        letter-spacing: 0.5px;
    }
    </style>
    <div class="prof-header">Prof. Uri Komornik</div>
    """,
    unsafe_allow_html=True,
)

st.title("Pile Geomechanical Model (Hollow Pile - Tension / Uplift) - Soil Plug & Load Test")
st.markdown("---")

SOIL_COLORS = {
    "Fill": "#d5d8dc",
    "Silt": "#d4efdf",
    "Marl": "#fcf3cf",
    "Loose Sand": "#f9e79f",
    "Dense Sand": "#f5b041",
    "Clay": "#d98880",
    "Kurkar": "#d7bde2",
    "Rock": "#aeb6bf",
}


def calc_shear_stress(w, t_peak, t_res, w_p, w_r):
    if w <= 1e-9 or t_peak <= 0:
        return 0.0, "No Displacement"
    if w <= w_p:
        return (t_peak / w_p) * w, "Elastic"
    if w <= w_r:
        slope = (t_peak - t_res) / max((w_r - w_p), 1e-6)
        return t_peak - slope * (w - w_p), "Softening"
    return t_res, "Residual"


def get_hollow_geometry(D_out, t_wall):
    D_in = max(D_out - 2.0 * t_wall, 0.0)
    A_gross = np.pi * (D_out ** 2) / 4.0
    A_inner = np.pi * (D_in ** 2) / 4.0
    A_wall = max(A_gross - A_inner, 1e-6)
    U_out = np.pi * D_out
    U_in = np.pi * D_in
    return D_in, A_gross, A_inner, A_wall, U_out, U_in


def run_hollow_tension_partial(
    layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt, target_T0
):
    """
    Solves partial uplift load (T_base = 0, w_base = 0) from head downwards
    using annular wall cross-section A_wall, outer shaft friction, wall self-weight,
    and optional internal soil plug weight contribution limited by inner plug friction.
    """
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    has_plug = (end_mode == "Open-Ended (Soil Plug)") and (H_plug > 0.0) and include_plug_weight
    z_plug_top = max(L_total - H_plug, 0.0) if has_plug else L_total
    n_s = len(layers_df)

    if target_T0 <= 1e-6:
        return (
            depths,
            np.zeros(n_s + 1),
            np.zeros(n_s + 1),
            np.zeros(n_s + 1),
            np.zeros(n_s + 1),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            ["No Displacement"] * n_s,
            "No Base Movement",
        )

    low_w, high_w = 0.0, 0.25
    for _ in range(65):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        T_curr = target_T0
        for idx in range(n_s):
            z_top, z_bot = depths[idx], depths[idx + 1]
            dz_s = max(z_bot - z_top, 0.01)
            plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if has_plug else 0.0

            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_tension_opt
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            dW_wall = gamma_pile * A_wall * dz_s
            dW_plug_raw = gamma_plug * A_inner * plug_len_seg if has_plug else 0.0
            f_in_cap = U_in * plug_len_seg * t_p if has_plug else 0.0
            dW_plug_eff = min(dW_plug_raw, f_in_cap)

            w_bot_est = max(w_curr - (T_curr * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff_out = U_out * dz_s * tm

            T_next = max(T_curr - ff_out - dW_wall - dW_plug_eff, 0.0)
            T_avg = 0.5 * (T_curr + T_next)
            w_curr = max(w_curr - (T_avg * dz_s) / (E * A_wall), 0.0)
            T_curr = T_next

        if T_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    w_total_node = np.zeros(n_s + 1)
    T_node = np.zeros(n_s + 1)
    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    t_mob_seg = np.zeros(n_s)
    F_out_seg = np.zeros(n_s)
    W_wall_seg = np.zeros(n_s)
    W_plug_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    T_node[0] = target_T0

    for idx in range(n_s):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if has_plug else 0.0

        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_tension_opt
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        dW_wall = gamma_pile * A_wall * dz_s
        dW_plug_raw = gamma_plug * A_inner * plug_len_seg if has_plug else 0.0
        f_in_cap = U_in * plug_len_seg * t_p if has_plug else 0.0
        dW_plug_eff = min(dW_plug_raw, f_in_cap)

        if T_node[idx] <= 1e-6:
            tm, st_txt = 0.0, "No Displacement"
            f_out = 0.0
            T_node[idx + 1] = 0.0
            dw_el = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (T_node[idx] * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            f_out_max = U_out * dz_s * tm
            rem_after_w = max(T_node[idx] - dW_wall - dW_plug_eff, 0.0)
            f_out = min(rem_after_w, f_out_max)
            if f_out < f_out_max and rem_after_w > 0:
                tm = f_out / (U_out * dz_s)
            elif rem_after_w == 0:
                tm = 0.0
                st_txt = "Self-Weight Only"
            T_node[idx + 1] = max(T_node[idx] - f_out - dW_wall - dW_plug_eff, 0.0)
            T_avg = 0.5 * (T_node[idx] + T_node[idx + 1])
            dw_el = (T_avg * dz_s) / (E * A_wall)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx] = t_p
        t_res_seg[idx] = t_r
        t_mob_seg[idx] = tm
        F_out_seg[idx] = f_out
        W_wall_seg[idx] = dW_wall
        W_plug_seg[idx] = dW_plug_eff
        dw_elastic_seg[idx] = dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg)

    plug_msg = (
        f"Plug Weight Included (W_plug_eff = {np.sum(W_plug_seg):.1f} kN)"
        if has_plug
        else "Plug Weight Excluded (Empty / Drained Hollow)"
    )

    return (
        depths,
        w_total_node,
        w_elastic_node,
        w_fric_node,
        T_node,
        t_peak_seg,
        t_res_seg,
        t_mob_seg,
        F_out_seg,
        cum_fric_seg,
        dw_elastic_seg,
        W_wall_seg,
        W_plug_seg,
        state_seg,
        plug_msg,
    )


def find_max_hollow_uplift_zero_base(
    layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt
):
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    has_plug = (end_mode == "Open-Ended (Soil Plug)") and (H_plug > 0.0) and include_plug_weight
    z_plug_top = max(L_total - H_plug, 0.0) if has_plug else L_total

    max_possible_T = 0.0
    for idx in range(len(layers_df)):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if has_plug else 0.0
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
        dW_wall = gamma_pile * A_wall * dz_s
        dW_plug_eff = min(gamma_plug * A_inner * plug_len_seg, U_in * plug_len_seg * t_p) if has_plug else 0.0
        max_possible_T += U_out * dz_s * t_p + dW_wall + dW_plug_eff

    if max_possible_T <= 0:
        return 0.0

    low_T, high_T = 0.0, max_possible_T * 1.2
    for _ in range(60):
        mid_T = 0.5 * (low_T + high_T)
        res = run_hollow_tension_partial(
            layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt, mid_T
        )
        if float(res[4][-1]) <= 1e-3:
            low_T = mid_T
        else:
            high_T = mid_T

    return low_T


def run_hollow_tension_from_base(
    layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt, w_base_up_m
):
    """
    Solves full hollow pile uplift from bottom up for a prescribed upward toe displacement w_base_up_m > 0.
    Boundary condition at z = L: T_base = 0 (no base suction/bearing in tension).
    Checks physical plug retention: R_plug = min(W_plug, F_inner_plug_friction).
    """
def run_hollow_tension_partial(
    layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt, target_T0
):
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    has_plug = (end_mode == "Open-Ended (Soil Plug)") and (H_plug > 0.0) and include_plug_weight
    z_plug_top = max(L_total - H_plug, 0.0) if has_plug else L_total
    n_s = len(layers_df)

    if target_T0 <= 1e-6:
        return (
            depths,
            np.zeros(n_s + 1),
            np.zeros(n_s + 1),
            np.zeros(n_s + 1),
            np.zeros(n_s + 1),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            np.zeros(n_s),
            ["No Displacement"] * n_s,
            "No Base Movement",
        )

    low_w, high_w = 0.0, 0.25
    for _ in range(65):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        T_curr = target_T0
        for idx in range(n_s):
            z_top, z_bot = depths[idx], depths[idx + 1]
            dz_s = max(z_bot - z_top, 0.01)
            plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if has_plug else 0.0

            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_tension_opt
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            dW_wall = gamma_pile * A_wall * dz_s
            dW_plug_raw = gamma_plug * A_inner * plug_len_seg if has_plug else 0.0
            f_in_cap = U_in * plug_len_seg * t_p if has_plug else 0.0
            dW_plug_eff = min(dW_plug_raw, f_in_cap)

            w_bot_est = max(w_curr - (T_curr * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff_out = U_out * dz_s * tm

            T_next = max(T_curr - ff_out - dW_wall - dW_plug_eff, 0.0)
            T_avg = 0.5 * (T_curr + T_next)
            w_curr = max(w_curr - (T_avg * dz_s) / (E * A_wall), 0.0)
            T_curr = T_next

        if T_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    w_total_node = np.zeros(n_s + 1)
    T_node = np.zeros(n_s + 1)
    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    t_mob_seg = np.zeros(n_s)
    F_out_seg = np.zeros(n_s)
    W_wall_seg = np.zeros(n_s)
    W_plug_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    T_node[0] = target_T0

    for idx in range(n_s):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if has_plug else 0.0

        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_tension_opt
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        dW_wall = gamma_pile * A_wall * dz_s
        dW_plug_raw = gamma_plug * A_inner * plug_len_seg if has_plug else 0.0
        f_in_cap = U_in * plug_len_seg * t_p if has_plug else 0.0
        dW_plug_eff = min(dW_plug_raw, f_in_cap)

        if T_node[idx] <= 1e-6:
            tm, st_txt = 0.0, "No Displacement"
            f_out = 0.0
            T_node[idx + 1] = 0.0
            dw_el = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (T_node[idx] * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            f_out_max = U_out * dz_s * tm
            rem_after_w = max(T_node[idx] - dW_wall - dW_plug_eff, 0.0)
            f_out = min(rem_after_w, f_out_max)
            if f_out < f_out_max and rem_after_w > 0:
                tm = f_out / (U_out * dz_s)
            elif rem_after_w == 0:
                tm = 0.0
                st_txt = "Self-Weight Only"
            T_node[idx + 1] = max(T_node[idx] - f_out - dW_wall - dW_plug_eff, 0.0)
            T_avg = 0.5 * (T_node[idx] + T_node[idx + 1])
            dw_el = (T_avg * dz_s) / (E * A_wall)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx] = t_p
        t_res_seg[idx] = t_r
        t_mob_seg[idx] = tm
        F_out_seg[idx] = f_out
        W_wall_seg[idx] = dW_wall
        W_plug_seg[idx] = dW_plug_eff
        dw_elastic_seg[idx] = dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg)

    plug_msg = (
        f"Plug Weight Included (W_plug_eff = {np.sum(W_plug_seg):.1f} kN)"
        if has_plug
        else "Plug Weight Excluded (Empty / Drained Hollow)"
    )

    return (
        depths,
        w_total_node,
        w_elastic_node,
        w_fric_node,
        T_node,
        t_peak_seg,
        t_res_seg,
        t_mob_seg,
        F_out_seg,
        cum_fric_seg,
        dw_elastic_seg,
        W_wall_seg,
        W_plug_seg,
        state_seg,
        plug_msg,
    )


def find_max_hollow_uplift_zero_base(
    layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt
):
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    has_plug = (end_mode == "Open-Ended (Soil Plug)") and (H_plug > 0.0) and include_plug_weight
    z_plug_top = max(L_total - H_plug, 0.0) if has_plug else L_total

    max_possible_T = 0.0
    for idx in range(len(layers_df)):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if has_plug else 0.0
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
        dW_wall = gamma_pile * A_wall * dz_s
        dW_plug_eff = min(gamma_plug * A_inner * plug_len_seg, U_in * plug_len_seg * t_p) if has_plug else 0.0
        max_possible_T += U_out * dz_s * t_p + dW_wall + dW_plug_eff

    if max_possible_T <= 0:
        return 0.0

    low_T, high_T = 0.0, max_possible_T * 1.2
    for _ in range(60):
        mid_T = 0.5 * (low_T + high_T)
        res = run_hollow_tension_partial(
            layers_df, E, D_out, t_wall, gamma_pile, end_mode, H_plug, include_plug_weight, gamma_plug, f_tension_opt, mid_T
        )
        if float(res[4][-1]) <= 1e-3:
            low_T = mid_T
        else:
            high_T = mid_T

    return low_T


def plot_hollow_tension_cross_section(
    layers_df, depths, D_out, t_wall, end_mode, H_plug, include_plug_weight, T_node, t_mob_seg, state_seg, w_wall_tot, w_plug_tot
):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    max_depth = depths[-1]
    D_in = max(D_out - 2.0 * t_wall, 0.0)
    fallback_colors = ("#fdebd0", "#fad7a0", "#f5cba7", "#edbb99", "#e59866", "#d5dbdb")

    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        dz = z_bot - z_top
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]

        color = SOIL_COLORS.get(s_type, fallback_colors[i % len(fallback_colors)])
        for key, val in SOIL_COLORS.items():
            if key.lower() in s_type.lower():
                color = val
                break

        rect_soil = patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.9)
        ax.add_patch(rect_soil)

        z_mid = 0.5 * (z_top + z_bot)
        ax.text(-2.85, z_mid, f"{s_type}\nσ'h = {sig_h:.0f} kPa", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#2c3e50")
        ax.text(2.85, z_mid, f"τ = {t_mob_seg.item(i):.1f} kPa\n[{state_seg[i]}]", va="center", ha="right", fontsize=8, color="#1a5276")

    outer_half_w = 0.52
    wall_vis_w = max(0.08, outer_half_w * (2.0 * t_wall / max(D_out, 0.1)))
    inner_half_w = max(outer_half_w - wall_vis_w, 0.12)

    rect_void = patches.Rectangle((-inner_half_w, 0.0), inner_half_w * 2, max_depth, facecolor="white", edgecolor="none", zorder=4)
    ax.add_patch(rect_void)

    if end_mode == "Open-Ended (Soil Plug)" and H_plug > 0:
        z_plug_top = max(max_depth - H_plug, 0.0)
        plug_col = "#a6acaf" if include_plug_weight else "#e5e8e8"
        plug_lbl = f"Soil Plug (Active)\nH={H_plug:.1f}m | +{w_plug_tot:.1f} kN" if include_plug_weight else f"Soil Plug (Excluded)\nH={H_plug:.1f}m | 0 kN"
        rect_plug = patches.Rectangle(
            (-inner_half_w, z_plug_top), inner_half_w * 2, max_depth - z_plug_top, facecolor=plug_col, alpha=0.78, zorder=5
        )
        ax.add_patch(rect_plug)
        ax.text(0, z_plug_top + 0.5 * (max_depth - z_plug_top), plug_lbl, ha="center", va="center", fontsize=7.2, fontweight="bold", color="#1b2631", zorder=7)

    rect_left = patches.Rectangle((-outer_half_w, 0.0), wall_vis_w, max_depth, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6)
