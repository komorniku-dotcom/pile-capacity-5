import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Pile Geomechanical Model - Hollow Tension", layout="wide")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, label, button, input, select, textarea, .stSubheader, .prof-header, .sub-title {
        font-family: 'Times New Roman', Times, serif !important;
    }
    .prof-header {
        color: #2e86c1;
        font-size: 26px;
        font-weight: bold;
        text-align: center;
        line-height: 1.15;
        margin-bottom: 2px;
    }
    .sub-title {
        color: #1f497d;
        font-size: 20px;
        font-weight: bold;
        text-align: center;
        line-height: 1.2;
        margin-bottom: 8px;
    }
    </style>
    <div class="prof-header">Prof. Uri Komornik</div>
    <div class="sub-title">Pile Geomechanical Model — Hollow Tension / Uplift Pile &amp; Soil Plug</div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")
st.subheader("Select Analysis Workflow Mode")
work_mode = st.radio(
    "Workflow Mode:",
    (
        "Mode 1: Forward Prediction (Lab & Pressuremeter Data)",
        "Mode 2: Field Uplift Test Comparison & Verification",
        "Mode 3: Back-Analysis & Site Calibration (Test Pile -> Design Pile)",
    ),
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown("---")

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

def slice_layers_to_pile_length(raw_layers_df, L_pile, max_dz=1.0):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= L_pile - 1e-6:
            break
        z_end = min(z_bot, L_pile)
        dz_layer = z_end - z_prev
        if dz_layer > 1e-6:
            n_sub = max(1, int(np.ceil(dz_layer / max_dz)))
            sub_dz = dz_layer / n_sub
            for k in range(n_sub):
                sub_row = row.copy()
                z_sub_bot = round(z_prev + (k + 1) * sub_dz, 3)
                sub_row["Layer Thickness (m)"] = round(sub_dz, 3)
                sub_row["Bottom Depth (m)"] = z_sub_bot
                rows.append(sub_row)
            z_prev = z_end
        if z_bot >= L_pile - 1e-6:
            break

    if len(rows) > 0 and z_prev < L_pile - 1e-6:
        ext_dz = L_pile - z_prev
        n_sub = max(1, int(np.ceil(ext_dz / max_dz)))
        sub_dz = ext_dz / n_sub
        base_row = rows[-1].copy()
        for k in range(n_sub):
            sub_row = base_row.copy()
            sub_row["Layer Thickness (m)"] = round(sub_dz, 3)
            sub_row["Bottom Depth (m)"] = round(z_prev + (k + 1) * sub_dz, 3)
            rows.append(sub_row)

    return pd.DataFrame(rows).reset_index(drop=True)
def run_hollow_tension_partial(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, target_T0):
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_plug_top = max(L_total - H_plug, 0.0) if plug_mode == "Open-Ended (Soil Plug)" else L_total
    n_s = len(layers_df)

    if target_T0 <= 1e-6:
        return (
            depths, np.zeros(n_s + 1), np.zeros(n_s + 1), np.zeros(n_s + 1), np.zeros(n_s + 1),
            np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s),
            np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), ["No Displacement"] * n_s, 0.0, "No Base Uplift",
        )

    low_w, high_w = 0.0, 0.25
    for _ in range(60):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        T_curr = target_T0
        for idx in range(n_s):
            z_top, z_bot = depths[idx], depths[idx + 1]
            dz_s = max(z_bot - z_top, 0.01)
            plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))

            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_t
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_t
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            dW_wall = gamma_pile * A_wall * dz_s
            w_bot_est = max(w_curr - (T_curr * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)

            T_next = max(T_curr - (U_out * dz_s * tm + U_in * plug_len_seg * tm) - dW_wall, 0.0)
            T_avg = 0.5 * (T_curr + T_next)
            w_curr = max(w_curr - (T_avg * dz_s) / (E * A_wall), 0.0)
            T_curr = T_next

        if T_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    w_total_node, T_node = np.zeros(n_s + 1), np.zeros(n_s + 1)
    t_peak_seg, t_res_seg, t_mob_seg = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s)
    F_out_seg, F_in_seg, W_wall_seg, dw_elastic_seg = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    T_node[0] = target_T0
    for idx in range(n_s):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))

        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_t
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_t
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0
        dW_wall = gamma_pile * A_wall * dz_s

        if T_node[idx] <= 1e-6:
            tm, st_txt, f_out, f_in, dw_el = 0.0, "No Displacement", 0.0, 0.0, 0.0
            T_node[idx + 1] = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (T_node[idx] * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)

            f_out_max = U_out * dz_s * tm
            f_in_max = U_in * plug_len_seg * tm
            f_tot_max = f_out_max + f_in_max
            rem_after_w = max(T_node[idx] - dW_wall, 0.0)

            if rem_after_w < f_tot_max and f_tot_max > 0:
                ratio = rem_after_w / f_tot_max
                f_out, f_in, tm = f_out_max * ratio, f_in_max * ratio, tm * ratio
            elif rem_after_w == 0:
                f_out, f_in, tm, st_txt = 0.0, 0.0, 0.0, "Self-Weight Only"
            else:
                f_out, f_in = f_out_max, f_in_max

            T_node[idx + 1] = max(T_node[idx] - (f_out + f_in) - dW_wall, 0.0)
            T_avg = 0.5 * (T_node[idx] + T_node[idx + 1])
            dw_el = (T_avg * dz_s) / (E * A_wall)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx], t_res_seg[idx], t_mob_seg[idx] = t_p, t_r, tm
        F_out_seg[idx], F_in_seg[idx], W_wall_seg[idx], dw_elastic_seg[idx] = f_out, f_in, dW_wall, dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg + F_in_seg)

    return (
        depths, w_total_node, w_elastic_node, w_fric_node, T_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
        cum_fric_seg, dw_elastic_seg, W_wall_seg, state_seg, 0.0, "No Base Uplift",
    )
@st.cache_data(show_spinner=False)
def find_max_hollow_uplift_zero_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t):
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_plug_top = max(L_total - H_plug, 0.0) if plug_mode == "Open-Ended (Soil Plug)" else L_total

    max_possible_T = 0.0
    for idx in range(len(layers_df)):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_t
        max_possible_T += (U_out * dz_s + U_in * plug_len_seg) * t_p + gamma_pile * A_wall * dz_s

    if max_possible_T <= 0:
        return 0.0

    low_T, high_T = 0.0, max_possible_T * 1.2
    for _ in range(55):
        mid_T = 0.5 * (low_T + high_T)
        res = run_hollow_tension_partial(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, mid_T)
        if float(res[4][-1]) <= 1e-3:
            low_T = mid_T
        else:
            high_T = mid_T

    return low_T
def run_hollow_tension_from_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, w_base_up_m):
    D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
    num_layers = len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_plug_top = max(L_total - H_plug, 0.0) if plug_mode == "Open-Ended (Soil Plug)" else L_total

    w_total_node, w_elastic_node, T_node = np.zeros(num_layers + 1), np.zeros(num_layers + 1), np.zeros(num_layers + 1)
    t_peak_seg, t_res_seg, t_mob_seg = np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers)
    F_out_seg, F_in_seg, W_wall_seg, dw_elastic_seg = np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers)
    state_seg = [""] * num_layers

    w_total_node[num_layers] = w_base_up_m
    W_plug_soil = gamma_soil * A_inner * H_plug if plug_mode == "Open-Ended (Soil Plug)" else 0.0

    if plug_mode == "Open-Ended (Soil Plug)" and H_plug > 0:
        F_plug_inner_mob = 0.0
        for i in range(num_layers - 1, -1, -1):
            z_top, z_bot = depths[i], depths[i + 1]
            plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))
            if plug_len_seg > 0:
                sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
                t_p = sig_h * np.tan(np.radians(layers_df.at[i, "Peak Friction δ_peak (°)"])) * f_t
                t_r = sig_h * np.tan(np.radians(layers_df.at[i, "Residual Friction δ_res (°)"])) * f_t
                w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
                w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0
                tm_est, _ = calc_shear_stress(w_base_up_m, t_p, t_r, w_p, w_r)
                F_plug_inner_mob += U_in * plug_len_seg * tm_est

        if F_plug_inner_mob >= W_plug_soil:
            T_base_plug = W_plug_soil
            plug_status = "Plug Lifted with Pile (F_inner >= W_plug)"
        else:
            T_base_plug = F_plug_inner_mob
            plug_status = "Plug Slips & Stays in Ground (F_inner < W_plug)"
    else:
        T_base_plug = 0.0
        plug_status = "No Internal Soil Plug (Hollow / Closed)"

    T_node[num_layers] = T_base_plug
    for i in range(num_layers - 1, -1, -1):
        z_top, z_bot = depths[i], depths[i + 1]
        dz = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))

        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[i, "Peak Friction δ_peak (°)"])) * f_t
        t_r = sig_h * np.tan(np.radians(layers_df.at[i, "Residual Friction δ_res (°)"])) * f_t
        w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0
        dW_wall = gamma_pile * A_wall * dz

        w_top_est = w_total_node[i + 1] + (T_node[i + 1] * dz) / (E * A_wall)
        w_mid = 0.5 * (w_total_node[i + 1] + w_top_est)
        t_mob, state = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        F_out = U_out * dz * t_mob
        F_in = U_in * plug_len_seg * t_mob if plug_status.startswith("Plug Lifted") else 0.0

        T_node[i] = T_node[i + 1] + F_out + F_in + dW_wall
        T_mean = 0.5 * (T_node[i] + T_node[i + 1])
        dw_el = (T_mean * dz) / (E * A_wall)
        dw_elastic_seg[i] = dw_el
        w_elastic_node[i] = w_elastic_node[i + 1] + dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el
        t_peak_seg[i], t_res_seg[i], t_mob_seg[i], F_out_seg[i], F_in_seg[i], W_wall_seg[i], state_seg[i] = t_p, t_r, t_mob, F_out, F_in, dW_wall, state

    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg + F_in_seg)

    return (
        depths, w_total_node, w_elastic_node, w_fric_node, T_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
        cum_fric_seg, dw_elastic_seg, W_wall_seg, state_seg, T_base_plug, plug_status,
    )

def plot_hollow_tension_cross_section(full_soil_df, pile_length_m, D_out, t_wall, plug_mode, H_plug, T_node, t_mob_seg, state_seg, W_wall_tot, T_plug_val):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], pile_length_m)
    D_in = max(D_out - 2.0 * t_wall, 0.0)
    fallback_colors = ("#fdebd0", "#fad7a0", "#f5cba7", "#edbb99", "#e59866", "#d5dbdb")

    for i in range(len(full_soil_df)):
        z_top, z_bot = soil_depths[i], soil_depths[i + 1]
        dz = z_bot - z_top
        s_type = str(full_soil_df.at[i, "Soil Type"]).strip()
        sig_h = full_soil_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        color = SOIL_COLORS.get(s_type, fallback_colors[i % len(fallback_colors)])
        for key, val in SOIL_COLORS.items():
            if key.lower() in s_type.lower():
                color = val
                break
        ax.add_patch(patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.9))
        if dz >= 0.35:
            z_mid = 0.5 * (z_top + z_bot)
            ax.text(-2.85, z_mid, f"{s_type}\nσ'h = {sig_h:.0f} kPa", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#2c3e50", fontname="Times New Roman")
            if z_top < pile_length_m - 1e-4:
                seg_idx = min(i, len(t_mob_seg) - 1)
                ax.text(2.85, z_mid, f"τ = {t_mob_seg.item(seg_idx):.1f} kPa\n[{state_seg[seg_idx]}]", va="center", ha="right", fontsize=8, color="#1a5276", fontname="Times New Roman")
            else:
                ax.text(2.85, z_mid, "[Below Pile Toe]", va="center", ha="right", fontsize=8, color="#7f8c8d", fontname="Times New Roman")

    outer_half_w = 0.52
    wall_vis_w = max(0.08, outer_half_w * (2.0 * t_wall / max(D_out, 0.1)))
    inner_half_w = max(outer_half_w - wall_vis_w, 0.12)
    ax.add_patch(patches.Rectangle((-inner_half_w, 0.0), inner_half_w * 2, pile_length_m, facecolor="white", edgecolor="none", zorder=4))

    if plug_mode == "Open-Ended (Soil Plug)" and H_plug > 0:
        z_plug_top = max(pile_length_m - H_plug, 0.0)
        ax.add_patch(patches.Rectangle((-inner_half_w, z_plug_top), inner_half_w * 2, pile_length_m - z_plug_top, facecolor="#a6acaf", alpha=0.75, zorder=5))
        ax.text(0, z_plug_top + 0.5 * (pile_length_m - z_plug_top), f"Soil Plug\nH={H_plug:.1f}m", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1b2631", fontname="Times New Roman", zorder=7)

    ax.add_patch(patches.Rectangle((-outer_half_w, 0.0), wall_vis_w, pile_length_m, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6))
    ax.add_patch(patches.Rectangle((inner_half_w, 0.0), wall_vis_w, pile_length_m, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6))

    ax.annotate(f"T0 (Uplift) = {float(T_node.item(0)):,.0f} kN ↑", xy=(0, -max_plot_depth * 0.14), xytext=(0, 0.0), ha="center", va="top", fontsize=9.5, fontweight="bold", color="#c0392b", fontname="Times New Roman", arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8))
    ax.annotate(f"W_wall={W_wall_tot:,.1f}kN | T_plug={T_plug_val:,.1f}kN ↓", xy=(0, pile_length_m + max_plot_depth * 0.12), xytext=(0, pile_length_m), ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#117864", fontname="Times New Roman", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), arrowprops=dict(facecolor="#117864", edgecolor="#117864", width=2, headwidth=7), zorder=8)
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.18, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(f"Hollow Tension Pile (D_out={D_out}m, D_in={D_in:.2f}m, L={pile_length_m:.2f}m)", fontsize=10.2, fontweight="bold", fontname="Times New Roman")
    plt.tight_layout()
    return fig
def sync_depths_and_thickness(df, prev_df=None, pile_mat="Rough Steel"):
    df = df.copy().reset_index(drop=True)
    if len(df) == 0:
        return df
    th = pd.to_numeric(df["Layer Thickness (m)"], errors="coerce").fillna(1.0).clip(lower=0.05)
    df["Layer Thickness (m)"] = th.round(3)
    df["Bottom Depth (m)"] = th.cumsum().round(3)

    if prev_df is not None and len(prev_df) > 0:
        for i in range(min(len(df), len(prev_df))):
            new_soil = str(df.at[i, "Soil Type"]).strip()
            old_soil = str(prev_df.at[i, "Soil Type"]).strip()
            if new_soil != old_soil:
                dp, wp, dr, wr = get_interface_params(pile_mat, new_soil)
                df.at[i, "Peak Friction δ_peak (°)"] = dp
                df.at[i, "Peak Disp w_peak (mm)"] = wp
                df.at[i, "Residual Friction δ_res (°)"] = dr
                df.at[i, "Residual Disp w_res (mm)"] = wr
    return df

if "pending_loaded_sidebar" in st.session_state:
    _loaded_sb = st.session_state.pop("pending_loaded_sidebar")
    for _k_sb, _v_sb in _loaded_sb.items():
        if _k_sb in ("ht_pile_mat", "ht_plug_mode", "ht_pm_mode"):
            st.session_state[_k_sb] = str(_v_sb)
        elif _k_sb == "ht_E":
            st.session_state[_k_sb] = int(round(float(_v_sb)))
        else:
            st.session_state[_k_sb] = float(_v_sb)

st.sidebar.header("1. Hollow Pile Geometry & Material")
if "ht_pile_mat" not in st.session_state:
    st.session_state["ht_pile_mat"] = "Rough Steel"
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()), key="ht_pile_mat")
default_E = MATERIAL_PROPS[pile_mat]["E"]
default_gamma = MATERIAL_PROPS[pile_mat]["gamma"]
if "ht_E" not in st.session_state:
    st.session_state["ht_E"] = default_E
E = st.sidebar.number_input("Elastic Modulus E (kPa)", step=1000000, key="ht_E")
if "ht_gamma_pile" not in st.session_state:
    st.session_state["ht_gamma_pile"] = float(default_gamma)
gamma_pile = st.sidebar.number_input("Pile Wall Unit Weight γ_pile (kN/m³)", min_value=0.0, max_value=120.0, step=0.5, key="ht_gamma_pile")

if "ht_D_out" not in st.session_state:
    st.session_state["ht_D_out"] = 0.6
D_out = st.sidebar.number_input("Outer Diameter D_out (m)", min_value=0.2, max_value=3.0, step=0.05, key="ht_D_out")
if "ht_t_wall_mm" not in st.session_state:
    st.session_state["ht_t_wall_mm"] = 16.0
t_wall_mm = st.sidebar.number_input("Wall Thickness t_wall (mm)", min_value=2.0, max_value=500.0, step=1.0, key="ht_t_wall_mm")
t_wall = t_wall_mm / 1000.0
if "ht_L" not in st.session_state:
    st.session_state["ht_L"] = 10.0
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=1.0, max_value=100.0, step=0.5, key="ht_L")

D_in, A_gross, A_inner, A_wall, U_out, U_in = get_hollow_geometry(D_out, t_wall)
st.sidebar.caption(f"D_in = {D_in:.3f} m | A_wall = {A_wall:.4f} m² | A_inner = {A_inner:.4f} m²")

st.sidebar.markdown("---")
st.sidebar.header("2. Internal Soil Plug & Uplift Parameters")
if "ht_plug_mode" not in st.session_state:
    st.session_state["ht_plug_mode"] = "Open-Ended (Soil Plug)"
plug_mode = st.sidebar.selectbox(
    "Internal Plug Condition",
    ("Open-Ended (Soil Plug)", "Open-Ended (No Plug / Clean Pipe)", "Closed-Ended (Sealed Toe)"),
    key="ht_plug_mode",
)
if "ht_H_plug" not in st.session_state:
    st.session_state["ht_H_plug"] = min(6.0, float(L_pile))
if "ht_gamma_soil" not in st.session_state:
    st.session_state["ht_gamma_soil"] = 18.5
H_plug = 0.0
gamma_soil = 18.5
if plug_mode == "Open-Ended (Soil Plug)":
    H_plug = st.sidebar.number_input("Soil Plug Height H_plug (m from toe):", min_value=0.0, max_value=float(L_pile), step=0.5, key="ht_H_plug")
    gamma_soil = st.sidebar.number_input("Plug Soil Unit Weight γ_soil (kN/m³)", min_value=10.0, max_value=26.0, step=0.5, key="ht_gamma_soil")

soil_preset = st.sidebar.selectbox(
    "Soil Profile Preset",
    (
        "Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)",
        "Soil Over Rock Socket (Clay, Marl, Chalk, Limestone)",
        "Dense Sand",
        "Loose Sand",
        "Clay",
        "Marl",
        "Silt",
        "Chalk",
        "Soft Limestone",
        "Hard Limestone / Dolomite",
    ),
)

st.sidebar.markdown("---")
st.sidebar.subheader("Groundwater & Pressuremeter Input")
if "ht_pm_mode" not in st.session_state:
    st.session_state["ht_pm_mode"] = "Effective Stress σ'h (kPa) — GWT Already Deducted"
pm_input_mode = st.sidebar.radio(
    "Pressuremeter Column Value Represents:",
    (
        "Effective Stress σ'h (kPa) — GWT Already Deducted",
        "Total Pressure P0_total (kPa) — Deduct Groundwater u0",
    ),
    key="ht_pm_mode",
)
if "ht_gwt_depth" not in st.session_state:
    st.session_state["ht_gwt_depth"] = 5.0
gwt_depth_m = 9999.0
if "Total Pressure" in pm_input_mode:
    gwt_depth_m = st.sidebar.number_input("Groundwater Table Depth z_GWT (m):", min_value=0.0, max_value=200.0, step=0.5, key="ht_gwt_depth")

st.sidebar.markdown("---")
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="ht_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Physics:</strong><br>
          &bull; <em>Plug Slippage (F<sub>in</sub> &le; W<sub>plug</sub>):</em> Capacity = F<sub>out</sub> + F<sub>in,plug</sub> + W<sub>pile</sub>.<br>
          &bull; <em>Plug Lifting (F<sub>in</sub> &gt; W<sub>plug</sub>):</em> Plug lifts with pile; Capacity = F<sub>out</sub> + W<sub>plug</sub> + W<sub>pile</sub>.<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Define <em>D<sub>out</sub></em>, <em>t<sub>wall</sub></em> (mm), <em>&gamma;<sub>pile</sub></em>, and plug unit weight <em>&gamma;<sub>soil</sub></em>.<br>
          2. Set plug height <em>H<sub>plug</sub></em> and maximum uplift load <em>T<sub>max</sub></em>.<br>
          3. Check governing mechanism (Slippage vs. Lifting) in results.
        </div>
        """,
        unsafe_allow_html=True,
    )

if "ht_layers_df" not in st.session_state:
    st.session_state["ht_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)

st.sidebar.markdown("---")
st.sidebar.header("3. Uplift Load Range")
if "ht_T_max" not in st.session_state:
    st.session_state["ht_T_max"] = 2500.0
T_max_user = st.sidebar.number_input("Max Uplift Load T_max (kN):", min_value=100.0, max_value=50000.0, step=100.0, key="ht_T_max")
use_tension_factor = st.sidebar.checkbox("Optional: Apply Tension Friction Factor (Default = Pure Physics 1.0)", value=False)
f_t = st.sidebar.slider("Tension Friction Multiplier α_t:", 0.5, 1.0, 0.8, 0.05) if use_tension_factor else 1.0

st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("ht_layers_df", pile_mat, project_prefix="ht")
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["ht_layers_df"].copy()
        if len(cur_df) > 0:
            last_row = cur_df.iloc[-1].to_dict()
            last_row["Layer Thickness (m)"] = 1.0
            last_row["Bottom Depth (m)"] = round(float(last_row["Bottom Depth (m)"]) + 1.0, 3)
        else:
            dp_def, wp_def, dr_def, wr_def = get_interface_params(pile_mat, "Dense Sand")
            last_row = {
                "Layer Thickness (m)": 1.0,
                "Bottom Depth (m)": 1.0,
                "Soil Type": "Dense Sand",
                "Initial Pressuremeter σ'h (kPa)": 100.0,
                "Peak Friction δ_peak (°)": dp_def,
                "Peak Disp w_peak (mm)": wp_def,
                "Residual Friction δ_res (°)": dr_def,
                "Residual Disp w_res (mm)": wr_def,
            }
        st.session_state["ht_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["ht_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["ht_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["ht_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
        st.rerun()

st.caption(f"Operator-set Pile Length L = {L_pile:.2f} m. Edit layers freely below — the model pauses until you click 'Apply Soil Profile & Run Analysis'.")

ed_ver = st.session_state.get("ht_editor_ver", 0)
table_height_px = max(220, int(36 * (len(st.session_state["ht_layers_df"]) + 2)))
with st.form("ht_soil_profile_form", clear_on_submit=False):
    edited_df = st.data_editor(
        st.session_state["ht_layers_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        height=table_height_px,
        key=f"ht_soil_editor_{ed_ver}",
        column_config={
            "Layer Thickness (m)": st.column_config.NumberColumn(
                "Layer Thickness (m)", min_value=0.1, max_value=50.0, step=0.1, format="%.2f", required=True
            ),
            "Bottom Depth (m)": st.column_config.NumberColumn(
                "Bottom Depth (m)", format="%.2f", disabled=True
            ),
            "Soil Type": st.column_config.SelectboxColumn(
                "Soil Type", options=list(SOIL_COLORS.keys()), required=True
            ),
        },
    )
    apply_soil_btn = st.form_submit_button(
        "Apply Soil Profile & Run Analysis",
        type="primary",
        use_container_width=True,
    )


if apply_soil_btn and len(edited_df) > 0:
    cleaned_edit = edited_df.copy()
    cleaned_edit["Layer Thickness (m)"] = pd.to_numeric(cleaned_edit["Layer Thickness (m)"], errors="coerce").fillna(1.0)
    cleaned_edit["Soil Type"] = cleaned_edit["Soil Type"].fillna("Dense Sand")
    cleaned_edit["Initial Pressuremeter σ'h (kPa)"] = pd.to_numeric(cleaned_edit["Initial Pressuremeter σ'h (kPa)"], errors="coerce").fillna(100.0)
    cleaned_edit["Peak Friction δ_peak (°)"] = pd.to_numeric(cleaned_edit["Peak Friction δ_peak (°)"], errors="coerce").fillna(30.0)
    cleaned_edit["Peak Disp w_peak (mm)"] = pd.to_numeric(cleaned_edit["Peak Disp w_peak (mm)"], errors="coerce").fillna(3.0)
    cleaned_edit["Residual Friction δ_res (°)"] = pd.to_numeric(cleaned_edit["Residual Friction δ_res (°)"], errors="coerce").fillna(25.0)
    cleaned_edit["Residual Disp w_res (mm)"] = pd.to_numeric(cleaned_edit["Residual Disp w_res (mm)"], errors="coerce").fillna(8.0)
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["ht_layers_df"], pile_mat)
    st.session_state["ht_layers_df"] = synced_df
    st.rerun()


raw_input_soil_df = st.session_state["ht_layers_df"].copy().reset_index(drop=True)
full_soil_df = raw_input_soil_df.copy()

if "Total Pressure" in pm_input_mode and len(full_soil_df) > 0:
    z_bots = full_soil_df["Bottom Depth (m)"].values.astype(float)
    z_tops = np.concatenate(([0.0], z_bots[:-1]))
    z_mids = 0.5 * (z_tops + z_bots)
    u0_kpa = np.maximum(0.0, 9.81 * (z_mids - float(gwt_depth_m)))
    p_tot_vals = full_soil_df["Initial Pressuremeter σ'h (kPa)"].values.astype(float)
    sig_eff_vals = np.maximum(0.0, p_tot_vals - u0_kpa)
    full_soil_df["Initial Pressuremeter σ'h (kPa)"] = np.round(sig_eff_vals, 1)

    gwt_preview_df = pd.DataFrame({
        "Layer": range(1, len(full_soil_df) + 1),
        "Soil Type": full_soil_df["Soil Type"],
        "Depth Interval (m)": [f"{z_tops[i]:.2f} - {z_bots[i]:.2f}" for i in range(len(full_soil_df))],
        "Mid-Depth z (m)": np.round(z_mids, 2),
        "Input P0_total (kPa)": np.round(p_tot_vals, 1),
        "Pore Water u0 (kPa)": np.round(u0_kpa, 1),
        "Effective σ'h Used (kPa)": np.round(sig_eff_vals, 1),
    })
    st.info(
        f"Groundwater Table Active at z_GWT = {gwt_depth_m:.2f} m: "
        "Hydrostatic pore pressure u0 = 9.81·(z - z_GWT) is automatically deducted below GWT to obtain effective σ'h."
    )
    with st.expander("View Effective Stress Conversion Table (P0_total - u0 -> σ'h)", expanded=True):
        st.dataframe(gwt_preview_df, use_container_width=True, hide_index=True)
else:
    st.info(
        "Pressuremeter Mode: Effective Horizontal Stress σ'h (kPa) — Groundwater pore pressure (u0) is already deducted."
    )

layers_df = slice_layers_to_pile_length(full_soil_df, L_pile)

if "ht_field_test_df" not in st.session_state:
    st.session_state["ht_field_test_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (250.0, 1.1), (500.0, 3.0), (750.0, 6.8), (950.0, 15.0)),
        columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"),
    )

if "ht_multi_stage_sensors_df" not in st.session_state:
    st.session_state["ht_multi_stage_sensors_df"] = pd.DataFrame.from_records(
        (
            (400.0, 2.0, 330.0, 0.18),
            (400.0, 5.0, 190.0, 0.30),
            (400.0, 8.0, 75.0, 0.38),
            (750.0, 2.0, 630.0, 0.36),
            (750.0, 5.0, 390.0, 0.62),
            (750.0, 8.0, 165.0, 0.80),
        ),
        columns=(
            "Test Load T0 (kN)",
            "Sensor Depth z (m)",
            "Axial Measurement T(z) / σ_wall(z) / ε(z)",
            "Measured Disp (mm)",
        ),
    )

sg_input_mode = "Measured Tensile Force T(z) [kN]"
tt_ref_mode = "Relative to Pile Head: Δw = w0 - w(z) [mm]"
active_sg_df = pd.DataFrame(columns=("Depth z (m)", "Force T(z) (kN)"))
active_tt_df = pd.DataFrame(columns=("Depth z (m)", "Measured Disp (mm)"))

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"))

elif work_mode == "Mode 2: Field Uplift Test Comparison & Verification":
    st.markdown("### Field Uplift Test Data (Head & Depth Instrumentation Verification)")
    st.caption(
        "Type all your numbers freely in the tables below without waiting. "
        "When finished, click 'Apply & Save Field Measurements' once to update all graphs."
    )

    with st.form("ht_mode2_field_data_form", clear_on_submit=False):
        st.markdown("#### A. Pile Head Uplift Load-Displacement Measurements (T0 vs. w0)")
        edited_head_m2 = st.data_editor(
            st.session_state["ht_field_test_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ht_field_editor_mode2_form",
            column_config={
                "Measured Uplift Load T0 (kN)": st.column_config.NumberColumn("Measured Uplift Load T0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
                "Measured Head Uplift w0 (mm)": st.column_config.NumberColumn("Measured Head Uplift w0 (mm)", min_value=0.0, step=0.1, format="%.2f"),
            },
        )

        st.markdown("#### B. Multi-Stage Depth Instrumentation (By Exact Field Uplift Load T0)")
        m_c1, m_c2 = st.columns(2)
        with m_c1:
            sg_input_mode = st.radio(
                "Tensile Sensor Input Unit:",
                (
                    "Measured Tensile Force T(z) [kN]",
                    "Measured Wall Tensile Stress σ_wall(z) [kPa]",
                    "Measured Micro-Strain ε(z) [με]",
                ),
                horizontal=True,
                key="ht_sg_unit_radio",
            )
        with m_c2:
            tt_ref_mode = st.radio(
                "Tell-Tale Uplift Datum:",
                (
                    "Relative to Pile Head: Δw = w0 - w(z) [mm]",
                    "Absolute Uplift: w(z) [mm]",
                ),
                horizontal=True,
                key="ht_tt_ref_radio",
            )

        edited_ms_m2 = st.data_editor(
            st.session_state["ht_multi_stage_sensors_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="ht_multi_stage_editor_form",
            column_config={
                "Test Load T0 (kN)": st.column_config.NumberColumn("Test Load T0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
                "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                "Axial Measurement T(z) / σ_wall(z) / ε(z)": st.column_config.NumberColumn("Axial Measurement", min_value=0.0, step=10.0, format="%.2f"),
                "Measured Disp (mm)": st.column_config.NumberColumn("Measured Disp (mm)", min_value=0.0, step=0.05, format="%.2f"),
            },
        )

        submitted_m2 = st.form_submit_button("Apply & Save Field Measurements", type="primary", use_container_width=True)
        if submitted_m2:
            st.session_state["ht_field_test_df"] = edited_head_m2.copy().reset_index(drop=True)
            st.session_state["ht_multi_stage_sensors_df"] = edited_ms_m2.copy().reset_index(drop=True)
            st.success("Field uplift measurements saved and applied!")

    field_test_df = st.session_state["ht_field_test_df"].copy()
    raw_ms = st.session_state["ht_multi_stage_sensors_df"].copy()
    raw_ms["T0_num"] = pd.to_numeric(raw_ms["Test Load T0 (kN)"], errors="coerce")
    raw_ms["z_num"] = pd.to_numeric(raw_ms["Sensor Depth z (m)"], errors="coerce")
    raw_ms["ax_num"] = pd.to_numeric(raw_ms["Axial Measurement T(z) / σ_wall(z) / ε(z)"], errors="coerce")
    raw_ms["disp_num"] = pd.to_numeric(raw_ms["Measured Disp (mm)"], errors="coerce")
    raw_ms = raw_ms.dropna(subset=["T0_num", "z_num"]).copy()

    if len(raw_ms) > 0:
        if sg_input_mode == "Measured Tensile Force T(z) [kN]":
            raw_ms["Force_kN"] = raw_ms["ax_num"]
        elif sg_input_mode == "Measured Wall Tensile Stress σ_wall(z) [kPa]":
            raw_ms["Force_kN"] = raw_ms["ax_num"] * A_wall
        else:
            raw_ms["Force_kN"] = raw_ms["ax_num"] * 1e-6 * E * A_wall

        st.session_state["ht_clean_multi_sensors"] = raw_ms.sort_values(["T0_num", "z_num"]).reset_index(drop=True)
        avail_test_loads = sorted(st.session_state["ht_clean_multi_sensors"]["T0_num"].unique().tolist())
        sel_stage_t0 = st.selectbox(
            "Select Field Uplift Test Load Stage for Section 3 Single-Stage Verification:",
            options=avail_test_loads,
            index=len(avail_test_loads) - 1,
            format_func=lambda x: f"T0 = {x:,.1f} kN ({x/10.0:,.1f} ton)",
            key="ht_sel_stage_t0_box",
        )
        stage_sub = st.session_state["ht_clean_multi_sensors"][
            np.isclose(st.session_state["ht_clean_multi_sensors"]["T0_num"], sel_stage_t0)
        ]
        sg_sub = stage_sub.dropna(subset=["Force_kN"])
        if len(sg_sub) > 0:
            active_sg_df = pd.DataFrame({"Depth z (m)": sg_sub["z_num"], "Force T(z) (kN)": sg_sub["Force_kN"]}).reset_index(drop=True)
        tt_sub = stage_sub.dropna(subset=["disp_num"])
        if len(tt_sub) > 0:
            active_tt_df = pd.DataFrame({"Depth z (m)": tt_sub["z_num"], "Measured Disp (mm)": tt_sub["disp_num"]}).reset_index(drop=True)
    else:
        st.session_state["ht_clean_multi_sensors"] = pd.DataFrame()
else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Hollow Pile Properties)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear laws (δ_peak -> δ_res), "
        "and test pile geometry (D_out, t_wall, L_test), this module calibrates the site-specific lateral stress factor (λ_σ) "
        "against field uplift test measurements, then saves the calibrated profile for new design piles."
    )
    ba_c1, ba_c2, ba_c3 = st.columns(3)
    with ba_c1:
        D_test_ba = st.number_input("Test Outer Dia. D_out (m):", min_value=0.2, max_value=3.0, value=float(D_out), step=0.05)
    with ba_c2:
        t_test_mm_ba = st.number_input("Test Wall t_wall (mm):", min_value=2.0, max_value=500.0, value=float(t_wall_mm), step=1.0)
    with ba_c3:
        L_test_ba = st.number_input("Test Pile Length L_test (m):", min_value=1.0, max_value=100.0, value=float(L_pile), step=0.5)

    st.session_state["ht_field_test_df"] = st.data_editor(
        st.session_state["ht_field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="ht_field_editor_mode3",
    )
    field_test_df = st.session_state["ht_field_test_df"].copy()

    if st.button("Run Hollow Uplift Back-Analysis Calibration", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Uplift Load T0 (kN)"] > 0]
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, L_test_ba)

        if len(clean_ba) == 0 or len(test_layers_ba) == 0:
            st.warning("Please enter at least one positive field uplift point and ensure soil layers exist.")
        else:
            with st.spinner("Calibrating site parameters (fast solver)..."):
                t_meas = clean_ba["Measured Uplift Load T0 (kN)"].values.astype(float)
                w_meas = clean_ba["Measured Head Uplift w0 (mm)"].values.astype(float)
                t_w_ba = t_test_mm_ba / 1000.0
                base_sig_orig = test_layers_ba["Initial Pressuremeter σ'h (kPa)"].values.copy()

                def _score_lam_s(ls_val):
                    df_try = test_layers_ba.copy()
                    df_try["Initial Pressuremeter σ'h (kPa)"] = base_sig_orig * ls_val
                    t_lim_ls = find_max_hollow_uplift_zero_base(df_try, E, D_test_ba, t_w_ba, gamma_pile, gamma_soil, plug_mode, H_plug, f_t)
                    err_sq = 0.0
                    for tm, wm in zip(t_meas, w_meas):
                        if tm <= t_lim_ls:
                            res_p = run_hollow_tension_partial(df_try, E, D_test_ba, t_w_ba, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, tm)
                            w_pred = float(res_p[1].item(0) * 1000.0)
                        else:
                            lw, hw = 0.0, 0.12
                            for _ in range(20):
                                mw = 0.5 * (lw + hw)
                                rt = run_hollow_tension_from_base(df_try, E, D_test_ba, t_w_ba, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, mw)
                                if float(rt[4].item(0)) < tm:
                                    lw = mw
                                else:
                                    hw = mw
                            rf = run_hollow_tension_from_base(df_try, E, D_test_ba, t_w_ba, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, 0.5 * (lw + hw))
                            t_ach = float(rf[4].item(0))
                            w_pred = float(rf[1].item(0) * 1000.0) + (0.25 * (tm - t_ach) if tm > t_ach + 5.0 else 0.0)
                        err_sq += (w_pred - wm) ** 2
                    return float(np.sqrt(err_sq / len(t_meas)))

                best_err = _score_lam_s(1.0)
                best_lam_s = 1.0
                for ls in [0.5, 0.75, 1.0, 1.25, 1.6, 2.0, 2.5]:
                    err_v = _score_lam_s(float(ls))
                    if err_v < best_err - 1e-4:
                        best_err, best_lam_s = err_v, float(ls)

                for ls in np.linspace(max(0.3, best_lam_s - 0.15), min(3.0, best_lam_s + 0.15), 7):
                    err_v = _score_lam_s(float(ls))
                    if err_v < best_err - 1e-4:
                        best_err, best_lam_s = err_v, float(ls)

                cal_full_df = full_soil_df.copy()
                cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (
                    cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s
                ).round(1)
                st.session_state["ht_ba_result"] = {
                    "lam_s": best_lam_s,
                    "rmse": best_err,
                    "cal_df": cal_full_df,
                    "D_test": D_test_ba,
                    "L_test": L_test_ba,
                }

    if "ht_ba_result" in st.session_state:
        ba_res = st.session_state["ht_ba_result"]
        st.success(
            f"Back-Analysis Complete (Test Pile D_out={ba_res['D_test']}m, L={ba_res['L_test']}m): "
            f"Calibrated Lateral Stress Factor λ_σ = {ba_res['lam_s']:.3f} | "
            f"Fit RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        ba_btn_c1, ba_btn_c2 = st.columns(2)
        with ba_btn_c1:
            if st.button("Save & Apply Calibrated Site Profile to Active Design", type="primary", use_container_width=True):
                if "ht_ba_backup_state" not in st.session_state:
                    st.session_state["ht_ba_backup_state"] = {
                        "layers_df": st.session_state["ht_layers_df"].copy(),
                        "pm_mode": str(st.session_state.get("ht_pm_mode", "Effective Stress σ'h (kPa) — GWT Already Deducted")),
                    }
                st.session_state["ht_layers_df"] = ba_res["cal_df"].copy()
                st.session_state["ht_editor_ver"] = st.session_state.get("ht_editor_ver", 0) + 1
                st.session_state["pending_loaded_sidebar"] = {
                    "ht_pm_mode": "Effective Stress σ'h (kPa) — GWT Already Deducted"
                }
                st.rerun()
        with ba_btn_c2:
            if "ht_ba_backup_state" in st.session_state:
                if st.button("Undo Calibration (Restore Original Profile)", use_container_width=True):
                    bk = st.session_state.pop("ht_ba_backup_state")
                    st.session_state["ht_layers_df"] = bk["layers_df"].copy()
                    st.session_state["ht_editor_ver"] = st.session_state.get("ht_editor_ver", 0) + 1
                    st.session_state["pending_loaded_sidebar"] = {
                        "ht_pm_mode": bk["pm_mode"],
                    }
                    st.rerun()


@st.cache_data(show_spinner=False)
def compute_hollow_tension_curve(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, T_max_user):
    T_threshold_zero_toe = find_max_hollow_uplift_zero_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t)
    T0_list, w0_tot_list, w0_el_list, w0_fr_list, cum_fric_list = [], [], [], [], []
    partial_loads = np.linspace(0.0, min(T_threshold_zero_toe, T_max_user), 25) if T_threshold_zero_toe > 0 else []
    for t_val in partial_loads:
        res_p = run_hollow_tension_partial(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, t_val)
        T0_list.append(float(res_p[4].item(0)))
        w0_tot_list.append(float(res_p[1].item(0) * 1000.0))
        w0_el_list.append(float(res_p[2].item(0) * 1000.0))
        w0_fr_list.append(float(res_p[3].item(0) * 1000.0))
        cum_fric_list.append(float(res_p[10].item(-1)))

    wb_grid = np.linspace(0.0001, 0.08, 80)
    peak_uplift_capacity = max(T0_list) if len(T0_list) > 0 else 0.0
    for wb in wb_grid:
        res_b = run_hollow_tension_from_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, wb)
        t_curr = float(res_b[4].item(0))
        w_curr_mm = float(res_b[1].item(0) * 1000.0)
        peak_uplift_capacity = max(peak_uplift_capacity, t_curr)
        T0_list.append(t_curr)
        w0_tot_list.append(w_curr_mm)
        w0_el_list.append(float(res_b[2].item(0) * 1000.0))
        w0_fr_list.append(float(res_b[3].item(0) * 1000.0))
        cum_fric_list.append(float(res_b[10].item(-1)))
        if t_curr >= T_max_user and wb > 0.01:
            break

    return T_threshold_zero_toe, peak_uplift_capacity, T0_list, w0_tot_list, w0_el_list, w0_fr_list, cum_fric_list

if len(layers_df) > 0:
    (
        T_threshold_zero_toe,
        peak_uplift_capacity,
        T0_list,
        w0_tot_list,
        w0_el_list,
        w0_fr_list,
        cum_fric_list,
    ) = compute_hollow_tension_curve(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, T_max_user)


    st.markdown("---")
    st.subheader("2. Interactive Hollow Pile Uplift Evaluation & Plugging Analysis")

    target_T0 = st.slider(
        "Select Evaluation Uplift Load T0 (kN):",
        min_value=0.0,
        max_value=float(T_max_user),
        value=min(round(T_threshold_zero_toe * 0.6, 1), float(T_max_user)),
        step=10.0,
    )

    if target_T0 <= T_threshold_zero_toe:
        (
            depths, w_total_node, w_elastic_node, w_fric_node, T_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
            cum_fric_seg, dw_elastic_seg, W_wall_seg, state_seg, T_plug_eval, plug_status_eval,
        ) = run_hollow_tension_partial(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, target_T0)
    else:
        low_wb, high_wb = 0.0, 0.08
        for _ in range(55):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_hollow_tension_from_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, mid_wb)
            if float(res_tmp[4].item(0)) < target_T0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb

        (
            depths, w_total_node, w_elastic_node, w_fric_node, T_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
            cum_fric_seg, dw_elastic_seg, W_wall_seg, state_seg, T_plug_eval, plug_status_eval,
        ) = run_hollow_tension_from_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, 0.5 * (low_wb + high_wb))

    t0_eval = float(T_node.item(0))
    w0_tot_eval = float(w_total_node.item(0) * 1000.0)
    w0_el_eval = float(w_elastic_node.item(0) * 1000.0)
    w0_fr_eval = float(w_fric_node.item(0) * 1000.0)
    W_wall_tot = float(np.sum(W_wall_seg))
    wall_stress_mpa = (t0_eval / A_wall) / 1000.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Uplift Head Load T0", f"{t0_eval:,.1f} kN", f"Wall Stress: {wall_stress_mpa:.1f} MPa")
    m2.metric("Total Head Uplift w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Wall Weight + Plug Load", f"{W_wall_tot + T_plug_eval:,.1f} kN", f"Wall: {W_wall_tot:.1f} | Plug: {T_plug_eval:.1f}")
    m4.metric("Peak Uplift Capacity T_ult", f"{peak_uplift_capacity:,.1f} kN", f"w_base=0 limit: {T_threshold_zero_toe:,.0f} kN")

    if target_T0 > t0_eval + 5.0:
        st.error(f"Pullout Failure: Requested uplift load ({target_T0:,.0f} kN) exceeds hollow pile capacity ({peak_uplift_capacity:,.1f} kN).")

    st.info(
        f"Plug Behavior: **{plug_status_eval}** | Elastic Wall Elongation = {w0_el_eval:.2f} mm | Interface/Toe Slip = {w0_fr_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    with c_vis:
        fig_soil = plot_hollow_tension_cross_section(full_soil_df, L_pile, D_out, t_wall, plug_mode, H_plug, T_node, t_mob_seg, state_seg, W_wall_tot, T_plug_eval)
        st.pyplot(fig_soil)

    with c_curve:
        fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
        ax_a.plot(w0_tot_list, T0_list, label="Model: Total Uplift (w_total)", color="#1f497d", linewidth=2.4)
        ax_a.plot(w0_el_list, T0_list, "--", label="Model: Elastic Wall Elongation (w_elastic)", color="#2e75b6")
        ax_a.plot(w0_fr_list, T0_list, "-.", label="Model: Shaft/Toe Slip (w_fric)", color="#e67e22")

        clean_field = field_test_df.dropna()
        if len(clean_field) > 0:
            ax_a.plot(
                clean_field["Measured Head Uplift w0 (mm)"],
                clean_field["Measured Uplift Load T0 (kN)"],
                "o-",
                color="#8e44ad",
                linewidth=1.8,
                markersize=6,
                label="Field Uplift Test (Measured)",
            )

        ax_a.axhline(peak_uplift_capacity, color="green", linestyle=":", label=f"Peak Uplift Capacity ({peak_uplift_capacity:.0f} kN)")
        ax_a.scatter([w0_tot_eval], [t0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
        ax_a.set_ylim(0, max(T_max_user, peak_uplift_capacity) * 1.08)
        ax_a.set_xlim(0, 50)
        ax_a.set_xlabel("Pile Head Upward Displacement w0 (mm)", fontname="Times New Roman")
        ax_a.set_ylabel("Pile Head Uplift Load T0 (kN)", fontname="Times New Roman")
        ax_a.set_title("Hollow Pile Tension / Uplift Load-Displacement Curve", fontname="Times New Roman", fontweight="bold")
        ax_a.grid(True, linestyle="--", alpha=0.5)
        ax_a.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_ls)


    st.markdown("---")
    st.subheader("2B. Multi-Stage Simulated Uplift Load Test & Depth Instrumentation Comparison")

    clean_ms_df = st.session_state.get("ht_clean_multi_sensors", pd.DataFrame())
    has_field_depth_stages = (
        work_mode == "Mode 2: Field Uplift Test Comparison & Verification"
        and isinstance(clean_ms_df, pd.DataFrame)
        and len(clean_ms_df) > 0
    )

    col_sim1, col_sim2 = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Maximum Uplift Load for Default 10-Step Simulation (kN):",
            min_value=50.0,
            max_value=50000.0,
            value=float(T_max_user),
            step=100.0,
            key="sim_ht_max_input",
        )
    with col_sim2:
        if has_field_depth_stages:
            use_exact_field_loads = st.checkbox(
                "Use Exact Field Uplift Load Stages from Section B Table (Uncheck for 10 Equal Increments)",
                value=True,
                key="ht_use_exact_field_loads_cb",
            )
        else:
            use_exact_field_loads = False
            st.caption("No depth sensor stages entered in Mode 2 — simulation divides T_max into 10 equal increments.")

    run_10_steps_btn = st.button("Run Multi-Stage Hollow Uplift Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn:
        if has_field_depth_stages and use_exact_field_loads:
            field_t_list = sorted(clean_ms_df["T0_num"].unique().tolist())
            step_loads = np.array([0.0] + [t for t in field_t_list if t > 0.0], dtype=float)
        else:
            step_loads = np.linspace(0.0, sim_max_load, 11)

        sim_records = []
        step_profiles = []

        for step_idx, t_req in enumerate(step_loads):
            if t_req <= T_threshold_zero_toe:
                res_s = run_hollow_tension_partial(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, t_req)
                failed_step = False
            else:
                low_wb, high_wb = 0.0, 0.08
                for _ in range(45):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_hollow_tension_from_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, mid_wb)
                    if float(res_tmp[4].item(0)) < t_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_hollow_tension_from_base(layers_df, E, D_out, t_wall, gamma_pile, gamma_soil, plug_mode, H_plug, f_t, 0.5 * (low_wb + high_wb))
                failed_step = t_req > float(res_s[4].item(0)) + 5.0

            d_s, wt_s, we_s, wf_s, Tn_s = res_s[0], res_s[1], res_s[2], res_s[3], res_s[4]
            t_act = float(Tn_s.item(0))
            wt_mm = float(wt_s.item(0) * 1000.0)
            we_mm = float(we_s.item(0) * 1000.0)
            st_msg = "OK (Partial)" if t_req <= T_threshold_zero_toe else ("Pullout Failure!" if failed_step else str(res_s[15]))

            sim_records.append({
                "Step": step_idx,
                "Target Uplift (kN)": round(float(t_req), 1),
                "Achieved Uplift T0 (kN)": round(t_act, 1),
                "Head Uplift w0 (mm)": round(wt_mm, 2),
                "Elastic Elong. (mm)": round(we_mm, 2),
                "Plug Uplift Load (kN)": round(float(res_s[14]), 1),
                "Status / Plug": st_msg,
            })

            if not failed_step:
                step_profiles.append({
                    "step": step_idx,
                    "T0": t_act,
                    "w0_mm": wt_mm,
                    "depths": d_s,
                    "w_mm": wt_s * 1000.0,
                    "sigma_wall_kPa": Tn_s / A_wall,
                    "T_kN": Tn_s,
                })

        st.session_state["sim_ht10_df"] = pd.DataFrame(sim_records)
        st.session_state["sim_ht10_profiles"] = step_profiles

    if "sim_ht10_df" in st.session_state:
        sim_ht10_df = st.session_state["sim_ht10_df"]
        step_profiles = st.session_state.get("sim_ht10_profiles", [])
        st.dataframe(sim_ht10_df, use_container_width=True, hide_index=True)

        env_pts = [(t, w) for t, w in zip(T0_list, w0_tot_list) if not (t == 0 and w > 0) and not (w == 0 and t > 0) and w <= 150.0]
        fig_10, ax_10 = plt.subplots(figsize=(8.6, 4.6))
        ax_10.plot([x[0] for x in env_pts], [x[1] for x in env_pts], color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Model Envelope (Continuous)")
        ax_10.plot(
            sim_ht10_df["Achieved Uplift T0 (kN)"],
            sim_ht10_df["Head Uplift w0 (mm)"],
            "s-",
            color="#d35400",
            linewidth=2.4,
            markersize=7,
            label="Simulated Uplift Stages (Model)",
        )
        if len(clean_field) > 0:
            ax_10.plot(
                clean_field["Measured Uplift Load T0 (kN)"],
                clean_field["Measured Head Uplift w0 (mm)"],
                "o-",
                color="#8e44ad",
                linewidth=2.2,
                markersize=6.5,
                label="Field Uplift Test (Measured)",
            )
        max_y_10 = max(float(sim_ht10_df["Head Uplift w0 (mm)"].max()) * 1.15, 60.0)
        ax_10.set_ylim(0, max_y_10)
        ax_10.set_xlim(0, max(float(sim_ht10_df["Achieved Uplift T0 (kN)"].max()) * 1.15, 200.0))
        ax_10.set_xlabel("Pile Head Uplift Load T0 (kN)", fontsize=10.5, fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Pile Head Upward Displacement w0 (mm)", fontsize=10.5, fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("Multi-Stage Simulated Hollow Pile Uplift Load Test vs. Field Data", fontsize=12, fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=8.5, loc="upper left", frameon=True)
        plt.tight_layout()
        st.pyplot(fig_10, use_container_width=False)
        fig_10_for_excel = fig_10


        if len(step_profiles) > 0:
            st.markdown("#### Depth Profiles Across Uplift Stages (Model Curves vs. Measured Field Points)")
            stage_filter_opt = ["Show All Uplift Stages"] + [
                f"Stage {p['step']}: T0 = {p['T0']:,.1f} kN ({p['T0']/10.0:,.1f} ton)"
                for p in step_profiles if p["T0"] > 0
            ]
            selected_stage_view = st.selectbox(
                "Filter Depth Profile Comparison by Uplift Stage:",
                options=stage_filter_opt,
                index=0,
                key="ht_stage_filter_view",
            )

            col_10w, col_10s = st.columns(2)
            cmap_steps = plt.get_cmap("tab10")

            with col_10w:
                fig_10w, ax_10w = plt.subplots(figsize=(6.0, 5.0))
                for idx_p, prof in enumerate(step_profiles):
                    lbl_s = f"Stage {prof['step']}: T0 = {prof['T0']:,.1f} kN ({prof['T0']/10.0:,.1f} ton)"
                    if selected_stage_view != "Show All Uplift Stages" and lbl_s != selected_stage_view:
                        continue
                    col_c = cmap_steps(idx_p % 10)
                    ax_10w.plot(prof["w_mm"], prof["depths"], marker="o", markersize=4.5, linewidth=1.8, color=col_c, label=f"Model: T0={prof['T0']:.0f} kN")
                    if has_field_depth_stages:
                        sub_f = clean_ms_df[np.isclose(clean_ms_df["T0_num"], prof["T0"], atol=1.0)].dropna(subset=["disp_num"])
                        if len(sub_f) > 0:
                            raw_d_vals = sub_f["disp_num"].values.astype(float)
                            if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]":
                                w_head_ref = prof["w0_mm"]
                                if len(clean_field) > 0:
                                    match_h = clean_field[np.isclose(clean_field["Measured Uplift Load T0 (kN)"], prof["T0"], atol=1.0)]
                                    if len(match_h) > 0:
                                        w_head_ref = float(match_h["Measured Head Uplift w0 (mm)"].iloc[0])
                                w_plot_meas = np.maximum(w_head_ref - raw_d_vals, 0.0)
                            else:
                                w_plot_meas = raw_d_vals
                            ax_10w.scatter(w_plot_meas, sub_f["z_num"].values, marker="D", s=55, color=col_c, edgecolor="black", zorder=8, label=f"Measured: T0={prof['T0']:.0f} kN")

                ax_10w.invert_yaxis()
                ax_10w.set_xlabel("Upward Axial Displacement w(z) [mm]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_title("Upward Displacement Along Hollow Pile (Model vs. Field)", fontweight="bold", fontname="Times New Roman")
                ax_10w.grid(True, linestyle="--", alpha=0.5)
                ax_10w.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5, framealpha=0.95)
                plt.tight_layout()
                st.pyplot(fig_10w, use_container_width=False)
                fig_10w_for_excel = fig_10w

            with col_10s:
                fig_10s, ax_10s = plt.subplots(figsize=(6.0, 5.0))
                for idx_p, prof in enumerate(step_profiles):
                    lbl_s = f"Stage {prof['step']}: T0 = {prof['T0']:,.1f} kN ({prof['T0']/10.0:,.1f} ton)"
                    if selected_stage_view != "Show All Uplift Stages" and lbl_s != selected_stage_view:
                        continue
                    col_c = cmap_steps(idx_p % 10)
                    ax_10s.plot(prof["T_kN"], prof["depths"], marker="^", markersize=4.5, linewidth=1.8, color=col_c, label=f"Model: T0={prof['T0']:.0f} kN")
                    if has_field_depth_stages:
                        sub_s = clean_ms_df[np.isclose(clean_ms_df["T0_num"], prof["T0"], atol=1.0)].dropna(subset=["Force_kN"])
                        if len(sub_s) > 0:
                            ax_10s.scatter(sub_s["Force_kN"].values, sub_s["z_num"].values, marker="s", s=55, color=col_c, edgecolor="black", zorder=8, label=f"Measured: T0={prof['T0']:.0f} kN")

                ax_10s.invert_yaxis()
                ax_10s.set_xlabel("Tensile Force T(z) [kN]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_title("Tensile Force Along Hollow Pile (Model vs. Field)", fontweight="bold", fontname="Times New Roman")
                ax_10s.grid(True, linestyle="--", alpha=0.5)
                ax_10s.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5, framealpha=0.95)
                plt.tight_layout()
                st.pyplot(fig_10s, use_container_width=False)
                fig_10s_for_excel = fig_10s

    st.subheader("3. Combined Depth Profile: Tensile Load & Upward Displacement Along Hollow Pile")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.2))

    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        bg_col = SOIL_COLORS.get(s_type, "#f2f4f4")
        ax_load.axhspan(z_top, z_bot, facecolor=bg_col, alpha=0.35)
        if z_bot - z_top >= 0.35:
            ax_load.text(max(float(T_node.item(0)) * 0.02, 5.0), 0.5 * (z_top + z_bot), f"{s_type} (τ={t_mob_seg.item(i):.1f} kPa | F_in={F_in_seg.item(i):.0f} kN)", va="center", ha="left", fontsize=8, color="#2c3e50", alpha=0.85, fontname="Times New Roman")

    line1 = ax_load.plot(T_node, depths, marker="^", markersize=7, linewidth=2.6, color="#8e44ad", label="Model: Tensile Load T(z) [kN]")
    max_t_plot = max(float(T_node.item(0)) * 1.15, 50.0)
    max_w_plot_top = max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0)

    rmse_messages = []
    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_sg_df) > 0:
        z_sg, t_sg = active_sg_df["Depth z (m)"].values.astype(float), active_sg_df["Force T(z) (kN)"].values.astype(float)
        rmse_t = float(np.sqrt(np.mean((np.interp(z_sg, depths, T_node) - t_sg) ** 2)))
        rmse_messages.append(f"Strain Gauge Tensile Force RMSE = {rmse_t:.1f} kN ({len(z_sg)} sensors)")
        max_t_plot = max(max_t_plot, float(np.max(t_sg)) * 1.15)
        line1 = line1 + ax_load.plot(t_sg, z_sg, "v--", markersize=8, markerfacecolor="#f1c40f", markeredgecolor="#4a235a", color="#6c3483", linewidth=1.8, zorder=7, label="Measured: Strain Gauges T(z) [kN]")

    ax_load.set_xlabel("Tensile Load Along Hollow Pile T(z) [kN]", color="#8e44ad", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_load.tick_params(axis="x", labelcolor="#8e44ad")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max_t_plot)
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Model: Upward Displacement w(z) [mm]")

    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_tt_df) > 0:
        z_tt, raw_w_tt = active_tt_df["Depth z (m)"].values.astype(float), active_tt_df["Measured Disp (mm)"].values.astype(float)
        w_abs_tt = np.maximum(w0_tot_eval - raw_w_tt, 0.0) if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]" else raw_w_tt
        rmse_w = float(np.sqrt(np.mean((np.interp(z_tt, depths, w_total_node * 1000.0) - w_abs_tt) ** 2)))
        rmse_messages.append(f"Tell-Tale Depth Uplift RMSE = {rmse_w:.2f} mm ({len(z_tt)} sensors)")
        max_w_plot_top = max(max_w_plot_top, float(np.max(w_abs_tt)) * 1.15)
        line2 = line2 + ax_disp.plot(w_abs_tt, z_tt, "D:", markersize=7.5, markerfacecolor="#2ecc71", markeredgecolor="#154360", color="#117864", linewidth=1.8, zorder=7, label="Measured: Tell-Tales w(z) [mm]")

    ax_disp.set_xlabel("Upward Displacement Along Hollow Pile w(z) [mm]", color="#1f497d", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")
    ax_disp.set_xlim(0.0, max_w_plot_top)
    ax_load.legend(line1 + line2, [l.get_label() for l in (line1 + line2)], loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5)
    ax_load.set_title(f"Hollow Pile Uplift Load Transfer & Displacement (T0 = {t0_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)", fontsize=11, fontweight="bold", fontname="Times New Roman", pad=14)
    plt.tight_layout()
    st.pyplot(fig_comb)
    if len(rmse_messages) > 0:
        st.success("Depth Instrumentation Verification Fit:  " + "   |   ".join(rmse_messages))
    st.markdown("---")
    st.subheader("4. Direct Shear Curves (τ - Δx) & Current Layer Operating Points")
    fig_ds, ax_ds = plt.subplots(figsize=(10.5, 5.2))
    cmap = plt.get_cmap("tab10")
    max_w_plot = max(float(layers_df["Residual Disp w_res (mm)"].max()) * 1.4, float(np.max(w_total_node) * 1000.0 * 1.1), 12.0)
    w_grid_mm = np.linspace(0.0, max_w_plot, 250)

    for i in range(len(layers_df)):
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        z_top, z_bot = depths[i], depths[i + 1]
        t_p, t_r = float(t_peak_seg.item(i)), float(t_res_seg.item(i))
        w_p, w_r = float(layers_df.at[i, "Peak Disp w_peak (mm)"]) / 1000.0, float(layers_df.at[i, "Residual Disp w_res (mm)"]) / 1000.0
        tau_curve = [calc_shear_stress(wm / 1000.0, t_p, t_r, w_p, w_r)[0] for wm in w_grid_mm]
        ax_ds.plot(w_grid_mm, tau_curve, color=cmap(i % 10), linewidth=2.0, label=f"L{i+1}: {s_type} ({z_top:.2f}-{z_bot:.2f}m) | τ_mob={t_mob_seg.item(i):.1f} kPa")
        ax_ds.scatter([0.5 * (float(w_total_node.item(i)) + float(w_total_node.item(i + 1))) * 1000.0], [float(t_mob_seg.item(i))], color="red", edgecolor="black", s=65, zorder=6)

    ax_ds.scatter([], [], color="red", edgecolor="black", s=65, label="Current Operating Point (Layer Mid-Depth)")
    ax_ds.set_xlabel("Interface Shear Displacement Δx [mm]", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_ds.set_ylabel("Mobilized Shear Stress τ [kPa]", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_ds.set_title("Direct Shear Stress-Displacement Curves by Soil Layer", fontsize=11.5, fontweight="bold", fontname="Times New Roman")
    ax_ds.set_xlim(0.0, max_w_plot)
    ax_ds.set_ylim(bottom=0.0)
    ax_ds.grid(True, linestyle="--", alpha=0.45)
    ax_ds.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    st.pyplot(fig_ds)

    st.markdown("---")
    st.subheader("5. Export Full Hollow Tension Engineering Report to Excel (Print-Ready)")
    if st.button("Prepare & Generate Full Hollow Tension Excel Report (.xlsx)", type="primary"):
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            workbook = writer.book
            prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
            title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})
            summary_rows = (
                ("Analysis Mode", "Hollow Pile - Tension / Uplift (Pure Physics)"),
                ("Pile Material", pile_mat),
                ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
                ("Outer Diameter D_out (m)", f"{D_out:.3f}"),
                ("Wall Thickness t_wall (mm)", f"{t_wall_mm:.1f}"),
                ("Inner Diameter D_in (m)", f"{D_in:.3f}"),
                ("Annular Wall Area A_wall (m²)", f"{A_wall:.4f}"),
                ("Operator-Set Pile Length L (m)", f"{L_pile:.2f}"),
                ("Internal Plug Condition", plug_mode),
                ("Soil Plug Height H_plug (m)", f"{H_plug:.2f}"),
                ("Active Plug Behavior", plug_status_eval),
                ("Evaluation Uplift Load T0 (kN)", f"{t0_eval:,.1f}"),
                ("Pile Wall Self-Weight W_wall (kN)", f"{W_wall_tot:,.1f}"),
                ("Plug Uplift Resistance T_plug (kN)", f"{T_plug_eval:,.1f}"),
                ("Total Head Uplift w0 (mm)", f"{w0_tot_eval:.2f}"),
                ("Peak Uplift Capacity T_ult (kN)", f"{peak_uplift_capacity:,.1f}"),
            )
            pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value")).to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)
            full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
            pd.DataFrame({"Uplift Load T0 (kN)": T0_list, "Total Head Uplift w0 (mm)": w0_tot_list, "Elastic Elongation (mm)": w0_el_list, "Shaft/Toe Slip (mm)": w0_fr_list, "Cumulative Shaft Friction (kN)": cum_fric_list}).to_excel(writer, sheet_name="Uplift Load-Disp Curve", startrow=2, index=False)
            ws_charts = workbook.add_worksheet("Engineering Charts")
            ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_charts.write(1, 0, "Hollow Pile (Tension) Graphical Output", title_fmt)
            for idx_c, (fig_obj, cell_pos, scale_val) in enumerate([(fig_soil, "A4", 0.62), (fig_ls, "J4", 0.62), (fig_comb, "A30", 0.62), (fig_ds, "A56", 0.62)]):
                img_buf = io.BytesIO()
                fig_obj.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
                img_buf.seek(0)
                ws_charts.insert_image(cell_pos, f"chart_ht_{idx_c}.png", {"image_data": img_buf, "x_scale": scale_val, "y_scale": scale_val})
        st.session_state["ht_ready_excel_bytes"] = excel_buffer.getvalue()
        st.success("Hollow Tension Excel Report is ready for download below!")

    if "ht_ready_excel_bytes" in st.session_state:
        st.download_button(label="Download Full Hollow Tension Excel Report (.xlsx)", data=st.session_state["ht_ready_excel_bytes"], file_name=f"Hollow_Tension_Pile_D{D_out}_L{L_pile:.1f}m.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
