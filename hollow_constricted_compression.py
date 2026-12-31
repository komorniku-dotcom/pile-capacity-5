import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Pile Geomechanical Model - Hollow Constricted", layout="wide")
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
    <div class="sub-title">Pile Geomechanical Model — Hollow Pile with Partial Constriction (Compression)</div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")
st.subheader("Select Analysis Workflow Mode")
work_mode = st.radio(
    "Workflow Mode:",
    (
        "Mode 1: Forward Prediction (Lab & Pressuremeter Data)",
        "Mode 2: Field Load Test Comparison & Verification",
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

def get_constricted_geometry(D_out, t_wall, D_open_toe):
    D_in_shaft = max(D_out - 2.0 * t_wall, 0.0)
    D_open_eff = min(max(D_open_toe, 0.0), D_in_shaft)
    A_gross = np.pi * (D_out ** 2) / 4.0
    A_inner_shaft = np.pi * (D_in_shaft ** 2) / 4.0
    A_wall_shaft = max(A_gross - A_inner_shaft, 1e-6)
    A_open_toe = np.pi * (D_open_eff ** 2) / 4.0
    A_toe_bearing = max(A_gross - A_open_toe, 1e-6)
    U_out = np.pi * D_out
    U_in_shaft = np.pi * D_in_shaft
    closure_ratio = (A_toe_bearing / A_gross) * 100.0 if A_gross > 0 else 100.0
    return D_in_shaft, D_open_eff, A_gross, A_wall_shaft, A_open_toe, A_toe_bearing, U_out, U_in_shaft, closure_ratio

def calc_base_unit_stress(w_base_m, base_model_type, A_bearing, B_parab, q_ult_hyp, k_init_hyp, base_table_df):
    if w_base_m <= 1e-9 or A_bearing <= 1e-9:
        return 0.0
    if base_model_type == "Parabolic (B * sqrt(w))":
        return (B_parab * np.sqrt(w_base_m)) / A_bearing
    if base_model_type == "Hyperbolic (Classic Load Test)":
        return w_base_m / ((1.0 / max(k_init_hyp, 1.0)) + (w_base_m / max(q_ult_hyp, 1.0)))
    df_sorted = base_table_df.dropna().sort_values(by="Base Settlement (mm)")
    return float(np.interp(w_base_m * 1000.0, df_sorted["Base Settlement (mm)"].values, df_sorted["Base Load (kN)"].values)) / A_bearing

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
def run_constricted_partial(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, target_P0):
    D_in_shaft, D_open_eff, A_gross, A_wall_shaft, A_open_toe, A_toe_bearing, U_out, U_in_shaft, _ = get_constricted_geometry(
        D_out, t_wall, D_open_toe
    )
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_plug_top = max(L_total - H_plug, 0.0) if (plug_mode == "Open Aperture (Soil Plug)" and D_open_eff > 1e-4) else L_total
    n_s = len(layers_df)

    if target_P0 <= 1e-6:
        return (
            depths, np.zeros(n_s + 1), np.zeros(n_s + 1), np.zeros(n_s + 1), np.zeros(n_s + 1),
            np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s),
            np.zeros(n_s), np.zeros(n_s), ["No Displacement"] * n_s, 0.0, 0.0, "No Base Movement",
        )

    low_w, high_w = 0.0, 0.25
    for _ in range(60):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        P_curr = target_P0
        for idx in range(n_s):
            z_top, z_bot = depths[idx], depths[idx + 1]
            dz_s = max(z_bot - z_top, 0.01)
            plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))

            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            w_bot_est = max(w_curr - (P_curr * dz_s) / (E * A_wall_shaft), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)

            P_next = max(P_curr - (U_out * dz_s * tm + U_in_shaft * plug_len_seg * tm), 0.0)
            P_avg = 0.5 * (P_curr + P_next)
            w_curr = max(w_curr - (P_avg * dz_s) / (E * A_wall_shaft), 0.0)
            P_curr = P_next

        if P_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    w_total_node, P_node = np.zeros(n_s + 1), np.zeros(n_s + 1)
    t_peak_seg, t_res_seg, t_mob_seg = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s)
    F_out_seg, F_in_seg, dw_elastic_seg = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    P_node[0] = target_P0
    for idx in range(n_s):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))

        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        if P_node[idx] <= 1e-6:
            tm, st_txt, f_out, f_in, dw_el = 0.0, "No Displacement", 0.0, 0.0, 0.0
            P_node[idx + 1] = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (P_node[idx] * dz_s) / (E * A_wall_shaft), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)

            f_out_max = U_out * dz_s * tm
            f_in_max = U_in_shaft * plug_len_seg * tm
            f_tot_max = f_out_max + f_in_max

            if P_node[idx] < f_tot_max and f_tot_max > 0:
                ratio = P_node[idx] / f_tot_max
                f_out, f_in, tm = f_out_max * ratio, f_in_max * ratio, tm * ratio
            else:
                f_out, f_in = f_out_max, f_in_max

            P_node[idx + 1] = max(P_node[idx] - (f_out + f_in), 0.0)
            P_avg = 0.5 * (P_node[idx] + P_node[idx + 1])
            dw_el = (P_avg * dz_s) / (E * A_wall_shaft)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx], t_res_seg[idx], t_mob_seg[idx] = t_p, t_r, tm
        F_out_seg[idx], F_in_seg[idx], dw_elastic_seg[idx] = f_out, f_in, dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg + F_in_seg)

    return (
        depths, w_total_node, w_elastic_node, w_fric_node, P_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
        cum_fric_seg, dw_elastic_seg, state_seg, 0.0, 0.0, "No Base Movement",
    )
@st.cache_data(show_spinner=False)
def find_max_constricted_load_zero_base(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug):
    D_in_shaft, D_open_eff, A_gross, A_wall_shaft, A_open_toe, A_toe_bearing, U_out, U_in_shaft, _ = get_constricted_geometry(
        D_out, t_wall, D_open_toe
    )
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_plug_top = max(L_total - H_plug, 0.0) if (plug_mode == "Open Aperture (Soil Plug)" and D_open_eff > 1e-4) else L_total

    max_possible_P = 0.0
    for idx in range(len(layers_df)):
        z_top, z_bot = depths[idx], depths[idx + 1]
        dz_s = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
        max_possible_P += (U_out * dz_s + U_in_shaft * plug_len_seg) * t_p

    if max_possible_P <= 0:
        return 0.0

    low_P, high_P = 0.0, max_possible_P * 1.2
    for _ in range(55):
        mid_P = 0.5 * (low_P + high_P)
        res = run_constricted_partial(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, mid_P)
        if float(res[4][-1]) <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P

    return low_P

def run_constricted_from_base(
    layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, w_base_m, base_model_type, B_parab, q_ult_hyp, k_init_hyp, base_table_df
):
    D_in_shaft, D_open_eff, A_gross, A_wall_shaft, A_open_toe, A_toe_bearing, U_out, U_in_shaft, closure_ratio = get_constricted_geometry(
        D_out, t_wall, D_open_toe
    )
    num_layers = len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_plug_top = max(L_total - H_plug, 0.0) if (plug_mode == "Open Aperture (Soil Plug)" and D_open_eff > 1e-4) else L_total

    w_total_node, w_elastic_node, P_node = np.zeros(num_layers + 1), np.zeros(num_layers + 1), np.zeros(num_layers + 1)
    t_peak_seg, t_res_seg, t_mob_seg = np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers)
    F_out_seg, F_in_seg, dw_elastic_seg = np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers)
    state_seg = [""] * num_layers

    w_total_node[num_layers] = w_base_m
    q_mob = calc_base_unit_stress(w_base_m, base_model_type, A_toe_bearing, B_parab, q_ult_hyp, k_init_hyp, base_table_df)

    if D_open_eff <= 1e-4 or plug_mode == "Closed Plate (100% Sealed)":
        P_base, plug_status, include_inner_friction = A_gross * q_mob, "100% Closed Plate (Full Gross Toe Bearing)", False
    elif plug_mode == "Open Aperture (Unplugged / No Plug Resistance)":
        P_base, plug_status, include_inner_friction = A_toe_bearing * q_mob, f"Unplugged Constricted Ring ({closure_ratio:.1f}% Area Bearing)", False
    else:
        P_constricted_ring, P_gross, F_plug_avail = A_toe_bearing * q_mob, A_gross * q_mob, 0.0
        for i in range(num_layers - 1, -1, -1):
            z_top, z_bot = depths[i], depths[i + 1]
            plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top))
            if plug_len_seg > 0:
                sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
                t_p = sig_h * np.tan(np.radians(layers_df.at[i, "Peak Friction δ_peak (°)"]))
                t_r = sig_h * np.tan(np.radians(layers_df.at[i, "Residual Friction δ_res (°)"]))
                w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
                w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0
                tm_est, _ = calc_shear_stress(w_base_m, t_p, t_r, w_p, w_r)
                F_plug_avail += U_in_shaft * plug_len_seg * tm_est

        if P_constricted_ring + F_plug_avail >= P_gross:
            P_base = P_gross
            plug_status = f"Plugged at Constriction ({closure_ratio:.1f}% Ring + Plug -> Full Gross Bearing)"
            include_inner_friction = False
        else:
            P_base = P_constricted_ring
            plug_status = f"Unplugged Slip ({closure_ratio:.1f}% Constricted Ring + Inner Shaft Shear)"
            include_inner_friction = True

    P_node[num_layers] = P_base
    for i in range(num_layers - 1, -1, -1):
        z_top, z_bot = depths[i], depths[i + 1]
        dz = max(z_bot - z_top, 0.01)
        plug_len_seg = max(0.0, z_bot - max(z_top, z_plug_top)) if include_inner_friction else 0.0

        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[i, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(layers_df.at[i, "Residual Friction δ_res (°)"]))
        w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        w_top_est = w_total_node[i + 1] + (P_node[i + 1] * dz) / (E * A_wall_shaft)
        w_mid = 0.5 * (w_total_node[i + 1] + w_top_est)
        t_mob, state = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        F_out = U_out * dz * t_mob
        F_in = U_in_shaft * plug_len_seg * t_mob

        P_node[i] = P_node[i + 1] + F_out + F_in
        P_mean = 0.5 * (P_node[i] + P_node[i + 1])
        dw_el = (P_mean * dz) / (E * A_wall_shaft)
        dw_elastic_seg[i] = dw_el
        w_elastic_node[i] = w_elastic_node[i + 1] + dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el
        t_peak_seg[i], t_res_seg[i], t_mob_seg[i], F_out_seg[i], F_in_seg[i], state_seg[i] = t_p, t_r, t_mob, F_out, F_in, state

    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg + F_in_seg)

    return (
        depths, w_total_node, w_elastic_node, w_fric_node, P_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
        cum_fric_seg, dw_elastic_seg, state_seg, P_base, q_mob, plug_status,
    )

def plot_constricted_pile_cross_section(
    full_soil_df, pile_length_m, D_out, t_wall, D_open_toe, plug_mode, H_plug, P_node, t_mob_seg, state_seg, closure_ratio
):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], pile_length_m)
    D_in_shaft = max(D_out - 2.0 * t_wall, 0.0)
    D_open_eff = min(max(D_open_toe, 0.0), D_in_shaft)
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

    outer_half_w = 0.55
    wall_vis_w = max(0.07, outer_half_w * (2.0 * t_wall / max(D_out, 0.1)))
    inner_half_w = max(outer_half_w - wall_vis_w, 0.14)
    ax.add_patch(patches.Rectangle((-inner_half_w, 0.0), inner_half_w * 2, pile_length_m, facecolor="white", edgecolor="none", zorder=4))

    if plug_mode == "Open Aperture (Soil Plug)" and H_plug > 0 and D_open_eff > 1e-4:
        z_plug_top = max(pile_length_m - H_plug, 0.0)
        ax.add_patch(patches.Rectangle((-inner_half_w, z_plug_top), inner_half_w * 2, pile_length_m - z_plug_top, facecolor="#a6acaf", alpha=0.75, zorder=5))
        ax.text(0, z_plug_top + 0.5 * (pile_length_m - z_plug_top), f"Soil Plug\nH={H_plug:.1f}m", ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1b2631", fontname="Times New Roman", zorder=7)

    ax.add_patch(patches.Rectangle((-outer_half_w, 0.0), wall_vis_w, pile_length_m, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6))
    ax.add_patch(patches.Rectangle((inner_half_w, 0.0), wall_vis_w, pile_length_m, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6))

    plate_h = pile_length_m * 0.045
    open_half_w = inner_half_w * (D_open_eff / max(D_in_shaft, 1e-4))
    flange_w = max(inner_half_w - open_half_w, 0.0)
    if flange_w > 0:
        ax.add_patch(patches.Rectangle((-inner_half_w, pile_length_m - plate_h), flange_w, plate_h, facecolor="#1f618d", edgecolor="#154360", linewidth=1.2, zorder=8))
        ax.add_patch(patches.Rectangle((open_half_w, pile_length_m - plate_h), flange_w, plate_h, facecolor="#1f618d", edgecolor="#154360", linewidth=1.2, zorder=8))

    ax.annotate(f"P0 = {float(P_node.item(0)):,.0f} kN ↓", xy=(0, 0.0), xytext=(0, -max_plot_depth * 0.14), ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#c0392b", fontname="Times New Roman", arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8))
    ax.annotate(f"P_base = {float(P_node.item(-1)):,.0f} kN ({closure_ratio:.0f}% Closed) ↑", xy=(0, pile_length_m), xytext=(0, pile_length_m + max_plot_depth * 0.12), ha="center", va="top", fontsize=9.0, fontweight="bold", color="#117864", fontname="Times New Roman", bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8), arrowprops=dict(facecolor="#117864", edgecolor="#117864", width=2.5, headwidth=8), zorder=9)
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.18, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(f"Constricted Toe (D_out={D_out}m, D_open={D_open_eff:.2f}m, L={pile_length_m:.2f}m)", fontsize=10.2, fontweight="bold", fontname="Times New Roman")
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
        if _k_sb in ("hcc_pile_mat", "hcc_plug_mode", "hcc_base_model", "hcc_pm_mode"):
            st.session_state[_k_sb] = str(_v_sb)
        elif _k_sb == "hcc_E":
            st.session_state[_k_sb] = int(round(float(_v_sb)))
        else:
            st.session_state[_k_sb] = float(_v_sb)

st.sidebar.header("1. Hollow Shaft & Toe Constriction")
if "hcc_pile_mat" not in st.session_state:
    st.session_state["hcc_pile_mat"] = "Rough Steel"
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()), key="hcc_pile_mat")
default_E = MATERIAL_PROPS[pile_mat]["E"]
if "hcc_E" not in st.session_state:
    st.session_state["hcc_E"] = default_E
E = st.sidebar.number_input("Elastic Modulus E (kPa)", step=1000000, key="hcc_E")

if "hcc_D_out" not in st.session_state:
    st.session_state["hcc_D_out"] = 0.6
D_out = st.sidebar.number_input("Outer Diameter D_out (m)", min_value=0.2, max_value=3.0, step=0.05, key="hcc_D_out")
if "hcc_t_wall_mm" not in st.session_state:
    st.session_state["hcc_t_wall_mm"] = 16.0
t_wall_mm = st.sidebar.number_input("Shaft Wall Thickness t_wall (mm)", min_value=2.0, max_value=500.0, step=1.0, key="hcc_t_wall_mm")
t_wall = t_wall_mm / 1000.0
if "hcc_L" not in st.session_state:
    st.session_state["hcc_L"] = 10.0
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=1.0, max_value=100.0, step=0.5, key="hcc_L")

D_in_shaft = max(D_out - 2.0 * t_wall, 0.0)
if "hcc_D_open" not in st.session_state:
    st.session_state["hcc_D_open"] = round(D_in_shaft * 0.55, 3)
D_open_toe = st.sidebar.number_input(
    f"Toe Opening Diameter D_open (m) [Max = {D_in_shaft:.3f} m]:",
    min_value=0.0,
    max_value=float(D_in_shaft),
    step=0.02,
    key="hcc_D_open",
)

D_in_shaft, D_open_eff, A_gross, A_wall_shaft, A_open_toe, A_toe_bearing, U_out, U_in_shaft, closure_ratio = get_constricted_geometry(
    D_out, t_wall, D_open_toe
)
st.sidebar.caption(
    f"D_in = {D_in_shaft:.3f} m | D_open = {D_open_eff:.3f} m | Toe Closure = {closure_ratio:.1f}% (A_bearing = {A_toe_bearing:.4f} m²)"
)

st.sidebar.markdown("---")
st.sidebar.header("2. Internal Soil Plug Condition")
if "hcc_plug_mode" not in st.session_state:
    st.session_state["hcc_plug_mode"] = "Open Aperture (Soil Plug)"
plug_mode = st.sidebar.selectbox(
    "Plug Behavior at Constricted Toe",
    ("Open Aperture (Soil Plug)", "Open Aperture (Unplugged / No Plug Resistance)", "Closed Plate (100% Sealed)"),
    key="hcc_plug_mode",
)
if "hcc_H_plug" not in st.session_state:
    st.session_state["hcc_H_plug"] = min(6.0, float(L_pile))
H_plug = 0.0
if plug_mode == "Open Aperture (Soil Plug)" and D_open_eff > 1e-4:
    H_plug = st.sidebar.number_input("Internal Soil Plug Height H_plug (m from toe):", min_value=0.0, max_value=float(L_pile), step=0.5, key="hcc_H_plug")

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
if "hcc_pm_mode" not in st.session_state:
    st.session_state["hcc_pm_mode"] = "Effective Stress σ'h (kPa) — GWT Already Deducted"
pm_input_mode = st.sidebar.radio(
    "Pressuremeter Column Value Represents:",
    ("Effective Stress σ'h (kPa) — GWT Already Deducted", "Total Pressure P0_total (kPa) — Deduct Groundwater u0"),
    key="hcc_pm_mode",
)
if "hcc_gwt_depth" not in st.session_state:
    st.session_state["hcc_gwt_depth"] = 5.0
gwt_depth_m = 9999.0
if "Total Pressure" in pm_input_mode:
    gwt_depth_m = st.sidebar.number_input("Groundwater Table Depth z_GWT (m):", min_value=0.0, max_value=200.0, step=0.5, key="hcc_gwt_depth")

st.sidebar.markdown("---")
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="hcc_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Physics:</strong><br>
          &bull; <em>Toe Aperture (D<sub>open</sub> &le; D<sub>in</sub>):</em> Solid ring A<sub>solid</sub> = (&pi;/4)(D<sub>out</sub><sup>2</sup>&minus;D<sub>open</sub><sup>2</sup>) bears directly on soil.<br>
          &bull; <em>Plug Check:</em> Locks when ring bearing + inner plug friction &ge; gross bearing.<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Enter <em>D<sub>out</sub></em>, <em>t<sub>wall</sub></em> (mm), and toe aperture diameter <em>D<sub>open</sub></em>.<br>
          2. Set plug height <em>H<sub>plug</sub></em> and base bearing parameters.<br>
          3. Use <em>Mode 3</em> to calibrate site parameters from load tests.
        </div>
        """,
        unsafe_allow_html=True,
    )

if "hcc_layers_df" not in st.session_state:
    st.session_state["hcc_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)



st.sidebar.markdown("---")
st.sidebar.header("3. Base Bearing Model & Load Range")
if "hcc_P_max" not in st.session_state:
    st.session_state["hcc_P_max"] = 4500.0
P_max_user = st.sidebar.number_input("Max Head Load P_max (kN):", min_value=100.0, max_value=50000.0, step=100.0, key="hcc_P_max")

if "hcc_base_model" not in st.session_state:
    st.session_state["hcc_base_model"] = "Hyperbolic (Classic Load Test)"
base_model_type = st.sidebar.radio("Base Resistance Model:", ("Hyperbolic (Classic Load Test)", "Parabolic (B * sqrt(w))", "Custom Load Test Table"), key="hcc_base_model")

if "hcc_q_ult" not in st.session_state:
    st.session_state["hcc_q_ult"] = 5000.0
if "hcc_k_init" not in st.session_state:
    st.session_state["hcc_k_init"] = 200000.0
if "hcc_B_parab" not in st.session_state:
    st.session_state["hcc_B_parab"] = 1500.0

B_parab, q_ult_hyp, k_init_hyp = st.session_state["hcc_B_parab"], st.session_state["hcc_q_ult"], st.session_state["hcc_k_init"]
default_base_table = pd.DataFrame.from_records(((0.0, 0.0), (2.0, 220.0), (5.0, 460.0), (10.0, 750.0), (20.0, 1080.0), (40.0, 1380.0), (80.0, 1550.0)), columns=("Base Settlement (mm)", "Base Load (kN)"))

if base_model_type == "Hyperbolic (Classic Load Test)":
    q_ult_hyp = st.sidebar.number_input("Ultimate Base Stress q_ult (kPa)", key="hcc_q_ult", step=250.0)
    k_init_hyp = st.sidebar.number_input("Initial Base Stiffness k_init (kPa/m)", key="hcc_k_init", step=10000.0)
elif base_model_type == "Parabolic (B * sqrt(w))":
    B_parab = st.sidebar.number_input("Parabolic Base Factor B (kN/m^0.5)", key="hcc_B_parab", step=100.0)
else:
    st.sidebar.write("Edit Base Load Test Table:")
    default_base_table = st.sidebar.data_editor(default_base_table, num_rows="dynamic", hide_index=True)

st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("hcc_layers_df", pile_mat, project_prefix="hcc")
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["hcc_layers_df"].copy()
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
        st.session_state["hcc_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["hcc_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["hcc_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["hcc_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
        st.rerun()

st.caption(f"Operator-set Pile Length L = {L_pile:.2f} m. Edit layers freely below — the model pauses until you click 'Apply Soil Profile & Run Analysis'.")

ed_ver = st.session_state.get("hcc_editor_ver", 0)
table_height_px = max(220, int(36 * (len(st.session_state["hcc_layers_df"]) + 2)))
with st.form("hcc_soil_profile_form", clear_on_submit=False):
    edited_df = st.data_editor(
        st.session_state["hcc_layers_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        height=table_height_px,
        key=f"hcc_soil_editor_{ed_ver}",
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["hcc_layers_df"], pile_mat)
    st.session_state["hcc_layers_df"] = synced_df
    st.rerun()


raw_input_soil_df = st.session_state["hcc_layers_df"].copy().reset_index(drop=True)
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
if "hcc_field_test_df" not in st.session_state:
    st.session_state["hcc_field_test_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (500.0, 1.4), (1000.0, 3.8), (1500.0, 8.2), (2000.0, 16.5)),
        columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"),
    )

if "hcc_multi_stage_sensors_df" not in st.session_state:
    st.session_state["hcc_multi_stage_sensors_df"] = pd.DataFrame.from_records(
        (
            (500.0, 2.0, 420.0, 0.22),
            (500.0, 5.0, 270.0, 0.40),
            (500.0, 8.0, 130.0, 0.55),
            (1000.0, 2.0, 880.0, 0.48),
            (1000.0, 5.0, 610.0, 0.85),
            (1000.0, 8.0, 320.0, 1.15),
        ),
        columns=(
            "Test Load P0 (kN)",
            "Sensor Depth z (m)",
            "Axial Measurement P(z) / σ_wall(z) / ε(z)",
            "Measured Disp (mm)",
        ),
    )

sg_input_mode = "Measured Axial Force P(z) [kN]"
tt_ref_mode = "Relative to Pile Head: Δw = w0 - w(z) [mm]"
active_sg_df = pd.DataFrame(columns=("Depth z (m)", "Force P(z) (kN)"))
active_tt_df = pd.DataFrame(columns=("Depth z (m)", "Measured Disp (mm)"))

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"))

elif work_mode == "Mode 2: Field Load Test Comparison & Verification":
    st.markdown("### Field Compression Load Test Data (Head & Depth Instrumentation Verification)")
    st.caption(
        "Type all your numbers freely in the tables below without waiting. "
        "When finished, click 'Apply & Save Field Measurements' once to update all graphs."
    )

    with st.form("hcc_mode2_field_data_form", clear_on_submit=False):
        st.markdown("#### A. Pile Head Load-Settlement Measurements (P0 vs. w0)")
        edited_head_m2 = st.data_editor(
            st.session_state["hcc_field_test_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="hcc_field_editor_mode2_form",
            column_config={
                "Measured Head Load P0 (kN)": st.column_config.NumberColumn("Measured Head Load P0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
                "Measured Head Settlement w0 (mm)": st.column_config.NumberColumn("Measured Head Settlement w0 (mm)", min_value=0.0, step=0.1, format="%.2f"),
            },
        )

        st.markdown("#### B. Multi-Stage Depth Instrumentation (By Exact Field Load P0)")
        m_c1, m_c2 = st.columns(2)
        with m_c1:
            sg_input_mode = st.radio(
                "Axial Sensor Input Unit:",
                (
                    "Measured Axial Force P(z) [kN]",
                    "Measured Wall Stress σ_wall(z) [kPa]",
                    "Measured Micro-Strain ε(z) [με]",
                ),
                horizontal=True,
                key="hcc_sg_unit_radio",
            )
        with m_c2:
            tt_ref_mode = st.radio(
                "Tell-Tale Settlement Datum:",
                (
                    "Relative to Pile Head: Δw = w0 - w(z) [mm]",
                    "Absolute Settlement: w(z) [mm]",
                ),
                horizontal=True,
                key="hcc_tt_ref_radio",
            )

        edited_ms_m2 = st.data_editor(
            st.session_state["hcc_multi_stage_sensors_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="hcc_multi_stage_editor_form",
            column_config={
                "Test Load P0 (kN)": st.column_config.NumberColumn("Test Load P0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
                "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                "Axial Measurement P(z) / σ_wall(z) / ε(z)": st.column_config.NumberColumn("Axial Measurement", min_value=0.0, step=10.0, format="%.2f"),
                "Measured Disp (mm)": st.column_config.NumberColumn("Measured Disp (mm)", min_value=0.0, step=0.05, format="%.2f"),
            },
        )

        submitted_m2 = st.form_submit_button("Apply & Save Field Measurements", type="primary", use_container_width=True)
        if submitted_m2:
            st.session_state["hcc_field_test_df"] = edited_head_m2.copy().reset_index(drop=True)
            st.session_state["hcc_multi_stage_sensors_df"] = edited_ms_m2.copy().reset_index(drop=True)
            st.success("Field measurements saved and applied!")

    field_test_df = st.session_state["hcc_field_test_df"].copy()
    raw_ms = st.session_state["hcc_multi_stage_sensors_df"].copy()
    raw_ms["P0_num"] = pd.to_numeric(raw_ms["Test Load P0 (kN)"], errors="coerce")
    raw_ms["z_num"] = pd.to_numeric(raw_ms["Sensor Depth z (m)"], errors="coerce")
    raw_ms["ax_num"] = pd.to_numeric(raw_ms["Axial Measurement P(z) / σ_wall(z) / ε(z)"], errors="coerce")
    raw_ms["disp_num"] = pd.to_numeric(raw_ms["Measured Disp (mm)"], errors="coerce")
    raw_ms = raw_ms.dropna(subset=["P0_num", "z_num"]).copy()

    if len(raw_ms) > 0:
        if sg_input_mode == "Measured Axial Force P(z) [kN]":
            raw_ms["Force_kN"] = raw_ms["ax_num"]
        elif sg_input_mode == "Measured Wall Stress σ_wall(z) [kPa]":
            raw_ms["Force_kN"] = raw_ms["ax_num"] * A_wall_shaft
        else:
            raw_ms["Force_kN"] = raw_ms["ax_num"] * 1e-6 * E * A_wall_shaft

        st.session_state["hcc_clean_multi_sensors"] = raw_ms.sort_values(["P0_num", "z_num"]).reset_index(drop=True)
        avail_test_loads = sorted(st.session_state["hcc_clean_multi_sensors"]["P0_num"].unique().tolist())
        sel_stage_p0 = st.selectbox(
            "Select Field Test Load Stage for Section 3 Single-Stage Verification:",
            options=avail_test_loads,
            index=len(avail_test_loads) - 1,
            format_func=lambda x: f"P0 = {x:,.1f} kN ({x/10.0:,.1f} ton)",
            key="hcc_sel_stage_p0_box",
        )
        stage_sub = st.session_state["hcc_clean_multi_sensors"][
            np.isclose(st.session_state["hcc_clean_multi_sensors"]["P0_num"], sel_stage_p0)
        ]
        sg_sub = stage_sub.dropna(subset=["Force_kN"])
        if len(sg_sub) > 0:
            active_sg_df = pd.DataFrame({"Depth z (m)": sg_sub["z_num"], "Force P(z) (kN)": sg_sub["Force_kN"]}).reset_index(drop=True)
        tt_sub = stage_sub.dropna(subset=["disp_num"])
        if len(tt_sub) > 0:
            active_tt_df = pd.DataFrame({"Depth z (m)": tt_sub["z_num"], "Measured Disp (mm)": tt_sub["disp_num"]}).reset_index(drop=True)
    else:
        st.session_state["hcc_clean_multi_sensors"] = pd.DataFrame()
else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Constricted Pile Properties)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear laws (δ_peak -> δ_res), "
        "and test pile geometry (D_out, t_wall, D_open, L_test), this module calibrates site-specific lateral stress (λ_σ) "
        "and base resistance (λ_base) against field load test measurements, then saves the calibrated profile for new design piles."
    )
    ba_c1, ba_c2, ba_c3, ba_c4, ba_c5 = st.columns(5)
    with ba_c1:
        D_test_ba = st.number_input("Test D_out (m):", min_value=0.2, max_value=3.0, value=float(D_out), step=0.05)
    with ba_c2:
        t_test_mm_ba = st.number_input("Test t_wall (mm):", min_value=2.0, max_value=500.0, value=float(t_wall_mm), step=1.0)
    with ba_c3:
        D_open_test_ba = st.number_input("Test D_open (m):", min_value=0.0, max_value=3.0, value=float(D_open_toe), step=0.02)
    with ba_c4:
        L_test_ba = st.number_input("Test Length L (m):", min_value=1.0, max_value=100.0, value=float(L_pile), step=0.5)
    with ba_c5:
        cal_base_opt = st.checkbox("Calibrate Base (λ_base)", value=True)

    st.session_state["hcc_field_test_df"] = st.data_editor(
        st.session_state["hcc_field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="hcc_field_editor_mode3",
    )
    field_test_df = st.session_state["hcc_field_test_df"].copy()

    if st.button("Run Constricted Pile Back-Analysis Calibration", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Head Load P0 (kN)"] > 0]
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, L_test_ba)

        if len(clean_ba) == 0 or len(test_layers_ba) == 0:
            st.warning("Please enter at least one positive field load-settlement point and ensure soil layers exist.")
        else:
            with st.spinner("Calibrating site parameters (fast solver)..."):
                p_meas = clean_ba["Measured Head Load P0 (kN)"].values.astype(float)
                w_meas = clean_ba["Measured Head Settlement w0 (mm)"].values.astype(float)
                t_w_m = t_test_mm_ba / 1000.0
                base_sig_orig = test_layers_ba["Initial Pressuremeter σ'h (kPa)"].values.copy()

                def _score_hcc_pair(ls_val, lb_val, p_lim_pre):
                    df_try = test_layers_ba.copy()
                    df_try["Initial Pressuremeter σ'h (kPa)"] = base_sig_orig * ls_val
                    err_sq = 0.0
                    for pm, wm in zip(p_meas, w_meas):
                        if pm <= p_lim_pre:
                            res_p = run_constricted_partial(df_try, E, D_test_ba, t_w_m, D_open_test_ba, plug_mode, H_plug, pm)
                            w_pred = float(res_p[1].item(0) * 1000.0)
                        else:
                            lw, hw = 0.0, 0.12
                            for _ in range(18):
                                mw = 0.5 * (lw + hw)
                                rt = run_constricted_from_base(
                                    df_try, E, D_test_ba, t_w_m, D_open_test_ba, plug_mode, H_plug, mw,
                                    base_model_type, B_parab * lb_val, q_ult_hyp * lb_val, k_init_hyp * lb_val, default_base_table
                                )
                                if float(rt[4].item(0)) < pm:
                                    lw = mw
                                else:
                                    hw = mw
                            rf = run_constricted_from_base(
                                df_try, E, D_test_ba, t_w_m, D_open_test_ba, plug_mode, H_plug, 0.5 * (lw + hw),
                                base_model_type, B_parab * lb_val, q_ult_hyp * lb_val, k_init_hyp * lb_val, default_base_table
                            )
                            p_ach = float(rf[4].item(0))
                            w_pred = float(rf[1].item(0) * 1000.0) + (0.15 * (pm - p_ach) if pm > p_ach + 5.0 else 0.0)
                        err_sq += (w_pred - wm) ** 2
                    return float(np.sqrt(err_sq / len(p_meas)))

                p_lim_1 = find_max_constricted_load_zero_base(
                    test_layers_ba, E, D_test_ba, t_w_m, D_open_test_ba, plug_mode, H_plug
                )
                best_err = _score_hcc_pair(1.0, 1.0, p_lim_1)
                best_lam_s, best_lam_b = 1.0, 1.0
                b_grid = [0.6, 0.8, 1.0, 1.25, 1.6, 2.2] if cal_base_opt else [1.0]

                for ls in [0.6, 0.8, 1.0, 1.25, 1.6, 2.2, 3.0]:
                    df_s = test_layers_ba.copy()
                    df_s["Initial Pressuremeter σ'h (kPa)"] = base_sig_orig * ls
                    p_lim_s = find_max_constricted_load_zero_base(
                        df_s, E, D_test_ba, t_w_m, D_open_test_ba, plug_mode, H_plug
                    )
                    for lb in b_grid:
                        err_v = _score_hcc_pair(float(ls), float(lb), p_lim_s)
                        if err_v < best_err - 1e-4:
                            best_err, best_lam_s, best_lam_b = err_v, float(ls), float(lb)

                cal_full_df = full_soil_df.copy()
                cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (
                    cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s
                ).round(1)
                st.session_state["hcc_ba_result"] = {
                    "lam_s": best_lam_s,
                    "lam_b": best_lam_b,
                    "rmse": best_err,
                    "cal_df": cal_full_df,
                    "D_test": D_test_ba,
                    "L_test": L_test_ba,
                }

    if "hcc_ba_result" in st.session_state:
        ba_res = st.session_state["hcc_ba_result"]
        st.success(
            f"Back-Analysis Complete (Test Pile D_out={ba_res['D_test']}m, L={ba_res['L_test']}m): "
            f"Calibrated Lateral Stress Factor λ_σ = {ba_res['lam_s']:.3f} | "
            f"Base Resistance Factor λ_base = {ba_res['lam_b']:.3f} | "
            f"Fit RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        ba_btn_c1, ba_btn_c2 = st.columns(2)
        with ba_btn_c1:
            if st.button("Save & Apply Calibrated Site Profile (Shaft + Base)", type="primary", use_container_width=True):
                if "hcc_ba_backup_state" not in st.session_state:
                    st.session_state["hcc_ba_backup_state"] = {
                        "layers_df": st.session_state["hcc_layers_df"].copy(),
                        "q_ult": float(st.session_state.get("hcc_q_ult", 5000.0)),
                        "k_init": float(st.session_state.get("hcc_k_init", 200000.0)),
                        "B_parab": float(st.session_state.get("hcc_B_parab", 1500.0)),
                        "pm_mode": str(st.session_state.get("hcc_pm_mode", "Effective Stress σ'h (kPa) — GWT Already Deducted")),
                    }
                lb_val = float(ba_res["lam_b"])
                st.session_state["hcc_layers_df"] = ba_res["cal_df"].copy()
                st.session_state["hcc_editor_ver"] = st.session_state.get("hcc_editor_ver", 0) + 1
                st.session_state["pending_loaded_sidebar"] = {
                    "hcc_q_ult": round(float(st.session_state.get("hcc_q_ult", 5000.0)) * lb_val, 1),
                    "hcc_k_init": round(float(st.session_state.get("hcc_k_init", 200000.0)) * lb_val, 1),
                    "hcc_B_parab": round(float(st.session_state.get("hcc_B_parab", 1500.0)) * lb_val, 1),
                    "hcc_pm_mode": "Effective Stress σ'h (kPa) — GWT Already Deducted",
                }
                st.rerun()
        with ba_btn_c2:
            if "hcc_ba_backup_state" in st.session_state:
                if st.button("Undo Calibration (Restore Original Profile)", use_container_width=True):
                    bk = st.session_state.pop("hcc_ba_backup_state")
                    st.session_state["hcc_layers_df"] = bk["layers_df"].copy()
                    st.session_state["hcc_editor_ver"] = st.session_state.get("hcc_editor_ver", 0) + 1
                    st.session_state["pending_loaded_sidebar"] = {
                        "hcc_q_ult": bk["q_ult"],
                        "hcc_k_init": bk["k_init"],
                        "hcc_B_parab": bk["B_parab"],
                        "hcc_pm_mode": bk["pm_mode"],
                    }
                    st.rerun()


@st.cache_data(show_spinner=False)
def compute_constricted_curve(
    layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, P_max_user, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
):
    P_threshold_zero_toe = find_max_constricted_load_zero_base(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug)
    P0_list, w0_tot_list, w0_el_list, w0_fr_list, Pbase_list, cum_fric_list = [], [], [], [], [], []
    partial_loads = np.linspace(0.0, min(P_threshold_zero_toe, P_max_user), 25) if P_threshold_zero_toe > 0 else []
    for p_val in partial_loads:
        res_p = run_constricted_partial(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, p_val)
        P0_list.append(float(res_p[4].item(0)))
        w0_tot_list.append(float(res_p[1].item(0) * 1000.0))
        w0_el_list.append(float(res_p[2].item(0) * 1000.0))
        w0_fr_list.append(float(res_p[3].item(0) * 1000.0))
        Pbase_list.append(float(res_p[13]))
        cum_fric_list.append(float(res_p[10].item(-1)))

    wb_grid = np.linspace(0.0001, 0.08, 80)
    peak_capacity = max(P0_list) if len(P0_list) > 0 else 0.0
    for wb in wb_grid:
        res_b = run_constricted_from_base(
            layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
        )
        p_curr = float(res_b[4].item(0))
        w_curr_mm = float(res_b[1].item(0) * 1000.0)
        peak_capacity = max(peak_capacity, p_curr)
        P0_list.append(p_curr)
        w0_tot_list.append(w_curr_mm)
        w0_el_list.append(float(res_b[2].item(0) * 1000.0))
        w0_fr_list.append(float(res_b[3].item(0) * 1000.0))
        Pbase_list.append(float(res_b[13]))
        cum_fric_list.append(float(res_b[10].item(-1)))
        if p_curr >= P_max_user and wb > 0.01:
            break

    return P_threshold_zero_toe, peak_capacity, P0_list, w0_tot_list, w0_el_list, w0_fr_list, Pbase_list, cum_fric_list

if len(layers_df) > 0:
    (
        P_threshold_zero_toe,
        peak_capacity,
        P0_list,
        w0_tot_list,
        w0_el_list,
        w0_fr_list,
        Pbase_list,
        cum_fric_list,
    ) = compute_constricted_curve(
        layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, P_max_user, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
    )


    st.markdown("---")
    st.subheader("2. Interactive Constricted Pile Evaluation & Plugging Analysis")

    target_P0 = st.slider(
        "Select Evaluation Head Load P0 (kN):",
        min_value=0.0,
        max_value=float(P_max_user),
        value=min(round(P_threshold_zero_toe * 0.6, 1), float(P_max_user)),
        step=10.0,
    )

    if target_P0 <= P_threshold_zero_toe:
        (
            depths, w_total_node, w_elastic_node, w_fric_node, P_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
            cum_fric_seg, dw_elastic_seg, state_seg, P_base_eval, q_base_eval, plug_status_eval,
        ) = run_constricted_partial(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, target_P0)
    else:
        low_wb, high_wb = 0.0, 0.08
        for _ in range(55):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_constricted_from_base(
                layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, mid_wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
            )
            if float(res_tmp[4].item(0)) < target_P0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb

        (
            depths, w_total_node, w_elastic_node, w_fric_node, P_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_out_seg, F_in_seg,
            cum_fric_seg, dw_elastic_seg, state_seg, P_base_eval, q_base_eval, plug_status_eval,
        ) = run_constricted_from_base(
            layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, 0.5 * (low_wb + high_wb), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
        )

    p0_eval = float(P_node.item(0))
    w0_tot_eval = float(w_total_node.item(0) * 1000.0)
    w0_el_eval = float(w_elastic_node.item(0) * 1000.0)
    w0_fr_eval = float(w_fric_node.item(0) * 1000.0)
    wall_stress_mpa = (p0_eval / A_wall_shaft) / 1000.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Head Load P0", f"{p0_eval:,.1f} kN", f"Wall Stress: {wall_stress_mpa:.1f} MPa")
    m2.metric("Total Head Settlement w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Base Load P_base", f"{P_base_eval:,.1f} kN", f"Toe Closure: {closure_ratio:.1f}%")
    m4.metric("Ultimate Capacity P_ult", f"{peak_capacity:,.1f} kN", f"w_base=0 limit: {P_threshold_zero_toe:,.0f} kN")

    if target_P0 > p0_eval + 5.0:
        st.error(f"Geotechnical Bearing Failure: Requested load ({target_P0:,.0f} kN) exceeds constricted pile capacity ({peak_capacity:,.1f} kN).")

    st.info(
        f"Active Toe State: **{plug_status_eval}** | Elastic Wall Shortening = {w0_el_eval:.2f} mm | Soil/Toe Settlement = {w0_fr_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    with c_vis:
        fig_soil = plot_constricted_pile_cross_section(
            full_soil_df, L_pile, D_out, t_wall, D_open_toe, plug_mode, H_plug, P_node, t_mob_seg, state_seg, closure_ratio
        )
        st.pyplot(fig_soil)

    with c_curve:
        fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
        ax_a.plot(w0_tot_list, P0_list, label="Model: Total Settlement (w_total)", color="#1f497d", linewidth=2.4)
        ax_a.plot(w0_el_list, P0_list, "--", label="Model: Elastic Wall Shortening (w_elastic)", color="#2e75b6")
        ax_a.plot(w0_fr_list, P0_list, "-.", label="Model: Shaft/Toe Slip (w_fric + w_base)", color="#e67e22")

        clean_field = field_test_df.dropna()
        if len(clean_field) > 0:
            ax_a.plot(
                clean_field["Measured Head Settlement w0 (mm)"],
                clean_field["Measured Head Load P0 (kN)"],
                "o-",
                color="#8e44ad",
                linewidth=1.8,
                markersize=6,
                label="Field Load Test (Measured)",
            )

        ax_a.axhline(peak_capacity, color="green", linestyle=":", label=f"Ultimate Capacity ({peak_capacity:.0f} kN)")
        ax_a.scatter([w0_tot_eval], [p0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
        ax_a.set_ylim(0, max(P_max_user, peak_capacity) * 1.08)
        ax_a.set_xlim(0, 50)
        ax_a.set_xlabel("Pile Head Settlement w0 (mm)", fontname="Times New Roman")
        ax_a.set_ylabel("Pile Head Load P0 (kN)", fontname="Times New Roman")
        ax_a.set_title("Constricted Hollow Pile Load-Settlement Curve", fontname="Times New Roman", fontweight="bold")
        ax_a.grid(True, linestyle="--", alpha=0.5)
        ax_a.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_ls)
    st.markdown("---")
    st.subheader("2B. Multi-Stage Simulated Load Test & Depth Instrumentation Comparison")

    clean_ms_df = st.session_state.get("hcc_clean_multi_sensors", pd.DataFrame())
    has_field_depth_stages = (
        work_mode == "Mode 2: Field Load Test Comparison & Verification"
        and isinstance(clean_ms_df, pd.DataFrame)
        and len(clean_ms_df) > 0
    )

    col_sim1, col_sim2 = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Maximum Load for Default 10-Step Simulation (kN):",
            min_value=50.0,
            max_value=50000.0,
            value=float(P_max_user),
            step=100.0,
            key="sim_hcc_max_input",
        )
    with col_sim2:
        if has_field_depth_stages:
            use_exact_field_loads = st.checkbox(
                "Use Exact Field Test Load Stages from Section B Table (Uncheck for 10 Equal Increments)",
                value=True,
                key="hcc_use_exact_field_loads_cb",
            )
        else:
            use_exact_field_loads = False
            st.caption("No depth sensor stages entered in Mode 2 — simulation divides P_max into 10 equal increments.")

    run_10_steps_btn = st.button("Run Multi-Stage Constricted Pile Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn:
        if has_field_depth_stages and use_exact_field_loads:
            field_p_list = sorted(clean_ms_df["P0_num"].unique().tolist())
            step_loads = np.array([0.0] + [p for p in field_p_list if p > 0.0], dtype=float)
        else:
            step_loads = np.linspace(0.0, sim_max_load, 11)

        sim_records = []
        step_profiles = []

        for step_idx, p_req in enumerate(step_loads):
            if p_req <= P_threshold_zero_toe:
                res_s = run_constricted_partial(layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, p_req)
                failed_step = False
            else:
                low_wb, high_wb = 0.0, 0.08
                for _ in range(45):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_constricted_from_base(
                        layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, mid_wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                    )
                    if float(res_tmp[4].item(0)) < p_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_constricted_from_base(
                    layers_df, E, D_out, t_wall, D_open_toe, plug_mode, H_plug, 0.5 * (low_wb + high_wb), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                )
                failed_step = p_req > float(res_s[4].item(0)) + 5.0

            d_s, wt_s, we_s, wf_s, Pn_s = res_s[0], res_s[1], res_s[2], res_s[3], res_s[4]
            p_act = float(Pn_s.item(0))
            wt_mm = float(wt_s.item(0) * 1000.0)
            we_mm = float(we_s.item(0) * 1000.0)
            st_msg = "OK (Partial)" if p_req <= P_threshold_zero_toe else ("Failure!" if failed_step else str(res_s[15]))

            sim_records.append({
                "Step": step_idx,
                "Target Load (kN)": round(float(p_req), 1),
                "Achieved Load P0 (kN)": round(p_act, 1),
                "Head Settlement w0 (mm)": round(wt_mm, 2),
                "Elastic Shortening (mm)": round(we_mm, 2),
                "Base Load P_base (kN)": round(float(res_s[13]), 1),
                "Status / Toe State": st_msg,
            })

            if not failed_step:
                step_profiles.append({
                    "step": step_idx,
                    "P0": p_act,
                    "w0_mm": wt_mm,
                    "depths": d_s,
                    "w_mm": wt_s * 1000.0,
                    "sigma_wall_kPa": Pn_s / A_wall_shaft,
                    "P_kN": Pn_s,
                })

        st.session_state["sim_hcc10_df"] = pd.DataFrame(sim_records)
        st.session_state["sim_hcc10_profiles"] = step_profiles

    if "sim_hcc10_df" in st.session_state:
        sim_hcc10_df = st.session_state["sim_hcc10_df"]
        step_profiles = st.session_state.get("sim_hcc10_profiles", [])
        st.dataframe(sim_hcc10_df, use_container_width=True, hide_index=True)

        env_pts = [(p, w) for p, w in zip(P0_list, w0_tot_list) if not (p == 0 and w > 0) and not (w == 0 and p > 0)]
        fig_10, ax_10 = plt.subplots(figsize=(8.6, 4.6))
        ax_10.plot([x[0] for x in env_pts], [x[1] for x in env_pts], color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Model Envelope (Continuous)")
        ax_10.plot(
            sim_hcc10_df["Achieved Load P0 (kN)"],
            sim_hcc10_df["Head Settlement w0 (mm)"],
            "s-",
            color="#d35400",
            linewidth=2.4,
            markersize=7,
            label="Simulated Load Stages (Model)",
        )
        if len(clean_field) > 0:
            ax_10.plot(
                clean_field["Measured Head Load P0 (kN)"],
                clean_field["Measured Head Settlement w0 (mm)"],
                "o-",
                color="#8e44ad",
                linewidth=2.2,
                markersize=6.5,
                label="Field Load Test (Measured)",
            )
        max_y_10 = max(float(sim_hcc10_df["Head Settlement w0 (mm)"].max()) * 1.15, 60.0)
        ax_10.set_ylim(max_y_10, 0)
        ax_10.set_xlim(0, max(float(sim_hcc10_df["Achieved Load P0 (kN)"].max()) * 1.15, 200.0))
        ax_10.set_xlabel("Pile Head Load P0 (kN)", fontsize=10.5, fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Pile Head Settlement w0 (mm)", fontsize=10.5, fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("Multi-Stage Simulated Constricted Pile Load Test vs. Field Data", fontsize=12, fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=8.5, loc="lower left", frameon=True)
        plt.tight_layout()
        st.pyplot(fig_10, use_container_width=False)
        fig_10_for_excel = fig_10

        if len(step_profiles) > 0:
            st.markdown("#### Depth Profiles Across Load Stages (Model Curves vs. Measured Field Points)")
            stage_filter_opt = ["Show All Load Stages"] + [
                f"Stage {p['step']}: P0 = {p['P0']:,.1f} kN ({p['P0']/10.0:,.1f} ton)"
                for p in step_profiles if p["P0"] > 0
            ]
            selected_stage_view = st.selectbox(
                "Filter Depth Profile Comparison by Load Stage:",
                options=stage_filter_opt,
                index=0,
                key="hcc_stage_filter_view",
            )

            col_10w, col_10s = st.columns(2)
            cmap_steps = plt.get_cmap("tab10")

            with col_10w:
                fig_10w, ax_10w = plt.subplots(figsize=(6.0, 5.0))
                for idx_p, prof in enumerate(step_profiles):
                    lbl_s = f"Stage {prof['step']}: P0 = {prof['P0']:,.1f} kN ({prof['P0']/10.0:,.1f} ton)"
                    if selected_stage_view != "Show All Load Stages" and lbl_s != selected_stage_view:
                        continue
                    col_c = cmap_steps(idx_p % 10)
                    ax_10w.plot(prof["w_mm"], prof["depths"], marker="o", markersize=4.5, linewidth=1.8, color=col_c, label=f"Model: P0={prof['P0']:.0f} kN")
                    if has_field_depth_stages:
                        sub_f = clean_ms_df[np.isclose(clean_ms_df["P0_num"], prof["P0"], atol=1.0)].dropna(subset=["disp_num"])
                        if len(sub_f) > 0:
                            raw_d_vals = sub_f["disp_num"].values.astype(float)
                            if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]":
                                w_head_ref = prof["w0_mm"]
                                if len(clean_field) > 0:
                                    match_h = clean_field[np.isclose(clean_field["Measured Head Load P0 (kN)"], prof["P0"], atol=1.0)]
                                    if len(match_h) > 0:
                                        w_head_ref = float(match_h["Measured Head Settlement w0 (mm)"].iloc[0])
                                w_plot_meas = np.maximum(w_head_ref - raw_d_vals, 0.0)
                            else:
                                w_plot_meas = raw_d_vals
                            ax_10w.scatter(w_plot_meas, sub_f["z_num"].values, marker="D", s=55, color=col_c, edgecolor="black", zorder=8, label=f"Measured: P0={prof['P0']:.0f} kN")

                ax_10w.invert_yaxis()
                ax_10w.set_xlabel("Axial Displacement w(z) [mm]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_title("Displacement Along Constricted Pile (Model vs. Field)", fontweight="bold", fontname="Times New Roman")
                ax_10w.grid(True, linestyle="--", alpha=0.5)
                ax_10w.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5, framealpha=0.95)
                plt.tight_layout()
                st.pyplot(fig_10w, use_container_width=False)
                fig_10w_for_excel = fig_10w

            with col_10s:
                fig_10s, ax_10s = plt.subplots(figsize=(6.0, 5.0))
                for idx_p, prof in enumerate(step_profiles):
                    lbl_s = f"Stage {prof['step']}: P0 = {prof['P0']:,.1f} kN ({prof['P0']/10.0:,.1f} ton)"
                    if selected_stage_view != "Show All Load Stages" and lbl_s != selected_stage_view:
                        continue
                    col_c = cmap_steps(idx_p % 10)
                    ax_10s.plot(prof["P_kN"], prof["depths"], marker="^", markersize=4.5, linewidth=1.8, color=col_c, label=f"Model: P0={prof['P0']:.0f} kN")
                    if has_field_depth_stages:
                        sub_s = clean_ms_df[np.isclose(clean_ms_df["P0_num"], prof["P0"], atol=1.0)].dropna(subset=["Force_kN"])
                        if len(sub_s) > 0:
                            ax_10s.scatter(sub_s["Force_kN"].values, sub_s["z_num"].values, marker="s", s=55, color=col_c, edgecolor="black", zorder=8, label=f"Measured: P0={prof['P0']:.0f} kN")

                ax_10s.invert_yaxis()
                ax_10s.set_xlabel("Axial Force P(z) [kN]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_title("Axial Force Along Constricted Pile (Model vs. Field)", fontweight="bold", fontname="Times New Roman")
                ax_10s.grid(True, linestyle="--", alpha=0.5)
                ax_10s.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5, framealpha=0.95)
                plt.tight_layout()
                st.pyplot(fig_10s, use_container_width=False)
                fig_10s_for_excel = fig_10s

    st.subheader("3. Combined Depth Profile: Axial Load & Settlement Along Constricted Pile")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.2))

    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        bg_col = SOIL_COLORS.get(s_type, "#f2f4f4")
        ax_load.axhspan(z_top, z_bot, facecolor=bg_col, alpha=0.35)
        if z_bot - z_top >= 0.35:
            ax_load.text(max(float(P_node.item(0)) * 0.02, 5.0), 0.5 * (z_top + z_bot), f"{s_type} (τ={t_mob_seg.item(i):.1f} kPa | F_in={F_in_seg.item(i):.0f} kN)", va="center", ha="left", fontsize=8, color="#2c3e50", alpha=0.85, fontname="Times New Roman")

    line1 = ax_load.plot(P_node, depths, marker="s", markersize=7, linewidth=2.6, color="#c0392b", label="Model: Axial Load P(z) [kN]")
    max_p_plot = max(float(P_node.item(0)) * 1.15, 50.0)
    max_w_plot_top = max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0)

    rmse_messages = []
    if work_mode == "Mode 2: Field Load Test Comparison & Verification" and len(active_sg_df) > 0:
        z_sg, p_sg = active_sg_df["Depth z (m)"].values.astype(float), active_sg_df["Force P(z) (kN)"].values.astype(float)
        rmse_p = float(np.sqrt(np.mean((np.interp(z_sg, depths, P_node) - p_sg) ** 2)))
        rmse_messages.append(f"Strain Gauge Axial Force RMSE = {rmse_p:.1f} kN ({len(z_sg)} sensors)")
        max_p_plot = max(max_p_plot, float(np.max(p_sg)) * 1.15)
        line1 = line1 + ax_load.plot(p_sg, z_sg, "v--", markersize=8, markerfacecolor="#f1c40f", markeredgecolor="#4a235a", color="#6c3483", linewidth=1.8, zorder=7, label="Measured: Strain Gauges P(z) [kN]")

    ax_load.set_xlabel("Axial Load Along Constricted Pile P(z) [kN]", color="#c0392b", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_load.tick_params(axis="x", labelcolor="#c0392b")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max_p_plot)
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Model: Settlement w(z) [mm]")

    if work_mode == "Mode 2: Field Load Test Comparison & Verification" and len(active_tt_df) > 0:
        z_tt, raw_w_tt = active_tt_df["Depth z (m)"].values.astype(float), active_tt_df["Measured Disp (mm)"].values.astype(float)
        w_abs_tt = np.maximum(w0_tot_eval - raw_w_tt, 0.0) if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]" else raw_w_tt
        rmse_w = float(np.sqrt(np.mean((np.interp(z_tt, depths, w_total_node * 1000.0) - w_abs_tt) ** 2)))
        rmse_messages.append(f"Tell-Tale Depth Settlement RMSE = {rmse_w:.2f} mm ({len(z_tt)} sensors)")
        max_w_plot_top = max(max_w_plot_top, float(np.max(w_abs_tt)) * 1.15)
        line2 = line2 + ax_disp.plot(w_abs_tt, z_tt, "D:", markersize=7.5, markerfacecolor="#2ecc71", markeredgecolor="#154360", color="#117864", linewidth=1.8, zorder=7, label="Measured: Tell-Tales w(z) [mm]")

    ax_disp.set_xlabel("Settlement Along Constricted Pile w(z) [mm]", color="#1f497d", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")
    ax_disp.set_xlim(0.0, max_w_plot_top)
    ax_load.legend(line1 + line2, [l.get_label() for l in (line1 + line2)], loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5)
    ax_load.set_title(f"Constricted Pile Load Transfer & Settlement (P0 = {p0_eval:,.1f} kN | P_base = {P_base_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)", fontsize=11, fontweight="bold", fontname="Times New Roman", pad=14)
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
    st.subheader("5. Export Full Constricted Pile Engineering Report to Excel (Print-Ready)")
    if st.button("Prepare & Generate Full Constricted Pile Excel Report (.xlsx)", type="primary"):
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            workbook = writer.book
            prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
            title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})
            summary_rows = (
                ("Analysis Mode", "Hollow Pile with Partial Constriction (Compression)"),
                ("Pile Material", pile_mat),
                ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
                ("Outer Diameter D_out (m)", f"{D_out:.3f}"),
                ("Shaft Wall Thickness t_wall (mm)", f"{t_wall_mm:.1f}"),
                ("Inner Shaft Diameter D_in (m)", f"{D_in_shaft:.3f}"),
                ("Toe Opening Diameter D_open (m)", f"{D_open_eff:.3f}"),
                ("Toe Closure Ratio (%)", f"{closure_ratio:.1f}%"),
                ("Effective Toe Bearing Area (m²)", f"{A_toe_bearing:.4f}"),
                ("Operator-Set Pile Length L (m)", f"{L_pile:.2f}"),
                ("Active Toe / Plug State", plug_status_eval),
                ("Evaluation Head Load P0 (kN)", f"{p0_eval:,.1f}"),
                ("Mobilized Base Load P_base (kN)", f"{P_base_eval:,.1f}"),
                ("Total Head Settlement w0 (mm)", f"{w0_tot_eval:.2f}"),
                ("Ultimate Capacity P_ult (kN)", f"{peak_capacity:,.1f}"),
            )
            pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value")).to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)
            full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
            pd.DataFrame({"Head Load P0 (kN)": P0_list, "Total Head Settlement w0 (mm)": w0_tot_list, "Elastic Shortening (mm)": w0_el_list, "Shaft/Toe Slip (mm)": w0_fr_list, "Base Load P_base (kN)": Pbase_list, "Cumulative Shaft Friction (kN)": cum_fric_list}).to_excel(writer, sheet_name="Load-Settlement Curve", startrow=2, index=False)
            ws_charts = workbook.add_worksheet("Engineering Charts")
            ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_charts.write(1, 0, "Constricted Hollow Pile Graphical Output", title_fmt)
            for idx_c, (fig_obj, cell_pos, scale_val) in enumerate([(fig_soil, "A4", 0.62), (fig_ls, "J4", 0.62), (fig_comb, "A30", 0.62), (fig_ds, "A56", 0.62)]):
                img_buf = io.BytesIO()
                fig_obj.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
                img_buf.seek(0)
                ws_charts.insert_image(cell_pos, f"chart_hcc_{idx_c}.png", {"image_data": img_buf, "x_scale": scale_val, "y_scale": scale_val})
        st.session_state["hcc_ready_excel_bytes"] = excel_buffer.getvalue()
        st.success("Constricted Pile Excel Report is ready for download below!")

    if "hcc_ready_excel_bytes" in st.session_state:
        st.download_button(label="Download Full Constricted Pile Excel Report (.xlsx)", data=st.session_state["hcc_ready_excel_bytes"], file_name=f"Hollow_Constricted_Pile_D{D_out}_L{L_pile:.1f}m.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
