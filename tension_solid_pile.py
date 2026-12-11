import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Pile Geomechanical Model - Solid Tension", layout="wide")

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
    <div class="sub-title">Pile Geomechanical Model — Solid Tension / Uplift Pile &amp; Load Test</div>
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
        return {"tau": 0.0, "state": "No Displacement"}
    if w <= w_p:
        return {"tau": (t_peak / w_p) * w, "state": "Elastic"}
    if w <= w_r:
        slope = (t_peak - t_res) / max((w_r - w_p), 1e-6)
        return {"tau": t_peak - slope * (w - w_p), "state": "Softening"}
    return {"tau": t_res, "state": "Residual"}


def slice_layers_to_pile_length(raw_layers_df, L_pile):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= L_pile - 1e-6:
            break
        if z_bot > L_pile + 1e-6:
            row["Bottom Depth (m)"] = round(L_pile, 3)
            row["Layer Thickness (m)"] = round(L_pile - z_prev, 3)
            rows.append(row)
            z_prev = L_pile
            break
        row["Layer Thickness (m)"] = round(z_bot - z_prev, 3)
        rows.append(row)
        z_prev = z_bot

    if len(rows) > 0 and z_prev < L_pile - 1e-6:
        ext_row = rows[-1].copy()
        ext_row["Layer Thickness (m)"] = round(L_pile - z_prev, 3)
        ext_row["Bottom Depth (m)"] = round(L_pile, 3)
        rows.append(ext_row)

    return pd.DataFrame(rows).reset_index(drop=True)


def run_tension_model_partial_load(layers_df, E, D, gamma_pile, f_tension_opt, target_T0):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)

    if target_T0 <= 1e-6:
        return {
            "depths": depths,
            "w_total": np.zeros(n_s + 1),
            "w_elastic": np.zeros(n_s + 1),
            "w_fric": np.zeros(n_s + 1),
            "T_node": np.zeros(n_s + 1),
            "t_peak": np.zeros(n_s),
            "t_res": np.zeros(n_s),
            "t_mob": np.zeros(n_s),
            "F_fric": np.zeros(n_s),
            "cum_fric": np.zeros(n_s),
            "dw_el": np.zeros(n_s),
            "W_seg": np.zeros(n_s),
            "state": ["No Displacement"] * n_s,
        }

    low_w, high_w = 0.0, 0.25
    for _ in range(65):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        T_curr = target_T0
        for idx in range(n_s):
            dz_s = max(depths[idx + 1] - depths[idx], 0.01)
            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_tension_opt
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            dW = gamma_pile * A * dz_s
            w_bot_est = max(w_curr - (T_curr * dz_s) / (E * A), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)["tau"]
            ff = U * dz_s * tm
            T_next = max(T_curr - ff - dW, 0.0)
            T_avg = 0.5 * (T_curr + T_next)
            w_curr = max(w_curr - (T_avg * dz_s) / (E * A), 0.0)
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
    F_fric_seg = np.zeros(n_s)
    W_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node.put(0, 0.5 * (low_w + high_w))
    T_node.put(0, target_T0)
    for idx in range(n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"])) * f_tension_opt
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0
        dW = gamma_pile * A * dz_s

        if T_node.item(idx) <= 1e-6:
            tm, st_txt = 0.0, "No Displacement"
            ff = 0.0
            T_node.put(idx + 1, 0.0)
            dw_el = 0.0
            w_total_node.put(idx + 1, 0.0)
        else:
            w_bot_est = max(w_total_node.item(idx) - (T_node.item(idx) * dz_s) / (E * A), 0.0)
            w_mid = 0.5 * (w_total_node.item(idx) + w_bot_est)
            sh_res = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            tm = sh_res["tau"]
            st_txt = sh_res["state"]
            ff_max = U * dz_s * tm
            rem_after_w = max(T_node.item(idx) - dW, 0.0)
            ff = min(rem_after_w, ff_max)
            if ff < ff_max and rem_after_w > 0:
                tm = ff / (U * dz_s)
            elif rem_after_w == 0:
                tm = 0.0
                st_txt = "Self-Weight Only"
            T_node.put(idx + 1, max(T_node.item(idx) - ff - dW, 0.0))
            T_avg = 0.5 * (T_node.item(idx) + T_node.item(idx + 1))
            dw_el = (T_avg * dz_s) / (E * A)
            w_total_node.put(idx + 1, max(w_total_node.item(idx) - dw_el, 0.0))

        t_peak_seg.put(idx, t_p)
        t_res_seg.put(idx, t_r)
        t_mob_seg.put(idx, tm)
        F_fric_seg.put(idx, ff)
        W_seg.put(idx, dW)
        dw_elastic_seg.put(idx, dw_el)
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_fric_seg)

    return {
        "depths": depths,
        "w_total": w_total_node,
        "w_elastic": w_elastic_node,
        "w_fric": w_fric_node,
        "T_node": T_node,
        "t_peak": t_peak_seg,
        "t_res": t_res_seg,
        "t_mob": t_mob_seg,
        "F_fric": F_fric_seg,
        "cum_fric": cum_fric_seg,
        "dw_el": dw_elastic_seg,
        "W_seg": W_seg,
        "state": state_seg,
    }


def find_max_uplift_at_zero_base_disp(layers_df, E, D, gamma_pile, f_tension_opt):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)

    max_possible_T = 0.0
    for idx in range(n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) * f_tension_opt
        max_possible_T += U * dz_s * t_p + gamma_pile * A * dz_s

    if max_possible_T <= 0:
        return 0.0

    low_T, high_T = 0.0, max_possible_T * 1.2
    for _ in range(60):
        mid_T = 0.5 * (low_T + high_T)
        res = run_tension_model_partial_load(layers_df, E, D, gamma_pile, f_tension_opt, mid_T)
        if float(res["T_node"].item(-1)) <= 1e-3:
            low_T = mid_T
        else:
            high_T = mid_T

    return low_T


def run_tension_model_from_base(layers_df, E, D, gamma_pile, f_tension_opt, w_base_up_m):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    num_layers = len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()

    w_total_node = np.zeros(num_layers + 1)
    w_elastic_node = np.zeros(num_layers + 1)
    T_node = np.zeros(num_layers + 1)

    t_peak_seg = np.zeros(num_layers)
    t_res_seg = np.zeros(num_layers)
    t_mob_seg = np.zeros(num_layers)
    F_fric_seg = np.zeros(num_layers)
    W_seg = np.zeros(num_layers)
    dw_elastic_seg = np.zeros(num_layers)
    state_seg = [""] * num_layers

    w_total_node.put(num_layers, w_base_up_m)
    w_elastic_node.put(num_layers, 0.0)
    T_node.put(num_layers, 0.0)

    for i in range(num_layers - 1, -1, -1):
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        d_peak = layers_df.at[i, "Peak Friction δ_peak (°)"]
        w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        d_res = layers_df.at[i, "Residual Friction δ_res (°)"]
        w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        t_p = sig_h * np.tan(np.radians(d_peak)) * f_tension_opt
        t_r = sig_h * np.tan(np.radians(d_res)) * f_tension_opt
        dW = gamma_pile * A * dz

        w_top_est = w_total_node.item(i + 1) + (T_node.item(i + 1) * dz) / (E * A)
        w_mid = 0.5 * (w_total_node.item(i + 1) + w_top_est)

        sh_res = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        t_mob = sh_res["tau"]
        state = sh_res["state"]
        F_fric = U * dz * t_mob

        T_node.put(i, T_node.item(i + 1) + F_fric + dW)
        T_mean = 0.5 * (T_node.item(i) + T_node.item(i + 1))

        dw_el = (T_mean * dz) / (E * A)
        dw_elastic_seg.put(i, dw_el)
        w_elastic_node.put(i, w_elastic_node.item(i + 1) + dw_el)
        w_total_node.put(i, w_total_node.item(i + 1) + dw_el)

        t_peak_seg.put(i, t_p)
        t_res_seg.put(i, t_r)
        t_mob_seg.put(i, t_mob)
        F_fric_seg.put(i, F_fric)
        W_seg.put(i, dW)
        state_seg[i] = state

    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_fric_seg)

    return {
        "depths": depths,
        "w_total": w_total_node,
        "w_elastic": w_elastic_node,
        "w_fric": w_fric_node,
        "T_node": T_node,
        "t_peak": t_peak_seg,
        "t_res": t_res_seg,
        "t_mob": t_mob_seg,
        "F_fric": F_fric_seg,
        "cum_fric": cum_fric_seg,
        "dw_el": dw_elastic_seg,
        "W_seg": W_seg,
        "state": state_seg,
    }


def plot_tension_pile_cross_section(full_soil_df, pile_length_m, D, T_node, t_mob_seg, state_seg, total_weight_kn):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], pile_length_m)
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

        rect_soil = patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.9)
        ax.add_patch(rect_soil)

        if dz >= 0.35:
            z_mid = 0.5 * (z_top + z_bot)
            ax.text(
                -2.85,
                z_mid,
                f"{s_type}\nσ'h = {sig_h:.0f} kPa",
                va="center",
                ha="left",
                fontsize=8.5,
                fontweight="bold",
                color="#2c3e50",
                fontname="Times New Roman",
            )
            if z_top < pile_length_m - 1e-4:
                seg_idx = min(i, len(t_mob_seg) - 1)
                ax.text(
                    2.85,
                    z_mid,
                    f"τ = {t_mob_seg.item(seg_idx):.1f} kPa\n[{state_seg[seg_idx]}]",
                    va="center",
                    ha="right",
                    fontsize=8,
                    color="#1a5276",
                    fontname="Times New Roman",
                )
            else:
                ax.text(
                    2.85,
                    z_mid,
                    "[Below Pile Toe]",
                    va="center",
                    ha="right",
                    fontsize=8,
                    color="#7f8c8d",
                    fontname="Times New Roman",
                )
    pile_half_w = 0.45
    rect_pile = patches.Rectangle(
        (-pile_half_w, 0.0), pile_half_w * 2, pile_length_m, facecolor="#7f8c8d", edgecolor="#2c3e50", linewidth=2, zorder=4
    )
    ax.add_patch(rect_pile)

    t_head_val = float(T_node.item(0))
    ax.annotate(
        f"T0 (Uplift) = {t_head_val:,.0f} kN ↑",
        xy=(0, -max_plot_depth * 0.14),
        xytext=(0, 0.0),
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#c0392b",
        fontname="Times New Roman",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8),
    )

    ax.annotate(
        f"T_base = 0 kN | Self-Weight W = {total_weight_kn:,.1f} kN ↓",
        xy=(0, pile_length_m + max_plot_depth * 0.12),
        xytext=(0, pile_length_m),
        ha="center",
        va="bottom",
        fontsize=8.5,
        fontweight="bold",
        color="#117864",
        fontname="Times New Roman",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.8),
        arrowprops=dict(facecolor="#117864", edgecolor="#117864", width=2, headwidth=7),
        zorder=6,
    )

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.18, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(f"Tension Pile Cross-Section (D = {D}m, L = {pile_length_m:.2f}m)", fontsize=11, fontweight="bold", fontname="Times New Roman")

    plt.tight_layout()
    return fig


def sync_depths_and_thickness(df, prev_df=None, pile_mat="Concrete"):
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


st.sidebar.header("1. Pile Properties & Density")
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()))
default_E = MATERIAL_PROPS[pile_mat]["E"]
default_gamma = MATERIAL_PROPS[pile_mat]["gamma"]
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)
gamma_pile = st.sidebar.number_input("Unit Weight γ_pile (kN/m³)", min_value=0.0, max_value=120.0, value=float(default_gamma), step=0.5)
D = st.sidebar.number_input("Pile Diameter D (m)", min_value=0.2, max_value=3.0, value=0.6, step=0.05)
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=1.0, max_value=100.0, value=10.0, step=0.5)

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
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="st_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Equations:</strong><br>
          &bull; <em>Uplift Equilibrium:</em> T(z+&Delta;z) = T(z) &minus; U&middot;&Delta;z&middot;&tau;(w) &minus; &Delta;W<sub>pile</sub><br>
          &bull; <em>Self-Weight:</em> &Delta;W<sub>pile</sub> = &gamma;<sub>pile</sub> &middot; A &middot; &Delta;z<br>
          &bull; <em>Base Condition:</em> Zero base bearing (T<sub>base</sub> = 0 unless tip suction f<sub>tip</sub> is set).<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Enter <em>D</em>, <em>L</em>, <em>E</em>, and unit weight <em>&gamma;<sub>pile</sub></em> (kN/m<sup>3</sup>).<br>
          2. Define maximum uplift load <em>T<sub>max</sub></em>.<br>
          3. Edit layers &amp; use <em>Mode 3</em> to calibrate &lambda;<sub>&sigma;</sub> from uplift tests.
        </div>
        """,
        unsafe_allow_html=True,
    )

preset_key = f"{pile_mat}_{soil_preset}"
if "st_layers_df" not in st.session_state or st.session_state.get("st_preset_key") != preset_key:
    st.session_state["st_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
    st.session_state["st_preset_key"] = preset_key

st.sidebar.markdown("---")
st.sidebar.header("2. Uplift Load Range & Physics Options")
T_max_user = st.sidebar.number_input("Max Uplift Load T_max (kN):", min_value=100.0, max_value=50000.0, value=3000.0, step=100.0)

use_tension_factor = st.sidebar.checkbox("Optional: Apply Tension Friction Factor (Default = Pure Physics 1.0)", value=False)
f_tension_opt = st.sidebar.slider("Tension Friction Multiplier α_t:", 0.5, 1.0, 0.8, 0.05) if use_tension_factor else 1.0

st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("st_layers_df", pile_mat)
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["st_layers_df"].copy()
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

        st.session_state["st_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["st_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["st_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["st_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
        st.rerun()

st.caption(f"Operator-set Pile Length L = {L_pile:.2f} m. Edit Layer Thickness (m) to update Bottom Depth (m) automatically.")
edited_df = st.data_editor(
    st.session_state["st_layers_df"],
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="st_soil_editor",
    column_config={
        "Layer Thickness (m)": st.column_config.NumberColumn("Layer Thickness (m)", min_value=0.1, max_value=50.0, step=0.1, format="%.2f", required=True),
        "Bottom Depth (m)": st.column_config.NumberColumn("Bottom Depth (m)", format="%.2f", disabled=True),
        "Soil Type": st.column_config.SelectboxColumn("Soil Type", options=list(SOIL_COLORS.keys()), required=True),
    },
)

if len(edited_df) > 0:
    cleaned_edit = edited_df.copy()
    cleaned_edit["Layer Thickness (m)"] = pd.to_numeric(cleaned_edit["Layer Thickness (m)"], errors="coerce").fillna(1.0)
    cleaned_edit["Soil Type"] = cleaned_edit["Soil Type"].fillna("Dense Sand")
    cleaned_edit["Initial Pressuremeter σ'h (kPa)"] = pd.to_numeric(cleaned_edit["Initial Pressuremeter σ'h (kPa)"], errors="coerce").fillna(100.0)
    cleaned_edit["Peak Friction δ_peak (°)"] = pd.to_numeric(cleaned_edit["Peak Friction δ_peak (°)"], errors="coerce").fillna(30.0)
    cleaned_edit["Peak Disp w_peak (mm)"] = pd.to_numeric(cleaned_edit["Peak Disp w_peak (mm)"], errors="coerce").fillna(3.0)
    cleaned_edit["Residual Friction δ_res (°)"] = pd.to_numeric(cleaned_edit["Residual Friction δ_res (°)"], errors="coerce").fillna(25.0)
    cleaned_edit["Residual Disp w_res (mm)"] = pd.to_numeric(cleaned_edit["Residual Disp w_res (mm)"], errors="coerce").fillna(8.0)
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["st_layers_df"], pile_mat)
    if not synced_df.equals(st.session_state["st_layers_df"]):
        st.session_state["st_layers_df"] = synced_df
        st.rerun()

full_soil_df = st.session_state["st_layers_df"].copy().reset_index(drop=True)
layers_df = slice_layers_to_pile_length(full_soil_df, L_pile)

if "st_field_test_df" not in st.session_state:
    st.session_state["st_field_test_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (300.0, 1.0), (600.0, 2.8), (900.0, 6.2), (1100.0, 14.5)),
        columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"),
    )

if "st_sg_force_df" not in st.session_state:
    st.session_state["st_sg_force_df"] = pd.DataFrame.from_records(
        ((2.0, 420.0), (5.0, 240.0), (8.0, 95.0), (10.0, 0.0)),
        columns=("Sensor Depth z (m)", "Measured Tensile Force T(z) (kN)"),
    )

if "st_sg_strain_df" not in st.session_state:
    st.session_state["st_sg_strain_df"] = pd.DataFrame.from_records(
        ((2.0, 49.5), (5.0, 28.3), (8.0, 11.2), (10.0, 0.0)),
        columns=("Sensor Depth z (m)", "Measured Micro-Strain ε(z) (με)"),
    )

if "st_tt_rel_df" not in st.session_state:
    st.session_state["st_tt_rel_df"] = pd.DataFrame.from_records(
        ((3.0, 0.16), (6.0, 0.27), (10.0, 0.34)),
        columns=("Tell-Tale Anchor Depth z (m)", "Relative Elongation Δw = w0 - w(z) (mm)"),
    )

if "st_tt_abs_df" not in st.session_state:
    st.session_state["st_tt_abs_df"] = pd.DataFrame.from_records(
        ((3.0, 1.85), (6.0, 1.74), (10.0, 1.67)),
        columns=("Tell-Tale Anchor Depth z (m)", "Absolute Uplift w(z) (mm)"),
    )

sg_input_mode = "Measured Tensile Force T(z) [kN]"
tt_ref_mode = "Relative to Pile Head: Δw = w0 - w(z) [mm]"
active_sg_df = pd.DataFrame(columns=("Depth z (m)", "Force T(z) (kN)"))
active_tt_df = pd.DataFrame(columns=("Depth z (m)", "Measured Disp (mm)"))

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"))

elif work_mode == "Mode 2: Field Uplift Test Comparison & Verification":
    st.markdown("### Field Uplift Test Data (Head & Depth Instrumentation Verification)")
    st.caption("Add or remove rows freely to match the exact number and depths of sensors installed in your field uplift test.")

    st.markdown("#### A. Pile Head Uplift Load-Displacement Measurements (T0 vs. w0)")
    st.session_state["st_field_test_df"] = st.data_editor(
        st.session_state["st_field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="st_field_editor_mode2",
        column_config={
            "Measured Uplift Load T0 (kN)": st.column_config.NumberColumn("Measured Uplift Load T0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
            "Measured Head Uplift w0 (mm)": st.column_config.NumberColumn("Measured Head Uplift w0 (mm)", min_value=0.0, step=0.1, format="%.2f"),
        },
    )
    field_test_df = st.session_state["st_field_test_df"].copy()

    st.markdown("#### B. Depth Instrumentation Measurements (At Selected Evaluation Uplift Load T0)")
    inst_c1, inst_c2 = st.columns(2)
    A_pile_inst = np.pi * (D ** 2) / 4.0

    with inst_c1:
        st.markdown("**1. Strain Gauges — Tensile Force T(z) or Micro-Strain ε(z)**")
        sg_input_mode = st.radio(
            "Strain Gauge Input Unit:",
            ("Measured Tensile Force T(z) [kN]", "Measured Micro-Strain ε(z) [με]"),
            horizontal=True,
            key="st_sg_unit_radio",
        )
        if sg_input_mode == "Measured Tensile Force T(z) [kN]":
            st.session_state["st_sg_force_df"] = st.data_editor(
                st.session_state["st_sg_force_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="st_sg_force_editor",
                column_config={
                    "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                    "Measured Tensile Force T(z) (kN)": st.column_config.NumberColumn("Measured Tensile Force T(z) (kN)", min_value=0.0, step=10.0, format="%.1f"),
                },
            )
            raw_sg = st.session_state["st_sg_force_df"].dropna().copy()
            if len(raw_sg) > 0:
                active_sg_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_sg["Sensor Depth z (m)"], errors="coerce"),
                    "Force T(z) (kN)": pd.to_numeric(raw_sg["Measured Tensile Force T(z) (kN)"], errors="coerce"),
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)
        else:
            st.session_state["st_sg_strain_df"] = st.data_editor(
                st.session_state["st_sg_strain_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="st_sg_strain_editor",
                column_config={
                    "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                    "Measured Micro-Strain ε(z) (με)": st.column_config.NumberColumn("Measured Micro-Strain ε(z) (με)", min_value=0.0, step=5.0, format="%.1f"),
                },
            )
            raw_sg = st.session_state["st_sg_strain_df"].dropna().copy()
            if len(raw_sg) > 0:
                eps_vals = pd.to_numeric(raw_sg["Measured Micro-Strain ε(z) (με)"], errors="coerce")
                t_conv = eps_vals * 1e-6 * E * A_pile_inst
                active_sg_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_sg["Sensor Depth z (m)"], errors="coerce"),
                    "Force T(z) (kN)": t_conv,
                    "Micro-Strain (με)": eps_vals,
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)
                st.caption(f"Auto-converted to Tension via T = ε · 10⁻⁶ · E · A (E·A = {E * A_pile_inst:,.0f} kN).")

    with inst_c2:
        st.markdown("**2. Tell-Tales — Depth Uplift Measurements**")
        tt_ref_mode = st.radio(
            "Tell-Tale Reference Datum:",
            ("Relative to Pile Head: Δw = w0 - w(z) [mm]", "Absolute Uplift: w(z) [mm]"),
            horizontal=True,
            key="st_tt_ref_radio",
        )
        if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]":
            st.session_state["st_tt_rel_df"] = st.data_editor(
                st.session_state["st_tt_rel_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="st_tt_rel_editor",
                column_config={
                    "Tell-Tale Anchor Depth z (m)": st.column_config.NumberColumn("Tell-Tale Anchor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                    "Relative Elongation Δw = w0 - w(z) (mm)": st.column_config.NumberColumn("Relative Elongation Δw = w0 - w(z) (mm)", min_value=0.0, step=0.05, format="%.2f"),
                },
            )
            raw_tt = st.session_state["st_tt_rel_df"].dropna().copy()
            if len(raw_tt) > 0:
                active_tt_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_tt["Tell-Tale Anchor Depth z (m)"], errors="coerce"),
                    "Measured Disp (mm)": pd.to_numeric(raw_tt["Relative Elongation Δw = w0 - w(z) (mm)"], errors="coerce"),
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)
        else:
            st.session_state["st_tt_abs_df"] = st.data_editor(
                st.session_state["st_tt_abs_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="st_tt_abs_editor",
                column_config={
                    "Tell-Tale Anchor Depth z (m)": st.column_config.NumberColumn("Tell-Tale Anchor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                    "Absolute Uplift w(z) (mm)": st.column_config.NumberColumn("Absolute Uplift w(z) (mm)", min_value=0.0, step=0.1, format="%.2f"),
                },
            )
            raw_tt = st.session_state["st_tt_abs_df"].dropna().copy()
            if len(raw_tt) > 0:
                active_tt_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_tt["Tell-Tale Anchor Depth z (m)"], errors="coerce"),
                    "Measured Disp (mm)": pd.to_numeric(raw_tt["Absolute Uplift w(z) (mm)"], errors="coerce"),
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)


else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Pile Properties)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear laws (δ_peak -> δ_res), "
        "and test pile geometry, this module calibrates the site-specific lateral stress factor (λ_σ) "
        "against field uplift test measurements, then saves the calibrated profile for new design piles."
    )
    ba_c1, ba_c2 = st.columns(2)
    with ba_c1:
        D_test_ba = st.number_input("Test Pile Diameter D_test (m):", min_value=0.2, max_value=3.0, value=float(D), step=0.05)
    with ba_c2:
        L_test_ba = st.number_input("Test Pile Length L_test (m):", min_value=1.0, max_value=100.0, value=float(L_pile), step=0.5)

    st.session_state["st_field_test_df"] = st.data_editor(
        st.session_state["st_field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="st_field_editor_mode3",
    )
    field_test_df = st.session_state["st_field_test_df"].copy()

    def _eval_head_uplift_for_load(df_sim, E_val, D_val, gamma_val, ft_val, t_target):
        if t_target <= 1e-6:
            return 0.0
        t_lim = find_max_uplift_at_zero_base_disp(df_sim, E_val, D_val, gamma_val, ft_val)
        if t_target <= t_lim:
            res_p = run_tension_model_partial_load(df_sim, E_val, D_val, gamma_val, ft_val, t_target)
            return float(res_p["w_total"].item(0) * 1000.0)
        lw, hw = 0.0, 0.08
        for _ in range(45):
            mw = 0.5 * (lw + hw)
            rt = run_tension_model_from_base(df_sim, E_val, D_val, gamma_val, ft_val, mw)
            if float(rt["T_node"].item(0)) < t_target:
                lw = mw
            else:
                hw = mw
        rf = run_tension_model_from_base(df_sim, E_val, D_val, gamma_val, ft_val, 0.5 * (lw + hw))
        t_achieved = float(rf["T_node"].item(0))
        if t_target > t_achieved + 5.0:
            return float(rf["w_total"].item(0) * 1000.0) + 0.25 * (t_target - t_achieved)
        return float(rf["w_total"].item(0) * 1000.0)

    if st.button("Run Tension Back-Analysis Calibration on Site Profile", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Uplift Load T0 (kN)"] > 0]
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, L_test_ba)

        if len(clean_ba) == 0 or len(test_layers_ba) == 0:
            st.warning("Please enter at least one positive field uplift point.")
        else:
            t_meas = clean_ba["Measured Uplift Load T0 (kN)"].values.astype(float)
            w_meas = clean_ba["Measured Head Uplift w0 (mm)"].values.astype(float)

            def _score_st(ls_v):
                df_try = test_layers_ba.copy()
                df_try["Initial Pressuremeter σ'h (kPa)"] = test_layers_ba["Initial Pressuremeter σ'h (kPa)"] * ls_v
                t_lim = find_max_uplift_at_zero_base_disp(df_try, E, D_test_ba, gamma_pile, f_tip)
                err_sq = 0.0
                for tm, wm in zip(t_meas, w_meas):
                    if tm <= t_lim:
                        res_p = run_tension_model_partial_load(df_try, E, D_test_ba, gamma_pile, f_tip, tm)
                        w_pred = float(res_p["w_total"].item(0) * 1000.0)
                    else:
                        lw, hw = 0.0, 0.08
                        for _ in range(28):
                            mw = 0.5 * (lw + hw)
                            rt = run_tension_model_from_base(df_try, E, D_test_ba, gamma_pile, f_tip, mw)
                            if float(rt["T_node"].item(0)) < tm:
                                lw = mw
                            else:
                                hw = mw
                        rf = run_tension_model_from_base(df_try, E, D_test_ba, gamma_pile, f_tip, 0.5 * (lw + hw))
                        t_ach = float(rf["T_node"].item(0))
                        w_pred = float(rf["w_total"].item(0) * 1000.0) + (0.25 * (tm - t_ach) if tm > t_ach + 5.0 else 0.0)
                    err_sq += (w_pred - wm) ** 2
                return float(np.sqrt(err_sq / len(t_meas)))

            best_err, best_lam_s = 1e18, 1.0
            for ls in np.linspace(0.4, 2.0, 17):
                ev = _score_st(float(ls))
                if ev < best_err:
                    best_err, best_lam_s = ev, float(ls)
            for ls in np.linspace(max(0.3, best_lam_s - 0.1), min(2.5, best_lam_s + 0.1), 17):
                ev = _score_st(float(ls))
                if ev < best_err:
                    best_err, best_lam_s = ev, float(ls)

            cal_full_df = full_soil_df.copy()
            cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s).round(1)
            st.session_state["st_ba_result"] = {
                "lam_s": best_lam_s,
                "rmse": best_err,
                "cal_df": cal_full_df,
                "D_test": D_test_ba,
                "L_test": L_test_ba,
            }


    if "st_ba_result" in st.session_state:
        ba_res = st.session_state["st_ba_result"]
        st.success(
            f"Back-Analysis Complete (Test Pile D={ba_res['D_test']}m, L={ba_res['L_test']}m): "
            f"Calibrated Lateral Stress Factor λ_σ = {ba_res['lam_s']:.3f} | "
            f"Fit RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        if st.button("Save & Apply Calibrated Site Profile to Active Design"):
            st.session_state["st_layers_df"] = ba_res["cal_df"].copy()
            st.rerun()

if len(layers_df) > 0:
    T_threshold_zero_toe = find_max_uplift_at_zero_base_disp(layers_df, E, D, gamma_pile, f_tension_opt)
    T0_list, w0_tot_list, w0_el_list, w0_fr_list, cum_fric_list = [], [], [], [], []
    partial_loads = np.linspace(0.0, min(T_threshold_zero_toe, T_max_user), 40) if T_threshold_zero_toe > 0 else []

    for t_val in partial_loads:
        res_p = run_tension_model_partial_load(layers_df, E, D, gamma_pile, f_tension_opt, t_val)
        T0_list.append(float(res_p["T_node"].item(0)))
        w0_tot_list.append(float(res_p["w_total"].item(0) * 1000.0))
        w0_el_list.append(float(res_p["w_elastic"].item(0) * 1000.0))
        w0_fr_list.append(float(res_p["w_fric"].item(0) * 1000.0))
        cum_fric_list.append(float(res_p["cum_fric"].item(-1)))

    wb_grid = np.linspace(0.0001, 0.08, 220)
    peak_uplift_capacity = max(T0_list) if len(T0_list) > 0 else 0.0
    for wb in wb_grid:
        res_b = run_tension_model_from_base(layers_df, E, D, gamma_pile, f_tension_opt, wb)
        t_curr = float(res_b["T_node"].item(0))
        w_curr_mm = float(res_b["w_total"].item(0) * 1000.0)
        peak_uplift_capacity = max(peak_uplift_capacity, t_curr)
        T0_list.append(t_curr)
        w0_tot_list.append(w_curr_mm)
        w0_el_list.append(float(res_b["w_elastic"].item(0) * 1000.0))
        w0_fr_list.append(float(res_b["w_fric"].item(0) * 1000.0))
        cum_fric_list.append(float(res_b["cum_fric"].item(-1)))
        if t_curr >= T_max_user and wb > 0.01:
            break

    st.markdown("---")
    st.subheader("2. Interactive Uplift Evaluation & Simulation Results")

    target_T0 = st.slider(
        "Select Evaluation Uplift Head Load T0 (kN):",
        min_value=0.0,
        max_value=float(T_max_user),
        value=min(round(T_threshold_zero_toe * 0.5, 1), float(T_max_user)),
        step=10.0,
    )

    if target_T0 <= T_threshold_zero_toe:
        eval_res = run_tension_model_partial_load(layers_df, E, D, gamma_pile, f_tension_opt, target_T0)
    else:
        low_wb, high_wb = 0.0, 0.05
        for _ in range(55):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_tension_model_from_base(layers_df, E, D, gamma_pile, f_tension_opt, mid_wb)
            if float(res_tmp["T_node"].item(0)) < target_T0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb

        eval_res = run_tension_model_from_base(layers_df, E, D, gamma_pile, f_tension_opt, 0.5 * (low_wb + high_wb))

    depths = eval_res["depths"]
    w_total_node = eval_res["w_total"]
    w_elastic_node = eval_res["w_elastic"]
    w_fric_node = eval_res["w_fric"]
    T_node = eval_res["T_node"]
    t_peak_seg = eval_res["t_peak"]
    t_res_seg = eval_res["t_res"]
    t_mob_seg = eval_res["t_mob"]
    F_fric_seg = eval_res["F_fric"]
    dw_elastic_seg = eval_res["dw_el"]
    W_seg = eval_res["W_seg"]
    state_seg = eval_res["state"]

    t0_eval = float(T_node.item(0))
    w0_tot_eval = float(w_total_node.item(0) * 1000.0)
    w0_el_eval = float(w_elastic_node.item(0) * 1000.0)
    w0_fr_eval = float(w_fric_node.item(0) * 1000.0)
    total_weight_kn = float(np.sum(W_seg))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Uplift Head Load T0", f"{t0_eval:,.1f} kN", f"{t0_eval/10.0:,.1f} ton")
    m2.metric("Total Head Uplift w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Pile Self-Weight W", f"{total_weight_kn:,.1f} kN", f"γ = {gamma_pile:.1f} kN/m³")
    m4.metric("Peak Uplift Capacity T_ult", f"{peak_uplift_capacity:,.1f} kN", f"w_base=0 limit: {T_threshold_zero_toe:,.0f} kN")

    if target_T0 > t0_eval + 5.0:
        st.error(f"Pullout Failure: Requested uplift load ({target_T0:,.0f} kN) exceeds ultimate uplift capacity ({peak_uplift_capacity:,.1f} kN).")

    st.info(
        f"Head Uplift Breakdown: Elastic Elongation = {w0_el_eval:.2f} mm | Interface/Toe Uplift = {w0_fr_eval:.2f} mm | Total Uplift = {w0_tot_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    fig_soil = plot_tension_pile_cross_section(full_soil_df, L_pile, D, T_node, t_mob_seg, state_seg, total_weight_kn)
    c_vis.pyplot(fig_soil)

    fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
    ax_a.plot(w0_tot_list, T0_list, label="Model: Total Uplift (w_total)", color="#1f497d", linewidth=2.4)
    ax_a.plot(w0_el_list, T0_list, "--", label="Model: Elastic Elongation (w_elastic)", color="#2e75b6")
    ax_a.plot(w0_fr_list, T0_list, "-.", label="Model: Interface/Toe Slip (w_fric)", color="#e67e22")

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

    ax_a.axhline(total_weight_kn, color="brown", linestyle=":", label=f"Pile Self-Weight W ({total_weight_kn:.1f} kN)")
    ax_a.axhline(peak_uplift_capacity, color="green", linestyle=":", label=f"Peak Uplift Capacity ({peak_uplift_capacity:.0f} kN)")
    ax_a.scatter([w0_tot_eval], [t0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
    ax_a.set_ylim(0, max(T_max_user, peak_uplift_capacity) * 1.08)
    ax_a.set_xlim(0, 50)
    ax_a.set_xlabel("Pile Head Upward Displacement w0 (mm)", fontname="Times New Roman")
    ax_a.set_ylabel("Pile Head Uplift Load T0 (kN)", fontname="Times New Roman")
    ax_a.set_title("Tension / Uplift Load-Displacement Curve", fontname="Times New Roman", fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8)
    plt.tight_layout()
    c_curve.pyplot(fig_ls)
    st.markdown("---")
    st.subheader("2B. 10-Increment Simulated Uplift Load Test (Instrumented Pile)")

    col_sim1, _ = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Enter Maximum Uplift Load for 10-Step Simulation (kN):",
            min_value=50.0,
            max_value=50000.0,
            value=float(T_max_user),
            step=100.0,
            key="sim_tension_max_input",
        )
    run_10_steps_btn = st.button("Run 10-Step Uplift Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn or "sim_t10_df" in st.session_state:
        A_pile = np.pi * (D ** 2) / 4.0
        step_loads = np.linspace(0.0, sim_max_load, 11)
        sim_records = []
        step_profiles = []

        for step_idx, t_req in enumerate(step_loads):
            if t_req <= T_threshold_zero_toe:
                res_s = run_tension_model_partial_load(layers_df, E, D, gamma_pile, f_tension_opt, t_req)
                failed_step = False
            else:
                low_wb, high_wb = 0.0, 0.05
                for _ in range(55):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_tension_model_from_base(layers_df, E, D, gamma_pile, f_tension_opt, mid_wb)
                    if float(res_tmp["T_node"].item(0)) < t_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_tension_model_from_base(layers_df, E, D, gamma_pile, f_tension_opt, 0.5 * (low_wb + high_wb))
                failed_step = t_req > float(res_s["T_node"].item(0)) + 5.0

            d_s = res_s["depths"]
            wt_s = res_s["w_total"]
            we_s = res_s["w_elastic"]
            wf_s = res_s["w_fric"]
            Tn_s = res_s["T_node"]

            t_act = float(Tn_s.item(0))
            wt_mm = float(wt_s.item(0) * 1000.0)
            we_mm = float(we_s.item(0) * 1000.0)
            wf_mm = float(wf_s.item(0) * 1000.0)
            st_msg = "OK (Partial)" if t_req <= T_threshold_zero_toe else ("Pullout Failure!" if failed_step else "OK (Full Mobilization)")

            sim_records.append({
                "Step": step_idx,
                "Target Uplift (kN)": round(float(t_req), 1),
                "Achieved Uplift T0 (kN)": round(t_act, 1),
                "Head Uplift w0 (mm)": round(wt_mm, 2),
                "Elastic Elong. (mm)": round(we_mm, 2),
                "Interface/Toe Slip (mm)": round(wf_mm, 2),
                "Status": st_msg,
            })

            if not failed_step:
                step_profiles.append({
                    "step": step_idx,
                    "T0": t_act,
                    "depths": d_s,
                    "w_mm": wt_s * 1000.0,
                    "sigma_kPa": Tn_s / A_pile,
                    "T_kN": Tn_s,
                })

        st.session_state["sim_t10_df"] = pd.DataFrame(sim_records)
        st.session_state["sim_t10_profiles"] = step_profiles

        sim_t10_df = st.session_state["sim_t10_df"]
        st.dataframe(sim_t10_df, use_container_width=True, hide_index=True)

        env_pairs = sorted(zip(w0_tot_list, T0_list), key=lambda x: x[0])
        env_w = [p[0] for p in env_pairs if p[0] <= 85.0]
        env_t = [p[1] for p in env_pairs if p[0] <= 85.0]

        fig_10, ax_10 = plt.subplots(figsize=(10.5, 5.2))
        ax_10.plot(
            env_t,
            env_w,
            color="#7f8c8d",
            linestyle="--",
            linewidth=1.8,
            label="Theoretical Model Envelope (Continuous)",
        )
        ax_10.plot(
            sim_t10_df["Achieved Uplift T0 (kN)"],
            sim_t10_df["Head Uplift w0 (mm)"],
            "s-",
            color="#d35400",
            linewidth=2.5,
            markersize=8,
            label="10-Step Simulated Uplift Test",
        )
        if len(clean_field) > 0:
            ax_10.plot(
                clean_field["Measured Uplift Load T0 (kN)"],
                clean_field["Measured Head Uplift w0 (mm)"],
                "o-",
                color="#8e44ad",
                linewidth=2.2,
                markersize=7,
                label="Field Uplift Test (Measured)",
            )
        ax_10.set_ylim(0, 60)
        ax_10.set_xlim(0, max(float(sim_t10_df["Achieved Uplift T0 (kN)"].max()) * 1.15, 200.0))
        ax_10.set_xlabel("Pile Head Uplift Load T0 (kN)", fontsize=11, fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Pile Head Upward Displacement w0 (mm)", fontsize=11, fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("10-Step Simulated Uplift Load Test vs. Field Data", fontsize=12.5, fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=9.5, loc="upper left", frameon=True)
        plt.tight_layout()
        st.pyplot(fig_10)
        fig_10_for_excel = fig_10

        if len(step_profiles) > 0:
            st.markdown("#### Depth Profiles Across Pre-Failure Uplift Steps (Including Pile Toe)")
            col_10w, col_10s = st.columns(2)
            cmap_steps = plt.get_cmap("viridis", len(step_profiles))

            with col_10w:
                fig_10w, ax_10w = plt.subplots(figsize=(6.2, 5.2))
                for idx_p, prof in enumerate(step_profiles):
                    ax_10w.plot(
                        prof["w_mm"],
                        prof["depths"],
                        marker="o",
                        markersize=4.5,
                        linewidth=1.8,
                        color=cmap_steps(idx_p),
                        label=f"Step {prof['step']}: T0={prof['T0']:.0f} kN",
                    )
                ax_10w.invert_yaxis()
                ax_10w.set_xlabel("Upward Axial Displacement w(z) [mm]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_title("Upward Displacement Along Pile & Toe", fontweight="bold", fontname="Times New Roman")
                ax_10w.grid(True, linestyle="--", alpha=0.5)
                ax_10w.legend(fontsize=7.5, loc="lower right")
                plt.tight_layout()
                st.pyplot(fig_10w)
                fig_10w_for_excel = fig_10w

            with col_10s:
                fig_10s, ax_10s = plt.subplots(figsize=(6.2, 5.2))
                for idx_p, prof in enumerate(step_profiles):
                    ax_10s.plot(
                        prof["sigma_kPa"],
                        prof["depths"],
                        marker="^",
                        markersize=4.5,
                        linewidth=1.8,
                        color=cmap_steps(idx_p),
                        label=f"Step {prof['step']}: T0={prof['T0']:.0f} kN",
                    )
                ax_10s.invert_yaxis()
                ax_10s.set_xlabel("Tensile Axial Stress σ_t(z) = T(z)/A [kPa]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_title("Tensile Stress Along Pile & Toe (T_base = 0)", fontweight="bold", fontname="Times New Roman")
                ax_10s.grid(True, linestyle="--", alpha=0.5)
                ax_10s.legend(fontsize=7.5, loc="lower right")
                plt.tight_layout()
                st.pyplot(fig_10s)
                fig_10s_for_excel = fig_10s

    st.subheader("3. Combined Depth Profile: Tensile Load & Upward Displacement Along Pile")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.2))

    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        bg_col = SOIL_COLORS.get(s_type, "#f2f4f4")
        ax_load.axhspan(z_top, z_bot, facecolor=bg_col, alpha=0.35)
        if z_bot - z_top >= 0.35:
            ax_load.text(
                max(float(T_node.item(0)) * 0.02, 5.0),
                0.5 * (z_top + z_bot),
                f"{s_type} (τ={t_mob_seg.item(i):.1f} kPa | dW={W_seg.item(i):.1f} kN)",
                va="center",
                ha="left",
                fontsize=8,
                color="#2c3e50",
                alpha=0.85,
                fontname="Times New Roman",
            )

    line1 = ax_load.plot(T_node, depths, marker="^", markersize=7, linewidth=2.6, color="#8e44ad", label="Model: Tensile Axial Load T(z) [kN]")
    max_t_plot = max(float(T_node.item(0)) * 1.15, 50.0)
    max_w_plot_top = max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0)

    rmse_messages = []
    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_sg_df) > 0:
        z_sg = active_sg_df["Depth z (m)"].values.astype(float)
        t_sg = active_sg_df["Force T(z) (kN)"].values.astype(float)
        t_model_interp = np.interp(z_sg, depths, T_node)
        rmse_t = float(np.sqrt(np.mean((t_model_interp - t_sg) ** 2)))
        rmse_messages.append(f"Strain Gauge Tensile Force RMSE = {rmse_t:.1f} kN ({len(z_sg)} sensors)")
        max_t_plot = max(max_t_plot, float(np.max(t_sg)) * 1.15)
        sg_lbl = "Measured: Strain Gauges T(z) [kN]" if sg_input_mode == "Measured Tensile Force T(z) [kN]" else "Measured: Strain Gauges (Converted from με) [kN]"
        line1_meas = ax_load.plot(
            t_sg,
            z_sg,
            "v--",
            markersize=8,
            markerfacecolor="#f1c40f",
            markeredgecolor="#4a235a",
            color="#6c3483",
            linewidth=1.8,
            zorder=7,
            label=sg_lbl,
        )
        line1 = line1 + line1_meas

    ax_load.set_xlabel("Tensile Axial Load Along Pile T(z) [kN]", color="#8e44ad", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_load.tick_params(axis="x", labelcolor="#8e44ad")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max_t_plot)
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(
        w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Model: Upward Displacement w(z) [mm]"
    )

    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_tt_df) > 0:
        z_tt = active_tt_df["Depth z (m)"].values.astype(float)
        raw_w_tt = active_tt_df["Measured Disp (mm)"].values.astype(float)
        if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]":
            w_abs_tt = np.maximum(w0_tot_eval - raw_w_tt, 0.0)
            tt_lbl = "Measured: Tell-Tales w(z) = w0 - Δw [mm]"
        else:
            w_abs_tt = raw_w_tt
            tt_lbl = "Measured: Tell-Tales Absolute w(z) [mm]"
        w_model_interp = np.interp(z_tt, depths, w_total_node * 1000.0)
        rmse_w = float(np.sqrt(np.mean((w_model_interp - w_abs_tt) ** 2)))
        rmse_messages.append(f"Tell-Tale Depth Uplift RMSE = {rmse_w:.2f} mm ({len(z_tt)} sensors)")
        max_w_plot_top = max(max_w_plot_top, float(np.max(w_abs_tt)) * 1.15)
        line2_meas = ax_disp.plot(
            w_abs_tt,
            z_tt,
            "D:",
            markersize=7.5,
            markerfacecolor="#2ecc71",
            markeredgecolor="#154360",
            color="#117864",
            linewidth=1.8,
            zorder=7,
            label=tt_lbl,
        )
        line2 = line2 + line2_meas

    ax_disp.set_xlabel("Upward Displacement Along Pile w(z) [mm]", color="#1f497d", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")
    ax_disp.set_xlim(0.0, max_w_plot_top)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax_load.legend(lines, labels, loc="lower right", frameon=True, facecolor="white", framealpha=0.92, fontsize=9.0)
    ax_load.set_title(
        f"Uplift Load Transfer & Displacement Distribution (T0 = {t0_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)",
        fontsize=11.5,
        fontweight="bold",
        fontname="Times New Roman",
        pad=14,
    )
    plt.tight_layout()
    st.pyplot(fig_comb)
    if len(rmse_messages) > 0:
        st.success("Depth Instrumentation Verification Fit:  " + "   |   ".join(rmse_messages))
    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_sg_df) > 0:
        if float(active_sg_df["Force T(z) (kN)"].max()) > t0_eval + 1.0:
            st.warning(f"Note: Max measured Strain Gauge tension ({float(active_sg_df['Force T(z) (kN)'].max()):,.1f} kN) exceeds the currently selected Evaluation Uplift Load T0 ({t0_eval:,.1f} kN). Adjust the T0 slider above to match the test load stage.")


    st.markdown("---")
    st.subheader("4. Direct Shear Curves (τ - Δx) & Current Layer Operating Points")
    fig_ds, ax_ds = plt.subplots(figsize=(10.5, 5.2))
    cmap = plt.get_cmap("tab10")

    max_w_plot = max(
        float(layers_df["Residual Disp w_res (mm)"].max()) * 1.4,
        float(np.max(w_total_node) * 1000.0 * 1.1),
        12.0,
    )
    w_grid_mm = np.linspace(0.0, max_w_plot, 250)

    for i in range(len(layers_df)):
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        z_top, z_bot = depths[i], depths[i + 1]
        t_p = float(t_peak_seg.item(i))
        t_r = float(t_res_seg.item(i))
        w_p = float(layers_df.at[i, "Peak Disp w_peak (mm)"]) / 1000.0
        w_r = float(layers_df.at[i, "Residual Disp w_res (mm)"]) / 1000.0

        tau_curve = [calc_shear_stress(wm / 1000.0, t_p, t_r, w_p, w_r)["tau"] for wm in w_grid_mm]
        line_col = cmap(i % 10)
        lbl = f"L{i+1}: {s_type} ({z_top:.2f}-{z_bot:.2f}m) | τ_mob={t_mob_seg.item(i):.1f} kPa"
        ax_ds.plot(w_grid_mm, tau_curve, color=line_col, linewidth=2.0, label=lbl)
 
        w_op_mm = 0.5 * (float(w_total_node.item(i)) + float(w_total_node.item(i + 1))) * 1000.0
        t_op = float(t_mob_seg.item(i))
        ax_ds.scatter([w_op_mm], [t_op], color="red", edgecolor="black", s=65, zorder=6)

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
    st.subheader("5. Export Full Tension Engineering Report to Excel (Print-Ready)")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        workbook = writer.book

        summary_rows = (
            ("Analysis Mode", "Tension / Uplift (Pure Physics)"),
            ("Pile Material", pile_mat),
            ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
            ("Unit Weight γ_pile (kN/m³)", f"{gamma_pile:.1f}"),
            ("Total Pile Self-Weight W (kN)", f"{total_weight_kn:,.1f}"),
            ("Pile Diameter D (m)", f"{D:.2f}"),
            ("Operator-Set Pile Length L (m)", f"{L_pile:.2f}"),
            ("Soil Profile Preset", soil_preset),
            ("Evaluation Uplift Load T0 (kN)", f"{t0_eval:,.1f}"),
            ("Total Head Uplift w0 (mm)", f"{w0_tot_eval:.2f}"),
            ("Elastic Elongation (mm)", f"{w0_el_eval:.2f}"),
            ("Interface/Toe Uplift (mm)", f"{w0_fr_eval:.2f}"),
            ("Peak Uplift Capacity T_ult (kN)", f"{peak_uplift_capacity:,.1f}"),
            (
                "Back-Analysis Site Calibration",
                f"λ_σ = {st.session_state['st_ba_result']['lam_s']:.3f} (RMSE={st.session_state['st_ba_result']['rmse']:.2f} mm)"
                if "st_ba_result" in st.session_state
                else "Not Applied (Initial Lab/Pressuremeter Data)",
            ),
        )

        summary_df = pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value"))
        summary_df.to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

        export_layers_df = pd.DataFrame({
            "Layer": range(1, len(layers_df) + 1),
            "Soil Type": layers_df["Soil Type"],
            "Thickness (m)": layers_df["Layer Thickness (m)"],
            "Depth (m)": [f"{depths[i]:.2f} - {depths[i+1]:.2f}" for i in range(len(layers_df))],
            "Upward Disp (mm)": w_total_node[:-1] * 1000.0,
            "Elastic Elong. (mm)": dw_elastic_seg * 1000.0,
            "Segment Weight dW (kN)": W_seg,
            "Peak Shear (kPa)": t_peak_seg,
            "Residual Shear (kPa)": t_res_seg,
            "Mobilized Shear (kPa)": t_mob_seg,
            "Layer Friction (kN)": F_fric_seg,
            "Tensile Load at Top (kN)": T_node[:-1],
            "State": state_seg,
        })
        export_layers_df.to_excel(writer, sheet_name="Summary & Results", startrow=19, index=False)

        ws_res = writer.sheets["Summary & Results"]
        prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
        title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

        ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_res.write(1, 0, "Tension / Uplift Pile Geomechanical Report", title_fmt)
        ws_res.set_column("A:B", 28)
        ws_res.set_column("C:M", 16)
        ws_res.set_landscape()
        ws_res.fit_to_pages(1, 0)

        full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
        ws_in = writer.sheets["Soil Input Data"]
        ws_in.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_in.write(1, 0, "Input Soil Profile & Pressuremeter Parameters", title_fmt)
        ws_in.set_column("A:H", 22)

        curve_df = pd.DataFrame({
            "Uplift Load T0 (kN)": T0_list,
            "Total Head Uplift w0 (mm)": w0_tot_list,
            "Elastic Elongation (mm)": w0_el_list,
            "Interface/Toe Slip (mm)": w0_fr_list,
            "Cumulative Friction (kN)": cum_fric_list,
        })
        curve_df.to_excel(writer, sheet_name="Uplift Load-Disp Curve", startrow=2, index=False)
        ws_curve = writer.sheets["Uplift Load-Disp Curve"]
        ws_curve.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_curve.write(1, 0, "Calculated Tension Load-Displacement Curve", title_fmt)
        ws_curve.set_column("A:E", 24)
                if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and (len(active_sg_df) > 0 or len(active_tt_df) > 0):
            ws_inst = workbook.add_worksheet("Depth Instrumentation")
            ws_inst.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_inst.write(1, 0, f"Field Uplift Depth Instrumentation Comparison (Evaluation Load T0 = {t0_eval:,.1f} kN)", title_fmt)
            ws_inst.set_column("A:E", 24)
            next_r = 3
            if len(active_sg_df) > 0:
                sg_xl = active_sg_df.copy()
                sg_xl["Model Tension T(z) (kN)"] = np.round(np.interp(sg_xl["Depth z (m)"].values, depths, T_node), 1)
                sg_xl["Diff (Meas - Model) (kN)"] = np.round(sg_xl["Force T(z) (kN)"] - sg_xl["Model Tension T(z) (kN)"], 1)
                sg_xl.to_excel(writer, sheet_name="Depth Instrumentation", startrow=next_r, index=False)
                next_r += len(sg_xl) + 3
            if len(active_tt_df) > 0:
                tt_xl = active_tt_df.copy()
                z_t_vals = tt_xl["Depth z (m)"].values
                raw_t_vals = tt_xl["Measured Disp (mm)"].values
                w_abs_vals = np.maximum(w0_tot_eval - raw_t_vals, 0.0) if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]" else raw_t_vals
                tt_xl["Measured Abs. w(z) (mm)"] = np.round(w_abs_vals, 2)
                tt_xl["Model Abs. w(z) (mm)"] = np.round(np.interp(z_t_vals, depths, w_total_node * 1000.0), 2)
                tt_xl["Diff (Meas - Model) (mm)"] = np.round(tt_xl["Measured Abs. w(z) (mm)"] - tt_xl["Model Abs. w(z) (mm)"], 2)
                tt_xl.to_excel(writer, sheet_name="Depth Instrumentation", startrow=next_r, index=False)

        if "sim_t10_df" in st.session_state:
            st.session_state["sim_t10_df"].to_excel(writer, sheet_name="10-Step Uplift Sim", startrow=2, index=False)
            ws_sim = writer.sheets["10-Step Uplift Sim"]
            ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_sim.write(1, 0, "10-Increment Simulated Uplift Load Test", title_fmt)
            ws_sim.set_column("A:G", 20)

        if "sim_t10_profiles" in st.session_state and len(st.session_state["sim_t10_profiles"]) > 0:
            prof_rows = []
            for prof in st.session_state["sim_t10_profiles"]:
                for z_val, w_val, sig_val, t_val in zip(prof["depths"], prof["w_mm"], prof["sigma_kPa"], prof["T_kN"]):
                    prof_rows.append({
                        "Step": prof["step"],
                        "Head Uplift T0 (kN)": round(prof["T0"], 1),
                        "Depth z (m)": round(float(z_val), 2),
                        "Upward Disp w(z) (mm)": round(float(w_val), 3),
                        "Tensile Stress σ_t(z) (kPa)": round(float(sig_val), 1),
                        "Tensile Load T(z) (kN)": round(float(t_val), 1),
                    })
            pd.DataFrame(prof_rows).to_excel(writer, sheet_name="10-Step Depth Profiles", startrow=2, index=False)
            ws_p10 = writer.sheets["10-Step Depth Profiles"]
            ws_p10.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_p10.write(1, 0, "Depth Profiles Across Pre-Failure Uplift Steps", title_fmt)
            ws_p10.set_column("A:F", 22)

        ws_charts = workbook.add_worksheet("Engineering Charts")
        ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_charts.write(1, 0, "Tension Pile Graphical Output (Spaced Layout)", title_fmt)
        ws_charts.set_landscape()
        ws_charts.fit_to_pages(1, 5)

        chart_list = [
            (fig_soil, "A4", 0.62),
            (fig_ls, "J4", 0.62),
            (fig_comb, "A30", 0.62),
            (fig_ds, "A56", 0.62),
        ]
        if fig_10_for_excel is not None:
            chart_list.append((fig_10_for_excel, "A82", 0.62))
        if fig_10w_for_excel is not None:
            chart_list.append((fig_10w_for_excel, "A108", 0.62))
        if fig_10s_for_excel is not None:
            chart_list.append((fig_10s_for_excel, "J108", 0.62))

        for idx_c, (fig_obj, cell_pos, scale_val) in enumerate(chart_list):
            img_buf = io.BytesIO()
            fig_obj.savefig(img_buf, format="png", dpi=180, bbox_inches="tight")
            img_buf.seek(0)
            ws_charts.insert_image(
                cell_pos,
                f"chart_t_{idx_c}.png",
                {
                    "image_data": img_buf,
                    "x_scale": scale_val,
                    "y_scale": scale_val,
                },
            )

    st.download_button(
        label="Download Full Tension Excel Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"Tension_Pile_Report_D{D}_L{L_pile:.1f}m.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
