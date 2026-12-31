import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Pile Geomechanical Model - Solid Compression", layout="wide")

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
    <div class="sub-title">Pile Geomechanical Model — Solid Compression Pile &amp; Load Test</div>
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


def calc_base_load(w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp, base_table_df):
    if w_base_m <= 1e-9:
        return 0.0
    if base_model_type == "Parabolic (B * sqrt(w))":
        return B_parab * np.sqrt(w_base_m)
    if base_model_type == "Hyperbolic (Classic Load Test)":
        q_b = w_base_m / ((1.0 / max(k_init_hyp, 1.0)) + (w_base_m / max(q_ult_hyp, 1.0)))
        return q_b * A
    df_sorted = base_table_df.dropna().sort_values(by="Base Settlement (mm)")
    w_mm_arr = df_sorted["Base Settlement (mm)"].values
    p_kn_arr = df_sorted["Base Load (kN)"].values
    return float(np.interp(w_base_m * 1000.0, w_mm_arr, p_kn_arr))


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

def run_pile_model_partial_load(layers_df, E, D, target_P0):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)

    if target_P0 <= 1e-6:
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
            0.0,
            ["No Displacement"] * n_s,
        )

    low_w, high_w = 0.0, 0.25
    for _ in range(65):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        P_curr = target_P0
        for idx in range(n_s):
            dz_s = max(depths[idx + 1] - depths[idx], 0.01)
            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            w_bot_est = max(w_curr - (P_curr * dz_s) / (E * A), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff = U * dz_s * tm
            P_next = max(P_curr - ff, 0.0)
            P_avg = 0.5 * (P_curr + P_next)
            w_curr = max(w_curr - (P_avg * dz_s) / (E * A), 0.0)
            P_curr = P_next

        if P_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    w_total_node = np.zeros(n_s + 1)
    P_node = np.zeros(n_s + 1)
    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    t_mob_seg = np.zeros(n_s)
    F_fric_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    P_node[0] = target_P0
    for idx in range(n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        if P_node[idx] <= 1e-6:
            tm, st_txt = 0.0, "No Displacement"
            ff = 0.0
            P_node[idx + 1] = 0.0
            dw_el = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (P_node[idx] * dz_s) / (E * A), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff_max = U * dz_s * tm
            ff = min(P_node[idx], ff_max)
            if ff < ff_max and P_node[idx] > 0:
                tm = ff / (U * dz_s)
            P_node[idx + 1] = max(P_node[idx] - ff, 0.0)
            P_avg = 0.5 * (P_node[idx] + P_node[idx + 1])
            dw_el = (P_avg * dz_s) / (E * A)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx] = t_p
        t_res_seg[idx] = t_r
        t_mob_seg[idx] = tm
        F_fric_seg[idx] = ff
        dw_elastic_seg[idx] = dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_fric_seg)
    q_base = float(P_node[-1]) / A

    return (
        depths,
        w_total_node,
        w_elastic_node,
        w_fric_node,
        P_node,
        t_peak_seg,
        t_res_seg,
        t_mob_seg,
        F_fric_seg,
        cum_fric_seg,
        dw_elastic_seg,
        q_base,
        state_seg,
    )

@st.cache_data(show_spinner=False)
def find_max_friction_load_zero_base(layers_df, E, D):
    U = np.pi * D
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)

    max_possible_P = 0.0
    for idx in range(n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
        max_possible_P += U * dz_s * t_p

    if max_possible_P <= 0:
        return 0.0

    low_P, high_P = 0.0, max_possible_P * 1.2
    for _ in range(60):
        mid_P = 0.5 * (low_P + high_P)
        res = run_pile_model_partial_load(layers_df, E, D, mid_P)
        P_node_res = res[4]
        if float(P_node_res[-1]) <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P

    return low_P


def run_pile_model_from_base(
    layers_df, E, D, w_base_m, base_model_type, B_parab, q_ult_hyp, k_init_hyp, base_table_df
):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    num_layers = len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()

    w_total_node = np.zeros(num_layers + 1)
    w_elastic_node = np.zeros(num_layers + 1)
    P_node = np.zeros(num_layers + 1)

    t_peak_seg = np.zeros(num_layers)
    t_res_seg = np.zeros(num_layers)
    t_mob_seg = np.zeros(num_layers)
    F_fric_seg = np.zeros(num_layers)
    dw_elastic_seg = np.zeros(num_layers)
    state_seg = [""] * num_layers

    w_total_node[num_layers] = w_base_m
    w_elastic_node[num_layers] = 0.0
    P_node[num_layers] = calc_base_load(
        w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp, base_table_df
    )

    for i in range(num_layers - 1, -1, -1):
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        d_peak = layers_df.at[i, "Peak Friction δ_peak (°)"]
        w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        d_res = layers_df.at[i, "Residual Friction δ_res (°)"]
        w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        t_p = sig_h * np.tan(np.radians(d_peak))
        t_r = sig_h * np.tan(np.radians(d_res))

        w_top_est = w_total_node[i + 1] + (P_node[i + 1] * dz) / (E * A)
        w_mid = 0.5 * (w_total_node[i + 1] + w_top_est)

        t_mob, state = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        F_fric = U * dz * t_mob

        P_node[i] = P_node[i + 1] + F_fric
        P_mean = 0.5 * (P_node[i] + P_node[i + 1])

        dw_el = (P_mean * dz) / (E * A)
        dw_elastic_seg[i] = dw_el
        w_elastic_node[i] = w_elastic_node[i + 1] + dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el

        t_peak_seg[i] = t_p
        t_res_seg[i] = t_r
        t_mob_seg[i] = t_mob
        F_fric_seg[i] = F_fric
        state_seg[i] = state

    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_fric_seg)
    q_base = float(P_node[-1]) / A

    return (
        depths,
        w_total_node,
        w_elastic_node,
        w_fric_node,
        P_node,
        t_peak_seg,
        t_res_seg,
        t_mob_seg,
        F_fric_seg,
        cum_fric_seg,
        dw_elastic_seg,
        q_base,
        state_seg,
    )


def plot_pile_soil_cross_section(full_soil_df, pile_length_m, D, P_node, t_mob_seg, state_seg, q_base):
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

    p_head_val = float(P_node.item(0))
    ax.annotate(
        f"P0 = {p_head_val:,.0f} kN",
        xy=(0, 0),
        xytext=(0, -max_plot_depth * 0.12),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#c0392b",
        fontname="Times New Roman",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8),
    )

    ax.annotate(
        f"P_base = {float(P_node.item(-1)):,.0f} kN (q = {q_base:,.0f} kPa)",
        xy=(0, pile_length_m),
        xytext=(0, pile_length_m + max_plot_depth * 0.12),
        ha="center",
        va="top",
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
    ax.set_title(f"Pile Cross-Section (D = {D}m, L = {pile_length_m:.2f}m)", fontsize=11, fontweight="bold", fontname="Times New Roman")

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


if "pending_loaded_sidebar" in st.session_state:
    _loaded_sb = st.session_state.pop("pending_loaded_sidebar")
    for _k_sb, _v_sb in _loaded_sb.items():
        if _k_sb in ("sc_pile_mat", "sc_base_model", "sc_pm_mode"):
            st.session_state[_k_sb] = str(_v_sb)
        elif _k_sb == "sc_E":
            st.session_state[_k_sb] = int(round(float(_v_sb)))
        else:
            st.session_state[_k_sb] = float(_v_sb)

st.sidebar.header("1. Pile Properties & Soil Preset")
if "sc_pile_mat" not in st.session_state:
    st.session_state["sc_pile_mat"] = "Concrete"
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()), key="sc_pile_mat")
default_E = MATERIAL_PROPS[pile_mat]["E"]
if "sc_E" not in st.session_state:
    st.session_state["sc_E"] = default_E
E = st.sidebar.number_input("Elastic Modulus E (kPa)", step=1000000, key="sc_E")
if "sc_D" not in st.session_state:
    st.session_state["sc_D"] = 0.6
D = st.sidebar.number_input("Pile Diameter D (m)", min_value=0.2, max_value=3.0, step=0.05, key="sc_D")
if "sc_L" not in st.session_state:
    st.session_state["sc_L"] = 10.0
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=1.0, max_value=100.0, step=0.5, key="sc_L")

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
if "sc_pm_mode" not in st.session_state:
    st.session_state["sc_pm_mode"] = "Effective Stress σ'h (kPa) — GWT Already Deducted"
pm_input_mode = st.sidebar.radio(
    "Pressuremeter Column Value Represents:",
    (
        "Effective Stress σ'h (kPa) — GWT Already Deducted",
        "Total Pressure P0_total (kPa) — Deduct Groundwater u0",
    ),
    key="sc_pm_mode",
)
if "sc_gwt_depth" not in st.session_state:
    st.session_state["sc_gwt_depth"] = 5.0
gwt_depth_m = 9999.0
if "Total Pressure" in pm_input_mode:
    gwt_depth_m = st.sidebar.number_input(
        "Groundwater Table Depth z_GWT (m):",
        min_value=0.0,
        max_value=200.0,
        step=0.5,
        key="sc_gwt_depth",
    )

st.sidebar.markdown("---")
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="sc_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Equations:</strong><br>
          &bull; <em>Axial Equilibrium:</em> P(z+&Delta;z) = P(z) &minus; U&middot;&Delta;z&middot;&tau;(w)<br>
          &bull; <em>Peak Shear:</em> &tau;<sub>peak</sub> = &sigma;'<sub>h</sub> &middot; tan(&delta;<sub>peak</sub>)<br>
          &bull; <em>Top-Down Integration:</em> Toe stays unstressed (w<sub>base</sub>=0) while P<sub>0</sub> &le; F<sub>shaft,max</sub>.<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Set <em>D</em>, <em>L</em>, and <em>E</em> in Section 1.<br>
          2. Choose base resistance model in Section 2.<br>
          3. Edit layer thicknesses &amp; pressuremeter <em>&sigma;'<sub>h</sub></em>.<br>
          4. Use <em>Mode 3</em> to calibrate &lambda;<sub>&sigma;</sub> &amp; &lambda;<sub>base</sub> from test pile data.
        </div>
        """,
        unsafe_allow_html=True,
    )

if "sc_layers_df" not in st.session_state:
    st.session_state["sc_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)

st.sidebar.markdown("---")
st.sidebar.header("2. Load Range & Base Resistance")
if "sc_P_max" not in st.session_state:
    st.session_state["sc_P_max"] = 5000.0
P_max_user = st.sidebar.number_input("Max Load for Curve P_max (kN):", min_value=100.0, max_value=50000.0, step=100.0, key="sc_P_max")

if "sc_base_model" not in st.session_state:
    st.session_state["sc_base_model"] = "Hyperbolic (Classic Load Test)"
base_model_type = st.sidebar.radio(
    "Base Resistance Model:",
    ("Hyperbolic (Classic Load Test)", "Parabolic (B * sqrt(w))", "Custom Load Test Table"),
    key="sc_base_model",
)


if "sc_q_ult" not in st.session_state:
    st.session_state["sc_q_ult"] = 3500.0
if "sc_k_init" not in st.session_state:
    st.session_state["sc_k_init"] = 150000.0
if "sc_B_parab" not in st.session_state:
    st.session_state["sc_B_parab"] = 1500.0

B_parab = st.session_state["sc_B_parab"]
q_ult_hyp = st.session_state["sc_q_ult"]
k_init_hyp = st.session_state["sc_k_init"]
base_rows = ((0.0, 0.0), (2.0, 180.0), (5.0, 380.0), (10.0, 620.0), (20.0, 900.0), (40.0, 1150.0), (80.0, 1300.0))
default_base_table = pd.DataFrame.from_records(base_rows, columns=("Base Settlement (mm)", "Base Load (kN)"))

if base_model_type == "Hyperbolic (Classic Load Test)":
    q_ult_hyp = st.sidebar.number_input("Ultimate Base Stress q_ult (kPa)", key="sc_q_ult", step=250.0)
    k_init_hyp = st.sidebar.number_input("Initial Base Stiffness k_init (kPa/m)", key="sc_k_init", step=10000.0)
elif base_model_type == "Parabolic (B * sqrt(w))":
    B_parab = st.sidebar.number_input("Parabolic Base Factor B (kN/m^0.5)", key="sc_B_parab", step=100.0)
else:
    st.sidebar.write("Edit Base Load Test Table:")
    default_base_table = st.sidebar.data_editor(default_base_table, num_rows="dynamic", hide_index=True)


st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("sc_layers_df", pile_mat)
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["sc_layers_df"].copy()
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


        st.session_state["sc_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["sc_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["sc_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["sc_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
        st.rerun()

st.caption(f"Operator-set Pile Length L = {L_pile:.2f} m. Edit layers freely below — the model pauses until you click 'Apply Soil Profile & Run Analysis'.")

ed_ver = st.session_state.get("sc_editor_ver", 0)
table_height_px = max(220, int(36 * (len(st.session_state["sc_layers_df"]) + 2)))
with st.form("sc_soil_profile_form", clear_on_submit=False):
    edited_df = st.data_editor(
        st.session_state["sc_layers_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        height=table_height_px,
        key=f"sc_soil_editor_{ed_ver}",
        column_config={
            "Layer Thickness (m)": st.column_config.NumberColumn("Layer Thickness (m)", min_value=0.1, max_value=50.0, step=0.1, format="%.2f", required=True),
            "Bottom Depth (m)": st.column_config.NumberColumn("Bottom Depth (m)", format="%.2f", disabled=True),
            "Soil Type": st.column_config.SelectboxColumn("Soil Type", options=list(SOIL_COLORS.keys()), required=True),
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["sc_layers_df"], pile_mat)
    st.session_state["sc_layers_df"] = synced_df
    st.rerun()


raw_input_soil_df = st.session_state["sc_layers_df"].copy().reset_index(drop=True)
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
    st.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 15px; font-weight: bold; color: #1f497d; background-color: #ebf5fb; padding: 8px 12px; border-left: 4px solid #1f497d; border-radius: 4px; margin-top: 6px; margin-bottom: 8px;">
            Pressuremeter Mode: Effective Horizontal Stress &sigma;'<sub>h</sub> (kPa) &mdash; Groundwater pore pressure (u<sub>0</sub>) is already deducted.
        </div>
        """,
        unsafe_allow_html=True,
    )

layers_df = slice_layers_to_pile_length(full_soil_df, L_pile)

if "field_test_df" not in st.session_state:
    st.session_state["field_test_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (400.0, 1.2), (800.0, 3.1), (1200.0, 6.5), (1600.0, 14.0)),
        columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"),
    )

if "sc_sg_force_df" not in st.session_state:
    st.session_state["sc_sg_force_df"] = pd.DataFrame.from_records(
        ((2.0, 920.0), (5.0, 610.0), (8.0, 290.0), (10.0, 110.0)),
        columns=("Sensor Depth z (m)", "Measured Axial Force P(z) (kN)"),
    )

if "sc_sg_strain_df" not in st.session_state:
    st.session_state["sc_sg_strain_df"] = pd.DataFrame.from_records(
        ((2.0, 108.0), (5.0, 72.0), (8.0, 34.0), (10.0, 13.0)),
        columns=("Sensor Depth z (m)", "Measured Micro-Strain ε(z) (με)"),
    )

if "sc_tt_rel_df" not in st.session_state:
    st.session_state["sc_tt_rel_df"] = pd.DataFrame.from_records(
        ((3.0, 0.35), (6.0, 0.62), (10.0, 0.85)),
        columns=("Tell-Tale Anchor Depth z (m)", "Relative Shortening Δw = w0 - w(z) (mm)"),
    )

if "sc_tt_abs_df" not in st.session_state:
    st.session_state["sc_tt_abs_df"] = pd.DataFrame.from_records(
        ((3.0, 3.80), (6.0, 3.53), (10.0, 3.30)),
        columns=("Tell-Tale Anchor Depth z (m)", "Absolute Settlement w(z) (mm)"),
    )

sg_input_mode = "Measured Axial Force P(z) [kN]"
tt_ref_mode = "Relative to Pile Head: Δw = w0 - w(z) [mm]"
active_sg_df = pd.DataFrame(columns=("Depth z (m)", "Force P(z) (kN)"))
active_tt_df = pd.DataFrame(columns=("Depth z (m)", "Measured Disp (mm)"))

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"))

elif work_mode == "Mode 2: Field Load Test Comparison & Verification":
    st.markdown("### Field Load Test Data (Head & Depth Instrumentation Verification)")
    st.caption(
        "Type all your numbers freely in the tables below without waiting. "
        "When finished, click 'Apply & Save Field Measurements' once to update all graphs."
    )

    if "sc_multi_stage_sensors_df" not in st.session_state:
        st.session_state["sc_multi_stage_sensors_df"] = pd.DataFrame.from_records(
            (
                (500.0, 2.0, 410.0, 0.18),
                (500.0, 5.0, 260.0, 0.32),
                (500.0, 8.0, 110.0, 0.44),
                (1000.0, 2.0, 860.0, 0.42),
                (1000.0, 5.0, 580.0, 0.78),
                (1000.0, 8.0, 290.0, 1.05),
                (1000.0, 10.0, 120.0, 1.22),
            ),
            columns=(
                "Test Load P0 (kN)",
                "Sensor Depth z (m)",
                "Axial Measurement P(z) / σ(z) / ε(z)",
                "Measured Disp (mm)",
            ),
        )

    A_pile_inst = np.pi * (D ** 2) / 4.0

    with st.form("mode2_field_data_form", clear_on_submit=False):
        st.markdown("#### A. Pile Head Load-Settlement Measurements (P0 vs. w0)")
        edited_head_m2 = st.data_editor(
            st.session_state["field_test_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="field_editor_mode2_form",
            column_config={
                "Measured Head Load P0 (kN)": st.column_config.NumberColumn("Measured Head Load P0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
                "Measured Head Settlement w0 (mm)": st.column_config.NumberColumn("Measured Head Settlement w0 (mm)", min_value=0.0, step=0.1, format="%.2f"),
            },
        )

        st.markdown("#### B. Multi-Stage Depth Instrumentation (By Exact Field Test Load P0)")
        m_c1, m_c2 = st.columns(2)
        with m_c1:
            sg_input_mode = st.radio(
                "Axial Sensor Input Unit:",
                (
                    "Measured Axial Force P(z) [kN]",
                    "Measured Axial Stress σ(z) [kPa]",
                    "Measured Micro-Strain ε(z) [με]",
                ),
                horizontal=True,
                key="sc_sg_unit_radio",
            )
        with m_c2:
            tt_ref_mode = st.radio(
                "Tell-Tale Displacement Datum:",
                (
                    "Relative to Pile Head: Δw = w0 - w(z) [mm]",
                    "Absolute Settlement: w(z) [mm]",
                ),
                horizontal=True,
                key="sc_tt_ref_radio",
            )

        edited_ms_m2 = st.data_editor(
            st.session_state["sc_multi_stage_sensors_df"],
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key="sc_multi_stage_editor_form",
            column_config={
                "Test Load P0 (kN)": st.column_config.NumberColumn("Test Load P0 (kN)", min_value=0.0, step=50.0, format="%.1f"),
                "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(L_pile), step=0.5, format="%.2f"),
                "Axial Measurement P(z) / σ(z) / ε(z)": st.column_config.NumberColumn("Axial Measurement", min_value=0.0, step=10.0, format="%.2f"),
                "Measured Disp (mm)": st.column_config.NumberColumn("Measured Disp (mm)", min_value=0.0, step=0.05, format="%.2f"),
            },
        )

        submitted_m2 = st.form_submit_button("Apply & Save Field Measurements", type="primary", use_container_width=True)
        if submitted_m2:
            st.session_state["field_test_df"] = edited_head_m2.copy().reset_index(drop=True)
            st.session_state["sc_multi_stage_sensors_df"] = edited_ms_m2.copy().reset_index(drop=True)
            st.success("Field measurements saved and applied!")

    field_test_df = st.session_state["field_test_df"].copy()
    raw_ms = st.session_state["sc_multi_stage_sensors_df"].copy()
    raw_ms["P0_num"] = pd.to_numeric(raw_ms["Test Load P0 (kN)"], errors="coerce")
    raw_ms["z_num"] = pd.to_numeric(raw_ms["Sensor Depth z (m)"], errors="coerce")
    raw_ms["ax_num"] = pd.to_numeric(raw_ms["Axial Measurement P(z) / σ(z) / ε(z)"], errors="coerce")
    raw_ms["disp_num"] = pd.to_numeric(raw_ms["Measured Disp (mm)"], errors="coerce")
    raw_ms = raw_ms.dropna(subset=["P0_num", "z_num"]).copy()

    if len(raw_ms) > 0:
        if sg_input_mode == "Measured Axial Force P(z) [kN]":
            raw_ms["Force_kN"] = raw_ms["ax_num"]
            raw_ms["Stress_kPa"] = raw_ms["ax_num"] / A_pile_inst
        elif sg_input_mode == "Measured Axial Stress σ(z) [kPa]":
            raw_ms["Stress_kPa"] = raw_ms["ax_num"]
            raw_ms["Force_kN"] = raw_ms["ax_num"] * A_pile_inst
        else:
            raw_ms["Force_kN"] = raw_ms["ax_num"] * 1e-6 * E * A_pile_inst
            raw_ms["Stress_kPa"] = raw_ms["ax_num"] * 1e-6 * E

        st.session_state["sc_clean_multi_sensors"] = raw_ms.sort_values(["P0_num", "z_num"]).reset_index(drop=True)
        avail_test_loads = sorted(st.session_state["sc_clean_multi_sensors"]["P0_num"].unique().tolist())
        sel_stage_p0 = st.selectbox(
            "Select Field Test Load Stage for Section 3 Single-Stage Verification:",
            options=avail_test_loads,
            index=len(avail_test_loads) - 1,
            format_func=lambda x: f"P0 = {x:,.1f} kN ({x/10.0:,.1f} ton)",
            key="sc_sel_stage_p0_box",
        )
        stage_sub = st.session_state["sc_clean_multi_sensors"][
            np.isclose(st.session_state["sc_clean_multi_sensors"]["P0_num"], sel_stage_p0)
        ]
        sg_sub = stage_sub.dropna(subset=["Force_kN"])
        if len(sg_sub) > 0:
            active_sg_df = pd.DataFrame({"Depth z (m)": sg_sub["z_num"], "Force P(z) (kN)": sg_sub["Force_kN"]}).reset_index(drop=True)
        tt_sub = stage_sub.dropna(subset=["disp_num"])
        if len(tt_sub) > 0:
            active_tt_df = pd.DataFrame({"Depth z (m)": tt_sub["z_num"], "Measured Disp (mm)": tt_sub["disp_num"]}).reset_index(drop=True)
    else:
        st.session_state["sc_clean_multi_sensors"] = pd.DataFrame()


else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Pile Properties)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear laws (δ_peak -> δ_res), "
        "and test pile geometry, this module calibrates site-specific lateral stress (λ_σ) and base resistance (λ_base) "
        "against field load test measurements, then saves the calibrated profile for new design piles (e.g., 10m test -> 7m design)."
    )
    ba_c1, ba_c2, ba_c3 = st.columns(3)
    with ba_c1:
        D_test_ba = st.number_input("Test Pile Diameter D_test (m):", min_value=0.2, max_value=3.0, value=float(D), step=0.05)
    with ba_c2:
        L_test_ba = st.number_input("Test Pile Length L_test (m):", min_value=1.0, max_value=100.0, value=float(L_pile), step=0.5)
    with ba_c3:
        cal_base_opt = st.checkbox("Also Calibrate Base Resistance (λ_base)", value=True)

    st.session_state["field_test_df"] = st.data_editor(
        st.session_state["field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="field_editor_mode3",
    )
    field_test_df = st.session_state["field_test_df"].copy()

    def _eval_head_settlement_for_load(df_sim, E_val, D_val, p_target, b_type, B_p, q_u, k_i, b_tbl):
        if p_target <= 1e-6:
            return 0.0
        f_lim = find_max_friction_load_zero_base(df_sim, E_val, D_val)
        if p_target <= f_lim:
            res_p = run_pile_model_partial_load(df_sim, E_val, D_val, p_target)
            return float(res_p[1].item(0) * 1000.0)
        lw, hw = 0.0, 0.5
        for _ in range(45):
            mw = 0.5 * (lw + hw)
            rt = run_pile_model_from_base(df_sim, E_val, D_val, mw, b_type, B_p, q_u, k_i, b_tbl)
            if float(rt[4].item(0)) < p_target:
                lw = mw
            else:
                hw = mw
        rf = run_pile_model_from_base(df_sim, E_val, D_val, 0.5 * (lw + hw), b_type, B_p, q_u, k_i, b_tbl)
        if p_target > float(rf[4].item(0)) + 5.0:
            return float(rf[1].item(0) * 1000.0) + 0.15 * (p_target - float(rf[4].item(0)))
        return float(rf[1].item(0) * 1000.0)

    @st.cache_data(show_spinner=False)
    def _run_fast_back_analysis(full_soil_df, L_test_ba, D_test_ba, E, p_meas_tup, w_meas_tup, cal_base_opt, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table):
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, L_test_ba, max_dz=2.0)
        p_meas = np.array(p_meas_tup, dtype=float)
        w_meas = np.array(w_meas_tup, dtype=float)
        base_sig_orig = test_layers_ba["Initial Pressuremeter σ'h (kPa)"].values.copy()

        def _score_app(ls_v, lb_v):
            df_try = test_layers_ba.copy()
            df_try["Initial Pressuremeter σ'h (kPa)"] = base_sig_orig * ls_v
            f_lim = find_max_friction_load_zero_base(df_try, E, D_test_ba)
            err_sq = 0.0
            for pm, wm in zip(p_meas, w_meas):
                if pm <= f_lim:
                    res_p = run_pile_model_partial_load(df_try, E, D_test_ba, pm)
                    w_pred = float(res_p[1].item(0) * 1000.0)
                else:
                    lw, hw = 0.0, 0.20
                    for _ in range(9):
                        mw = 0.5 * (lw + hw)
                        rt = run_pile_model_from_base(
                            df_try, E, D_test_ba, mw, base_model_type,
                            B_parab * lb_v, q_ult_hyp * lb_v, k_init_hyp * lb_v, default_base_table
                        )
                        if float(rt[4].item(0)) < pm:
                            lw = mw
                        else:
                            hw = mw
                    rf = run_pile_model_from_base(
                        df_try, E, D_test_ba, 0.5 * (lw + hw), base_model_type,
                        B_parab * lb_v, q_ult_hyp * lb_v, k_init_hyp * lb_v, default_base_table
                    )
                    p_ach = float(rf[4].item(0))
                    w_pred = float(rf[1].item(0) * 1000.0) + (0.15 * (pm - p_ach) if pm > p_ach + 5.0 else 0.0)
                err_sq += (w_pred - wm) ** 2
            return float(np.sqrt(err_sq / len(p_meas)))

        best_err = _score_app(1.0, 1.0)
        best_lam_s, best_lam_b = 1.0, 1.0
        b_coarse = [0.6, 0.8, 1.0, 1.25, 1.6, 2.2] if cal_base_opt else [1.0]
        for ls in [0.6, 0.8, 1.0, 1.25, 1.6, 2.2, 3.0]:
            for lb in b_coarse:
                ev = _score_app(float(ls), float(lb))
                if ev < best_err - 1e-4:
                    best_err, best_lam_s, best_lam_b = ev, float(ls), float(lb)

        b_fine = np.linspace(max(0.3, best_lam_b - 0.15), best_lam_b + 0.15, 5) if cal_base_opt else [1.0]
        for ls in np.linspace(max(0.3, best_lam_s - 0.15), best_lam_s + 0.15, 5):
            for lb in b_fine:
                ev = _score_app(float(ls), float(lb))
                if ev < best_err - 1e-4:
                    best_err, best_lam_s, best_lam_b = ev, float(ls), float(lb)

        cal_full_df = full_soil_df.copy()
        cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s).round(1)
        return best_lam_s, best_lam_b, best_err, cal_full_df


    if st.button("Run Back-Analysis Calibration on Site Profile", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Head Load P0 (kN)"] > 0]
        if len(clean_ba) == 0 or len(full_soil_df) == 0:
            st.warning("Please enter at least one positive field load-settlement point.")
        else:
            with st.spinner("Calibrating site parameters (fast cached solver)..."):
                p_tup = tuple(clean_ba["Measured Head Load P0 (kN)"].values.astype(float).tolist())
                w_tup = tuple(clean_ba["Measured Head Settlement w0 (mm)"].values.astype(float).tolist())
                best_lam_s, best_lam_b, best_err, cal_full_df = _run_fast_back_analysis(
                    full_soil_df, L_test_ba, D_test_ba, E, p_tup, w_tup, cal_base_opt,
                    base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                )
                st.session_state["ba_result"] = {
                    "lam_s": best_lam_s,
                    "lam_b": best_lam_b,
                    "rmse": best_err,
                    "cal_df": cal_full_df,
                    "D_test": D_test_ba,
                    "L_test": L_test_ba,
                }



    if "ba_result" in st.session_state:
        ba_res = st.session_state["ba_result"]
        st.success(
            f"Back-Analysis Complete (Test Pile D={ba_res['D_test']}m, L={ba_res['L_test']}m): "
            f"Calibrated Lateral Stress Factor λ_σ = {ba_res['lam_s']:.3f} | "
            f"Base Resistance Factor λ_base = {ba_res['lam_b']:.3f} | "
            f"Fit RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        ba_btn_c1, ba_btn_c2 = st.columns(2)
        with ba_btn_c1:
            if st.button("Save & Apply Calibrated Site Profile (Shaft + Base)", type="primary", use_container_width=True):
                if "ba_backup_state" not in st.session_state:
                    st.session_state["ba_backup_state"] = {
                        "layers_df": st.session_state["sc_layers_df"].copy(),
                        "q_ult": float(st.session_state.get("sc_q_ult", 3500.0)),
                        "k_init": float(st.session_state.get("sc_k_init", 150000.0)),
                        "B_parab": float(st.session_state.get("sc_B_parab", 1500.0)),
                        "pm_mode": str(st.session_state.get("sc_pm_mode", "Effective Stress σ'h (kPa) — GWT Already Deducted")),
                    }
                lb_val = float(ba_res["lam_b"])
                st.session_state["sc_layers_df"] = ba_res["cal_df"].copy()
                st.session_state["sc_editor_ver"] = st.session_state.get("sc_editor_ver", 0) + 1
                st.session_state["pending_loaded_sidebar"] = {
                    "sc_pm_mode": "Effective Stress σ'h (kPa) — GWT Already Deducted",
                    "sc_q_ult": round(float(st.session_state.get("sc_q_ult", 3500.0)) * lb_val, 1),
                    "sc_k_init": round(float(st.session_state.get("sc_k_init", 150000.0)) * lb_val, 1),
                    "sc_B_parab": round(float(st.session_state.get("sc_B_parab", 1500.0)) * lb_val, 1),
                }
                st.rerun()

        with ba_btn_c2:
            if "ba_backup_state" in st.session_state:
                if st.button("Undo Calibration (Restore Original Profile)", use_container_width=True):
                    bk = st.session_state.pop("ba_backup_state")
                    st.session_state["sc_layers_df"] = bk["layers_df"].copy()
                    st.session_state["sc_editor_ver"] = st.session_state.get("sc_editor_ver", 0) + 1
                    st.session_state["pending_loaded_sidebar"] = {
                        "sc_pm_mode": bk["pm_mode"],
                        "sc_q_ult": bk["q_ult"],
                        "sc_k_init": bk["k_init"],
                        "sc_B_parab": bk["B_parab"],
                    }
                    st.rerun()



@st.cache_data(show_spinner=False)
def compute_load_settlement_curve(layers_df, E, D, P_max_user, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table):
    F_fric_at_zero_base = find_max_friction_load_zero_base(layers_df, E, D)
    P0_list, w0_tot_list, w0_el_list, w0_fr_list, Pbase_list, cum_fric_list = [], [], [], [], [], []
    partial_loads = []

    if F_fric_at_zero_base > 0:
        partial_loads = np.linspace(0.0, min(F_fric_at_zero_base, P_max_user), 15)

    for p_val in partial_loads:
        _, wt, we, wf, Pn, _, _, _, _, cf, _, _, _ = run_pile_model_partial_load(layers_df, E, D, p_val)
        P0_list.append(float(Pn.item(0)))
        w0_tot_list.append(float(wt.item(0) * 1000.0))
        w0_el_list.append(float(we.item(0) * 1000.0))
        w0_fr_list.append(float(wf.item(0) * 1000.0))
        Pbase_list.append(0.0)
        cum_fric_list.append(float(cf.item(-1)))

    if P_max_user > F_fric_at_zero_base:
        wb_grid = np.linspace(0.0001, 0.15, 50)
        last_w_mm = w0_tot_list[-1] if len(w0_tot_list) > 0 else 0.0
        for wb in wb_grid:
            _, wt, we, wf, Pn, _, _, _, _, cf, _, _, _ = run_pile_model_from_base(
                layers_df, E, D, wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
            )
            p_curr = float(Pn.item(0))
            w_curr_mm = float(wt.item(0) * 1000.0)
            if w_curr_mm > last_w_mm and p_curr >= F_fric_at_zero_base * 0.85:
                P0_list.append(p_curr)
                w0_tot_list.append(w_curr_mm)
                w0_el_list.append(float(we.item(0) * 1000.0))
                w0_fr_list.append(float(wf.item(0) * 1000.0))
                Pbase_list.append(float(Pn.item(-1)))
                cum_fric_list.append(float(cf.item(-1)))
                last_w_mm = w_curr_mm

            if p_curr >= P_max_user:
                break

    return F_fric_at_zero_base, P0_list, w0_tot_list, w0_el_list, w0_fr_list, Pbase_list, cum_fric_list


if len(layers_df) > 0:
    (
        F_fric_at_zero_base,
        P0_list,
        w0_tot_list,
        w0_el_list,
        w0_fr_list,
        Pbase_list,
        cum_fric_list,
    ) = compute_load_settlement_curve(
        layers_df, E, D, P_max_user, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
    )

    st.subheader("2. Interactive Load Evaluation & Simulation Results")

    target_P0 = st.slider(
        "Select Evaluation Head Load P0 (kN):",
        min_value=0.0,
        max_value=float(P_max_user),
        value=min(round(F_fric_at_zero_base * 0.5, 1), float(P_max_user)),
        step=10.0,
    )

    if target_P0 <= F_fric_at_zero_base:
        (
            depths,
            w_total_node,
            w_elastic_node,
            w_fric_node,
            P_node,
            t_peak_seg,
            t_res_seg,
            t_mob_seg,
            F_fric_seg,
            cum_fric_seg,
            dw_elastic_seg,
            q_base,
            state_seg,
        ) = run_pile_model_partial_load(layers_df, E, D, target_P0)
    else:
        low_wb, high_wb = 0.0, 0.5
        for _ in range(55):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_pile_model_from_base(
                layers_df, E, D, mid_wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
            )
            P_node_tmp = res_tmp[4]
            if float(P_node_tmp.item(0)) < target_P0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb

        (
            depths,
            w_total_node,
            w_elastic_node,
            w_fric_node,
            P_node,
            t_peak_seg,
            t_res_seg,
            t_mob_seg,
            F_fric_seg,
            cum_fric_seg,
            dw_elastic_seg,
            q_base,
            state_seg,
        ) = run_pile_model_from_base(
            layers_df, E, D, 0.5 * (low_wb + high_wb), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
        )

    p0_eval = float(P_node.item(0))
    w0_tot_eval = float(w_total_node.item(0) * 1000.0)
    w0_el_eval = float(w_elastic_node.item(0) * 1000.0)
    w0_fr_eval = float(w_fric_node.item(0) * 1000.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Head Load P0", f"{p0_eval:,.1f} kN", f"{p0_eval/10.0:,.1f} ton")
    m2.metric("Total Head Disp w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Base Load P_base", f"{float(P_node.item(-1)):,.1f} kN", f"q_base: {q_base:,.0f} kPa")
    m4.metric("Friction Load (q_base=0)", f"{F_fric_at_zero_base:,.1f} kN")

    if target_P0 > p0_eval + 5.0:
        st.error(f"Geotechnical Bearing Failure: Applied head load ({target_P0:,.0f} kN) exceeds ultimate pile capacity ({p0_eval:,.1f} kN).")

    st.info(
        f"Head Displacement Breakdown: Elastic = {w0_el_eval:.2f} mm | Friction/Soil = {w0_fr_eval:.2f} mm | Total = {w0_tot_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    fig_soil = plot_pile_soil_cross_section(full_soil_df, L_pile, D, P_node, t_mob_seg, state_seg, q_base)
    c_vis.pyplot(fig_soil)

    fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
    ax_a.plot(w0_tot_list, P0_list, label="Model: Total Disp (w_total)", color="#1f497d", linewidth=2.4)
    ax_a.plot(w0_el_list, P0_list, "--", label="Model: Elastic Shortening (w_elastic)", color="#2e75b6")
    ax_a.plot(w0_fr_list, P0_list, "-.", label="Model: Friction/Base Disp (w_fric)", color="#e67e22")

    clean_field = field_test_df.dropna()
    if len(clean_field) > 0:
        ax_a.plot(
            clean_field.get("Measured Head Settlement w0 (mm)"),
            clean_field.get("Measured Head Load P0 (kN)"),
            "o-",
            color="#8e44ad",
            linewidth=1.8,
            markersize=6,
            label="Field Load Test (Measured)",
        )

    ax_a.axhline(F_fric_at_zero_base, color="green", linestyle=":", label=f"Friction Limit q_base=0 ({F_fric_at_zero_base:.0f} kN)")
    ax_a.scatter([w0_tot_eval], [p0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
    max_p_field_y = float(clean_field["Measured Head Load P0 (kN)"].max()) if len(clean_field) > 0 else 0.0
    ax_a.set_ylim(0, max(P_max_user * 1.05, max_p_field_y * 1.08))
    max_w_field_x = float(clean_field["Measured Head Settlement w0 (mm)"].max()) if len(clean_field) > 0 else 0.0
    max_w_curve_x = max([w for p, w in zip(P0_list, w0_tot_list) if p <= P_max_user], default=50.0)
    auto_x_lim = max(50.0, max_w_field_x * 1.15, w0_tot_eval * 1.15, min(max_w_curve_x * 1.1, 250.0))
    ax_a.set_xlim(0, auto_x_lim)

    ax_a.set_xlabel("Pile Head Settlement w0 (mm)", fontname="Times New Roman")
    ax_a.set_ylabel("Pile Head Load P0 (kN)", fontname="Times New Roman")
    ax_a.set_title(f"Load-Settlement Curve (0 to {P_max_user:,.0f} kN)", fontname="Times New Roman", fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8)
    plt.tight_layout()
    c_curve.pyplot(fig_ls)

    st.markdown("---")
    st.subheader("2B. Multi-Stage Simulated Load Test & Depth Instrumentation Comparison")

    clean_ms_df = st.session_state.get("sc_clean_multi_sensors", pd.DataFrame())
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
            key="sim_max_load_input",
        )
    with col_sim2:
        if has_field_depth_stages:
            use_exact_field_loads = st.checkbox(
                "Use Exact Field Test Load Stages from Section B Table (Uncheck for 10 Equal Increments)",
                value=True,
                key="sc_use_exact_field_loads_cb",
            )
        else:
            use_exact_field_loads = False
            st.caption("No depth sensor stages entered in Mode 2 — simulation automatically divides P_max into 10 equal increments.")

    run_10_steps_btn = st.button("Run Multi-Stage Load Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn:
        A_pile = np.pi * (D ** 2) / 4.0
        if has_field_depth_stages and use_exact_field_loads:
            p_from_b = clean_ms_df["P0_num"].dropna().tolist()
            p_from_a = clean_field["Measured Head Load P0 (kN)"].dropna().tolist() if len(clean_field) > 0 else []
            field_p_list = sorted(set(round(float(p), 1) for p in (p_from_a + p_from_b) if p > 0.0))
            step_loads = np.array([0.0] + field_p_list, dtype=float)
        else:
            step_loads = np.linspace(0.0, float(sim_max_load), 11)

        sim_records = []
        step_profiles = []

        for step_idx, p_req in enumerate(step_loads):
            if p_req <= F_fric_at_zero_base + 0.05:
                res_s = run_pile_model_partial_load(layers_df, E, D, min(p_req, F_fric_at_zero_base))
            else:
                low_wb, high_wb = 0.0, 0.15
                for _ in range(55):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_pile_model_from_base(
                        layers_df, E, D, mid_wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                    )
                    if float(res_tmp[4].item(0)) < p_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_pile_model_from_base(
                    layers_df, E, D, 0.5 * (low_wb + high_wb), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                )


            d_s, wt_s, we_s, wf_s, Pn_s, qb_s = res_s[0], res_s[1], res_s[2], res_s[3], res_s[4], res_s[11]
            p_act = float(Pn_s.item(0))
            wt_mm = float(wt_s.item(0) * 1000.0)
            we_mm = float(we_s.item(0) * 1000.0)
            wf_mm = float(wf_s.item(0) * 1000.0)
            pb_kn = float(Pn_s.item(-1))
            st_msg = "OK (Friction)" if p_req <= F_fric_at_zero_base else ("Plunging Failure!" if p_req > p_act + 5.0 else "OK (Shaft + Base)")

            sim_records.append({
                "Step": step_idx,
                "Target Load (kN)": round(float(p_req), 1),
                "Achieved Load P0 (kN)": round(p_act, 1),
                "Head Settlement w0 (mm)": round(wt_mm, 2),
                "Elastic Comp. (mm)": round(we_mm, 2),
                "Soil/Base Disp. (mm)": round(wf_mm, 2),
                "Base Load P_base (kN)": round(pb_kn, 1),
                "Base Stress q_base (kPa)": round(float(qb_s), 1),
                "Status": st_msg,
            })

            step_profiles.append({
                "step": step_idx,
                "P0": p_act,
                "w0_mm": wt_mm,
                "depths": d_s,
                "w_mm": wt_s * 1000.0,
                "sigma_kPa": Pn_s / A_pile,
                "P_kN": Pn_s,
            })

        st.session_state["sim_10_df"] = pd.DataFrame(sim_records)
        st.session_state["sim_10_profiles"] = step_profiles

    if "sim_10_df" in st.session_state:
        sim_10_df = st.session_state["sim_10_df"]
        step_profiles = st.session_state.get("sim_10_profiles", [])
        st.dataframe(sim_10_df, use_container_width=True, hide_index=True)

        valid_sim_df = sim_10_df[sim_10_df["Status"] != "Plunging Failure!"]
        fig_10, ax_10 = plt.subplots(figsize=(8.6, 4.6))
        env_pts = [(p, w) for p, w in zip(P0_list, w0_tot_list) if not (p == 0 and w > 0) and not (w == 0 and p > 0)]
        ax_10.plot([x[0] for x in env_pts], [x[1] for x in env_pts], color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Model Envelope (Continuous)")
        ax_10.plot(
            valid_sim_df["Achieved Load P0 (kN)"],
            valid_sim_df["Head Settlement w0 (mm)"],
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
        max_w_v = float(valid_sim_df["Head Settlement w0 (mm)"].max()) if len(valid_sim_df) > 0 else 20.0
        max_w_f = float(clean_field["Measured Head Settlement w0 (mm)"].max()) if len(clean_field) > 0 else 0.0
        max_y_10 = max(max_w_v * 1.25, max_w_f * 1.15, 25.0)
        ax_10.set_ylim(max_y_10, 0)
        max_p_f = float(clean_field["Measured Head Load P0 (kN)"].max()) if len(clean_field) > 0 else 0.0
        ax_10.set_xlim(0, max(float(sim_10_df["Achieved Load P0 (kN)"].max()) * 1.15, max_p_f * 1.12, 200.0))
        ax_10.set_xlabel("Pile Head Load P0 (kN)", fontsize=10.5, fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Pile Head Settlement w0 (mm)", fontsize=10.5, fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("Multi-Stage Simulated Load Test vs. Field Data", fontsize=12, fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=8.5, loc="lower left", frameon=True)
        plt.tight_layout()
        st.pyplot(fig_10, use_container_width=False)
        fig_10_for_excel = fig_10

        st.markdown("#### Depth Profiles Across Load Stages (Model Curves vs. Measured Field Points)")
        stage_filter_opt = ["Show All Load Stages"] + [
            f"Stage {p['step']}: P0 = {p['P0']:,.1f} kN ({p['P0']/10.0:,.1f} ton)"
            for p in step_profiles if p["P0"] > 0
        ]
        selected_stage_view = st.selectbox(
            "Filter Depth Profile Comparison by Load Stage (e.g., Inspect Single 100-ton Stage):",
            options=stage_filter_opt,
            index=0,
            key="sc_stage_filter_view",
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
                ax_10w.plot(
                    prof["w_mm"],
                    prof["depths"],
                    marker="o",
                    markersize=4.5,
                    linewidth=1.8,
                    color=col_c,
                    label=f"Model: P0={prof['P0']:.0f} kN",
                )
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
                        ax_10w.scatter(
                            w_plot_meas,
                            sub_f["z_num"].values,
                            marker="D",
                            s=55,
                            color=col_c,
                            edgecolor="black",
                            zorder=8,
                            label=f"Measured: P0={prof['P0']:.0f} kN",
                        )

            ax_10w.invert_yaxis()
            ax_10w.set_xlabel("Axial Displacement w(z) [mm]", fontweight="bold", fontname="Times New Roman")
            ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_10w.set_title("Displacement Along Pile (Model vs. Field)", fontweight="bold", fontname="Times New Roman")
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
                ax_10s.plot(
                    prof["P_kN"],
                    prof["depths"],
                    marker="^",
                    markersize=4.5,
                    linewidth=1.8,
                    color=col_c,
                    label=f"Model: P0={prof['P0']:.0f} kN",
                )
            if has_field_depth_stages:
                all_s = clean_ms_df.dropna(subset=["Force_kN"])
                for idx_f, (p_f_val, grp_s) in enumerate(all_s.groupby("P0_num")):
                    lbl_f = f"Stage {idx_f+1}: P0 = {p_f_val:,.1f} kN ({p_f_val/10.0:,.1f} ton)"
                    if selected_stage_view != "Show All Load Stages" and f"P0 = {p_f_val:,.1f} kN" not in selected_stage_view:
                        continue
                    ax_10s.scatter(
                        grp_s["Force_kN"].values,
                        grp_s["z_num"].values,
                        marker="s",
                        s=60,
                        color=cmap_steps(idx_f % 10),
                        edgecolor="black",
                        zorder=9,
                        label=f"Measured: P0={p_f_val:.0f} kN",
                    )

            ax_10s.invert_yaxis()
            ax_10s.set_xlabel("Axial Force P(z) [kN]", fontweight="bold", fontname="Times New Roman")
            ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_10s.set_title("Axial Force Along Pile (Model vs. Field)", fontweight="bold", fontname="Times New Roman")
            ax_10s.grid(True, linestyle="--", alpha=0.5)
            ax_10s.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5, framealpha=0.95)
            plt.tight_layout()
            st.pyplot(fig_10s, use_container_width=False)
            fig_10s_for_excel = fig_10s




    st.subheader("3. Combined Depth Profile: Axial Load & Settlement Along the Pile")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.2))

    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        bg_col = SOIL_COLORS.get(s_type, "#f2f4f4")
        ax_load.axhspan(z_top, z_bot, facecolor=bg_col, alpha=0.35)
        if z_bot - z_top >= 0.35:
            ax_load.text(
                max(float(P_node.item(0)) * 0.02, 5.0),
                0.5 * (z_top + z_bot),
                f"{s_type} (τ={t_mob_seg.item(i):.1f} kPa)",
                va="center",
                ha="left",
                fontsize=8,
                color="#2c3e50",
                alpha=0.85,
                fontname="Times New Roman",
            )

    line1 = ax_load.plot(P_node, depths, marker="^", markersize=7, linewidth=2.6, color="#8e44ad", label="Model: Axial Load P(z) [kN]")
    max_p_plot = max(float(P_node.item(0)) * 1.15, 50.0)
    max_w_plot_top = max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0)

    rmse_messages = []
    if work_mode == "Mode 2: Field Load Test Comparison & Verification" and len(active_sg_df) > 0:
        z_sg = active_sg_df["Depth z (m)"].values.astype(float)
        p_sg = active_sg_df["Force P(z) (kN)"].values.astype(float)
        p_model_interp = np.interp(z_sg, depths, P_node)
        rmse_p = float(np.sqrt(np.mean((p_model_interp - p_sg) ** 2)))
        rmse_messages.append(f"Strain Gauge Axial Force RMSE = {rmse_p:.1f} kN ({len(z_sg)} sensors)")
        max_p_plot = max(max_p_plot, float(np.max(p_sg)) * 1.15)
        sg_lbl = "Measured: Strain Gauges P(z) [kN]" if sg_input_mode == "Measured Axial Force P(z) [kN]" else "Measured: Strain Gauges (Converted from με) [kN]"
        line1_meas = ax_load.plot(
            p_sg,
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

    ax_load.set_xlabel("Axial Load Along Pile P(z) [kN]", color="#8e44ad", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_load.tick_params(axis="x", labelcolor="#8e44ad")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max_p_plot)
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(
        w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Model: Total Settlement w(z) [mm]"
    )

    if work_mode == "Mode 2: Field Load Test Comparison & Verification" and len(active_tt_df) > 0:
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
        rmse_messages.append(f"Tell-Tale Depth Settlement RMSE = {rmse_w:.2f} mm ({len(z_tt)} sensors)")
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

    ax_disp.set_xlabel("Settlement Along Pile w(z) [mm]", color="#1f497d", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")
    ax_disp.set_xlim(0.0, max_w_plot_top)

    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax_load.legend(lines, labels, loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5)
    ax_load.set_title(
        f"Load Transfer & Settlement Distribution Along Pile (P0 = {p0_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)",
        fontsize=11.5,
        fontweight="bold",
        fontname="Times New Roman",
        pad=14,
    )
    plt.tight_layout()
    st.pyplot(fig_comb)
    if len(rmse_messages) > 0:
        st.success("Depth Instrumentation Verification Fit:  " + "   |   ".join(rmse_messages))
    if work_mode == "Mode 2: Field Load Test Comparison & Verification" and len(active_sg_df) > 0:
        if float(active_sg_df["Force P(z) (kN)"].max()) > p0_eval + 1.0:
            st.warning(f"Note: Max measured Strain Gauge force ({float(active_sg_df['Force P(z) (kN)'].max()):,.1f} kN) exceeds the currently selected Evaluation Head Load P0 ({p0_eval:,.1f} kN). Adjust the P0 slider above to match the test load stage.")

    st.markdown("---")
    st.subheader("4. Direct Shear Curves (τ - Δx) & Current Layer Operating Points")
    fig_ds, ax_ds = plt.subplots(figsize=(10.5, 5.2))
    cmap = plt.get_cmap("tab10")

    max_w_plot = max(
        float(layers_df.get("Residual Disp w_res (mm)").max()) * 1.4,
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

        tau_curve = [calc_shear_stress(wm / 1000.0, t_p, t_r, w_p, w_r)[0] for wm in w_grid_mm]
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
    st.subheader("5. Export Full Engineering Report to Excel (Print-Ready)")
    st.caption("Click 'Prepare Excel Report' when you are ready to export charts and tables (keeps the interface fast during editing).")

    if st.button("Prepare Full Excel Report with Charts", type="primary"):
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            workbook = writer.book

            summary_rows = (
                ("Pile Material", pile_mat),
                ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
                ("Pile Diameter D (m)", f"{D:.2f}"),
                ("Operator-Set Pile Length L (m)", f"{L_pile:.2f}"),
                ("Soil Profile Preset", soil_preset),
                ("Evaluation Head Load P0 (kN)", f"{p0_eval:,.1f}"),
                ("Total Head Settlement w0 (mm)", f"{w0_tot_eval:.2f}"),
                ("Elastic Shortening (mm)", f"{w0_el_eval:.2f}"),
                ("Friction/Base Settlement (mm)", f"{w0_fr_eval:.2f}"),
                ("Base Load P_base (kN)", f"{float(P_node.item(-1)):,.1f}"),
                ("Base Stress q_base (kPa)", f"{q_base:,.1f}"),
                ("Ultimate Base Stress q_ult (kPa)", f"{q_ult_hyp:,.1f}"),
                ("Initial Base Stiffness k_init (kPa/m)", f"{k_init_hyp:,.1f}"),
                ("Max Friction Load q_base=0 (kN)", f"{F_fric_at_zero_base:,.1f}"),

                (
                    "Back-Analysis Site Calibration",
                    f"λ_σ = {st.session_state['ba_result']['lam_s']:.3f}, λ_base = {st.session_state['ba_result']['lam_b']:.3f} (RMSE={st.session_state['ba_result']['rmse']:.2f} mm)"
                    if "ba_result" in st.session_state
                    else "Not Applied (Initial Lab/Pressuremeter Data)",
                ),
            )

            summary_df = pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value"))
            summary_df.to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

            export_layers_df = pd.DataFrame({
                "Layer": range(1, len(layers_df) + 1),
                "Soil Type": layers_df["Soil Type"],
                "Depth (m)": [f"{depths[i]:.2f} - {depths[i+1]:.2f}" for i in range(len(layers_df))],
                "Total Disp (mm)": w_total_node[:-1] * 1000.0,
                "Elastic Shortening (mm)": dw_elastic_seg * 1000.0,
                "Friction Disp (mm)": w_fric_node[:-1] * 1000.0,
                "Peak Shear (kPa)": t_peak_seg,
                "Residual Shear (kPa)": t_res_seg,
                "Mobilized Shear (kPa)": t_mob_seg,
                "Layer Friction (kN)": F_fric_seg,
                "Axial Load at Top (kN)": P_node[:-1],
                "State": state_seg,
            })
            export_layers_df.to_excel(writer, sheet_name="Summary & Results", startrow=17, index=False)

            ws_res = writer.sheets["Summary & Results"]
            prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
            title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

            ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_res.write(1, 0, "Pile Geomechanical Analysis Report", title_fmt)
            ws_res.set_column("A:B", 28)
            ws_res.set_column("C:L", 16)
            ws_res.set_landscape()
            ws_res.fit_to_pages(1, 0)

            full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
            ws_in = writer.sheets["Soil Input Data"]
            ws_in.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_in.write(1, 0, "Input Soil Profile & Pressuremeter Parameters", title_fmt)
            ws_in.set_column("A:H", 22)
            ws_in.set_landscape()
            ws_in.fit_to_pages(1, 0)

            curve_df = pd.DataFrame({
                "Head Load P0 (kN)": P0_list,
                "Total Settlement w0 (mm)": w0_tot_list,
                "Elastic Shortening (mm)": w0_el_list,
                "Friction/Base Settlement (mm)": w0_fr_list,
                "Base Load P_base (kN)": Pbase_list,
                "Cumulative Friction (kN)": cum_fric_list,
            })
            curve_df.to_excel(writer, sheet_name="Load-Settlement Curve", startrow=2, index=False)
            ws_curve = writer.sheets["Load-Settlement Curve"]
            ws_curve.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_curve.write(1, 0, "Calculated Load-Settlement Curve Points", title_fmt)
            ws_curve.set_column("A:F", 24)
            if len(st.session_state.get("field_test_df", pd.DataFrame())) > 0:
                st.session_state["field_test_df"].to_excel(writer, sheet_name="Head_Load_Test", index=False)
            if len(st.session_state.get("sc_multi_stage_sensors_df", pd.DataFrame())) > 0:
                st.session_state["sc_multi_stage_sensors_df"].to_excel(writer, sheet_name="Depth_Sensors_By_Load", index=False)

            if work_mode == "Mode 2: Field Load Test Comparison & Verification" and (len(active_sg_df) > 0 or len(active_tt_df) > 0):
                ws_inst = workbook.add_worksheet("Depth Instrumentation")
                ws_inst.write(0, 0, "Prof. Uri Komornik", prof_fmt)
                ws_inst.write(1, 0, f"Field Depth Instrumentation Comparison (Evaluation Load P0 = {p0_eval:,.1f} kN)", title_fmt)
                ws_inst.set_column("A:E", 24)
                next_r = 3
                if len(active_sg_df) > 0:
                    sg_xl = active_sg_df.copy()
                    sg_xl["Model Force P(z) (kN)"] = np.round(np.interp(sg_xl["Depth z (m)"].values, depths, P_node), 1)
                    sg_xl["Diff (Meas - Model) (kN)"] = np.round(sg_xl["Force P(z) (kN)"] - sg_xl["Model Force P(z) (kN)"], 1)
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

            if "sim_10_df" in st.session_state:
                sim_export_df = st.session_state["sim_10_df"]
                sim_export_df.to_excel(writer, sheet_name="10-Step Simulation", startrow=2, index=False)
                ws_sim = writer.sheets["10-Step Simulation"]
                ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
                ws_sim.write(1, 0, "10-Increment Simulated Load Test Results", title_fmt)
                ws_sim.set_column("A:I", 20)
                ws_sim.set_landscape()
                ws_sim.fit_to_pages(1, 0)

            ws_charts = workbook.add_worksheet("Engineering Charts")
            ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_charts.write(1, 0, "Pile Analysis Graphical Output", title_fmt)
            ws_charts.set_landscape()
            ws_charts.fit_to_pages(1, 5)

            chart_list = [(fig_soil, "A4", 0.62), (fig_ls, "J4", 0.62), (fig_comb, "A30", 0.62), (fig_ds, "A56", 0.62)]
            if fig_10_for_excel is not None:
                chart_list.append((fig_10_for_excel, "A82", 0.62))
            if fig_10w_for_excel is not None:
                chart_list.append((fig_10w_for_excel, "A108", 0.62))
            if fig_10s_for_excel is not None:
                chart_list.append((fig_10s_for_excel, "J108", 0.62))

            for idx_c, (fig_obj, cell_pos, scale_val) in enumerate(chart_list):
                img_buf = io.BytesIO()
                fig_obj.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
                img_buf.seek(0)
                ws_charts.insert_image(cell_pos, f"chart_{idx_c}.png", {"image_data": img_buf, "x_scale": scale_val, "y_scale": scale_val})

        st.session_state["sc_ready_excel_bytes"] = excel_buffer.getvalue()
        st.success("Excel Report is ready for download below!")

    if "sc_ready_excel_bytes" in st.session_state:
        st.download_button(
            label="Download Full Excel Report with Charts (.xlsx)",
            data=st.session_state["sc_ready_excel_bytes"],
            file_name=f"Pile_Full_Report_D{D}_L{L_pile:.1f}m.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

