import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Slurry Wall / Barrette Model - Compression", layout="wide")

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
    <div class="sub-title">Geomechanical Foundation Model — Slurry Wall / Barrette Compression &amp; Load Test</div>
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
        "Mode 3: Back-Analysis & Site Calibration (Test Barrette -> Design Barrette)",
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


def slice_layers_to_pile_length(raw_layers_df, L_wall):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= L_wall - 1e-6:
            break
        if z_bot > L_wall + 1e-6:
            row["Bottom Depth (m)"] = round(L_wall, 3)
            row["Layer Thickness (m)"] = round(L_wall - z_prev, 3)
            rows.append(row)
            z_prev = L_wall
            break
        row["Layer Thickness (m)"] = round(z_bot - z_prev, 3)
        rows.append(row)
        z_prev = z_bot

    if len(rows) > 0 and z_prev < L_wall - 1e-6:
        ext_row = rows[-1].copy()
        ext_row["Layer Thickness (m)"] = round(L_wall - z_prev, 3)
        ext_row["Bottom Depth (m)"] = round(L_wall, 3)
        rows.append(ext_row)

    return pd.DataFrame(rows).reset_index(drop=True)


def run_barrette_partial_load(layers_df, E, B_w, L_w, target_P0):
    A = B_w * L_w
    U = 2.0 * (B_w + L_w)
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
def find_max_friction_load_zero_base(layers_df, E, B_w, L_w):
    U = 2.0 * (B_w + L_w)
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
        res = run_barrette_partial_load(layers_df, E, B_w, L_w, mid_P)
        P_node_res = res[4]
        if float(P_node_res[-1]) <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P

    return low_P


def run_barrette_from_base(
    layers_df, E, B_w, L_w, w_base_m, base_model_type, B_parab, q_ult_hyp, k_init_hyp, base_table_df
):
    A = B_w * L_w
    U = 2.0 * (B_w + L_w)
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


def plot_barrette_soil_cross_section(full_soil_df, wall_depth_m, B_w, L_w, P_node, t_mob_seg, state_seg, q_base):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], wall_depth_m)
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
            if z_top < wall_depth_m - 1e-4:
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
                    "[Below Wall Toe]",
                    va="center",
                    ha="right",
                    fontsize=8,
                    color="#7f8c8d",
                    fontname="Times New Roman",
                )
    wall_half_w = 0.55
    rect_wall = patches.Rectangle(
        (-wall_half_w, 0.0), wall_half_w * 2, wall_depth_m, facecolor="#7f8c8d", edgecolor="#2c3e50", linewidth=2, zorder=4
    )
    ax.add_patch(rect_wall)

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
        xy=(0, wall_depth_m),
        xytext=(0, wall_depth_m + max_plot_depth * 0.12),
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
    ax.set_title(
        f"Barrette Section ({B_w:.2f}m × {L_w:.2f}m, H = {wall_depth_m:.2f}m)",
        fontsize=11,
        fontweight="bold",
        fontname="Times New Roman",
    )

    plt.tight_layout()
    return fig
def sync_depths_and_thickness(df, prev_df=None, wall_mat="Concrete"):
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
                dp, wp, dr, wr = get_interface_params(wall_mat, new_soil)
                df.at[i, "Peak Friction δ_peak (°)"] = dp
                df.at[i, "Peak Disp w_peak (mm)"] = wp
                df.at[i, "Residual Friction δ_res (°)"] = dr
                df.at[i, "Residual Disp w_res (mm)"] = wr
    return df


st.sidebar.header("1. Barrette Geometry & Soil Preset")
wall_mat = st.sidebar.selectbox("Barrette Material", tuple(MATERIAL_PROPS.keys()))
default_E = MATERIAL_PROPS[wall_mat]["E"]
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)
B_w = st.sidebar.number_input("Barrette Width B (m)", min_value=0.3, max_value=5.0, value=1.0, step=0.1)
L_w = st.sidebar.number_input("Barrette Plan Length Lw (m)", min_value=0.5, max_value=15.0, value=2.0, step=0.1)
H_wall = st.sidebar.number_input("Barrette Embedded Depth H (m)", min_value=1.0, max_value=100.0, value=15.0, step=0.5)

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
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="bc_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Equations:</strong><br>
          &bull; <em>Cross-Section &amp; Perimeter:</em> A = B&middot;L<sub>w</sub>, U = 2(B + L<sub>w</sub>)<br>
          &bull; <em>Axial Equilibrium:</em> P(z+&Delta;z) = P(z) &minus; U&middot;&Delta;z&middot;&tau;(w)<br>
          &bull; <em>Uniform Lateral Stress:</em> &tau;<sub>peak</sub> = &sigma;'<sub>h</sub> &middot; tan(&delta;<sub>peak</sub>)<br>
          &bull; <em>Top-Down Integration:</em> Toe stays unstressed (w<sub>base</sub>=0) while P<sub>0</sub> &le; F<sub>shaft,max</sub>.<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Set width <em>B</em>, length <em>L<sub>w</sub></em>, depth <em>H</em>, and <em>E</em>.<br>
          2. Choose base resistance model in Section 2.<br>
          3. Edit soil layers &amp; pressuremeter <em>&sigma;'<sub>h</sub></em>.<br>
          4. Use <em>Mode 3</em> to calibrate &lambda;<sub>&sigma;</sub> &amp; &lambda;<sub>base</sub> from test barrette data.
        </div>
        """,
        unsafe_allow_html=True,
    )

preset_key = f"{wall_mat}_{soil_preset}"
if "bc_layers_df" not in st.session_state or st.session_state.get("bc_preset_key") != preset_key:
    st.session_state["bc_layers_df"] = build_layered_profile_df(soil_preset, wall_mat)
    st.session_state["bc_preset_key"] = preset_key

st.sidebar.markdown("---")
st.sidebar.header("2. Load Range & Base Resistance")
P_max_user = st.sidebar.number_input("Max Load for Curve P_max (kN):", min_value=500.0, max_value=150000.0, value=15000.0, step=500.0)

base_model_type = st.sidebar.radio(
    "Base Resistance Model:",
    ("Hyperbolic (Classic Load Test)", "Parabolic (B * sqrt(w))", "Custom Load Test Table"),
)

if "bc_q_ult" not in st.session_state:
    st.session_state["bc_q_ult"] = 3500.0
if "bc_k_init" not in st.session_state:
    st.session_state["bc_k_init"] = 150000.0
if "bc_B_parab" not in st.session_state:
    st.session_state["bc_B_parab"] = 6000.0

B_parab = st.session_state["bc_B_parab"]
q_ult_hyp = st.session_state["bc_q_ult"]
k_init_hyp = st.session_state["bc_k_init"]
base_rows = ((0.0, 0.0), (2.0, 900.0), (5.0, 1900.0), (10.0, 3100.0), (20.0, 4500.0), (40.0, 5750.0), (80.0, 6500.0))
default_base_table = pd.DataFrame.from_records(base_rows, columns=("Base Settlement (mm)", "Base Load (kN)"))

if base_model_type == "Hyperbolic (Classic Load Test)":
    q_ult_hyp = st.sidebar.number_input("Ultimate Base Stress q_ult (kPa)", key="bc_q_ult", step=250.0)
    k_init_hyp = st.sidebar.number_input("Initial Base Stiffness k_init (kPa/m)", key="bc_k_init", step=10000.0)
elif base_model_type == "Parabolic (B * sqrt(w))":
    B_parab = st.sidebar.number_input("Parabolic Base Factor B (kN/m^0.5)", key="bc_B_parab", step=250.0)
else:
    st.sidebar.write("Edit Base Load Test Table:")
    default_base_table = st.sidebar.data_editor(default_base_table, num_rows="dynamic", hide_index=True)

st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("bc_layers_df", wall_mat)
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["bc_layers_df"].copy()
        if len(cur_df) > 0:
            last_row = cur_df.iloc[-1].to_dict()
            last_row["Layer Thickness (m)"] = 1.0
            last_row["Bottom Depth (m)"] = round(float(last_row["Bottom Depth (m)"]) + 1.0, 3)
        else:
            dp_def, wp_def, dr_def, wr_def = get_interface_params(wall_mat, "Dense Sand")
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
        st.session_state["bc_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["bc_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["bc_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["bc_layers_df"] = build_layered_profile_df(soil_preset, wall_mat)
        st.rerun()

st.caption(
    f"Barrette Section: B = {B_w:.2f} m × Lw = {L_w:.2f} m (A = {B_w*L_w:.2f} m², U = {2*(B_w+L_w):.2f} m) | "
    f"Embedded Depth H = {H_wall:.2f} m."
)
edited_df = st.data_editor(
    st.session_state["bc_layers_df"],
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="bc_soil_editor",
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["bc_layers_df"], wall_mat)
    if not synced_df.equals(st.session_state["bc_layers_df"]):
        st.session_state["bc_layers_df"] = synced_df
        st.rerun()

full_soil_df = st.session_state["bc_layers_df"].copy().reset_index(drop=True)
layers_df = slice_layers_to_pile_length(full_soil_df, H_wall)
if "bc_field_df" not in st.session_state:
        st.session_state["bc_field_df"] = pd.DataFrame.from_records(
            ((0.0, 0.0), (2000.0, 1.5), (4000.0, 3.8), (6000.0, 7.5), (8000.0, 14.5)),
            columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"),
        )
if "bc_sg_force_df" not in st.session_state:
        st.session_state["bc_sg_force_df"] = pd.DataFrame.from_records(
            ((3.0, 4800.0), (7.0, 3200.0), (11.0, 1650.0), (15.0, 520.0)),
            columns=("Sensor Depth z (m)", "Measured Axial Force P(z) (kN)"),
        )
if "bc_sg_strain_df" not in st.session_state:
        st.session_state["bc_sg_strain_df"] = pd.DataFrame.from_records(
            ((3.0, 80.0), (7.0, 53.0), (11.0, 27.5), (15.0, 8.7)),
            columns=("Sensor Depth z (m)", "Measured Micro-Strain ε(z) (με)"),
        )
if "bc_tt_rel_df" not in st.session_state:
        st.session_state["bc_tt_rel_df"] = pd.DataFrame.from_records(
            ((4.0, 0.42), (9.0, 0.85), (15.0, 1.25)),
            columns=("Tell-Tale Anchor Depth z (m)", "Relative Shortening Δw = w0 - w(z) (mm)"),
        )
if "bc_tt_abs_df" not in st.session_state:
        st.session_state["bc_tt_abs_df"] = pd.DataFrame.from_records(
            ((4.0, 3.38), (9.0, 2.95), (15.0, 2.55)),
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
    st.caption("Add or remove rows freely to match the exact number and depths of sensors installed in your test barrette.")
    st.markdown("#### A. Barrette Head Load-Settlement Measurements (P0 vs. w0)")
    st.session_state["bc_field_df"] = st.data_editor(
        st.session_state["bc_field_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="bc_field_editor_mode2",
        column_config={
            "Measured Head Load P0 (kN)": st.column_config.NumberColumn("Measured Head Load P0 (kN)", min_value=0.0, step=100.0, format="%.1f"),
            "Measured Head Settlement w0 (mm)": st.column_config.NumberColumn("Measured Head Settlement w0 (mm)", min_value=0.0, step=0.1, format="%.2f"),
        },
    )
    field_test_df = st.session_state["bc_field_df"].copy()

    st.markdown("#### B. Depth Instrumentation Measurements (At Selected Evaluation Load P0)")
    inst_c1, inst_c2 = st.columns(2)
    A_barrette_inst = B_w * L_w
    with inst_c1:
        st.markdown("**1. Strain Gauges — Axial Force P(z) or Micro-Strain ε(z)**")
        sg_input_mode = st.radio(
            "Strain Gauge Input Unit:",
            ("Measured Axial Force P(z) [kN]", "Measured Micro-Strain ε(z) [με]"),
            horizontal=True,
            key="bc_sg_unit_radio",
        )
        if sg_input_mode == "Measured Axial Force P(z) [kN]":
            st.session_state["bc_sg_force_df"] = st.data_editor(
                st.session_state["bc_sg_force_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="bc_sg_force_editor",
                column_config={
                    "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(H_wall), step=0.5, format="%.2f"),
                    "Measured Axial Force P(z) (kN)": st.column_config.NumberColumn("Measured Axial Force P(z) (kN)", min_value=0.0, step=50.0, format="%.1f"),
                },
            )
            raw_sg = st.session_state["bc_sg_force_df"].dropna().copy()
            if len(raw_sg) > 0:
                active_sg_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_sg["Sensor Depth z (m)"], errors="coerce"),
                    "Force P(z) (kN)": pd.to_numeric(raw_sg["Measured Axial Force P(z) (kN)"], errors="coerce"),
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)
        else:
            st.session_state["bc_sg_strain_df"] = st.data_editor(
                st.session_state["bc_sg_strain_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="bc_sg_strain_editor",
                column_config={
                    "Sensor Depth z (m)": st.column_config.NumberColumn("Sensor Depth z (m)", min_value=0.0, max_value=float(H_wall), step=0.5, format="%.2f"),
                    "Measured Micro-Strain ε(z) (με)": st.column_config.NumberColumn("Measured Micro-Strain ε(z) (με)", min_value=0.0, step=5.0, format="%.1f"),
                },
            )
            raw_sg = st.session_state["bc_sg_strain_df"].dropna().copy()
            if len(raw_sg) > 0:
                eps_vals = pd.to_numeric(raw_sg["Measured Micro-Strain ε(z) (με)"], errors="coerce")
                p_conv = eps_vals * 1e-6 * E * A_barrette_inst
                active_sg_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_sg["Sensor Depth z (m)"], errors="coerce"),
                    "Force P(z) (kN)": p_conv,
                    "Micro-Strain (με)": eps_vals,
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)
            st.caption(f"Auto-converted via P = ε · 10⁻⁶ · E · A (E·A = {E * A_barrette_inst:,.0f} kN).")

    with inst_c2:
        st.markdown("**2. Tell-Tales — Depth Displacement Measurements**")
        tt_ref_mode = st.radio(
            "Tell-Tale Reference Datum:",
            ("Relative to Pile Head: Δw = w0 - w(z) [mm]", "Absolute Settlement: w(z) [mm]"),
            horizontal=True,
            key="bc_tt_ref_radio",
        )
        if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]":
            st.session_state["bc_tt_rel_df"] = st.data_editor(
                st.session_state["bc_tt_rel_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="bc_tt_rel_editor",
                column_config={
                    "Tell-Tale Anchor Depth z (m)": st.column_config.NumberColumn("Tell-Tale Anchor Depth z (m)", min_value=0.0, max_value=float(H_wall), step=0.5, format="%.2f"),
                    "Relative Shortening Δw = w0 - w(z) (mm)": st.column_config.NumberColumn("Relative Shortening Δw = w0 - w(z) (mm)", min_value=0.0, step=0.05, format="%.2f"),
                },
            )
            raw_tt = st.session_state["bc_tt_rel_df"].dropna().copy()
            if len(raw_tt) > 0:
                active_tt_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_tt["Tell-Tale Anchor Depth z (m)"], errors="coerce"),
                    "Measured Disp (mm)": pd.to_numeric(raw_tt["Relative Shortening Δw = w0 - w(z) (mm)"], errors="coerce"),
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)
        else:
            st.session_state["bc_tt_abs_df"] = st.data_editor(
                st.session_state["bc_tt_abs_df"],
                num_rows="dynamic",
                use_container_width=True,
                hide_index=True,
                key="bc_tt_abs_editor",
                column_config={
                    "Tell-Tale Anchor Depth z (m)": st.column_config.NumberColumn("Tell-Tale Anchor Depth z (m)", min_value=0.0, max_value=float(H_wall), step=0.5, format="%.2f"),
                    "Absolute Settlement w(z) (mm)": st.column_config.NumberColumn("Absolute Settlement w(z) (mm)", min_value=0.0, step=0.1, format="%.2f"),
                },
            )
            raw_tt = st.session_state["bc_tt_abs_df"].dropna().copy()
            if len(raw_tt) > 0:
                active_tt_df = pd.DataFrame({
                    "Depth z (m)": pd.to_numeric(raw_tt["Tell-Tale Anchor Depth z (m)"], errors="coerce"),
                    "Measured Disp (mm)": pd.to_numeric(raw_tt["Absolute Settlement w(z) (mm)"], errors="coerce"),
                }).dropna().sort_values("Depth z (m)").reset_index(drop=True)

else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Barrette Geometry)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear laws (δ_peak -> δ_res), "
        "and test barrette geometry (B_test, Lw_test, H_test), this module calibrates site-specific lateral stress (λ_σ) "
        "and base resistance (λ_base) against field load test measurements, then applies the calibrated profile to any new design barrette."
    )
    ba_c1, ba_c2, ba_c3, ba_c4 = st.columns(4)
    with ba_c1:
        B_test_ba = st.number_input("Test Width B_test (m):", min_value=0.3, max_value=5.0, value=float(B_w), step=0.1)
    with ba_c2:
        Lw_test_ba = st.number_input("Test Plan Length Lw_test (m):", min_value=0.5, max_value=15.0, value=float(L_w), step=0.1)
    with ba_c3:
        H_test_ba = st.number_input("Test Embedded Depth H_test (m):", min_value=1.0, max_value=100.0, value=float(H_wall), step=0.5)
    with ba_c4:
        cal_base_opt = st.checkbox("Calibrate Base (λ_base)", value=True)

    st.session_state["bc_field_df"] = st.data_editor(
        st.session_state["bc_field_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="bc_field_editor_mode3",
    )
    field_test_df = st.session_state["bc_field_df"].copy()

    if st.button("Run Barrette Back-Analysis Calibration", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Head Load P0 (kN)"] > 0]
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, H_test_ba)

        if len(clean_ba) == 0 or len(test_layers_ba) == 0:
            st.warning("Please enter at least one positive field load-settlement point.")
        else:
            p_meas = clean_ba["Measured Head Load P0 (kN)"].values.astype(float)
            w_meas = clean_ba["Measured Head Settlement w0 (mm)"].values.astype(float)

            def _score_bc(ls_v, lb_v):
                df_try = test_layers_ba.copy()
                df_try["Initial Pressuremeter σ'h (kPa)"] = test_layers_ba["Initial Pressuremeter σ'h (kPa)"] * ls_v
                f_lim = find_max_friction_load_zero_base(df_try, E, B_test_ba, Lw_test_ba)
                err_sq = 0.0
                for pm, wm in zip(p_meas, w_meas):
                    if pm <= f_lim:
                        res_p = run_barrette_partial_load(df_try, E, B_test_ba, Lw_test_ba, pm)
                        w_pred = float(res_p[1].item(0) * 1000.0)
                    else:
                        lw, hw = 0.0, 0.5
                        for _ in range(28):
                            mw = 0.5 * (lw + hw)
                            rt = run_barrette_from_base(
                                df_try, E, B_test_ba, Lw_test_ba, mw, base_model_type,
                                B_parab * lb_v, q_ult_hyp * lb_v, k_init_hyp * lb_v, default_base_table
                            )
                            if float(rt[4].item(0)) < pm:
                                lw = mw
                            else:
                                hw = mw
                        rf = run_barrette_from_base(
                            df_try, E, B_test_ba, Lw_test_ba, 0.5 * (lw + hw), base_model_type,
                            B_parab * lb_v, q_ult_hyp * lb_v, k_init_hyp * lb_v, default_base_table
                        )
                        p_ach = float(rf[4].item(0))
                        w_pred = float(rf[1].item(0) * 1000.0) + (0.15 * (pm - p_ach) if pm > p_ach + 5.0 else 0.0)
                    err_sq += (w_pred - wm) ** 2
                return float(np.sqrt(err_sq / len(p_meas)))

            best_err, best_lam_s, best_lam_b = 1e18, 1.0, 1.0
            b_coarse = np.linspace(0.4, 2.0, 9) if cal_base_opt else [1.0]
            for ls in np.linspace(0.4, 2.0, 17):
                for lb in b_coarse:
                    ev = _score_bc(float(ls), float(lb))
                    if ev < best_err:
                        best_err, best_lam_s, best_lam_b = ev, float(ls), float(lb)

            b_fine = np.linspace(max(0.3, best_lam_b - 0.15), min(2.5, best_lam_b + 0.15), 7) if cal_base_opt else [1.0]
            for ls in np.linspace(max(0.3, best_lam_s - 0.1), min(2.5, best_lam_s + 0.1), 11):
                for lb in b_fine:
                    ev = _score_bc(float(ls), float(lb))
                    if ev < best_err:
                        best_err, best_lam_s, best_lam_b = ev, float(ls), float(lb)

            cal_full_df = full_soil_df.copy()
            cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s).round(1)
            st.session_state["bc_ba_result"] = {
                "lam_s": best_lam_s,
                "lam_b": best_lam_b,
                "rmse": best_err,
                "cal_df": cal_full_df,
                "B_test": B_test_ba,
                "Lw_test": Lw_test_ba,
                "H_test": H_test_ba,
            }

        if "bc_ba_result" in st.session_state:
            ba_res = st.session_state["bc_ba_result"]
            st.success(
            f"Back-Analysis Complete (Test Barrette {ba_res['B_test']}m×{ba_res['Lw_test']}m, H={ba_res['H_test']}m): "
            f"λ_σ = {ba_res['lam_s']:.3f} | λ_base = {ba_res['lam_b']:.3f} | RMSE = {ba_res['rmse']:.2f} mm"
            )
            st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
            if st.button("Save & Apply Calibrated Site Profile to Active Design"):
                st.session_state["bc_layers_df"] = ba_res["cal_df"].copy()
                lb_val = ba_res["lam_b"]
                st.session_state["bc_q_ult"] = round(float(st.session_state["bc_q_ult"]) * lb_val, 1)
                st.session_state["bc_k_init"] = round(float(st.session_state["bc_k_init"]) * lb_val, 1)
                st.session_state["bc_B_parab"] = round(float(st.session_state["bc_B_parab"]) * lb_val, 1)
                st.rerun()


if len(layers_df) > 0:
    F_fric_at_zero_base = find_max_friction_load_zero_base(layers_df, E, B_w, L_w)
    P0_list, w0_tot_list, w0_el_list, w0_fr_list, Pbase_list, cum_fric_list = [], [], [], [], [], []
    partial_loads = np.linspace(0.0, min(F_fric_at_zero_base, P_max_user), 40) if F_fric_at_zero_base > 0 else []

    for p_val in partial_loads:
        _, wt, we, wf, Pn, _, _, _, _, cf, _, _, _ = run_barrette_partial_load(layers_df, E, B_w, L_w, p_val)
        P0_list.append(float(Pn.item(0)))
        w0_tot_list.append(float(wt.item(0) * 1000.0))
        w0_el_list.append(float(we.item(0) * 1000.0))
        w0_fr_list.append(float(wf.item(0) * 1000.0))
        Pbase_list.append(0.0)
        cum_fric_list.append(float(cf.item(-1)))

    if P_max_user > F_fric_at_zero_base:
        wb_grid = np.linspace(0.0001, 0.15, 250)
        last_w_mm = w0_tot_list[-1] if len(w0_tot_list) > 0 else 0.0
        for wb in wb_grid:
            _, wt, we, wf, Pn, _, _, _, _, cf, _, _, _ = run_barrette_from_base(
                layers_df, E, B_w, L_w, wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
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

    st.markdown("---")
    st.subheader("2. Interactive Load Evaluation & Simulation Results")

    target_P0 = st.slider(
        "Select Evaluation Head Load P0 (kN):",
        min_value=0.0,
        max_value=float(P_max_user),
        value=min(round(F_fric_at_zero_base * 0.5, 1), float(P_max_user)),
        step=50.0,
    )

    if target_P0 <= F_fric_at_zero_base:
        (
            depths, w_total_node, w_elastic_node, w_fric_node, P_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg,
            dw_elastic_seg, q_base, state_seg,
        ) = run_barrette_partial_load(layers_df, E, B_w, L_w, target_P0)
    else:
        low_wb, high_wb = 0.0, 0.5
        for _ in range(55):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_barrette_from_base(
                layers_df, E, B_w, L_w, mid_wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
            )
            if float(res_tmp[4].item(0)) < target_P0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb

        (
            depths, w_total_node, w_elastic_node, w_fric_node, P_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg,
            dw_elastic_seg, q_base, state_seg,
        ) = run_barrette_from_base(
            layers_df, E, B_w, L_w, 0.5 * (low_wb + high_wb), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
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
        st.error(f"Geotechnical Bearing Failure: Applied head load ({target_P0:,.0f} kN) exceeds ultimate capacity ({p0_eval:,.1f} kN).")

    st.info(
        f"Head Displacement Breakdown: Elastic = {w0_el_eval:.2f} mm | Friction/Soil = {w0_fr_eval:.2f} mm | Total = {w0_tot_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    fig_soil = plot_barrette_soil_cross_section(full_soil_df, H_wall, B_w, L_w, P_node, t_mob_seg, state_seg, q_base)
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
    ax_a.set_ylim(0, P_max_user * 1.05)
    ax_a.set_xlim(0, 50)
    ax_a.set_xlabel("Barrette Head Settlement w0 (mm)", fontname="Times New Roman")
    ax_a.set_ylabel("Barrette Head Load P0 (kN)", fontname="Times New Roman")
    ax_a.set_title(f"Load-Settlement Curve (0 to {P_max_user:,.0f} kN)", fontname="Times New Roman", fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8)
    plt.tight_layout()
    c_curve.pyplot(fig_ls)

    st.markdown("---")
    st.subheader("2B. 10-Increment Simulated Load Test vs. Field Test")

    col_sim1, _ = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Enter Maximum Load for 10-Step Simulation (kN):",
            min_value=100.0,
            max_value=150000.0,
            value=float(P_max_user),
            step=500.0,
            key="bc_sim_max_load_input",
        )
    run_10_steps_btn = st.button("Run 10-Step Load Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn or "bc_sim_10_df" in st.session_state:
        A_wall = B_w * L_w
        step_loads = np.linspace(0.0, sim_max_load, 11)
        sim_records = []
        step_profiles = []

        for step_idx, p_req in enumerate(step_loads):
            if p_req <= F_fric_at_zero_base:
                res_s = run_barrette_partial_load(layers_df, E, B_w, L_w, p_req)
            else:
                low_wb, high_wb = 0.0, 0.5
                for _ in range(55):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_barrette_from_base(
                        layers_df, E, B_w, L_w, mid_wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                    )
                    if float(res_tmp[4][0]) < p_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_barrette_from_base(
                    layers_df, E, B_w, L_w, 0.5 * (low_wb + high_wb), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                )

            d_s = res_s[0]
            wt_s = res_s[1]
            we_s = res_s[2]
            wf_s = res_s[3]
            Pn_s = res_s[4]
            qb_s = float(res_s[11])

            p_act = float(Pn_s[0])
            wt_mm = float(wt_s[0] * 1000.0)
            we_mm = float(we_s[0] * 1000.0)
            wf_mm = float(wf_s[0] * 1000.0)
            pb_kn = float(Pn_s[-1])
            st_msg = "OK (Friction)" if p_req <= F_fric_at_zero_base else ("Plunging Failure!" if p_req > p_act + 5.0 else "OK (Shaft + Base)")

            sim_records.append({
                "Step": step_idx,
                "Target Load (kN)": round(float(p_req), 1),
                "Achieved Load P0 (kN)": round(p_act, 1),
                "Head Settlement w0 (mm)": round(wt_mm, 2),
                "Elastic Comp. (mm)": round(we_mm, 2),
                "Soil/Base Disp. (mm)": round(wf_mm, 2),
                "Base Load P_base (kN)": round(pb_kn, 1),
                "Base Stress q_base (kPa)": round(qb_s, 1),
                "Status": st_msg,
            })

            step_profiles.append({
                "step": step_idx,
                "P0": p_act,
                "depths": d_s,
                "w_mm": wt_s * 1000.0,
                "sigma_kPa": Pn_s / A_wall,
                "P_kN": Pn_s,
            })

        st.session_state["bc_sim_10_df"] = pd.DataFrame(sim_records)
        st.session_state["bc_sim_10_profiles"] = step_profiles
        sim_10_df = st.session_state["bc_sim_10_df"]
        st.dataframe(sim_10_df, use_container_width=True, hide_index=True, height=425)

        fig_10, ax_10 = plt.subplots(figsize=(10.5, 5.0))
        env_pts = [(p, w) for p, w in zip(P0_list, w0_tot_list) if not (p == 0 and w > 0) and not (w == 0 and p > 0)]
        ax_10.plot([x[0] for x in env_pts], [x[1] for x in env_pts], color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Envelope")
        ax_10.plot(sim_10_df["Achieved Load P0 (kN)"], sim_10_df["Head Settlement w0 (mm)"], "s-", color="#d35400", linewidth=2.5, markersize=8, label="10-Step Simulated Test")
        if len(clean_field) > 0:
            ax_10.plot(clean_field["Measured Head Load P0 (kN)"], clean_field["Measured Head Settlement w0 (mm)"], "o-", color="#8e44ad", linewidth=2.2, markersize=7, label="Field Load Test (Measured)")
        ax_10.set_ylim(max(float(sim_10_df["Head Settlement w0 (mm)"].max()) * 1.12, 60.0), 0)
        ax_10.set_xlim(0, max(float(sim_10_df["Achieved Load P0 (kN)"].max()) * 1.15, 200.0))
        ax_10.set_xlabel("Head Load P0 (kN)", fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Head Settlement w0 (mm)", fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("10-Step Simulated Load Test vs. Field Data", fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=9.5, loc="lower left")
        plt.tight_layout()
        st.pyplot(fig_10)
        fig_10_for_excel = fig_10

        st.markdown("#### Depth Profiles Across All 10 Load Steps (Including Wall Toe / Base)")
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
                    label=f"Step {prof['step']}: P0={prof['P0']:.0f} kN",
                )
            ax_10w.invert_yaxis()
            ax_10w.set_xlabel("Axial Displacement w(z) [mm]", fontweight="bold", fontname="Times New Roman")
            ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_10w.set_title("Displacement Along Barrette & Toe (All Load Steps)", fontweight="bold", fontname="Times New Roman")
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
                    label=f"Step {prof['step']}: P0={prof['P0']:.0f} kN",
                )
            ax_10s.invert_yaxis()
            ax_10s.set_xlabel("Axial Stress σ(z) = P(z)/A [kPa]", fontweight="bold", fontname="Times New Roman")
            ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_10s.set_title("Axial Stress Along Barrette & Toe (All Load Steps)", fontweight="bold", fontname="Times New Roman")
            ax_10s.grid(True, linestyle="--", alpha=0.5)
            ax_10s.legend(fontsize=7.5, loc="lower right")
            plt.tight_layout()
            st.pyplot(fig_10s)
            fig_10s_for_excel = fig_10s
            fig_10_for_excel = fig_10

        st.subheader("3. Combined Depth Profile: Axial Load & Settlement Along the Barrette")
    fig_comb, ax_load = plt.subplots(figsize=(9.5, 4.8))
    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        ax_load.axhspan(z_top, z_bot, facecolor=SOIL_COLORS.get(s_type, "#f2f4f4"), alpha=0.35)

    line1 = ax_load.plot(P_node, depths, marker="^", markersize=7, linewidth=2.6, color="#8e44ad", label="Axial Load P(z) [kN]")
    max_p_plot = max(float(P_node.item(0)) * 1.15, 50.0)
    max_w_plot_top = max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0)
    rmse_messages = []

    if work_mode == "Mode 2: Field Load Test Comparison & Verification" and len(active_sg_df) > 0:
        z_sg = active_sg_df["Depth z (m)"].values.astype(float)
        p_sg = active_sg_df["Force P(z) (kN)"].values.astype(float)
        p_model_interp = np.interp(z_sg, depths, P_node)
        rmse_p = float(np.sqrt(np.mean((p_model_interp - p_sg) ** 2)))
        rmse_messages.append(f"Strain Gauge Axial Force RMSE = {rmse_p:.1f} kN")
        max_p_plot = max(max_p_plot, float(np.max(p_sg)) * 1.15)
        sg_lbl = "Measured: Strain Gauges P(z) [kN]" if sg_input_mode == "Measured Axial Force P(z) [kN]" else "Measured: Strain Gauges (Converted P) [kN]"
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

    ax_load.set_xlabel("Axial Load P(z) [kN]", color="#8e44ad", fontweight="bold", fontname="Times New Roman")
    ax_load.tick_params(axis="x", labelcolor="#8e44ad")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max_p_plot)
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Settlement w(z) [mm]")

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
        rmse_messages.append(f"Tell-Tale Depth Settlement RMSE = {rmse_w:.2f} mm")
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

    ax_disp.set_xlabel("Settlement w(z) [mm]", color="#1f497d", fontweight="bold", fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")
    ax_disp.set_xlim(0.0, max_w_plot_top)

    lines = line1 + line2
    ax_load.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=9.0)
    ax_load.set_title(f"Load Transfer & Settlement Distribution (P0 = {p0_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)", fontweight="bold", fontname="Times New Roman", pad=14)
    plt.tight_layout()
    st.pyplot(fig_comb, use_container_width=False)

    if len(rmse_messages) > 0:
        st.success("Depth Instrumentation Verification Fit: " + " | ".join(rmse_messages))

    st.markdown("---")
    st.subheader("4. Export Full Engineering Report to Excel (Print-Ready)")
    if st.button("Prepare & Generate Barrette Excel Report (.xlsx)", type="primary"):
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            workbook = writer.book
            prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
            title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

            summary_rows = (
                ("Barrette Material", wall_mat),
                ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
                ("Section Width B (m)", f"{B_w:.2f}"),
                ("Section Plan Length Lw (m)", f"{L_w:.2f}"),
                ("Cross-Section Area A (m²)", f"{B_w * L_w:.2f}"),
                ("Friction Perimeter U (m)", f"{2.0 * (B_w + L_w):.2f}"),
                ("Embedded Depth H (m)", f"{H_wall:.2f}"),
                ("Evaluation Head Load P0 (kN)", f"{p0_eval:,.1f}"),
                ("Total Head Settlement w0 (mm)", f"{w0_tot_eval:.2f}"),
                ("Elastic Shortening (mm)", f"{w0_el_eval:.2f}"),
                ("Friction/Base Settlement (mm)", f"{w0_fr_eval:.2f}"),
                ("Base Load P_base (kN)", f"{float(P_node.item(-1)):,.1f}"),
                ("Base Stress q_base (kPa)", f"{q_base:,.1f}"),
                ("Max Friction Load q_base=0 (kN)", f"{F_fric_at_zero_base:,.1f}"),
                (
                    "Back-Analysis Site Calibration",
                    f"λ_σ = {st.session_state['bc_ba_result']['lam_s']:.3f}, λ_base = {st.session_state['bc_ba_result']['lam_b']:.3f} (RMSE={st.session_state['bc_ba_result']['rmse']:.2f} mm)"
                    if "bc_ba_result" in st.session_state
                    else "Not Applied (Initial Lab/Pressuremeter Data)",
                ),
            )
            pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value")).to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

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
            export_layers_df.to_excel(writer, sheet_name="Summary & Results", startrow=19, index=False)

            ws_res = writer.sheets["Summary & Results"]
            ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_res.write(1, 0, "Slurry Wall / Barrette Compression Report", title_fmt)
            ws_res.set_column("A:B", 30)
            ws_res.set_column("C:L", 16)
            ws_res.set_landscape()
            ws_res.fit_to_pages(1, 0)

            full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
            ws_in = writer.sheets["Soil Input Data"]
            ws_in.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_in.write(1, 0, "Input Soil Profile & Pressuremeter Parameters", title_fmt)
            ws_in.set_column("A:H", 22)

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

            if work_mode == "Mode 2: Field Load Test Comparison & Verification" and (len(active_sg_df) > 0 or len(active_tt_df) > 0):
                ws_inst = workbook.add_worksheet("Depth Instrumentation")
                ws_inst.write(0, 0, "Prof. Uri Komornik", prof_fmt)
                ws_inst.write(1, 0, f"Barrette Depth Instrumentation Comparison (Eval Load P0 = {p0_eval:,.1f} kN)", title_fmt)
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

            if "bc_sim_10_df" in st.session_state:
                st.session_state["bc_sim_10_df"].to_excel(writer, sheet_name="10-Step Simulation", startrow=2, index=False)
                ws_sim = writer.sheets["10-Step Simulation"]
                ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
                ws_sim.write(1, 0, "10-Increment Simulated Load Test Results", title_fmt)
                ws_sim.set_column("A:I", 20)

            ws_charts = workbook.add_worksheet("Engineering Charts")
            ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_charts.write(1, 0, "Barrette Analysis Graphical Output", title_fmt)
            chart_list = [(fig_soil, "A4", 0.62), (fig_ls, "J4", 0.62), (fig_comb, "A30", 0.62)]
            if fig_10_for_excel is not None:
                chart_list.append((fig_10_for_excel, "A56", 0.62))
            if fig_10w_for_excel is not None:
                chart_list.append((fig_10w_for_excel, "A82", 0.62))
            if fig_10s_for_excel is not None:
                chart_list.append((fig_10s_for_excel, "J82", 0.62))

            for idx_c, (fig_obj, cell_pos, scale_val) in enumerate(chart_list):
                img_buf = io.BytesIO()
                fig_obj.savefig(img_buf, format="png", dpi=140, bbox_inches="tight")
                img_buf.seek(0)
                ws_charts.insert_image(cell_pos, f"chart_{idx_c}.png", {"image_data": img_buf, "x_scale": scale_val, "y_scale": scale_val})

        st.download_button(
            label="Download Full Excel Report with Charts (.xlsx)",
            data=excel_buffer.getvalue(),
            file_name=f"Barrette_Compression_B{B_w}_Lw{L_w}_H{H_wall:.1f}m.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )


