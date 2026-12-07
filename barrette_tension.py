import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Slurry Wall / Barrette Model - Tension / Uplift", layout="wide")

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
    <div class="sub-title">Geomechanical Foundation Model — Slurry Wall / Barrette Tension &amp; Uplift</div>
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


def slice_layers_to_wall_depth(raw_layers_df, H_wall):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= H_wall - 1e-6:
            break
        if z_bot > H_wall + 1e-6:
            row["Bottom Depth (m)"] = round(H_wall, 3)
            row["Layer Thickness (m)"] = round(H_wall - z_prev, 3)
            rows.append(row)
            z_prev = H_wall
            break
        row["Layer Thickness (m)"] = round(z_bot - z_prev, 3)
        rows.append(row)
        z_prev = z_bot

    if len(rows) > 0 and z_prev < H_wall - 1e-6:
        ext_row = rows[-1].copy()
        ext_row["Layer Thickness (m)"] = round(H_wall - z_prev, 3)
        ext_row["Bottom Depth (m)"] = round(H_wall, 3)
        rows.append(ext_row)

    return pd.DataFrame(rows).reset_index(drop=True)


def run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, target_T0):
    A = B_w * L_w
    U = 2.0 * (B_w + L_w)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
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
            ["No Displacement"] * n_s,
        )

    low_w, high_w = 0.0, 0.15
    for _ in range(60):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        T_curr = target_T0
        for idx in range(n_s):
            dz_s = max(depths[idx + 1] - depths[idx], 0.01)
            sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
            t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
            w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            w_bot_est = max(w_curr - (T_curr * dz_s) / (E * A), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            dW = gamma_wall * A * dz_s
            ff = U * dz_s * tm + dW
            T_next = max(T_curr - ff, 0.0)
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
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    T_node[0] = target_T0
    for idx in range(n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
        w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        if T_node[idx] <= 1e-6:
            tm, st_txt, ff, dw_el = 0.0, "No Displacement", 0.0, 0.0
            T_node[idx + 1] = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (T_node[idx] * dz_s) / (E * A), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            dW = gamma_wall * A * dz_s
            ff_shaft = U * dz_s * tm
            ff_tot = min(T_node[idx], ff_shaft + dW)
            T_node[idx + 1] = max(T_node[idx] - ff_tot, 0.0)
            T_avg = 0.5 * (T_node[idx] + T_node[idx + 1])
            dw_el = (T_avg * dz_s) / (E * A)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)
            ff = ff_tot

        t_peak_seg[idx] = t_p
        t_res_seg[idx] = t_r
        t_mob_seg[idx] = tm
        F_fric_seg[idx] = ff
        dw_elastic_seg[idx] = dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_fric_seg)

    return (
        depths, w_total_node, w_elastic_node, w_fric_node, T_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg, state_seg,
    )
def find_max_uplift_zero_base_disp(layers_df, E, B_w, L_w, gamma_wall):
    A = B_w * L_w
    U = 2.0 * (B_w + L_w)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)

    max_possible_T = 0.0
    for idx in range(n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
        max_possible_T += U * dz_s * t_p + gamma_wall * A * dz_s

    if max_possible_T <= 0:
        return 0.0

    low_T, high_T = 0.0, max_possible_T * 1.15
    for _ in range(55):
        mid_T = 0.5 * (low_T + high_T)
        res = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, mid_T)
        if float(res[4][-1]) <= 1e-3:
            low_T = mid_T
        else:
            high_T = mid_T

    return low_T


def run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, w_base_m):
    A = B_w * L_w
    U = 2.0 * (B_w + L_w)
    num_layers = len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()

    w_total_node = np.zeros(num_layers + 1)
    w_elastic_node = np.zeros(num_layers + 1)
    T_node = np.zeros(num_layers + 1)

    t_peak_seg = np.zeros(num_layers)
    t_res_seg = np.zeros(num_layers)
    t_mob_seg = np.zeros(num_layers)
    F_fric_seg = np.zeros(num_layers)
    dw_elastic_seg = np.zeros(num_layers)
    state_seg = [""] * num_layers

    w_total_node[num_layers] = w_base_m
    w_elastic_node[num_layers] = 0.0
    T_node[num_layers] = 0.0

    for i in range(num_layers - 1, -1, -1):
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        d_peak = layers_df.at[i, "Peak Friction δ_peak (°)"]
        w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        d_res = layers_df.at[i, "Residual Friction δ_res (°)"]
        w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        t_p = sig_h * np.tan(np.radians(d_peak))
        t_r = sig_h * np.tan(np.radians(d_res))

        w_top_est = w_total_node[i + 1] + (T_node[i + 1] * dz) / (E * A)
        w_mid = 0.5 * (w_total_node[i + 1] + w_top_est)

        t_mob, state = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        dW = gamma_wall * A * dz
        F_tot = U * dz * t_mob + dW

        T_node[i] = T_node[i + 1] + F_tot
        T_mean = 0.5 * (T_node[i] + T_node[i + 1])

        dw_el = (T_mean * dz) / (E * A)
        dw_elastic_seg[i] = dw_el
        w_elastic_node[i] = w_elastic_node[i + 1] + dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el

        t_peak_seg[i] = t_p
        t_res_seg[i] = t_r
        t_mob_seg[i] = t_mob
        F_fric_seg[i] = F_tot
        state_seg[i] = state

    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_fric_seg)

    return (
        depths, w_total_node, w_elastic_node, w_fric_node, T_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg, state_seg,
    )


def plot_barrette_tension_section(full_soil_df, wall_depth_m, B_w, L_w, T_node, t_mob_seg, state_seg):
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
                ax.text(2.85, z_mid, "[Below Wall Toe]", va="center", ha="right", fontsize=8, color="#7f8c8d", fontname="Times New Roman")

    wall_half_w = 0.55
    rect_wall = patches.Rectangle((-wall_half_w, 0.0), wall_half_w * 2, wall_depth_m, facecolor="#7f8c8d", edgecolor="#2c3e50", linewidth=2, zorder=4)
    ax.add_patch(rect_wall)

    t_head_val = float(T_node.item(0))
    ax.annotate(
        f"T0 = {t_head_val:,.0f} kN (Uplift)",
        xy=(0, -max_plot_depth * 0.13),
        xytext=(0, 0),
        ha="center",
        va="top",
        fontsize=9.5,
        fontweight="bold",
        color="#c0392b",
        fontname="Times New Roman",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8),
    )

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.14, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(
        f"Barrette Uplift ({B_w:.2f}m × {L_w:.2f}m, H = {wall_depth_m:.2f}m)",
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
default_gamma = MATERIAL_PROPS[wall_mat]["gamma"]
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)
gamma_wall = st.sidebar.number_input("Unit Weight γ_wall (kN/m³)", value=float(default_gamma), step=0.5)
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
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="bt_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Equations:</strong><br>
          &bull; <em>Uplift Equilibrium:</em> T(z+&Delta;z) = T(z) &minus; U&middot;&Delta;z&middot;&tau;(w) &minus; &Delta;W<sub>wall</sub><br>
          &bull; <em>Geometry:</em> A = B&middot;L<sub>w</sub>, U = 2(B + L<sub>w</sub>), &Delta;W<sub>wall</sub> = &gamma;<sub>wall</sub>&middot;A&middot;&Delta;z<br>
          &bull; <em>Pullout Capacity:</em> T<sub>ult</sub> = F<sub>shaft,max</sub> + W<sub>wall</sub> (T<sub>base</sub> = 0).<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Set <em>B</em>, <em>L<sub>w</sub></em>, depth <em>H</em>, <em>E</em>, and <em>&gamma;<sub>wall</sub></em>.<br>
          2. Define maximum uplift load <em>T<sub>max</sub></em>.<br>
          3. Edit soil layers &amp; pressuremeter <em>&sigma;'<sub>h</sub></em>.<br>
          4. Use <em>Mode 3</em> to calibrate &lambda;<sub>&sigma;</sub> from uplift test data.
        </div>
        """,
        unsafe_allow_html=True,
    )

preset_key = f"{wall_mat}_{soil_preset}"
if "bt_layers_df" not in st.session_state or st.session_state.get("bt_preset_key") != preset_key:
    st.session_state["bt_layers_df"] = build_layered_profile_df(soil_preset, wall_mat)
    st.session_state["bt_preset_key"] = preset_key

st.sidebar.markdown("---")
st.sidebar.header("2. Uplift Load Range")
T_max_user = st.sidebar.number_input("Max Uplift Load T_max (kN):", min_value=200.0, max_value=100000.0, value=8000.0, step=250.0)

st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("bt_layers_df", wall_mat)
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["bt_layers_df"].copy()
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
        st.session_state["bt_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["bt_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["bt_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["bt_layers_df"] = build_layered_profile_df(soil_preset, wall_mat)
        st.rerun()

st.caption(
    f"Barrette Section: B = {B_w:.2f} m × Lw = {L_w:.2f} m (A = {B_w*L_w:.2f} m², U = {2*(B_w+L_w):.2f} m) | "
    f"Embedded Depth H = {H_wall:.2f} m."
)
edited_df = st.data_editor(
    st.session_state["bt_layers_df"],
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="bt_soil_editor",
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["bt_layers_df"], wall_mat)
    if not synced_df.equals(st.session_state["bt_layers_df"]):
        st.session_state["bt_layers_df"] = synced_df
        st.rerun()

full_soil_df = st.session_state["bt_layers_df"].copy().reset_index(drop=True)
layers_df = slice_layers_to_wall_depth(full_soil_df, H_wall)

if "bt_field_df" not in st.session_state:
    st.session_state["bt_field_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (1200.0, 1.4), (2400.0, 3.6), (3600.0, 7.2), (4800.0, 14.0)),
        columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"),
    )

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"))

elif work_mode == "Mode 2: Field Uplift Test Comparison & Verification":
    st.markdown("### Field Uplift Test Data (Verification Against Calculated Curve)")
    st.caption("Enter measured field uplift load-displacement points below to overlay on the model curve.")
    st.session_state["bt_field_df"] = st.data_editor(
        st.session_state["bt_field_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="bt_field_editor_mode2",
    )
    field_test_df = st.session_state["bt_field_df"].copy()

else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Barrette Geometry)")
    ba_c1, ba_c2, ba_c3 = st.columns(3)
    with ba_c1:
        B_test_ba = st.number_input("Test Width B_test (m):", min_value=0.3, max_value=5.0, value=float(B_w), step=0.1)
    with ba_c2:
        Lw_test_ba = st.number_input("Test Plan Length Lw_test (m):", min_value=0.5, max_value=15.0, value=float(L_w), step=0.1)
    with ba_c3:
        H_test_ba = st.number_input("Test Embedded Depth H_test (m):", min_value=1.0, max_value=100.0, value=float(H_wall), step=0.5)

    st.session_state["bt_field_df"] = st.data_editor(
        st.session_state["bt_field_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="bt_field_editor_mode3",
    )
    field_test_df = st.session_state["bt_field_df"].copy()

    if st.button("Run Barrette Uplift Back-Analysis Calibration", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Uplift Load T0 (kN)"] > 0]
        test_layers_ba = slice_layers_to_wall_depth(full_soil_df, H_test_ba)

        if len(clean_ba) == 0 or len(test_layers_ba) == 0:
            st.warning("Please enter at least one positive field uplift point.")
        else:
            t_meas = clean_ba["Measured Uplift Load T0 (kN)"].values.astype(float)
            w_meas = clean_ba["Measured Head Uplift w0 (mm)"].values.astype(float)

        def _score_bt(ls_v):
            df_try = test_layers_ba.copy()
            df_try["Initial Pressuremeter σ'h (kPa)"] = test_layers_ba["Initial Pressuremeter σ'h (kPa)"] * ls_v
            t_lim = find_max_uplift_zero_base_disp(df_try, E, B_test_ba, Lw_test_ba, gamma_wall)
            err_sq = 0.0
            for tm, wm in zip(t_meas, w_meas):
                if tm <= t_lim:
                    res_p = run_barrette_tension_partial(df_try, E, B_test_ba, Lw_test_ba, gamma_wall, tm)
                    w_pred = float(res_p[1].item(0)) * 1000.0
                else:
                    lw, hw = 0.0, 0.08
                    for _ in range(28):
                        mw = 0.5 * (lw + hw)
                        res_m = run_barrette_tension_from_base(df_try, E, B_test_ba, Lw_test_ba, gamma_wall, mw)
                        if float(res_m[4].item(0)) < tm:
                            lw = mw
                        else:
                            hw = mw
                    res_f = run_barrette_tension_from_base(df_try, E, B_test_ba, Lw_test_ba, gamma_wall, 0.5 * (lw + hw))
                    w_pred = float(res_f[1].item(0)) * 1000.0
                err_sq += (w_pred - wm) ** 2
            return err_sq

        with st.spinner("Calibrating horizontal stress factor against field uplift curve..."):
            grid_ls = np.linspace(0.4, 2.5, 43)
            best_ls = 1.0
            best_err = float("inf")
            for cand_ls in grid_ls:
                sc = _score_bt(cand_ls)
                if sc < best_err:
                    best_err = sc
                    best_ls = float(cand_ls)
            for fine_ls in np.linspace(max(0.2, best_ls - 0.12), min(3.0, best_ls + 0.12), 25):
                sc = _score_bt(fine_ls)
                if sc < best_err:
                    best_err = sc
                    best_ls = float(fine_ls)

        rmse_val = float(np.sqrt(best_err / len(t_meas)))
        st.session_state["bt_cal_result"] = {
            "lam_sig": round(best_ls, 3),
            "rmse": round(rmse_val, 3),
        }

if "bt_cal_result" in st.session_state:
    cal_r = st.session_state["bt_cal_result"]
    st.success(
        f"Calibration Complete: Optimal Horizontal Stress Factor λ_σ = {cal_r['lam_sig']:.3f}  |  RMSE = {cal_r['rmse']:.2f} mm"
    )
    if st.button("Save & Apply Calibrated Site Profile", key="bt_apply_cal"):
        st.session_state["calibrated_site_profile"] = {
            "lam_sig": cal_r["lam_sig"],
            "lam_base": 1.0,
        }
        st.session_state["bt_layers_df"]["Initial Pressuremeter σ'h (kPa)"] = (
            st.session_state["bt_layers_df"]["Initial Pressuremeter σ'h (kPa)"] * cal_r["lam_sig"]
        ).round(2)
        st.rerun()

if len(layers_df) > 0:
    W_wall_total = gamma_wall * (B_w * L_w) * H_wall
    T_lim_zero_base = find_max_uplift_zero_base_disp(layers_df, E, B_w, L_w, gamma_wall)

    T0_list, w0_tot_list, w0_el_list, w0_fr_list = [], [], [], []
    partial_loads = np.linspace(0.0, min(T_lim_zero_base, T_max_user), 40) if T_lim_zero_base > 0 else []

    for t_val in partial_loads:
        _, wt, we, wf, Tn, _, _, _, _, _, _ = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, t_val)
        T0_list.append(float(Tn.item(0)))
        w0_tot_list.append(float(wt.item(0) * 1000.0))
        w0_el_list.append(float(we.item(0) * 1000.0))
        w0_fr_list.append(float(wf.item(0) * 1000.0))

    if T_max_user > T_lim_zero_base:
        wb_grid = np.linspace(0.0001, 0.08, 150)
        last_w_mm = w0_tot_list[-1] if len(w0_tot_list) > 0 else 0.0
        for wb in wb_grid:
            _, wt, we, wf, Tn, _, _, _, _, _, _ = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, wb)
            t_curr = float(Tn.item(0))
            w_curr_mm = float(wt.item(0) * 1000.0)
            if w_curr_mm > last_w_mm and t_curr >= T_lim_zero_base * 0.85:
                T0_list.append(t_curr)
                w0_tot_list.append(w_curr_mm)
                w0_el_list.append(float(we.item(0) * 1000.0))
                w0_fr_list.append(float(wf.item(0) * 1000.0))
                last_w_mm = w_curr_mm
            if t_curr >= T_max_user:
                break

    T_ult_est = max(T0_list) if len(T0_list) > 0 else W_wall_total

    st.markdown("---")
    st.subheader("2. Interactive Uplift Evaluation & Simulation Results")

    target_T0 = st.slider(
        "Select Evaluation Head Tension T0 (kN):",
        min_value=0.0,
        max_value=float(T_max_user),
        value=min(round(T_lim_zero_base * 0.5, 1), float(T_max_user)),
        step=50.0,
    )

    if target_T0 <= T_lim_zero_base:
        (
            depths, w_total_node, w_elastic_node, w_fric_node, T_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg, state_seg,
        ) = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, target_T0)
    else:
        low_wb, high_wb = 0.0, 0.15
        for _ in range(50):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, mid_wb)
            if float(res_tmp[4].item(0)) < target_T0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb
        (
            depths, w_total_node, w_elastic_node, w_fric_node, T_node,
            t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg, state_seg,
        ) = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, 0.5 * (low_wb + high_wb))

    t0_eval = float(T_node.item(0))
    w0_tot_eval = float(w_total_node.item(0) * 1000.0)
    w0_el_eval = float(w_elastic_node.item(0) * 1000.0)
    w0_fr_eval = float(w_fric_node.item(0) * 1000.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Head Tension T0", f"{t0_eval:,.1f} kN", f"{t0_eval/10.0:,.1f} ton")
    m2.metric("Total Head Uplift w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Barrette Self-Weight W", f"{W_wall_total:,.1f} kN")
    m4.metric("Est. Pullout Capacity T_ult", f"{T_ult_est:,.1f} kN")

    if target_T0 > t0_eval + 5.0:
        st.error(f"Pullout Failure: Applied head tension ({target_T0:,.0f} kN) exceeds ultimate uplift capacity ({t0_eval:,.1f} kN).")

    st.info(
        f"Head Uplift Breakdown: Elastic Elongation = {w0_el_eval:.2f} mm | Shaft Slip = {w0_fr_eval:.2f} mm | Total = {w0_tot_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    fig_soil = plot_barrette_tension_section(full_soil_df, H_wall, B_w, L_w, T_node, t_mob_seg, state_seg)
    c_vis.pyplot(fig_soil)

    fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
    ax_a.plot(w0_tot_list, T0_list, label="Model: Total Uplift (w_total)", color="#1f497d", linewidth=2.4)
    ax_a.plot(w0_el_list, T0_list, "--", label="Model: Elastic Elongation (w_elastic)", color="#2e75b6")
    ax_a.plot(w0_fr_list, T0_list, "-.", label="Model: Shaft Slip (w_fric)", color="#e67e22")

    clean_field = field_test_df.dropna()
    if len(clean_field) > 0:
        ax_a.plot(
            clean_field.get("Measured Head Uplift w0 (mm)"),
            clean_field.get("Measured Uplift Load T0 (kN)"),
            "o-",
            color="#8e44ad",
            linewidth=1.8,
            markersize=6,
            label="Field Uplift Test (Measured)",
        )

    ax_a.scatter([w0_tot_eval], [t0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
    ax_a.set_ylim(0, T_max_user * 1.05)
    ax_a.set_xlim(0, 40)
    ax_a.set_xlabel("Barrette Head Uplift w0 (mm)", fontname="Times New Roman")
    ax_a.set_ylabel("Barrette Head Tension T0 (kN)", fontname="Times New Roman")
    ax_a.set_title(f"Uplift Load-Displacement Curve (0 to {T_max_user:,.0f} kN)", fontname="Times New Roman", fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8)
    plt.tight_layout()
    c_curve.pyplot(fig_ls)

    st.markdown("---")
    st.subheader("2B. 10-Increment Simulated Uplift Load Test")
    col_sim1, _ = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_t = st.number_input(
            "Enter Maximum Uplift Load for 10-Step Simulation (kN):",
            min_value=100.0,
            max_value=100000.0,
            value=float(T_max_user),
            step=250.0,
            key="bt_sim_max_input",
        )
    run_10_btn = st.button("Run 10-Step Uplift Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_btn or "bt_sim_10_df" in st.session_state:
        A_wall = B_w * L_w
        step_loads = np.linspace(0.0, sim_max_t, 11)
        sim_records = []
        step_profiles = []

        for step_idx, t_req in enumerate(step_loads):
            if t_req <= T_lim_zero_base:
                res_s = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, t_req)
            else:
                low_wb, high_wb = 0.0, 0.15
                for _ in range(50):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, mid_wb)
                    if float(res_tmp[4][0]) < t_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, 0.5 * (low_wb + high_wb))

            d_s = res_s[0]
            wt_s = res_s[1]
            we_s = res_s[2]
            wf_s = res_s[3]
            Tn_s = res_s[4]

            t_act = float(Tn_s[0])
            wt_mm = float(wt_s[0] * 1000.0)
            we_mm = float(we_s[0] * 1000.0)
            wf_mm = float(wf_s[0] * 1000.0)
            st_msg = "Pullout Failure!" if t_req > t_act + 5.0 else "OK"

            sim_records.append({
                "Step": step_idx,
                "Target Tension (kN)": round(float(t_req), 1),
                "Achieved Tension T0 (kN)": round(t_act, 1),
                "Head Uplift w0 (mm)": round(wt_mm, 2),
                "Elastic Elong. (mm)": round(we_mm, 2),
                "Shaft Slip (mm)": round(wf_mm, 2),
                "Status": st_msg,
            })

            step_profiles.append({
                "step": step_idx,
                "T0": t_act,
                "depths": d_s,
                "w_mm": wt_s * 1000.0,
                "sigma_kPa": Tn_s / A_wall,
            })

        st.session_state["bt_sim_10_df"] = pd.DataFrame(sim_records)
        sim_10_df = st.session_state["bt_sim_10_df"]
        st.dataframe(sim_10_df, use_container_width=True, hide_index=True, height=425)

        fig_10, ax_10 = plt.subplots(figsize=(10.5, 5.0))
        ax_10.plot(w0_tot_list, T0_list, color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Envelope")
        ax_10.plot(sim_10_df["Head Uplift w0 (mm)"], sim_10_df["Achieved Tension T0 (kN)"], "s-", color="#d35400", linewidth=2.5, markersize=8, label="10-Step Simulated Uplift")
        if len(clean_field) > 0:
            ax_10.plot(clean_field["Measured Head Uplift w0 (mm)"], clean_field["Measured Uplift Load T0 (kN)"], "o-", color="#8e44ad", linewidth=2.2, markersize=7, label="Field Uplift Test (Measured)")
        ax_10.set_xlabel("Head Uplift w0 (mm)", fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Head Tension T0 (kN)", fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("10-Step Simulated Uplift Test vs. Field Data", fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=9.5)
        plt.tight_layout()
        st.pyplot(fig_10)
        fig_10_for_excel = fig_10

        st.markdown("#### Depth Profiles Across All 10 Uplift Steps")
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
            ax_10w.set_xlabel("Axial Uplift w(z) [mm]", fontweight="bold", fontname="Times New Roman")
            ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_10w.set_title("Uplift Displacement Along Barrette (All Steps)", fontweight="bold", fontname="Times New Roman")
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
            ax_10s.set_xlabel("Axial Tensile Stress σ(z) = T(z)/A [kPa]", fontweight="bold", fontname="Times New Roman")
            ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_10s.set_title("Axial Tensile Stress Along Barrette (All Steps)", fontweight="bold", fontname="Times New Roman")
            ax_10s.grid(True, linestyle="--", alpha=0.5)
            ax_10s.legend(fontsize=7.5, loc="lower right")
            plt.tight_layout()
            st.pyplot(fig_10s)
            fig_10s_for_excel = fig_10s

    st.subheader("2C. Combined Depth Profile: Axial Tension & Uplift Along the Barrette")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.0))
    for i in range(len(layers_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(layers_df.at[i, "Soil Type"]).strip()
        ax_load.axhspan(z_top, z_bot, facecolor=SOIL_COLORS.get(s_type, "#f2f4f4"), alpha=0.35)

    line1 = ax_load.plot(T_node, depths, marker="^", markersize=7, linewidth=2.6, color="#8e44ad", label="Axial Tension T(z) [kN]")
    ax_load.set_xlabel("Axial Tension T(z) [kN]", color="#8e44ad", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max(float(T_node.item(0)) * 1.15, 50.0))
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Uplift w(z) [mm]")
    ax_disp.set_xlabel("Uplift w(z) [mm]", color="#1f497d", fontweight="bold", fontname="Times New Roman")
    ax_disp.set_xlim(0.0, max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0))

    lines = line1 + line2
    ax_load.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=9.5)
    ax_load.set_title(f"Tension Transfer & Uplift Distribution (T0 = {t0_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)", fontweight="bold", fontname="Times New Roman", pad=14)
    plt.tight_layout()
    st.pyplot(fig_comb)


    st.markdown("---")
    st.subheader("3. Export Full Engineering Report to Excel (Print-Ready)")
    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        workbook = writer.book
        prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
        title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

        summary_rows = (
            ("Barrette Material", wall_mat),
            ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
            ("Unit Weight γ_wall (kN/m³)", f"{gamma_wall:.1f}"),
            ("Section Width B (m)", f"{B_w:.2f}"),
            ("Section Plan Length Lw (m)", f"{L_w:.2f}"),
            ("Cross-Section Area A (m²)", f"{B_w * L_w:.2f}"),
            ("Friction Perimeter U (m)", f"{2.0 * (B_w + L_w):.2f}"),
            ("Embedded Depth H (m)", f"{H_wall:.2f}"),
            ("Barrette Self-Weight W (kN)", f"{W_wall_total:,.1f}"),
            ("Evaluation Head Tension T0 (kN)", f"{t0_eval:,.1f}"),
            ("Total Head Uplift w0 (mm)", f"{w0_tot_eval:.2f}"),
            ("Elastic Elongation (mm)", f"{w0_el_eval:.2f}"),
            ("Shaft Slip Displacement (mm)", f"{w0_fr_eval:.2f}"),
            ("Estimated Pullout Capacity T_ult (kN)", f"{T_ult_est:,.1f}"),
            (
                "Back-Analysis Site Calibration",
                f"λ_σ = {st.session_state['bt_ba_result']['lam_s']:.3f} (RMSE={st.session_state['bt_ba_result']['rmse']:.2f} mm)"
                if "bt_ba_result" in st.session_state
                else "Not Applied (Initial Lab/Pressuremeter Data)",
            ),
        )
        pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value")).to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

        export_layers_df = pd.DataFrame({
            "Layer": range(1, len(layers_df) + 1),
            "Soil Type": layers_df["Soil Type"],
            "Depth (m)": [f"{depths[i]:.2f} - {depths[i+1]:.2f}" for i in range(len(layers_df))],
            "Total Uplift (mm)": w_total_node[:-1] * 1000.0,
            "Elastic Elongation (mm)": w_elastic_node[:-1] * 1000.0,
            "Shaft Slip (mm)": w_fric_node[:-1] * 1000.0,
            "Peak Shear (kPa)": t_peak_seg,
            "Residual Shear (kPa)": t_res_seg,
            "Mobilized Shear (kPa)": t_mob_seg,
            "Segment Resistance (kN)": F_fric_seg,
            "Axial Tension at Top (kN)": T_node[:-1],
            "State": state_seg,
        })
        export_layers_df.to_excel(writer, sheet_name="Summary & Results", startrow=19, index=False)

        ws_res = writer.sheets["Summary & Results"]
        ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_res.write(1, 0, "Slurry Wall / Barrette Uplift Analysis Report", title_fmt)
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
            "Head Tension T0 (kN)": T0_list,
            "Total Uplift w0 (mm)": w0_tot_list,
            "Elastic Elongation (mm)": w0_el_list,
            "Shaft Slip (mm)": w0_fr_list,
        })
        curve_df.to_excel(writer, sheet_name="Uplift Load-Disp Curve", startrow=2, index=False)
        ws_curve = writer.sheets["Uplift Load-Disp Curve"]
        ws_curve.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_curve.write(1, 0, "Calculated Uplift Load-Displacement Curve Points", title_fmt)
        ws_curve.set_column("A:D", 24)

        if "bt_sim_10_df" in st.session_state:
            st.session_state["bt_sim_10_df"].to_excel(writer, sheet_name="10-Step Uplift Sim", startrow=2, index=False)
            ws_sim = writer.sheets["10-Step Uplift Sim"]
            ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_sim.write(1, 0, "10-Increment Simulated Uplift Test Results", title_fmt)
            ws_sim.set_column("A:G", 20)

        ws_charts = workbook.add_worksheet("Engineering Charts")
        ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_charts.write(1, 0, "Barrette Uplift Graphical Output", title_fmt)
        chart_list = [(fig_soil, "A4", 0.62), (fig_ls, "J4", 0.62), (fig_comb, "A30", 0.62)]
        if fig_10_for_excel is not None:
            chart_list.append((fig_10_for_excel, "A56", 0.62))
        if fig_10w_for_excel is not None:
            chart_list.append((fig_10w_for_excel, "A82", 0.62))
        if fig_10s_for_excel is not None:
            chart_list.append((fig_10s_for_excel, "J82", 0.62))
        for idx_c, (fig_obj, cell_pos, scale_val) in enumerate(chart_list):
            img_buf = io.BytesIO()
            fig_obj.savefig(img_buf, format="png", dpi=180, bbox_inches="tight")
            img_buf.seek(0)
            ws_charts.insert_image(cell_pos, f"chart_{idx_c}.png", {"image_data": img_buf, "x_scale": scale_val, "y_scale": scale_val})

    st.download_button(
        label="Download Full Excel Report with Charts (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"Barrette_Tension_B{B_w}_Lw{L_w}_H{H_wall:.1f}m.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
