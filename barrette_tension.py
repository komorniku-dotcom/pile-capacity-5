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

def slice_layers_to_wall_depth(raw_layers_df, H_wall, max_dz=1.0):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= H_wall - 1e-6:
            break
        z_end = min(z_bot, H_wall)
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
        if z_bot >= H_wall - 1e-6:
            break

    if len(rows) > 0 and z_prev < H_wall - 1e-6:
        ext_dz = H_wall - z_prev
        n_sub = max(1, int(np.ceil(ext_dz / max_dz)))
        sub_dz = ext_dz / n_sub
        base_row = rows[-1].copy()
        for k in range(n_sub):
            sub_row = base_row.copy()
            sub_row["Layer Thickness (m)"] = round(sub_dz, 3)
            sub_row["Bottom Depth (m)"] = round(z_prev + (k + 1) * sub_dz, 3)
            rows.append(sub_row)

    return pd.DataFrame(rows).reset_index(drop=True)
def run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, target_T0):
    A = B_w * L_w
    U = 2.0 * (B_w + L_w)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)

    if target_T0 <= 1e-6:
        return (
            depths, np.zeros(n_s + 1), np.zeros(n_s + 1), np.zeros(n_s + 1), np.zeros(n_s + 1),
            np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s),
            ["No Displacement"] * n_s,
        )

    low_w, high_w = 0.0, 0.15
    for _ in range(55):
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
            tm, _ = calc_shear_stress(0.5 * (w_curr + w_bot_est), t_p, t_r, w_p, w_r)
            dW = gamma_wall * A * dz_s
            T_next = max(T_curr - (U * dz_s * tm + dW), 0.0)
            w_curr = max(w_curr - (0.5 * (T_curr + T_next) * dz_s) / (E * A), 0.0)
            T_curr = T_next

        if T_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    w_total_node, T_node = np.zeros(n_s + 1), np.zeros(n_s + 1)
    t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, dw_elastic_seg = np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s), np.zeros(n_s)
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
            tm, st_txt = calc_shear_stress(0.5 * (w_total_node[idx] + w_bot_est), t_p, t_r, w_p, w_r)
            dW = gamma_wall * A * dz_s
            ff = min(T_node[idx], U * dz_s * tm + dW)
            T_node[idx + 1] = max(T_node[idx] - ff, 0.0)
            dw_el = (0.5 * (T_node[idx] + T_node[idx + 1]) * dz_s) / (E * A)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx], t_res_seg[idx], t_mob_seg[idx], F_fric_seg[idx], dw_elastic_seg[idx], state_seg[idx] = t_p, t_r, tm, ff, dw_el, st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    return (
        depths, w_total_node, w_elastic_node, np.maximum(w_total_node - w_elastic_node, 0.0), T_node,
        t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, np.cumsum(F_fric_seg), state_seg,
    )
@st.cache_data(show_spinner=False)
def find_max_uplift_zero_base_disp(layers_df, E, B_w, L_w, gamma_wall):
    A, U = B_w * L_w, 2.0 * (B_w + L_w)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    max_possible_T = 0.0
    for idx in range(len(layers_df)):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        max_possible_T += U * dz_s * sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"])) + gamma_wall * A * dz_s
    if max_possible_T <= 0:
        return 0.0
    low_T, high_T = 0.0, max_possible_T * 1.15
    for _ in range(55):
        mid_T = 0.5 * (low_T + high_T)
        if float(run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, mid_T)[4][-1]) <= 1e-3:
            low_T = mid_T
        else:
            high_T = mid_T
    return low_T

def run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, w_base_m):
    A, U, num_layers = B_w * L_w, 2.0 * (B_w + L_w), len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    w_total_node, w_elastic_node, T_node = np.zeros(num_layers + 1), np.zeros(num_layers + 1), np.zeros(num_layers + 1)
    t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, dw_elastic_seg = np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers), np.zeros(num_layers)
    state_seg = [""] * num_layers
    w_total_node[num_layers] = w_base_m
    for i in range(num_layers - 1, -1, -1):
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[i, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(layers_df.at[i, "Residual Friction δ_res (°)"]))
        w_p, w_r = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0, layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0
        w_top_est = w_total_node[i + 1] + (T_node[i + 1] * dz) / (E * A)
        t_mob, state = calc_shear_stress(0.5 * (w_total_node[i + 1] + w_top_est), t_p, t_r, w_p, w_r)
        F_tot = U * dz * t_mob + gamma_wall * A * dz
        T_node[i] = T_node[i + 1] + F_tot
        dw_el = (0.5 * (T_node[i] + T_node[i + 1]) * dz) / (E * A)
        dw_elastic_seg[i], w_elastic_node[i], w_total_node[i] = dw_el, w_elastic_node[i + 1] + dw_el, w_total_node[i + 1] + dw_el
        t_peak_seg[i], t_res_seg[i], t_mob_seg[i], F_fric_seg[i], state_seg[i] = t_p, t_r, t_mob, F_tot, state
    return (depths, w_total_node, w_elastic_node, np.maximum(w_total_node - w_elastic_node, 0.0), T_node, t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, np.cumsum(F_fric_seg), state_seg)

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
        ax.add_patch(patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.2, alpha=0.9))
        if dz >= 0.35:
            z_mid = 0.5 * (z_top + z_bot)
            ax.text(-2.85, z_mid, f"{s_type}\nσ'h = {sig_h:.0f} kPa", va="center", ha="left", fontsize=8.5, fontweight="bold", color="#2c3e50", fontname="Times New Roman")
            if z_top < wall_depth_m - 1e-4:
                seg_idx = min(i, len(t_mob_seg) - 1)
                ax.text(2.85, z_mid, f"τ = {t_mob_seg.item(seg_idx):.1f} kPa\n[{state_seg[seg_idx]}]", va="center", ha="right", fontsize=8, color="#1a5276", fontname="Times New Roman")
            else:
                ax.text(2.85, z_mid, "[Below Wall Toe]", va="center", ha="right", fontsize=8, color="#7f8c8d", fontname="Times New Roman")
    wall_half_w = 0.55
    ax.add_patch(patches.Rectangle((-wall_half_w, 0.0), wall_half_w * 2, wall_depth_m, facecolor="#7f8c8d", edgecolor="#2c3e50", linewidth=2, zorder=4))
    ax.annotate(f"T0 = {float(T_node.item(0)):,.0f} kN (Uplift)", xy=(0, -max_plot_depth * 0.13), xytext=(0, 0), ha="center", va="top", fontsize=9.5, fontweight="bold", color="#c0392b", fontname="Times New Roman", arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8))
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.14, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(f"Barrette Uplift ({B_w:.2f}m × {L_w:.2f}m, H = {wall_depth_m:.2f}m)", fontsize=11, fontweight="bold", fontname="Times New Roman")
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

if "pending_loaded_sidebar" in st.session_state:
    _loaded_sb = st.session_state.pop("pending_loaded_sidebar")
    for _k_sb, _v_sb in _loaded_sb.items():
        if _k_sb in ("bt_pile_mat", "bt_pm_mode"):
            st.session_state[_k_sb] = str(_v_sb)
        elif _k_sb == "bt_E":
            st.session_state[_k_sb] = int(round(float(_v_sb)))
        else:
            st.session_state[_k_sb] = float(_v_sb)

st.sidebar.header("1. Barrette Geometry & Soil Preset")
if "bt_pile_mat" not in st.session_state:
    st.session_state["bt_pile_mat"] = "Concrete"
wall_mat = st.sidebar.selectbox("Barrette Material", tuple(MATERIAL_PROPS.keys()), key="bt_pile_mat")
default_E, default_gamma = MATERIAL_PROPS[wall_mat]["E"], MATERIAL_PROPS[wall_mat]["gamma"]
if "bt_E" not in st.session_state:
    st.session_state["bt_E"] = default_E
E = st.sidebar.number_input("Elastic Modulus E (kPa)", step=1000000, key="bt_E")
if "bt_gamma" not in st.session_state:
    st.session_state["bt_gamma"] = float(default_gamma)
gamma_wall = st.sidebar.number_input("Unit Weight γ_wall (kN/m³)", step=0.5, key="bt_gamma")
if "bt_B_w" not in st.session_state:
    st.session_state["bt_B_w"] = 1.0
B_w = st.sidebar.number_input("Barrette Width B (m)", min_value=0.3, max_value=5.0, step=0.1, key="bt_B_w")
if "bt_L_w" not in st.session_state:
    st.session_state["bt_L_w"] = 2.0
L_w = st.sidebar.number_input("Barrette Plan Length Lw (m)", min_value=0.5, max_value=15.0, step=0.1, key="bt_L_w")
if "bt_H_wall" not in st.session_state:
    st.session_state["bt_H_wall"] = 15.0
H_wall = st.sidebar.number_input("Barrette Embedded Depth H (m)", min_value=1.0, max_value=100.0, step=0.5, key="bt_H_wall")

soil_preset = st.sidebar.selectbox(
    "Soil Profile Preset",
    (
        "Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)",
        "Soil Over Rock Socket (Clay, Marl, Chalk, Limestone)",
        "Dense Sand", "Loose Sand", "Clay", "Marl", "Silt", "Chalk", "Soft Limestone", "Hard Limestone / Dolomite",
    ),
)

st.sidebar.markdown("---")
st.sidebar.subheader("Groundwater & Pressuremeter Input")
if "bt_pm_mode" not in st.session_state:
    st.session_state["bt_pm_mode"] = "Effective Stress σ'h (kPa) — GWT Already Deducted"
pm_input_mode = st.sidebar.radio(
    "Pressuremeter Column Value Represents:",
    ("Effective Stress σ'h (kPa) — GWT Already Deducted", "Total Pressure P0_total (kPa) — Deduct Groundwater u0"),
    key="bt_pm_mode",
)
if "bt_gwt_depth" not in st.session_state:
    st.session_state["bt_gwt_depth"] = 5.0
gwt_depth_m = 9999.0
if "Total Pressure" in pm_input_mode:
    gwt_depth_m = st.sidebar.number_input("Groundwater Table Depth z_GWT (m):", min_value=0.0, max_value=200.0, step=0.5, key="bt_gwt_depth")

if "bt_layers_df" not in st.session_state:
    st.session_state["bt_layers_df"] = build_layered_profile_df(soil_preset, wall_mat)


st.sidebar.markdown("---")
st.sidebar.header("2. Uplift Load Range")
if "bt_T_max" not in st.session_state:
    st.session_state["bt_T_max"] = 8000.0
T_max_user = st.sidebar.number_input("Max Uplift Load T_max (kN):", min_value=200.0, max_value=100000.0, step=250.0, key="bt_T_max")

st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("bt_layers_df", wall_mat, project_prefix="bt")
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
                "Layer Thickness (m)": 1.0, "Bottom Depth (m)": 1.0, "Soil Type": "Dense Sand",
                "Initial Pressuremeter σ'h (kPa)": 100.0, "Peak Friction δ_peak (°)": dp_def,
                "Peak Disp w_peak (mm)": wp_def, "Residual Friction δ_res (°)": dr_def, "Residual Disp w_res (mm)": wr_def,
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

st.caption(f"Barrette Section: B = {B_w:.2f} m × Lw = {L_w:.2f} m (A = {B_w*L_w:.2f} m², U = {2*(B_w+L_w):.2f} m) | Embedded Depth H = {H_wall:.2f} m. Edit layers freely below — the model pauses until you click 'Apply Soil Profile & Run Analysis'.")

ed_ver = st.session_state.get("bt_editor_ver", 0)
table_height_px = max(220, int(36 * (len(st.session_state["bt_layers_df"]) + 2)))
with st.form("bt_soil_profile_form", clear_on_submit=False):
    edited_df = st.data_editor(
        st.session_state["bt_layers_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        height=table_height_px,
        key=f"bt_soil_editor_{ed_ver}",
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["bt_layers_df"], wall_mat)
    st.session_state["bt_layers_df"] = synced_df
    st.rerun()


raw_input_soil_df = st.session_state["bt_layers_df"].copy().reset_index(drop=True)
full_soil_df = raw_input_soil_df.copy()

if "Total Pressure" in pm_input_mode and len(full_soil_df) > 0:
    z_bots = full_soil_df["Bottom Depth (m)"].values.astype(float)
    z_tops = np.concatenate(([0.0], z_bots[:-1]))
    z_mids = 0.5 * (z_tops + z_bots)
    u0_kpa = np.maximum(0.0, 9.81 * (z_mids - float(gwt_depth_m)))
    p_tot_vals = full_soil_df["Initial Pressuremeter σ'h (kPa)"].values.astype(float)
    sig_eff_vals = np.maximum(0.0, p_tot_vals - u0_kpa)
    full_soil_df["Initial Pressuremeter σ'h (kPa)"] = np.round(sig_eff_vals, 1)
    st.info(f"Groundwater Table Active at z_GWT = {gwt_depth_m:.2f} m: u0 = 9.81·(z - z_GWT) deducted below GWT.")
else:
    st.info("Pressuremeter Mode: Effective Horizontal Stress σ'h (kPa) — Groundwater pore pressure (u0) is already deducted.")

layers_df = slice_layers_to_wall_depth(full_soil_df, H_wall)

if "bt_field_df" not in st.session_state:
    st.session_state["bt_field_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (1200.0, 1.4), (2400.0, 3.6), (3600.0, 7.2), (4800.0, 14.0)),
        columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"),
    )

if "bt_multi_stage_sensors_df" not in st.session_state:
    st.session_state["bt_multi_stage_sensors_df"] = pd.DataFrame.from_records(
        (
            (2400.0, 3.0, 1950.0, 0.28),
            (2400.0, 8.0, 1150.0, 0.55),
            (2400.0, 13.0, 380.0, 0.80),
            (4800.0, 3.0, 4100.0, 0.65),
            (4800.0, 8.0, 2600.0, 1.25),
            (4800.0, 13.0, 950.0, 1.80),
        ),
        columns=("Test Load T0 (kN)", "Sensor Depth z (m)", "Axial Measurement T(z) / σ_t(z) / ε(z)", "Measured Disp (mm)"),
    )

sg_input_mode = "Measured Tensile Force T(z) [kN]"
tt_ref_mode = "Relative to Pile Head: Δw = w0 - w(z) [mm]"
active_sg_df = pd.DataFrame(columns=("Depth z (m)", "Force T(z) (kN)"))
active_tt_df = pd.DataFrame(columns=("Depth z (m)", "Measured Disp (mm)"))

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Uplift Load T0 (kN)", "Measured Head Uplift w0 (mm)"))

elif work_mode == "Mode 2: Field Uplift Test Comparison & Verification":
    st.markdown("### Field Uplift Test Data (Head & Depth Instrumentation Verification)")
    A_barrette_inst = B_w * L_w
    with st.form("bt_mode2_field_data_form", clear_on_submit=False):
        st.markdown("#### A. Barrette Head Uplift Load-Displacement Measurements (T0 vs. w0)")
        edited_head_m2 = st.data_editor(st.session_state["bt_field_df"], num_rows="dynamic", use_container_width=True, hide_index=True, key="bt_field_editor_mode2_form")
        st.markdown("#### B. Multi-Stage Depth Instrumentation (By Exact Field Uplift Load T0)")
        m_c1, m_c2 = st.columns(2)
        with m_c1:
            sg_input_mode = st.radio("Tensile Sensor Input Unit:", ("Measured Tensile Force T(z) [kN]", "Measured Tensile Stress σ_t(z) [kPa]", "Measured Micro-Strain ε(z) [με]"), horizontal=True, key="bt_sg_unit_radio")
        with m_c2:
            tt_ref_mode = st.radio("Tell-Tale Uplift Datum:", ("Relative to Pile Head: Δw = w0 - w(z) [mm]", "Absolute Uplift: w(z) [mm]"), horizontal=True, key="bt_tt_ref_radio")
        edited_ms_m2 = st.data_editor(st.session_state["bt_multi_stage_sensors_df"], num_rows="dynamic", use_container_width=True, hide_index=True, key="bt_multi_stage_editor_form")
        if st.form_submit_button("Apply & Save Field Measurements", type="primary", use_container_width=True):
            st.session_state["bt_field_df"] = edited_head_m2.copy().reset_index(drop=True)
            st.session_state["bt_multi_stage_sensors_df"] = edited_ms_m2.copy().reset_index(drop=True)
            st.success("Field uplift measurements saved and applied!")

    field_test_df = st.session_state["bt_field_df"].copy()
    raw_ms = st.session_state["bt_multi_stage_sensors_df"].copy()
    raw_ms["T0_num"] = pd.to_numeric(raw_ms["Test Load T0 (kN)"], errors="coerce")
    raw_ms["z_num"] = pd.to_numeric(raw_ms["Sensor Depth z (m)"], errors="coerce")
    raw_ms["ax_num"] = pd.to_numeric(raw_ms["Axial Measurement T(z) / σ_t(z) / ε(z)"], errors="coerce")
    raw_ms["disp_num"] = pd.to_numeric(raw_ms["Measured Disp (mm)"], errors="coerce")
    raw_ms = raw_ms.dropna(subset=["T0_num", "z_num"]).copy()

    if len(raw_ms) > 0:
        if sg_input_mode == "Measured Tensile Force T(z) [kN]":
            raw_ms["Force_kN"] = raw_ms["ax_num"]
        elif sg_input_mode == "Measured Tensile Stress σ_t(z) [kPa]":
            raw_ms["Force_kN"] = raw_ms["ax_num"] * A_barrette_inst
        else:
            raw_ms["Force_kN"] = raw_ms["ax_num"] * 1e-6 * E * A_barrette_inst
        st.session_state["bt_clean_multi_sensors"] = raw_ms.sort_values(["T0_num", "z_num"]).reset_index(drop=True)
        avail_loads = sorted(st.session_state["bt_clean_multi_sensors"]["T0_num"].unique().tolist())
        sel_t0 = st.selectbox("Select Field Uplift Stage for Section 2C Verification:", options=avail_loads, index=len(avail_loads) - 1, format_func=lambda x: f"T0 = {x:,.1f} kN", key="bt_sel_stage_t0")
        sub_st = st.session_state["bt_clean_multi_sensors"][np.isclose(st.session_state["bt_clean_multi_sensors"]["T0_num"], sel_t0)]
        if len(sub_st.dropna(subset=["Force_kN"])) > 0:
            active_sg_df = pd.DataFrame({"Depth z (m)": sub_st["z_num"], "Force T(z) (kN)": sub_st["Force_kN"]}).dropna().reset_index(drop=True)
        if len(sub_st.dropna(subset=["disp_num"])) > 0:
            active_tt_df = pd.DataFrame({"Depth z (m)": sub_st["z_num"], "Measured Disp (mm)": sub_st["disp_num"]}).dropna().reset_index(drop=True)
    else:
        st.session_state["bt_clean_multi_sensors"] = pd.DataFrame()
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
        if len(clean_ba) > 0 and len(test_layers_ba) > 0:
            with st.spinner("Calibrating site parameters..."):
                t_meas = clean_ba["Measured Uplift Load T0 (kN)"].values.astype(float)
                w_meas = clean_ba["Measured Head Uplift w0 (mm)"].values.astype(float)
                base_sig_orig = test_layers_ba["Initial Pressuremeter σ'h (kPa)"].values.copy()

                def _score_bt(ls_v):
                    df_try = test_layers_ba.copy()
                    df_try["Initial Pressuremeter σ'h (kPa)"] = base_sig_orig * ls_v
                    t_lim = find_max_uplift_zero_base_disp(df_try, E, B_test_ba, Lw_test_ba, gamma_wall)
                    err_sq = 0.0
                    for tm, wm in zip(t_meas, w_meas):
                        if tm <= t_lim:
                            w_pred = float(run_barrette_tension_partial(df_try, E, B_test_ba, Lw_test_ba, gamma_wall, tm)[1].item(0) * 1000.0)
                        else:
                            lw, hw = 0.0, 0.15
                            for _ in range(18):
                                mw = 0.5 * (lw + hw)
                                rt = run_barrette_tension_from_base(df_try, E, B_test_ba, Lw_test_ba, gamma_wall, mw)
                                if float(rt[4].item(0)) < tm:
                                    lw = mw
                                else:
                                    hw = mw
                            rf = run_barrette_tension_from_base(df_try, E, B_test_ba, Lw_test_ba, gamma_wall, 0.5 * (lw + hw))
                            t_ach = float(rf[4].item(0))
                            w_pred = float(rf[1].item(0) * 1000.0) + (0.25 * (tm - t_ach) if tm > t_ach + 5.0 else 0.0)
                        err_sq += (w_pred - wm) ** 2
                    return float(np.sqrt(err_sq / len(t_meas)))

                best_err = _score_bt(1.0)
                best_lam_s = 1.0
                for ls in [0.5, 0.75, 1.0, 1.25, 1.6, 2.0, 2.5]:
                    ev = _score_bt(float(ls))
                    if ev < best_err - 1e-4:
                        best_err, best_lam_s = ev, float(ls)
                for ls in np.linspace(max(0.3, best_lam_s - 0.15), min(3.0, best_lam_s + 0.15), 7):
                    ev = _score_bt(float(ls))
                    if ev < best_err - 1e-4:
                        best_err, best_lam_s = ev, float(ls)

                cal_full_df = full_soil_df.copy()
                cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (
                    cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s
                ).round(1)
                st.session_state["bt_ba_result"] = {
                    "lam_s": best_lam_s,
                    "rmse": best_err,
                    "cal_df": cal_full_df,
                    "B_test": B_test_ba,
                    "Lw_test": Lw_test_ba,
                    "H_test": H_test_ba,
                }

    if "bt_ba_result" in st.session_state:
        ba_res = st.session_state["bt_ba_result"]
        st.success(
            f"Back-Analysis Complete ({ba_res['B_test']}m×{ba_res['Lw_test']}m, H={ba_res['H_test']}m): "
            f"λ_σ = {ba_res['lam_s']:.3f} | RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        ba_btn_c1, ba_btn_c2 = st.columns(2)
        with ba_btn_c1:
            if st.button("Save & Apply Calibrated Site Profile to Active Design", type="primary", use_container_width=True):
                if "bt_ba_backup_state" not in st.session_state:
                    st.session_state["bt_ba_backup_state"] = {
                        "layers_df": st.session_state["bt_layers_df"].copy(),
                        "pm_mode": str(st.session_state.get("bt_pm_mode", "Effective Stress σ'h (kPa) — GWT Already Deducted")),
                    }
                st.session_state["bt_layers_df"] = ba_res["cal_df"].copy()
                st.session_state["bt_editor_ver"] = st.session_state.get("bt_editor_ver", 0) + 1
                st.session_state["pending_loaded_sidebar"] = {
                    "bt_pm_mode": "Effective Stress σ'h (kPa) — GWT Already Deducted",
                }
                st.rerun()
        with ba_btn_c2:
            if "bt_ba_backup_state" in st.session_state:
                if st.button("Undo Calibration (Restore Original Profile)", use_container_width=True):
                    bk = st.session_state.pop("bt_ba_backup_state")
                    st.session_state["bt_layers_df"] = bk["layers_df"].copy()
                    st.session_state["bt_editor_ver"] = st.session_state.get("bt_editor_ver", 0) + 1
                    st.session_state["pending_loaded_sidebar"] = {
                        "bt_pm_mode": bk["pm_mode"],
                    }
                    st.rerun()


@st.cache_data(show_spinner=False)
def compute_barrette_tension_curve(layers_df, E, B_w, L_w, gamma_wall, T_max_user):
    W_wall_total = gamma_wall * (B_w * L_w) * float(layers_df["Bottom Depth (m)"].iloc[-1])
    T_lim_zero_base = find_max_uplift_zero_base_disp(layers_df, E, B_w, L_w, gamma_wall)

    T0_list, w0_tot_list, w0_el_list, w0_fr_list = [], [], [], []
    partial_loads = np.linspace(0.0, min(T_lim_zero_base, T_max_user), 25) if T_lim_zero_base > 0 else []

    for t_val in partial_loads:
        _, wt, we, wf, Tn, _, _, _, _, _, _ = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, t_val)
        T0_list.append(float(Tn.item(0)))
        w0_tot_list.append(float(wt.item(0) * 1000.0))
        w0_el_list.append(float(we.item(0) * 1000.0))
        w0_fr_list.append(float(wf.item(0) * 1000.0))

    if T_max_user > T_lim_zero_base:
        wb_grid = np.linspace(0.0001, 0.08, 70)
        last_w_mm = w0_tot_list[-1] if len(w0_tot_list) > 0 else 0.0
        for wb in wb_grid:
            _, wt, we, wf, Tn, _, _, _, _, _, _ = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, wb)
            t_curr, w_curr_mm = float(Tn.item(0)), float(wt.item(0) * 1000.0)
            if w_curr_mm > last_w_mm and t_curr >= T_lim_zero_base * 0.85:
                T0_list.append(t_curr)
                w0_tot_list.append(w_curr_mm)
                w0_el_list.append(float(we.item(0) * 1000.0))
                w0_fr_list.append(float(wf.item(0) * 1000.0))
                last_w_mm = w_curr_mm
            if t_curr >= T_max_user:
                break

    T_ult_est = max(T0_list) if len(T0_list) > 0 else W_wall_total
    return W_wall_total, T_lim_zero_base, T_ult_est, T0_list, w0_tot_list, w0_el_list, w0_fr_list

if len(layers_df) > 0:
    (
        W_wall_total,
        T_lim_zero_base,
        T_ult_est,
        T0_list,
        w0_tot_list,
        w0_el_list,
        w0_fr_list,
    ) = compute_barrette_tension_curve(layers_df, E, B_w, L_w, gamma_wall, T_max_user)


    T_ult_est = max(T0_list) if len(T0_list) > 0 else W_wall_total
    st.markdown("---")
    st.subheader("2. Interactive Uplift Evaluation & Simulation Results")
    target_T0 = st.slider("Select Evaluation Head Tension T0 (kN):", 0.0, float(T_max_user), min(round(T_lim_zero_base * 0.5, 1), float(T_max_user)), 50.0)

    if target_T0 <= T_lim_zero_base:
        depths, w_total_node, w_elastic_node, w_fric_node, T_node, t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg, state_seg = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, target_T0)
    else:
        low_wb, high_wb = 0.0, 0.15
        for _ in range(50):
            mid_wb = 0.5 * (low_wb + high_wb)
            if float(run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, mid_wb)[4].item(0)) < target_T0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb
        depths, w_total_node, w_elastic_node, w_fric_node, T_node, t_peak_seg, t_res_seg, t_mob_seg, F_fric_seg, cum_fric_seg, state_seg = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, 0.5 * (low_wb + high_wb))

    t0_eval, w0_tot_eval, w0_el_eval, w0_fr_eval = float(T_node.item(0)), float(w_total_node.item(0) * 1000.0), float(w_elastic_node.item(0) * 1000.0), float(w_fric_node.item(0) * 1000.0)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Head Tension T0", f"{t0_eval:,.1f} kN", f"{t0_eval/10.0:,.1f} ton")
    m2.metric("Total Head Uplift w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Barrette Self-Weight W", f"{W_wall_total:,.1f} kN")
    m4.metric("Est. Pullout Capacity T_ult", f"{T_ult_est:,.1f} kN")
    if target_T0 > t0_eval + 5.0:
        st.error(f"Pullout Failure: Applied head tension ({target_T0:,.0f} kN) exceeds ultimate uplift capacity ({t0_eval:,.1f} kN).")

    c_vis, c_curve = st.columns([1.0, 1.45])
    fig_soil = plot_barrette_tension_section(full_soil_df, H_wall, B_w, L_w, T_node, t_mob_seg, state_seg)
    c_vis.pyplot(fig_soil)

    fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
    ax_a.plot(w0_tot_list, T0_list, label="Model: Total Uplift (w_total)", color="#1f497d", linewidth=2.4)
    ax_a.plot(w0_el_list, T0_list, "--", label="Model: Elastic Elongation (w_elastic)", color="#2e75b6")
    ax_a.plot(w0_fr_list, T0_list, "-.", label="Model: Shaft Slip (w_fric)", color="#e67e22")
    clean_field = field_test_df.dropna()
    if len(clean_field) > 0:
        ax_a.plot(clean_field.get("Measured Head Uplift w0 (mm)"), clean_field.get("Measured Uplift Load T0 (kN)"), "o-", color="#8e44ad", linewidth=1.8, markersize=6, label="Field Uplift Test (Measured)")
    ax_a.scatter([w0_tot_eval], [t0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
    ax_a.set_ylim(0, T_max_user * 1.05)
    ax_a.set_xlim(0, 40)
    ax_a.set_xlabel("Barrette Head Uplift w0 (mm)", fontname="Times New Roman")
    ax_a.set_ylabel("Barrette Head Tension T0 (kN)", fontname="Times New Roman")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8)
    plt.tight_layout()
    c_curve.pyplot(fig_ls)
    st.markdown("---")
    st.subheader("2B. Multi-Stage Simulated Uplift Load Test & Depth Instrumentation Comparison")

    clean_ms_df = st.session_state.get("bt_clean_multi_sensors", pd.DataFrame())
    has_field_depth_stages = (
        work_mode == "Mode 2: Field Uplift Test Comparison & Verification"
        and isinstance(clean_ms_df, pd.DataFrame)
        and len(clean_ms_df) > 0
    )

    col_sim1, col_sim2 = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_t = st.number_input("Maximum Uplift Load for Default 10-Step Simulation (kN):", min_value=100.0, max_value=100000.0, value=float(T_max_user), step=250.0, key="bt_sim_max_input")
    with col_sim2:
        if has_field_depth_stages:
            use_exact_field_loads = st.checkbox("Use Exact Field Uplift Load Stages from Section B Table (Uncheck for 10 Equal Increments)", value=True, key="bt_use_exact_field_loads_cb")
        else:
            use_exact_field_loads = False
            st.caption("No depth sensor stages entered in Mode 2 — simulation divides T_max into 10 equal increments.")

    run_10_btn = st.button("Run Multi-Stage Uplift Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_btn:
        A_wall = B_w * L_w
        if has_field_depth_stages and use_exact_field_loads:
            field_t_list = sorted(clean_ms_df["T0_num"].unique().tolist())
            step_loads = np.array([0.0] + [t for t in field_t_list if t > 0.0], dtype=float)
        else:
            step_loads = np.linspace(0.0, sim_max_t, 11)

        sim_records, step_profiles = [], []
        for step_idx, t_req in enumerate(step_loads):
            if t_req <= T_lim_zero_base:
                res_s = run_barrette_tension_partial(layers_df, E, B_w, L_w, gamma_wall, t_req)
            else:
                low_wb, high_wb = 0.0, 0.15
                for _ in range(45):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    if float(run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, mid_wb)[4][0]) < t_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_barrette_tension_from_base(layers_df, E, B_w, L_w, gamma_wall, 0.5 * (low_wb + high_wb))

            d_s, wt_s, we_s, wf_s, Tn_s = res_s[0], res_s[1], res_s[2], res_s[3], res_s[4]
            t_act, wt_mm, we_mm, wf_mm = float(Tn_s[0]), float(wt_s[0] * 1000.0), float(we_s[0] * 1000.0), float(wf_s[0] * 1000.0)
            failed_step = t_req > t_act + 5.0
            sim_records.append({"Step": step_idx, "Target Tension (kN)": round(float(t_req), 1), "Achieved Tension T0 (kN)": round(t_act, 1), "Head Uplift w0 (mm)": round(wt_mm, 2), "Elastic Elong. (mm)": round(we_mm, 2), "Shaft Slip (mm)": round(wf_mm, 2), "Status": "Pullout Failure!" if failed_step else "OK"})
            if not failed_step:
                step_profiles.append({"step": step_idx, "T0": t_act, "w0_mm": wt_mm, "depths": d_s, "w_mm": wt_s * 1000.0, "sigma_kPa": Tn_s / A_wall, "T_kN": Tn_s})

        st.session_state["bt_sim_10_df"] = pd.DataFrame(sim_records)
        st.session_state["bt_sim_10_profiles"] = step_profiles

    if "bt_sim_10_df" in st.session_state:
        sim_10_df = st.session_state["bt_sim_10_df"]
        step_profiles = st.session_state.get("bt_sim_10_profiles", [])
        st.dataframe(sim_10_df, use_container_width=True, hide_index=True)

        fig_10, ax_10 = plt.subplots(figsize=(8.6, 4.6))
        ax_10.plot(w0_tot_list, T0_list, color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Envelope")
        ax_10.plot(sim_10_df["Head Uplift w0 (mm)"], sim_10_df["Achieved Tension T0 (kN)"], "s-", color="#d35400", linewidth=2.4, markersize=7, label="Simulated Uplift Stages")
        if len(clean_field) > 0:
            ax_10.plot(clean_field["Measured Head Uplift w0 (mm)"], clean_field["Measured Uplift Load T0 (kN)"], "o-", color="#8e44ad", linewidth=2.2, markersize=6.5, label="Field Uplift Test (Measured)")
        ax_10.set_xlabel("Head Uplift w0 (mm)", fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Head Tension T0 (kN)", fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig_10, use_container_width=False)
        fig_10_for_excel = fig_10
        if len(step_profiles) > 0:
            st.markdown("#### Depth Profiles Across Uplift Stages (Model Curves vs. Measured Field Points)")
            stage_filter_opt = ["Show All Uplift Stages"] + [
                f"Stage {p['step']}: T0 = {p['T0']:,.1f} kN ({p['T0']/10.0:,.1f} ton)"
                for p in step_profiles if p["T0"] > 0
            ]
            selected_stage_view = st.selectbox("Filter Depth Profile Comparison by Uplift Stage:", options=stage_filter_opt, index=0, key="bt_stage_filter_view")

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
                ax_10w.set_xlabel("Axial Uplift w(z) [mm]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10w.grid(True, linestyle="--", alpha=0.5)
                ax_10w.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5)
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
                ax_10s.grid(True, linestyle="--", alpha=0.5)
                ax_10s.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", borderaxespad=0.0, fontsize=7.5)
                plt.tight_layout()
                st.pyplot(fig_10s, use_container_width=False)
                fig_10s_for_excel = fig_10s
    st.subheader("2C. Combined Depth Profile: Axial Tension & Uplift Along the Barrette")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.0))
    for i in range(len(layers_df)):
        ax_load.axhspan(depths[i], depths[i + 1], facecolor=SOIL_COLORS.get(str(layers_df.at[i, "Soil Type"]).strip(), "#f2f4f4"), alpha=0.35)

    line1 = ax_load.plot(T_node, depths, marker="^", markersize=7, linewidth=2.6, color="#8e44ad", label="Model: Axial Tension T(z) [kN]")
    max_t_plot = max(float(T_node.item(0)) * 1.15, 50.0)
    max_w_plot_top = max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0)
    rmse_messages = []

    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_sg_df) > 0:
        z_sg, t_sg = active_sg_df["Depth z (m)"].values.astype(float), active_sg_df["Force T(z) (kN)"].values.astype(float)
        rmse_t = float(np.sqrt(np.mean((np.interp(z_sg, depths, T_node) - t_sg) ** 2)))
        rmse_messages.append(f"Strain Gauge Tensile Force RMSE = {rmse_t:.1f} kN")
        max_t_plot = max(max_t_plot, float(np.max(t_sg)) * 1.15)
        line1 = line1 + ax_load.plot(t_sg, z_sg, "v--", markersize=8, markerfacecolor="#f1c40f", markeredgecolor="#4a235a", color="#6c3483", linewidth=1.8, zorder=7, label="Measured: Strain Gauges T(z) [kN]")

    ax_load.set_xlabel("Axial Tension T(z) [kN]", color="#8e44ad", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max_t_plot)
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Model: Uplift w(z) [mm]")

    if work_mode == "Mode 2: Field Uplift Test Comparison & Verification" and len(active_tt_df) > 0:
        z_tt, raw_w_tt = active_tt_df["Depth z (m)"].values.astype(float), active_tt_df["Measured Disp (mm)"].values.astype(float)
        w_abs_tt = np.maximum(w0_tot_eval - raw_w_tt, 0.0) if tt_ref_mode == "Relative to Pile Head: Δw = w0 - w(z) [mm]" else raw_w_tt
        rmse_w = float(np.sqrt(np.mean((np.interp(z_tt, depths, w_total_node * 1000.0) - w_abs_tt) ** 2)))
        rmse_messages.append(f"Tell-Tale Depth Uplift RMSE = {rmse_w:.2f} mm")
        max_w_plot_top = max(max_w_plot_top, float(np.max(w_abs_tt)) * 1.15)
        line2 = line2 + ax_disp.plot(w_abs_tt, z_tt, "D:", markersize=7.5, markerfacecolor="#2ecc71", markeredgecolor="#154360", color="#117864", linewidth=1.8, zorder=7, label="Measured: Tell-Tales w(z) [mm]")

    ax_disp.set_xlabel("Uplift w(z) [mm]", color="#1f497d", fontweight="bold", fontname="Times New Roman")
    ax_disp.set_xlim(0.0, max_w_plot_top)
    ax_load.legend(line1 + line2, [l.get_label() for l in (line1 + line2)], loc="lower right", fontsize=9.0)
    ax_load.set_title(f"Tension Transfer & Uplift Distribution (T0 = {t0_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)", fontweight="bold", fontname="Times New Roman", pad=14)
    plt.tight_layout()
    st.pyplot(fig_comb, use_container_width=False)
    if len(rmse_messages) > 0:
        st.success("Depth Instrumentation Verification Fit: " + " | ".join(rmse_messages))

    st.markdown("---")
    st.subheader("3. Export Full Engineering Report to Excel (Print-Ready)")
    if st.button("Prepare & Generate Barrette Uplift Excel Report (.xlsx)", type="primary"):
        excel_buffer = io.BytesIO()
        with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
            workbook = writer.book
            prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
            title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})
            summary_rows = (("Barrette Material", wall_mat), ("Elastic Modulus E (kPa)", f"{E:,.0f}"), ("Unit Weight γ_wall (kN/m³)", f"{gamma_wall:.1f}"), ("Section Width B (m)", f"{B_w:.2f}"), ("Section Plan Length Lw (m)", f"{L_w:.2f}"), ("Embedded Depth H (m)", f"{H_wall:.2f}"), ("Barrette Self-Weight W (kN)", f"{W_wall_total:,.1f}"), ("Evaluation Head Tension T0 (kN)", f"{t0_eval:,.1f}"), ("Total Head Uplift w0 (mm)", f"{w0_tot_eval:.2f}"), ("Estimated Pullout Capacity T_ult (kN)", f"{T_ult_est:,.1f}"))
            pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value")).to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)
            full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
            ws_charts = workbook.add_worksheet("Engineering Charts")
            ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_charts.write(1, 0, "Barrette Uplift Graphical Output", title_fmt)
            for idx_c, (fig_obj, cell_pos, scale_val) in enumerate([(fig_soil, "A4", 0.62), (fig_ls, "J4", 0.62), (fig_comb, "A30", 0.62)]):
                img_buf = io.BytesIO()
                fig_obj.savefig(img_buf, format="png", dpi=150, bbox_inches="tight")
                img_buf.seek(0)
                ws_charts.insert_image(cell_pos, f"chart_{idx_c}.png", {"image_data": img_buf, "x_scale": scale_val, "y_scale": scale_val})
        st.session_state["bt_ready_excel_bytes"] = excel_buffer.getvalue()
        st.success("Barrette Uplift Excel Report is ready for download below!")

    if "bt_ready_excel_bytes" in st.session_state:
        st.download_button(label="Download Full Excel Report with Charts (.xlsx)", data=st.session_state["bt_ready_excel_bytes"], file_name=f"Barrette_Tension_B{B_w}_Lw{L_w}_H{H_wall:.1f}m.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
