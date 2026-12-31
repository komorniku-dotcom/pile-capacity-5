import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import (
    MATERIAL_PROPS,
    SOIL_COLORS,
    get_interface_params,
    render_shared_soil_toolbar,
)
  
st.set_page_config(
    page_title="Pile Geomechanical Model - Negative Skin Friction",
    layout="wide",
)

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, label,
    button, input, select, textarea, .stSubheader, .prof-header, .sub-title {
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
    <div class="sub-title">
        Module 12: Negative Skin Friction (Downdrag) &amp; Neutral Plane Analysis
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")
st.subheader("Select Analysis Workflow Mode")
work_mode = st.radio(
    "Workflow Mode:",
    (
        "Mode 1: Forward Prediction (Consolidation & Bearing Data)",
        "Mode 2: Field Downdrag & Settlement Comparison",
        "Mode 3: Back-Analysis & Site Calibration (Test Pile -> Design Pile)",
    ),
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown("---")


def calc_signed_shear(dw_rel, t_peak, t_res, w_p, w_r):
    w_abs = abs(dw_rel)
    if w_abs <= 1e-9 or t_peak <= 0.0:
        return 0.0, "Neutral (tau=0)"
    sgn = 1.0 if dw_rel > 0.0 else -1.0
    if w_abs <= w_p:
        return sgn * (t_peak / w_p) * w_abs, "Elastic"
    if w_abs <= w_r:
        slope = (t_peak - t_res) / max((w_r - w_p), 1e-6)
        return sgn * (t_peak - slope * (w_abs - w_p)), "Softening"
    return sgn * t_res, "Residual"


def calc_base_load(w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp):
    if w_base_m <= 1e-9:
        return 0.0
    if base_model_type == "Parabolic (B * sqrt(w))":
        return float(B_parab) * np.sqrt(w_base_m)
    k_val = max(float(k_init_hyp), 1.0)
    q_val = max(float(q_ult_hyp), 1.0)
    q_b = w_base_m / ((1.0 / k_val) + (w_base_m / q_val))
    return q_b * A


def slice_layers_to_pile_length(raw_layers_df, L_pile):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        orig_dz = max(z_bot - z_prev, 0.01)
        orig_ds = float(row["Max Consolidation Settlement ds_max (mm)"])
        if z_prev >= L_pile - 1e-6:
            break
        if z_bot > L_pile + 1e-6:
            new_dz = L_pile - z_prev
            row["Bottom Depth (m)"] = round(L_pile, 3)
            row["Layer Thickness (m)"] = round(new_dz, 3)
            row["Max Consolidation Settlement ds_max (mm)"] = round(
                orig_ds * (new_dz / orig_dz), 3
            )
            rows.append(row)
            z_prev = L_pile
            break
        row["Layer Thickness (m)"] = round(orig_dz, 3)
        rows.append(row)
        z_prev = z_bot

    if len(rows) > 0 and z_prev < L_pile - 1e-6:
        ext_row = rows[-1].copy()
        prev_dz = max(float(ext_row["Layer Thickness (m)"]), 0.01)
        add_dz = L_pile - z_prev
        ext_row["Layer Thickness (m)"] = round(add_dz, 3)
        ext_row["Bottom Depth (m)"] = round(L_pile, 3)
        ext_row["Max Consolidation Settlement ds_max (mm)"] = round(
            float(ext_row["Max Consolidation Settlement ds_max (mm)"]) * (add_dz / prev_dz), 3
        )
        rows.append(ext_row)

    return pd.DataFrame(rows).reset_index(drop=True)
def build_downdrag_mesh(layers_df, max_dz=1.0):
    rows = []
    z_prev = 0.0
    for i in range(len(layers_df)):
        z_bot = float(layers_df.at[i, "Bottom Depth (m)"])
        base_row = layers_df.iloc[i].to_dict()
        seg_len = max(z_bot - z_prev, 0.01)
        orig_ds = float(base_row["Max Consolidation Settlement ds_max (mm)"])
        n_sub = max(1, int(np.ceil(seg_len / max_dz)))
        sub_dz = seg_len / n_sub
        for m in range(n_sub):
            sub_bot = z_prev + (m + 1) * sub_dz
            r_sub = base_row.copy()
            r_sub["Bottom Depth (m)"] = round(sub_bot, 4)
            r_sub["Layer Thickness (m)"] = round(sub_dz, 4)
            r_sub["Max Consolidation Settlement ds_max (mm)"] = orig_ds * (sub_dz / seg_len)
            rows.append(r_sub)
        z_prev = z_bot
    return pd.DataFrame(rows).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def solve_downdrag_equilibrium(
    mesh_df, E, D, P0_service, consol_prog, base_model_type, B_parab, q_ult_hyp, k_init_hyp
):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    n_s = len(mesh_df)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()

    ds_seg_m = np.zeros(n_s)
    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    w_p_seg = np.zeros(n_s)
    w_r_seg = np.zeros(n_s)

    for i in range(n_s):
        is_settling = bool(mesh_df.at[i, "Settling Layer?"])
        ds_max_m = float(mesh_df.at[i, "Max Consolidation Settlement ds_max (mm)"]) / 1000.0
        ds_seg_m[i] = (ds_max_m * consol_prog) if is_settling else 0.0

        sig_h = float(mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"])
        d_peak = float(mesh_df.at[i, "Peak Friction δ_peak (°)"])
        d_res = float(mesh_df.at[i, "Residual Friction δ_res (°)"])
        t_peak_seg[i] = sig_h * np.tan(np.radians(d_peak))
        t_res_seg[i] = sig_h * np.tan(np.radians(d_res))
        w_p_seg[i] = float(mesh_df.at[i, "Peak Disp w_peak (mm)"]) / 1000.0
        w_r_seg[i] = float(mesh_df.at[i, "Residual Disp w_res (mm)"]) / 1000.0

    w_soil_node = np.zeros(n_s + 1)
    for i in range(n_s - 1, -1, -1):
        w_soil_node[i] = w_soil_node[i + 1] + ds_seg_m[i]

    def _integrate_from_base(w_base_m):
        w_pile = np.zeros(n_s + 1)
        P_node = np.zeros(n_s + 1)
        t_mob = np.zeros(n_s)
        F_shaft = np.zeros(n_s)
        st_seg = [""] * n_s

        w_pile[n_s] = w_base_m
        P_node[n_s] = calc_base_load(
            w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp
        )

        for i in range(n_s - 1, -1, -1):
            dz = max(depths[i + 1] - depths[i], 0.01)
            w_p_top_est = w_pile[i + 1] + (P_node[i + 1] * dz) / (E * A)
            w_p_mid = 0.5 * (w_pile[i + 1] + w_p_top_est)
            w_s_mid = 0.5 * (w_soil_node[i] + w_soil_node[i + 1])
            dw_rel = w_p_mid - w_s_mid

            tm, st_txt = calc_signed_shear(
                dw_rel, t_peak_seg[i], t_res_seg[i], w_p_seg[i], w_r_seg[i]
            )
            if tm < -1e-6:
                st_txt = f"Negative Drag ({st_txt})"
            elif tm > 1e-6:
                st_txt = f"Positive Support ({st_txt})"

            f_up = U * dz * tm
            P_node[i] = P_node[i + 1] + f_up
            P_mean = 0.5 * (P_node[i] + P_node[i + 1])
            dw_el = (P_mean * dz) / (E * A)
            w_pile[i] = w_pile[i + 1] + dw_el
            t_mob[i] = tm
            F_shaft[i] = f_up
            st_seg[i] = st_txt

        return w_pile, P_node, t_mob, F_shaft, st_seg

    low_wb, high_wb = 0.0, 0.35
    for _ in range(60):
        mid_wb = 0.5 * (low_wb + high_wb)
        P_top_try = float(_integrate_from_base(mid_wb)[1][0])
        if P_top_try < P0_service:
            low_wb = mid_wb
        else:
            high_wb = mid_wb

    w_pile_node, P_node, t_mob_seg, F_shaft_seg, state_seg = _integrate_from_base(
        0.5 * (low_wb + high_wb)
    )

    dw_nodes = w_pile_node - w_soil_node
    z_neutral = float(depths[-1])
    for i in range(n_s):
        if dw_nodes[i] <= 0.0 and dw_nodes[i + 1] >= 0.0:
            denom = max(abs(dw_nodes[i]) + abs(dw_nodes[i + 1]), 1e-9)
            frac = abs(dw_nodes[i]) / denom
            z_neutral = depths[i] + frac * (depths[i + 1] - depths[i])
            break
    if np.all(dw_nodes > 0.0):
        z_neutral = 0.0

    q_base = float(P_node[-1]) / A
    return {
        "depths": depths,
        "w_soil": w_soil_node,
        "w_pile": w_pile_node,
        "P_node": P_node,
        "t_mob": t_mob_seg,
        "F_shaft": F_shaft_seg,
        "state": state_seg,
        "z_neutral": float(z_neutral),
        "q_base": float(q_base),
    }


def plot_downdrag_cross_section(
    full_soil_df, pile_length_m, D, P_node, t_mob_seg, state_seg, mesh_depths, z_neutral, q_base
):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], pile_length_m)
    fallback_colors = ("#f5b7b1", "#fcf3cf", "#d4efdf", "#f5b041", "#aeb6bf")

    for i in range(len(full_soil_df)):
        z_top, z_bot = soil_depths[i], soil_depths[i + 1]
        dz = z_bot - z_top
        s_type = str(full_soil_df.at[i, "Soil Type"]).strip()
        is_set = bool(full_soil_df.at[i, "Settling Layer?"])
        color = SOIL_COLORS.get(s_type, fallback_colors[i % len(fallback_colors)])
        ax.add_patch(
            patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.1, alpha=0.88)
        )
        if dz >= 0.4:
            z_mid = 0.5 * (z_top + z_bot)
            tag = "Settling Layer" if is_set else "Bearing / Rock"
            ax.text(
                -2.85, z_mid, f"{s_type}\n[{tag}]",
                va="center", ha="left", fontsize=8.0, fontweight="bold", color="#2c3e50", fontname="Times New Roman",
            )
            if z_top < pile_length_m - 1e-4:
                seg_idx = 0
                for k in range(len(mesh_depths) - 1):
                    if mesh_depths[k] <= z_mid <= mesh_depths[k + 1] + 1e-4:
                        seg_idx = k
                        break
                ax.text(
                    2.85, z_mid, f"τ = {t_mob_seg.item(seg_idx):+.1f} kPa\n[{state_seg[seg_idx]}]",
                    va="center", ha="right", fontsize=7.6, color="#1a5276", fontname="Times New Roman",
                )

    pile_w = 0.72
    ax.add_patch(
        patches.Rectangle((-pile_w / 2, 0.0), pile_w, pile_length_m, facecolor="#7f8c8d", edgecolor="#2c3e50", linewidth=1.6, zorder=5)
    )
    if 0.0 < z_neutral < pile_length_m:
        ax.axhline(z_neutral, color="#c0392b", linestyle="--", linewidth=2.2, zorder=8)
        ax.text(
            0.0, z_neutral, f"Neutral Plane z_n = {z_neutral:.2f} m",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#922b21",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#c0392b", alpha=0.92), zorder=9,
        )

    ax.annotate(
        f"P0 = {float(P_node.item(0)):,.0f} kN ↓",
        xy=(0, 0.0), xytext=(0, -max_plot_depth * 0.13),
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color="#c0392b",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.2, headwidth=7),
    )
    ax.annotate(
        f"P_base = {float(P_node.item(-1)):,.0f} kN (q={q_base:,.0f} kPa) ↑",
        xy=(0, pile_length_m), xytext=(0, pile_length_m + max_plot_depth * 0.12),
        ha="center", va="top", fontsize=8.4, fontweight="bold", color="#117864",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85),
        arrowprops=dict(facecolor="#117864", edgecolor="#117864", width=2.0, headwidth=7), zorder=7,
    )
    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.18, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(f"Negative Skin Friction Cross-Section (D={D}m, L={pile_length_m:.1f}m)", fontsize=10.5, fontweight="bold")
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
                is_soft = any(k in new_soil.lower() for k in ("clay", "silt", "fill", "organic", "peat"))
                df.at[i, "Settling Layer?"] = is_soft
                df.at[i, "Max Consolidation Settlement ds_max (mm)"] = 12.0 if is_soft else 0.0
    return df


def build_downdrag_preset_df(preset_name, material_name):
    cols = (
        "Layer Thickness (m)",
        "Bottom Depth (m)",
        "Soil Type",
        "Settling Layer?",
        "Max Consolidation Settlement ds_max (mm)",
        "Initial Pressuremeter σ'h (kPa)",
        "Peak Friction δ_peak (°)",
        "Peak Disp w_peak (mm)",
        "Residual Friction δ_res (°)",
        "Residual Disp w_res (mm)",
    )
    if preset_name == "Soft Clay Over Hard Limestone Socket":
        strat = (
            (1.5, 1.5, "Fill", True, 18.0, 40.0),
            (2.5, 4.0, "Soft Clay", True, 32.0, 35.0),
            (3.0, 7.0, "Soft Clay", True, 28.0, 45.0),
            (3.0, 10.0, "Medium Clay", True, 18.0, 65.0),
            (2.0, 12.0, "Marl", False, 0.0, 130.0),
            (3.0, 15.0, "Hard Limestone / Dolomite", False, 0.0, 650.0),
        )
    else:
        strat = (
            (2.0, 2.0, "Fill", True, 20.0, 45.0),
            (3.0, 5.0, "Soft Clay", True, 35.0, 40.0),
            (3.0, 8.0, "Silt", True, 22.0, 60.0),
            (3.0, 11.0, "Dense Sand", False, 0.0, 150.0),
            (4.0, 15.0, "Dense Sand", False, 0.0, 210.0),
        )
    rows = []
    for th, zb, stype, is_s, ds_v, sig_h in strat:
        dp, wp, dr, wr = get_interface_params(material_name, stype)
        rows.append((th, zb, stype, is_s, ds_v, sig_h, dp, wp, dr, wr))
    return pd.DataFrame.from_records(rows, columns=cols)


if "pending_loaded_sidebar" in st.session_state:
    _loaded_sb = st.session_state.pop("pending_loaded_sidebar")
    for _k_sb, _v_sb in _loaded_sb.items():
        if _k_sb in ("nsf_pile_mat", "nsf_base_model"):
            st.session_state[_k_sb] = str(_v_sb)
        elif _k_sb == "nsf_E":
            st.session_state[_k_sb] = int(round(float(_v_sb)))
        else:
            st.session_state[_k_sb] = float(_v_sb)

st.sidebar.header("1. Pile Geometry & Service Load")
if "nsf_pile_mat" not in st.session_state:
    st.session_state["nsf_pile_mat"] = "Concrete"
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()), key="nsf_pile_mat")
default_E = MATERIAL_PROPS[pile_mat]["E"]
if "nsf_E" not in st.session_state:
    st.session_state["nsf_E"] = default_E
E = st.sidebar.number_input("Elastic Modulus E (kPa)", step=1000000, key="nsf_E")
if "nsf_D" not in st.session_state:
    st.session_state["nsf_D"] = 0.60
D = st.sidebar.number_input("Pile Diameter D (m)", min_value=0.2, max_value=3.0, step=0.05, key="nsf_D")
if "nsf_L" not in st.session_state:
    st.session_state["nsf_L"] = 15.0
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=2.0, max_value=100.0, step=0.5, key="nsf_L")
if "nsf_P0" not in st.session_state:
    st.session_state["nsf_P0"] = 1200.0
P0_service = st.sidebar.number_input("Structural Head Load P0 (kN):", min_value=0.0, max_value=50000.0, step=50.0, key="nsf_P0")

soil_preset = st.sidebar.selectbox(
    "Stratigraphy Preset",
    ("Soft Clay Over Hard Limestone Socket", "Soft Clay & Fill Over Dense Sand"),
)

st.sidebar.markdown("---")
st.sidebar.header("2. Toe / Rock Socket Bearing")
if "nsf_base_model" not in st.session_state:
    st.session_state["nsf_base_model"] = "Hyperbolic (Classic Load Test)"
base_model_type = st.sidebar.radio(
    "Toe Bearing Model:", ("Hyperbolic (Classic Load Test)", "Parabolic (B * sqrt(w))"), key="nsf_base_model"
)
if "nsf_q_ult" not in st.session_state:
    st.session_state["nsf_q_ult"] = 12000.0
if "nsf_k_init" not in st.session_state:
    st.session_state["nsf_k_init"] = 450000.0
if "nsf_B_parab" not in st.session_state:
    st.session_state["nsf_B_parab"] = 3500.0

q_ult_hyp = st.session_state["nsf_q_ult"]
k_init_hyp = st.session_state["nsf_k_init"]
B_parab = st.session_state["nsf_B_parab"]
if base_model_type == "Hyperbolic (Classic Load Test)":
    q_ult_hyp = st.sidebar.number_input("Ultimate Base Stress q_ult (kPa)", key="nsf_q_ult", step=500.0)
    k_init_hyp = st.sidebar.number_input("Initial Base Stiffness k_init (kPa/m)", key="nsf_k_init", step=20000.0)
else:
    B_parab = st.sidebar.number_input("Parabolic Base Factor B (kN/m^0.5)", key="nsf_B_parab", step=250.0)

if "nsf_layers_df" not in st.session_state:
    st.session_state["nsf_layers_df"] = build_downdrag_preset_df(soil_preset, pile_mat)

st.subheader("1. Soil Stratigraphy & Consolidation Settlement Table (Editable)")
render_shared_soil_toolbar("nsf_layers_df", pile_mat, project_prefix="nsf")
b_c1, b_c2, b_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with b_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["nsf_layers_df"].copy()
        last_r = cur_df.iloc[-1].to_dict() if len(cur_df) > 0 else {}
        last_r["Layer Thickness (m)"] = 1.0
        last_r["Bottom Depth (m)"] = round(float(last_r.get("Bottom Depth (m)", 0.0)) + 1.0, 3)
        st.session_state["nsf_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_r])], ignore_index=True)
        st.rerun()
with b_c2:
    if st.button("- Remove Last Layer", use_container_width=True) and len(st.session_state["nsf_layers_df"]) > 1:
        st.session_state["nsf_layers_df"] = st.session_state["nsf_layers_df"].iloc[:-1].reset_index(drop=True)
        st.rerun()
with b_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["nsf_layers_df"] = build_downdrag_preset_df(soil_preset, pile_mat)
        st.session_state["nsf_editor_ver"] = st.session_state.get("nsf_editor_ver", 0) + 1
        st.rerun()

ed_ver = st.session_state.get("nsf_editor_ver", 0)
table_height_px = max(220, int(36 * (len(st.session_state["nsf_layers_df"]) + 2)))
with st.form("nsf_soil_profile_form", clear_on_submit=False):
    edited_df = st.data_editor(
        st.session_state["nsf_layers_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        height=table_height_px,
        key=f"nsf_soil_editor_{ed_ver}",
        column_config={
            "Bottom Depth (m)": st.column_config.NumberColumn("Bottom Depth (m)", format="%.2f", disabled=True),
            "Soil Type": st.column_config.SelectboxColumn("Soil Type", options=list(SOIL_COLORS.keys()), required=True),
            "Settling Layer?": st.column_config.CheckboxColumn("Settling Layer?", default=True),
        },
    )
    apply_soil_btn = st.form_submit_button("Apply Soil Profile & Run Analysis", type="primary", use_container_width=True)

if apply_soil_btn and len(edited_df) > 0:
    st.session_state["nsf_layers_df"] = sync_depths_and_thickness(edited_df, st.session_state["nsf_layers_df"], pile_mat)
    st.rerun()

full_soil_df = st.session_state["nsf_layers_df"].copy().reset_index(drop=True)
layers_df = slice_layers_to_pile_length(full_soil_df, L_pile)

if "nsf_field_df" not in st.session_state:
    st.session_state["nsf_field_df"] = pd.DataFrame.from_records(
        ((25.0, 4.2), (50.0, 7.8), (75.0, 11.0), (100.0, 14.2)),
        columns=("Consolidation Degree U (%)", "Measured Pile Head Settlement w0 (mm)"),
    )

if work_mode == "Mode 1: Forward Prediction (Consolidation & Bearing Data)":
    field_nsf_df = pd.DataFrame(columns=("Consolidation Degree U (%)", "Measured Pile Head Settlement w0 (mm)"))
elif work_mode == "Mode 2: Field Downdrag & Settlement Comparison":
    st.markdown("### Field Settlement Monitoring Data (Verification Against Calculated Curve)")
    with st.form("nsf_mode2_field_form", clear_on_submit=False):
        edited_m2 = st.data_editor(st.session_state["nsf_field_df"], num_rows="dynamic", use_container_width=True, hide_index=True, key="nsf_field_m2")
        if st.form_submit_button("Apply & Save Field Measurements", type="primary"):
            st.session_state["nsf_field_df"] = edited_m2.copy().reset_index(drop=True)
            st.success("Field measurements saved!")
    field_nsf_df = st.session_state["nsf_field_df"].copy()
else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Consolidation & Drag Factor)")
    ba_c1, ba_c2 = st.columns(2)
    with ba_c1:
        D_test_ba = st.number_input("Test Pile Diameter D_test (m):", min_value=0.2, max_value=3.0, value=float(D), step=0.05)
    with ba_c2:
        L_test_ba = st.number_input("Test Pile Length L_test (m):", min_value=2.0, max_value=100.0, value=float(L_pile), step=0.5)

    st.session_state["nsf_field_df"] = st.data_editor(
        st.session_state["nsf_field_df"], num_rows="dynamic", use_container_width=True, hide_index=True, key="nsf_field_m3"
    )
    field_nsf_df = st.session_state["nsf_field_df"].copy()

    if st.button("Run Downdrag Back-Analysis Calibration", type="primary"):
        clean_ba = field_nsf_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Consolidation Degree U (%)"] > 0]
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, L_test_ba)
        if len(clean_ba) > 0 and len(test_layers_ba) > 0:
            with st.spinner("Calibrating site consolidation factor..."):
                u_meas = clean_ba["Consolidation Degree U (%)"].values.astype(float) / 100.0
                w_meas = clean_ba["Measured Pile Head Settlement w0 (mm)"].values.astype(float)

                def _score_nsf(lam_c):
                    df_try = test_layers_ba.copy()
                    df_try["Max Consolidation Settlement ds_max (mm)"] = test_layers_ba["Max Consolidation Settlement ds_max (mm)"] * lam_c
                    m_try = build_downdrag_mesh(df_try)
                    err_sq = 0.0
                    for uv, wv in zip(u_meas, w_meas):
                        r_t = solve_downdrag_equilibrium(m_try, E, D_test_ba, P0_service, float(uv), base_model_type, B_parab, q_ult_hyp, k_init_hyp)
                        err_sq += (float(r_t["w_pile"][0] * 1000.0) - wv) ** 2
                    return float(np.sqrt(err_sq / len(u_meas)))

                best_err = _score_nsf(1.0)
                best_lam = 1.0
                for lc in [0.5, 0.75, 1.0, 1.25, 1.6, 2.0, 2.5]:
                    ev = _score_nsf(float(lc))
                    if ev < best_err - 1e-4:
                        best_err, best_lam = ev, float(lc)
                for lc in np.linspace(max(0.3, best_lam - 0.15), min(3.0, best_lam + 0.15), 7):
                    ev = _score_nsf(float(lc))
                    if ev < best_err - 1e-4:
                        best_err, best_lam = ev, float(lc)

                cal_df = full_soil_df.copy()
                cal_df["Max Consolidation Settlement ds_max (mm)"] = (cal_df["Max Consolidation Settlement ds_max (mm)"] * best_lam).round(2)
                st.session_state["nsf_ba_result"] = {"lam": best_lam, "rmse": best_err, "cal_df": cal_df}

    if "nsf_ba_result" in st.session_state:
        ba_res = st.session_state["nsf_ba_result"]
        st.success(f"Back-Analysis Complete: Consolidation Factor λ_cons = {ba_res['lam']:.3f} | RMSE = {ba_res['rmse']:.2f} mm")
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        c_b1, c_b2 = st.columns(2)
        with c_b1:
            if st.button("Save & Apply Calibrated Consolidation Profile", type="primary", use_container_width=True):
                if "nsf_ba_backup" not in st.session_state:
                    st.session_state["nsf_ba_backup"] = st.session_state["nsf_layers_df"].copy()
                st.session_state["nsf_layers_df"] = ba_res["cal_df"].copy()
                st.session_state["nsf_editor_ver"] = st.session_state.get("nsf_editor_ver", 0) + 1
                st.rerun()
        with c_b2:
            if "nsf_ba_backup" in st.session_state:
                if st.button("Undo Calibration (Restore Original Profile)", use_container_width=True):
                    st.session_state["nsf_layers_df"] = st.session_state.pop("nsf_ba_backup").copy()
                    st.session_state["nsf_editor_ver"] = st.session_state.get("nsf_editor_ver", 0) + 1
                    st.rerun()

if len(layers_df) > 0:
    st.markdown("---")
    st.subheader("2. Consolidation Time Progression & Neutral Plane Evaluation")
    consol_pct = st.slider("Degree of Soil Consolidation U (% of Long-Term Settlement):", 0, 100, 100, 5)
    consol_prog = consol_pct / 100.0

    mesh_df = build_downdrag_mesh(layers_df)
    res_t0 = solve_downdrag_equilibrium(mesh_df, E, D, P0_service, 0.0, base_model_type, B_parab, q_ult_hyp, k_init_hyp)
    res_now = solve_downdrag_equilibrium(mesh_df, E, D, P0_service, consol_prog, base_model_type, B_parab, q_ult_hyp, k_init_hyp)

    depths = res_now["depths"]
    w_soil_n, w_pile_n, P_node = res_now["w_soil"], res_now["w_pile"], res_now["P_node"]
    t_mob_s, F_shaft_s, state_s = res_now["t_mob"], res_now["F_shaft"], res_now["state"]
    z_neutral, q_base = res_now["z_neutral"], res_now["q_base"]

    w0_soil_mm = float(w_soil_n[0] * 1000.0)
    w0_pile_mm = float(w_pile_n[0] * 1000.0)
    P_max_axial = float(np.max(P_node))
    Q_downdrag = max(P_max_axial - float(P0_service), 0.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Neutral Plane Depth z_n", f"{z_neutral:.2f} m", f"Pile Length L = {L_pile:.1f} m")
    m2.metric("Max Axial Force P_max", f"{P_max_axial:,.1f} kN", f"Downdrag +Q_dd = +{Q_downdrag:,.1f} kN")
    m3.metric("Pile Head Settlement w0", f"{w0_pile_mm:.2f} mm", f"At t=0: {res_t0['w_pile'][0]*1000.0:.2f} mm")
    m4.metric("Ground Surface Settlement", f"{w0_soil_mm:.1f} mm", f"Base Load: {P_node[-1]:,.0f} kN")

    c_vis, c_comb = st.columns([1.0, 1.45])
    with c_vis:
        fig_soil = plot_downdrag_cross_section(full_soil_df, L_pile, D, P_node, t_mob_s, state_s, depths, z_neutral, q_base)
        st.pyplot(fig_soil)

    with c_comb:
        fig_comb, ax_f = plt.subplots(figsize=(6.8, 5.4))
        for i in range(len(mesh_df)):
            ax_f.axhspan(depths[i], depths[i + 1], facecolor=SOIL_COLORS.get(str(mesh_df.at[i, "Soil Type"]).strip(), "#f2f4f4"), alpha=0.32)
        if 0.0 < z_neutral < depths[-1]:
            ax_f.axhline(z_neutral, color="#c0392b", linestyle="--", linewidth=1.8, label=f"Neutral Plane z_n = {z_neutral:.2f} m")
        l1 = ax_f.plot(res_t0["P_node"], depths, "--", color="#7f8c8d", linewidth=1.8, label="Axial Load P(z) at t=0 (No Drag)")
        l2 = ax_f.plot(P_node, depths, "s-", color="#c0392b", markersize=5.5, linewidth=2.4, label=f"Axial Load P(z) at U={consol_pct}% (Peak={P_max_axial:,.0f} kN)")
        ax_f.set_xlabel("Axial Compressive Load P(z) [kN]", color="#c0392b", fontweight="bold")
        ax_f.set_ylabel("Depth z [m]", fontweight="bold")
        ax_f.set_ylim(depths[-1], 0.0)
        ax_f.grid(True, linestyle="--", alpha=0.45)

        ax_d = ax_f.twiny()
        l3 = ax_d.plot(w_soil_n * 1000.0, depths, ":", color="#117864", linewidth=2.2, label="Free Soil Settlement w_soil(z) [mm]")
        l4 = ax_d.plot(w_pile_n * 1000.0, depths, "o-", color="#1f497d", markersize=5.0, linewidth=2.2, label="Pile Settlement w_pile(z) [mm]")
        ax_d.set_xlabel("Downward Settlement [mm]", color="#1f497d", fontweight="bold")
        all_lines = l1 + l2 + l3 + l4
        ax_f.legend(all_lines, [ln.get_label() for ln in all_lines], loc="lower right", fontsize=8.0, frameon=True)
        ax_f.set_title("Neutral Plane (w_pile = w_soil) & Downdrag Force Peak", fontweight="bold", pad=12)
        plt.tight_layout()
        st.pyplot(fig_comb)

    st.markdown("---")
    st.subheader("3. Time Progression (t=0 to End of Consolidation) & Excel Export")
    u_steps = np.linspace(0.0, 1.0, 11)
    prog_rows = []
    for u_v in u_steps:
        rt = solve_downdrag_equilibrium(mesh_df, E, D, P0_service, float(u_v), base_model_type, B_parab, q_ult_hyp, k_init_hyp)
        p_pk = float(np.max(rt["P_node"]))
        prog_rows.append({
            "Consolidation U (%)": int(round(u_v * 100)),
            "Neutral Plane z_n (m)": round(rt["z_neutral"], 2),
            "Downdrag Force Q_dd (kN)": round(max(p_pk - P0_service, 0.0), 1),
            "Max Axial Load P_max (kN)": round(p_pk, 1),
            "Pile Head Settlement w0 (mm)": round(float(rt["w_pile"][0] * 1000.0), 2),
            "Soil Surface Settlement (mm)": round(float(rt["w_soil"][0] * 1000.0), 1),
        })
    prog_df = pd.DataFrame(prog_rows)
    st.dataframe(prog_df, use_container_width=True, hide_index=True)

    xl_buf = io.BytesIO()
    with pd.ExcelWriter(xl_buf, engine="xlsxwriter") as writer:
        prog_df.to_excel(writer, sheet_name="Consolidation Progression", index=False)
        full_soil_df.to_excel(writer, sheet_name="Soil Stratigraphy", index=False)
    st.download_button(
        label="Download Negative Skin Friction Report (.xlsx)",
        data=xl_buf.getvalue(),
        file_name=f"Negative_Skin_Friction_D{D}_L{L_pile:.1f}m.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
