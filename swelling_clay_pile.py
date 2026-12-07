import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Pile Geomechanical Model - Swelling Clay & Uplift", layout="wide")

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
    <div class="sub-title">Pile Geomechanical Model — Swelling Clays, Wetting Front &amp; Plastic Sleeve</div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")
st.subheader("Select Analysis Workflow Mode")
work_mode = st.radio(
    "Workflow Mode:",
    (
        "Mode 1: Forward Prediction (Lab Swell & Wetting Front Data)",
        "Mode 2: Field Heave Monitoring Comparison & Verification",
        "Mode 3: Back-Analysis & Site Calibration (Test Pile -> Design Pile)",
    ),
    horizontal=True,
    label_visibility="collapsed",
)
st.markdown("---")

SOIL_COLORS = {
    "Swelling Clay (High)": "#e6b0aa",
    "Swelling Clay (Medium)": "#f5cba7",
    "Swelling Marl": "#fcf3cf",
    "Non-Swelling Fill": "#d5d8dc",
    "Silt": "#d4efdf",
    "Dense Sand (Anchor)": "#f5b041",
    "Kurkar (Anchor)": "#d7bde2",
    "Chalk (Anchor)": "#ebdef0",
    "Soft Limestone (Anchor)": "#d6eaf8",
    "Hard Limestone / Dolomite (Anchor)": "#aeb6bf",
    "Weathered Basalt (Anchor)": "#85929e",
}

def calc_shear_stress(w, t_peak, t_res, w_p, w_r):
    w_abs = abs(w)
    if w_abs <= 1e-9 or t_peak <= 0:
        return 0.0, "No Relative Disp"
    sign_w = 1.0 if w > 0 else -1.0
    if w_abs <= w_p:
        return sign_w * (t_peak / w_p) * w_abs, "Elastic"
    if w_abs <= w_r:
        slope = (t_peak - t_res) / max((w_r - w_p), 1e-6)
        return sign_w * (t_peak - slope * (w_abs - w_p)), "Softening"
    return sign_w * t_res, "Residual"


def calc_swell_development(moisture_progress, dh_max_m, sig_swell_max, w_swell_peak_m):
    p = min(max(moisture_progress, 0.0), 1.0)
    if p <= 1e-6 or dh_max_m <= 0:
        return 0.0, 0.0
    dh_mob = dh_max_m * (1.0 - np.exp(-4.5 * p)) / (1.0 - np.exp(-4.5))
    ratio_w = dh_mob / max(w_swell_peak_m, 1e-5)
    if ratio_w <= 1.0:
        sig_mob = sig_swell_max * (2.0 * ratio_w - (ratio_w ** 2))
    else:
        sig_mob = sig_swell_max
    return float(dh_mob), float(sig_mob)


def slice_layers_to_pile_length(raw_layers_df, L_pile):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        orig_dz = max(z_bot - z_prev, 0.01)
        orig_dh = float(row["Max Free Swell Δh_max (mm)"])
        if z_prev >= L_pile - 1e-6:
            break
        if z_bot > L_pile + 1e-6:
            new_dz = L_pile - z_prev
            row["Bottom Depth (m)"] = round(L_pile, 3)
            row["Layer Thickness (m)"] = round(new_dz, 3)
            row["Max Free Swell Δh_max (mm)"] = round(orig_dh * (new_dz / orig_dz), 3)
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
        ext_row["Max Free Swell Δh_max (mm)"] = round(float(ext_row["Max Free Swell Δh_max (mm)"]) * (add_dz / prev_dz), 3)
        rows.append(ext_row)

    return pd.DataFrame(rows).reset_index(drop=True)


def build_swell_mesh(layers_df, z_wet, z_sleeve):
    split_depths = set()
    if z_wet > 1e-4:
        split_depths.add(round(float(z_wet), 4))
    if z_sleeve > 1e-4:
        split_depths.add(round(float(z_sleeve), 4))

    rows = []
    z_prev = 0.0
    for i in range(len(layers_df)):
        z_bot = float(layers_df.at[i, "Bottom Depth (m)"])
        base_row = layers_df.iloc[i].to_dict()

        internal_cuts = sorted([d for d in split_depths if z_prev + 1e-4 < d < z_bot - 1e-4])
        pts = [z_prev] + internal_cuts + [z_bot]

        orig_dz = max(z_bot - z_prev, 0.01)
        orig_dh_max = float(base_row["Max Free Swell Δh_max (mm)"])

        for k in range(len(pts) - 1):
            sub_top, sub_bot = pts[k], pts[k + 1]
            sub_dz = sub_bot - sub_top
            r_sub = base_row.copy()
            r_sub["Bottom Depth (m)"] = round(sub_bot, 4)
            r_sub["Layer Thickness (m)"] = round(sub_dz, 4)
            r_sub["Max Free Swell Δh_max (mm)"] = orig_dh_max * (sub_dz / orig_dz)
            rows.append(r_sub)

        z_prev = z_bot

    return pd.DataFrame(rows).reset_index(drop=True)
def solve_swelling_pile_equilibrium(
    mesh_df, E, D, gamma_pile, P0_service, z_wet, z_sleeve, moisture_progress
):
    A = np.pi * (D ** 2) / 4.0
    U = np.pi * D
    n_s = len(mesh_df)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()

    dh_seg_m = np.zeros(n_s)
    sig_h_eff_seg = np.zeros(n_s)
    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    w_p_seg = np.zeros(n_s)
    w_r_seg = np.zeros(n_s)
    in_sleeve_seg = [False] * n_s
    is_wetted_seg = [False] * n_s

    for i in range(n_s):
        z_top, z_bot = depths[i], depths[i + 1]
        z_mid = 0.5 * (z_top + z_bot)
        in_sleeve = z_mid <= z_sleeve + 1e-5
        is_wetted = z_mid <= z_wet + 1e-5
        in_sleeve_seg[i] = in_sleeve
        is_wetted_seg[i] = is_wetted

        is_swell_layer = bool(mesh_df.at[i, "Swelling Layer?"])
        dh_max_m = float(mesh_df.at[i, "Max Free Swell Δh_max (mm)"]) / 1000.0
        sig_swell_max = float(mesh_df.at[i, "Max Swell Pressure σ_swell (kPa)"])
        w_swell_p_m = float(mesh_df.at[i, "Peak Swell Disp w_sw_peak (mm)"]) / 1000.0
        sig_h_init = float(mesh_df.at[i, "Initial Lateral Stress σ'h0 (kPa)"])

        if is_swell_layer and is_wetted and dh_max_m > 0:
            dh_mob, sig_sw_mob = calc_swell_development(moisture_progress, dh_max_m, sig_swell_max, w_swell_p_m)
            dh_seg_m[i] = dh_mob
            sig_h_eff_seg[i] = max(sig_h_init, sig_sw_mob)
        else:
            dh_seg_m[i] = 0.0
            sig_h_eff_seg[i] = sig_h_init

        d_peak = float(mesh_df.at[i, "Peak Friction δ_peak (°)"])
        d_res = float(mesh_df.at[i, "Residual Friction δ_res (°)"])
        w_p_seg[i] = float(mesh_df.at[i, "Peak Disp w_peak (mm)"]) / 1000.0
        w_r_seg[i] = float(mesh_df.at[i, "Residual Disp w_res (mm)"]) / 1000.0

        if in_sleeve:
            t_peak_seg[i] = 0.0
            t_res_seg[i] = 0.0
        else:
            t_peak_seg[i] = sig_h_eff_seg[i] * np.tan(np.radians(d_peak))
            t_res_seg[i] = sig_h_eff_seg[i] * np.tan(np.radians(d_res))

    w_soil_node = np.zeros(n_s + 1)
    for i in range(n_s - 1, -1, -1):
        w_soil_node[i] = w_soil_node[i + 1] + dh_seg_m[i]

    def integrate_from_head(w0_up_m):
        w_pile = np.zeros(n_s + 1)
        P_node = np.zeros(n_s + 1)
        t_mob = np.zeros(n_s)
        F_shaft = np.zeros(n_s)
        dW_seg = np.zeros(n_s)
        dw_el_seg = np.zeros(n_s)
        st_seg = [""] * n_s

        w_pile.put(0, w0_up_m)
        P_node.put(0, P0_service)

        for i in range(n_s):
            dz = max(depths[i + 1] - depths[i], 0.01)
            dW = gamma_pile * A * dz
            dW_seg[i] = dW

            dw_el_est = (P_node[i] * dz) / (E * A)
            w_pile_bot_est = w_pile[i] + dw_el_est
            w_pile_mid = 0.5 * (w_pile[i] + w_pile_bot_est)
            w_soil_mid = 0.5 * (w_soil_node[i] + w_soil_node[i + 1])

            dw_rel = w_soil_mid - w_pile_mid

            if in_sleeve_seg[i]:
                tm, st_txt = 0.0, "Plastic Sleeve (τ=0)"
            else:
                tm, st_txt = calc_shear_stress(dw_rel, t_peak_seg[i], t_res_seg[i], w_p_seg[i], w_r_seg[i])
                if tm > 1e-6:
                    st_txt = f"Uplift Pull ({st_txt})"
                elif tm < -1e-6:
                    st_txt = f"Anchor Hold ({st_txt})"

            f_up = U * dz * tm
            P_node[i + 1] = P_node[i] + dW - f_up

            P_avg = 0.5 * (P_node[i] + P_node[i + 1])
            dw_el = (P_avg * dz) / (E * A)
            dw_el_seg[i] = dw_el
            w_pile[i + 1] = w_pile[i] + dw_el

            t_mob[i] = tm
            F_shaft[i] = f_up
            st_seg[i] = st_txt

        return w_pile, P_node, t_mob, F_shaft, dW_seg, dw_el_seg, st_seg

    low_w0, high_w0 = -0.10, max(float(w_soil_node.item(0)) * 1.25, 0.15)
    for _ in range(70):
        mid_w0 = 0.5 * (low_w0 + high_w0)
        _, P_tmp, _, _, _, _, _ = integrate_from_head(mid_w0)
        if float(P_tmp.item(-1)) < 0.0:
            low_w0 = mid_w0
        else:
            high_w0 = mid_w0

    w0_eq = 0.5 * (low_w0 + high_w0)
    w_pile_node, P_node, t_mob_seg, F_shaft_seg, dW_seg, dw_el_seg, state_seg = integrate_from_head(w0_eq)

    return {
        "depths": depths,
        "w_soil": w_soil_node,
        "w_pile": w_pile_node,
        "P_node": P_node,
        "t_peak": t_peak_seg,
        "t_res": t_res_seg,
        "t_mob": t_mob_seg,
        "F_shaft": F_shaft_seg,
        "dW_seg": dW_seg,
        "dw_el": dw_el_seg,
        "state": state_seg,
        "in_sleeve": in_sleeve_seg,
        "is_wetted": is_wetted_seg,
    }
def plot_swelling_cross_section(
    full_soil_df, pile_length_m, D, z_wet, z_sleeve, P0_service, w0_up_mm, t_mob_seg, state_seg, mesh_depths, is_wetted_seg
):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], pile_length_m)
    fallback_colors = ("#e6b0aa", "#f5cba7", "#fcf3cf", "#f5b041", "#d7bde2", "#aeb6bf")

    for i in range(len(full_soil_df)):
        z_top, z_bot = soil_depths[i], soil_depths[i + 1]
        dz = z_bot - z_top
        s_type = str(full_soil_df.at[i, "Soil Type"]).strip()
        is_sw = bool(full_soil_df.at[i, "Swelling Layer?"])

        color = SOIL_COLORS.get(s_type, fallback_colors[i % len(fallback_colors)])
        for key, val in SOIL_COLORS.items():
            if key.lower() in s_type.lower():
                color = val
                break

        z_mid = 0.5 * (z_top + z_bot)
        wet_flag = z_mid <= z_wet + 1e-4
        alpha_val = 0.95 if (is_sw and wet_flag) else 0.65
        rect_soil = patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.0, alpha=alpha_val)
        ax.add_patch(rect_soil)

        if dz >= 0.4:
            wet_tag = "WET" if wet_flag else "DRY"
            sw_tag = f"Swelling ({wet_tag})" if is_sw else "Non-Swelling Anchor"
            ax.text(
                -2.85,
                z_mid,
                f"{s_type}\n[{sw_tag}]",
                va="center",
                ha="left",
                fontsize=7.8,
                fontweight="bold",
                color="#2c3e50",
                fontname="Times New Roman",
            )
            if z_top < pile_length_m - 1e-4:
                seg_idx = 0
                for k in range(len(mesh_depths) - 1):
                    if mesh_depths[k] <= z_mid <= mesh_depths[k + 1] + 1e-4:
                        seg_idx = k
                        break
                ax.text(
                    2.85,
                    z_mid,
                    f"τ = {t_mob_seg.item(seg_idx):+.1f} kPa\n[{state_seg[seg_idx]}]",
                    va="center",
                    ha="right",
                    fontsize=7.5,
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

    pile_w = 0.72
    rect_pile = patches.Rectangle((-pile_w / 2, 0.0), pile_w, pile_length_m, facecolor="#7f8c8d", edgecolor="#2c3e50", linewidth=1.5, zorder=5)
    ax.add_patch(rect_pile)

    if z_sleeve > 0:
        sleeve_h = min(z_sleeve, pile_length_m)
        rect_sl_l = patches.Rectangle((-pile_w / 2 - 0.08, 0.0), 0.08, sleeve_h, facecolor="#2980b9", edgecolor="#154360", linewidth=1.0, zorder=7)
        rect_sl_r = patches.Rectangle((pile_w / 2, 0.0), 0.08, sleeve_h, facecolor="#2980b9", edgecolor="#154360", linewidth=1.0, zorder=7)
        ax.add_patch(rect_sl_l)
        ax.add_patch(rect_sl_r)
        ax.text(
            0.0,
            0.5 * sleeve_h,
            f"Plastic Sleeve\n(0-{sleeve_h:.1f}m, τ=0)",
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="white",
            fontname="Times New Roman",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#1f618d", edgecolor="none", alpha=0.88),
            zorder=8,
        )

    if 0 < z_wet <= max_plot_depth:
        ax.axhline(z_wet, color="#117864", linestyle="--", linewidth=2.2, zorder=9)
        ax.text(
            -2.9,
            z_wet - max_plot_depth * 0.015,
            f"▼ Wetting Front z_wet = {z_wet:.1f} m",
            fontsize=8.2,
            fontweight="bold",
            color="#0e6251",
            fontname="Times New Roman",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#117864", alpha=0.9),
            zorder=10,
        )

    ax.annotate(
        f"P0 = {P0_service:,.0f} kN | Heave w0 = {w0_up_mm:+.2f} mm",
        xy=(0, 0.0),
        xytext=(0, -max_plot_depth * 0.13),
        ha="center",
        va="bottom",
        fontsize=9.0,
        fontweight="bold",
        color="#c0392b",
        fontname="Times New Roman",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.2, headwidth=7),
    )

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.12, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(f"Swelling Clay Pile Cross-Section (D={D}m, L={pile_length_m:.2f}m)", fontsize=10.2, fontweight="bold", fontname="Times New Roman")

    plt.tight_layout()
    return fig


def _map_swell_soil_to_lib(soil_label):
    s = str(soil_label).strip()
    if "Swelling Clay" in s:
        return "Clay"
    if "Swelling Marl" in s:
        return "Marl"
    if "Non-Swelling Fill" in s:
        return "Fill"
    if " (Anchor)" in s:
        return s.replace(" (Anchor)", "").strip()
    return s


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
                lib_key = _map_swell_soil_to_lib(new_soil)
                dp, wp, dr, wr = get_interface_params(pile_mat, lib_key)
                df.at[i, "Peak Friction δ_peak (°)"] = dp
                df.at[i, "Peak Disp w_peak (mm)"] = wp
                df.at[i, "Residual Friction δ_res (°)"] = dr
                df.at[i, "Residual Disp w_res (mm)"] = wr
                if "(Anchor)" in new_soil or "Non-Swelling" in new_soil or new_soil == "Silt":
                    df.at[i, "Swelling Layer?"] = False
                    df.at[i, "Max Free Swell Δh_max (mm)"] = 0.0
                    df.at[i, "Max Swell Pressure σ_swell (kPa)"] = 0.0
    return df



def build_swell_preset_df(preset_name, material_name):
    cols = (
        "Layer Thickness (m)",
        "Bottom Depth (m)",
        "Soil Type",
        "Swelling Layer?",
        "Max Free Swell Δh_max (mm)",
        "Max Swell Pressure σ_swell (kPa)",
        "Peak Swell Disp w_sw_peak (mm)",
        "Initial Lateral Stress σ'h0 (kPa)",
        "Peak Friction δ_peak (°)",
        "Peak Disp w_peak (mm)",
        "Residual Friction δ_res (°)",
        "Residual Disp w_res (mm)",
    )
    dp_c, wp_c, dr_c, wr_c = get_interface_params(material_name, "Clay")
    dp_m, wp_m, dr_m, wr_m = get_interface_params(material_name, "Marl")
    dp_s, wp_s, dr_s, wr_s = get_interface_params(material_name, "Dense Sand")

    if preset_name == "Swelling Clay Over Dense Sand Anchor":
        rows = (
            (1.0, 1.0, "Swelling Clay (High)", True, 18.0, 220.0, 6.0, 45.0, dp_c, wp_c, dr_c, wr_c),
            (1.0, 2.0, "Swelling Clay (High)", True, 15.0, 200.0, 5.5, 55.0, dp_c, wp_c, dr_c, wr_c),
            (1.0, 3.0, "Swelling Clay (Medium)", True, 11.0, 170.0, 5.0, 65.0, dp_c, wp_c, dr_c, wr_c),
            (1.0, 4.0, "Swelling Clay (Medium)", True, 8.0, 145.0, 4.5, 75.0, dp_c, wp_c, dr_c, wr_c),
            (1.0, 5.0, "Swelling Marl", True, 5.0, 120.0, 4.0, 85.0, dp_m, wp_m, dr_m, wr_m),
            (1.0, 6.0, "Swelling Marl", True, 3.0, 105.0, 3.5, 95.0, dp_m, wp_m, dr_m, wr_m),
            (1.0, 7.0, "Dense Sand (Anchor)", False, 0.0, 0.0, 1.0, 120.0, dp_s, wp_s, dr_s, wr_s),
            (1.0, 8.0, "Dense Sand (Anchor)", False, 0.0, 0.0, 1.0, 135.0, dp_s, wp_s, dr_s, wr_s),
            (1.0, 9.0, "Dense Sand (Anchor)", False, 0.0, 0.0, 1.0, 150.0, dp_s, wp_s, dr_s, wr_s),
            (1.0, 10.0, "Dense Sand (Anchor)", False, 0.0, 0.0, 1.0, 165.0, dp_s, wp_s, dr_s, wr_s),
        )
        return pd.DataFrame.from_records(rows, columns=cols)

    rows = tuple(
        (
            1.0,
            float(i + 1),
            "Swelling Clay (High)" if i < 5 else "Swelling Clay (Medium)",
            True,
            round(max(20.0 - i * 1.8, 2.0), 1),
            round(max(240.0 - i * 14.0, 90.0), 1),
            5.0,
            45.0 + i * 8.0,
            dp_c,
            wp_c,
            dr_c,
            wr_c,
        )
        for i in range(10)
    )
    return pd.DataFrame.from_records(rows, columns=cols)


st.sidebar.header("1. Pile Geometry & Material")
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()))
default_E = MATERIAL_PROPS[pile_mat]["E"]
default_gamma = MATERIAL_PROPS[pile_mat]["gamma"]
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)
gamma_pile = st.sidebar.number_input("Pile Unit Weight γ_pile (kN/m³)", min_value=0.0, max_value=100.0, value=float(default_gamma), step=0.5)
D = st.sidebar.number_input("Pile Diameter D (m)", min_value=0.2, max_value=3.0, value=0.6, step=0.05)
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=2.0, max_value=100.0, value=10.0, step=0.5)

st.sidebar.markdown("---")
st.sidebar.header("2. Plastic Isolation Sleeve & Service Load")
z_sleeve = st.sidebar.number_input(
    "Upper Plastic Sleeve Length z_sleeve (m, τ = 0):",
    min_value=0.0,
    max_value=float(L_pile),
    value=min(2.0, float(L_pile)),
    step=0.5,
)
P0_service = st.sidebar.number_input(
    "Sustained Service Compression Load at Head P0 (kN):",
    min_value=0.0,
    max_value=20000.0,
    value=150.0,
    step=25.0,
)

soil_preset = st.sidebar.selectbox(
    "Soil Profile Preset",
    ("Swelling Clay Over Dense Sand Anchor", "Full-Depth Swelling Clay Profile"),
)
st.sidebar.markdown("---")
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="sw_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Physics:</strong><br>
          &bull; <em>Wetted Active Zone (z &le; z<sub>wet</sub>):</em> Soil heave &Delta;h<sub>mob</sub> pulls pile upward (P(z) &lt; 0).<br>
          &bull; <em>Plastic Sleeve (z &le; z<sub>sleeve</sub>):</em> Eliminates interface shear (&tau; = 0).<br>
          &bull; <em>Anchorage Zone:</em> Dry/non-swelling layers resist uplift until P(L) = 0.<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Edit <em>Layer Thickness</em>; depths auto-update.<br>
          2. Set <em>&Delta;h<sub>max</sub></em> (mm) &amp; <em>&sigma;<sub>swell</sub></em> (kPa) for swelling strata.<br>
          3. Use <em>Mode 3</em> to calibrate &lambda;<sub>swell</sub> from field heave data.
        </div>
        """,
        unsafe_allow_html=True,
    )

preset_key = f"{pile_mat}_{soil_preset}"
if "sw_layers_df" not in st.session_state or st.session_state.get("sw_preset_key") != preset_key:
    st.session_state["sw_layers_df"] = build_swell_preset_df(soil_preset, pile_mat)
    st.session_state["sw_preset_key"] = preset_key

st.subheader("1. Lab Swelling Test & Layer Parameters Table (Editable)")
render_shared_soil_toolbar("sw_layers_df", pile_mat, is_swelling_model=True)
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["sw_layers_df"].copy()
        if len(cur_df) > 0:
            last_row = cur_df.iloc[-1].to_dict()
            last_row["Layer Thickness (m)"] = 1.0
            last_row["Bottom Depth (m)"] = round(float(last_row["Bottom Depth (m)"]) + 1.0, 3)
        else:
            dp_def, wp_def, dr_def, wr_def = get_interface_params(pile_mat, "Dense Sand")
            last_row = {
                "Layer Thickness (m)": 1.0,
                "Bottom Depth (m)": 1.0,
                "Soil Type": "Dense Sand (Anchor)",
                "Swelling Layer?": False,
                "Max Free Swell Δh_max (mm)": 0.0,
                "Max Swell Pressure σ_swell (kPa)": 0.0,
                "Peak Swell Disp w_sw_peak (mm)": 1.0,
                "Initial Lateral Stress σ'h0 (kPa)": 120.0,
                "Peak Friction δ_peak (°)": dp_def,
                "Peak Disp w_peak (mm)": wp_def,
                "Residual Friction δ_res (°)": dr_def,
                "Residual Disp w_res (mm)": wr_def,
            }

        st.session_state["sw_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["sw_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["sw_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["sw_layers_df"] = build_swell_preset_df(soil_preset, pile_mat)
        st.rerun()

st.caption(f"Operator-set Pile Length L = {L_pile:.2f} m. Edit Layer Thickness (m) to update Bottom Depth (m) automatically.")

edited_df = st.data_editor(
    st.session_state["sw_layers_df"],
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="sw_soil_editor",
    column_config={
        "Layer Thickness (m)": st.column_config.NumberColumn("Layer Thickness (m)", min_value=0.1, max_value=50.0, step=0.1, format="%.2f", required=True),
        "Bottom Depth (m)": st.column_config.NumberColumn("Bottom Depth (m)", format="%.2f", disabled=True),
        "Soil Type": st.column_config.SelectboxColumn("Soil Type", options=list(SOIL_COLORS.keys()), required=True),
        "Swelling Layer?": st.column_config.CheckboxColumn("Swelling Layer?", default=True),
    },
)

if len(edited_df) > 0:
    cleaned_edit = edited_df.copy()
    cleaned_edit["Layer Thickness (m)"] = pd.to_numeric(cleaned_edit["Layer Thickness (m)"], errors="coerce").fillna(1.0)
    cleaned_edit["Soil Type"] = cleaned_edit["Soil Type"].fillna("Swelling Clay (High)")
    cleaned_edit["Swelling Layer?"] = cleaned_edit["Swelling Layer?"].fillna(True).astype(bool)
    cleaned_edit["Max Free Swell Δh_max (mm)"] = pd.to_numeric(cleaned_edit["Max Free Swell Δh_max (mm)"], errors="coerce").fillna(0.0)
    cleaned_edit["Max Swell Pressure σ_swell (kPa)"] = pd.to_numeric(cleaned_edit["Max Swell Pressure σ_swell (kPa)"], errors="coerce").fillna(0.0)
    cleaned_edit["Peak Swell Disp w_sw_peak (mm)"] = pd.to_numeric(cleaned_edit["Peak Swell Disp w_sw_peak (mm)"], errors="coerce").fillna(3.0)
    cleaned_edit["Initial Lateral Stress σ'h0 (kPa)"] = pd.to_numeric(cleaned_edit["Initial Lateral Stress σ'h0 (kPa)"], errors="coerce").fillna(80.0)
    cleaned_edit["Peak Friction δ_peak (°)"] = pd.to_numeric(cleaned_edit["Peak Friction δ_peak (°)"], errors="coerce").fillna(25.0)
    cleaned_edit["Peak Disp w_peak (mm)"] = pd.to_numeric(cleaned_edit["Peak Disp w_peak (mm)"], errors="coerce").fillna(3.0)
    cleaned_edit["Residual Friction δ_res (°)"] = pd.to_numeric(cleaned_edit["Residual Friction δ_res (°)"], errors="coerce").fillna(18.0)
    cleaned_edit["Residual Disp w_res (mm)"] = pd.to_numeric(cleaned_edit["Residual Disp w_res (mm)"], errors="coerce").fillna(9.0)
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["sw_layers_df"], pile_mat)
    if not synced_df.equals(st.session_state["sw_layers_df"]):
        st.session_state["sw_layers_df"] = synced_df
        st.rerun()

full_soil_df = st.session_state["sw_layers_df"].copy().reset_index(drop=True)
layers_df = slice_layers_to_pile_length(full_soil_df, L_pile)
if "sw_field_df" not in st.session_state:
    st.session_state["sw_field_df"] = pd.DataFrame.from_records(
        ((1.0, 2.5), (2.0, 6.0), (3.0, 10.5), (4.5, 16.0), (6.0, 20.5)),
        columns=("Measured Wetting Depth z_wet (m)", "Measured Pile Head Heave w0 (mm)"),
    )

if work_mode == "Mode 1: Forward Prediction (Lab Swell & Wetting Front Data)":
    field_heave_df = pd.DataFrame(columns=("Measured Wetting Depth z_wet (m)", "Measured Pile Head Heave w0 (mm)"))

elif work_mode == "Mode 2: Field Heave Monitoring Comparison & Verification":
    st.markdown("### Field Heave Monitoring Data (Verification Against Calculated Curve)")
    st.caption("Enter measured wetting front depths and pile head heave values below to compare on the 10-stage chart.")
    st.session_state["sw_field_df"] = st.data_editor(
        st.session_state["sw_field_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="sw_field_editor_mode2",
    )
    field_heave_df = st.session_state["sw_field_df"].copy()

else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Pile Geometry)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear parameters, "
        "and test pile geometry (D_test, L_test, z_sleeve_test), this module calibrates the site swell factor (λ_swell) "
        "against field heave measurements, then applies the calibrated profile to your new design pile."
    )
    ba_c1, ba_c2, ba_c3, ba_c4 = st.columns(4)
    with ba_c1:
        D_test_ba = st.number_input("Test Pile Diameter D_test (m):", min_value=0.2, max_value=3.0, value=float(D), step=0.05)
    with ba_c2:
        L_test_ba = st.number_input("Test Pile Length L_test (m):", min_value=2.0, max_value=100.0, value=float(L_pile), step=0.5)
    with ba_c3:
        z_sl_test_ba = st.number_input("Test Sleeve Length z_sleeve (m):", min_value=0.0, max_value=float(L_test_ba), value=min(float(z_sleeve), float(L_test_ba)), step=0.5)
    with ba_c4:
        moist_test_ba = st.number_input("Test Saturation (%):", min_value=10, max_value=100, value=80, step=5)

    st.session_state["sw_field_df"] = st.data_editor(
        st.session_state["sw_field_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="sw_field_editor_mode3",
    )
    field_heave_df = st.session_state["sw_field_df"].copy()

    if st.button("Run Swelling Pile Back-Analysis Calibration", type="primary"):
        clean_ba = field_heave_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Wetting Depth z_wet (m)"] > 0]
        test_layers_ba = slice_layers_to_pile_length(full_soil_df, L_test_ba)

        if len(clean_ba) == 0 or len(test_layers_ba) == 0:
            st.warning("Please enter at least one positive field wetting-heave measurement.")
        else:
            zw_meas = clean_ba["Measured Wetting Depth z_wet (m)"].values.astype(float)
            w0_meas = clean_ba["Measured Pile Head Heave w0 (mm)"].values.astype(float)

            def _score_lam_sw(l_sw):
                df_try = test_layers_ba.copy()
                df_try["Max Free Swell Δh_max (mm)"] = test_layers_ba["Max Free Swell Δh_max (mm)"] * l_sw
                df_try["Max Swell Pressure σ_swell (kPa)"] = test_layers_ba["Max Swell Pressure σ_swell (kPa)"] * l_sw
                err_sq = 0.0
                for zw_v, w0_v in zip(zw_meas, w0_meas):
                    m_try = build_swell_mesh(df_try, float(zw_v), z_sl_test_ba)
                    r_try = solve_swelling_pile_equilibrium(
                        m_try, E, D_test_ba, gamma_pile, P0_service, float(zw_v), z_sl_test_ba, moist_test_ba / 100.0
                    )
                    w0_pred = float(r_try["w_pile"].item(0) * 1000.0)
                    err_sq += (w0_pred - w0_v) ** 2
                return float(np.sqrt(err_sq / len(zw_meas)))

            best_lam_sw = 1.0
            best_err = 1e18
            for l_cand in np.linspace(0.4, 2.0, 17):
                e_val = _score_lam_sw(float(l_cand))
                if e_val < best_err:
                    best_err = e_val
                    best_lam_sw = float(l_cand)
            for l_cand in np.linspace(max(0.3, best_lam_sw - 0.1), min(2.5, best_lam_sw + 0.1), 17):
                e_val = _score_lam_sw(float(l_cand))
                if e_val < best_err:
                    best_err = e_val
                    best_lam_sw = float(l_cand)

            cal_full_df = full_soil_df.copy()
            cal_full_df["Max Free Swell Δh_max (mm)"] = (cal_full_df["Max Free Swell Δh_max (mm)"] * best_lam_sw).round(2)
            cal_full_df["Max Swell Pressure σ_swell (kPa)"] = (cal_full_df["Max Swell Pressure σ_swell (kPa)"] * best_lam_sw).round(1)

            st.session_state["sw_ba_result"] = {
                "lam_sw": best_lam_sw,
                "rmse": best_err,
                "cal_df": cal_full_df,
                "D_test": D_test_ba,
                "L_test": L_test_ba,
            }

    if "sw_ba_result" in st.session_state:
        ba_res = st.session_state["sw_ba_result"]
        st.success(
            f"Back-Analysis Complete (Test Pile D={ba_res['D_test']}m, L={ba_res['L_test']}m) | "
            f"Calibrated Site Swell Factor λ_swell = {ba_res['lam_sw']:.3f} | "
            f"Fit RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        if st.button("Save & Apply Calibrated Swelling Profile to Active Design Table"):
            st.session_state["sw_layers_df"] = ba_res["cal_df"].copy()
            st.rerun()

if len(layers_df) > 0:
    st.markdown("---")
    st.subheader("2. Top-Down Wetting Front & Moisture/Time Progression")

    c_sl1, c_sl2 = st.columns(2)
    with c_sl1:
        z_wet = st.slider(
            "Top-Down Wetting Front Depth z_wet (m):",
            min_value=0.0,
            max_value=float(L_pile),
            value=round(float(L_pile) * 0.5, 2),
            step=0.25,
        )
    with c_sl2:
        moisture_pct = st.slider(
            "Moisture / Time Swell Development (% of Full Saturation):",
            min_value=0,
            max_value=100,
            value=80,
            step=5,
        )
    moisture_progress = moisture_pct / 100.0

    mesh_df = build_swell_mesh(layers_df, z_wet, z_sleeve)
    eq_res = solve_swelling_pile_equilibrium(
        mesh_df, E, D, gamma_pile, P0_service, z_wet, z_sleeve, moisture_progress
    )

    depths = eq_res["depths"]
    w_soil_node = eq_res["w_soil"]
    w_pile_node = eq_res["w_pile"]
    P_node = eq_res["P_node"]
    t_mob_seg = eq_res["t_mob"]
    F_shaft_seg = eq_res["F_shaft"]
    dW_seg = eq_res["dW_seg"]
    state_seg = eq_res["state"]
    in_sleeve_seg = eq_res["in_sleeve"]
    is_wetted_seg = eq_res["is_wetted"]

    w0_soil_mm = float(w_soil_node.item(0) * 1000.0)
    w0_pile_mm = float(w_pile_node.item(0) * 1000.0)
    max_tension_kN = abs(min(float(np.min(P_node)), 0.0))
    total_uplift_pull = float(np.sum(np.maximum(F_shaft_seg, 0.0)))
    total_anchor_hold = abs(float(np.sum(np.minimum(F_shaft_seg, 0.0))))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Pile Head Heave w0_pile", f"{w0_pile_mm:+.2f} mm", f"Free Soil Heave: {w0_soil_mm:.1f} mm")
    m2.metric("Max Induced Tension T_max", f"{max_tension_kN:,.1f} kN", f"Service P0: {P0_service:,.0f} kN")
    m3.metric("Total Swelling Uplift Pull", f"{total_uplift_pull:,.1f} kN", f"Wetting Front: {z_wet:.1f} m")
    m4.metric("Total Anchor Resistance", f"{total_anchor_hold:,.1f} kN", f"Pile Weight: {np.sum(dW_seg):,.1f} kN")

    c_vis, c_lab = st.columns([1.0, 1.45])
    with c_vis:
        fig_soil = plot_swelling_cross_section(
            full_soil_df, L_pile, D, z_wet, z_sleeve, P0_service, w0_pile_mm, t_mob_seg, state_seg, depths, is_wetted_seg
        )
        st.pyplot(fig_soil)

    with c_lab:
        fig_lab, ax_lab = plt.subplots(figsize=(6.8, 5.2))
        prog_grid = np.linspace(0.0, 1.0, 100)
        cmap_sw = plt.get_cmap("tab10")
        plotted_any = False

        for i in range(len(layers_df)):
            if bool(layers_df.at[i, "Swelling Layer?"]):
                dh_m = float(layers_df.at[i, "Max Free Swell Δh_max (mm)"]) / 1000.0
                sig_m = float(layers_df.at[i, "Max Swell Pressure σ_swell (kPa)"])
                wsp_m = float(layers_df.at[i, "Peak Swell Disp w_sw_peak (mm)"]) / 1000.0
                if dh_m > 0 and sig_m > 0:
                    plotted_any = True
                    dh_vals, sig_vals = [], []
                    for pr in prog_grid:
                        d_v, s_v = calc_swell_development(pr, dh_m, sig_m, wsp_m)
                        dh_vals.append(d_v * 1000.0)
                        sig_vals.append(s_v)
                    col_l = cmap_sw(i % 10)
                    z_b_orig = float(layers_df.at[i, "Bottom Depth (m)"])
                    z_t_orig = 0.0 if i == 0 else float(layers_df.at[i - 1, "Bottom Depth (m)"])
                    ax_lab.plot(
                        dh_vals,
                        sig_vals,
                        color=col_l,
                        linewidth=2.0,
                        label=f"L{i+1}: {layers_df.at[i, 'Soil Type']} ({z_t_orig:.1f}-{z_b_orig:.1f}m)",
                    )
                    d_cur, s_cur = calc_swell_development(moisture_progress, dh_m, sig_m, wsp_m)
                    ax_lab.scatter([d_cur * 1000.0], [s_cur], color="red", edgecolor="black", s=55, zorder=6)

        if not plotted_any:
            ax_lab.text(0.5, 0.5, "No Active Swelling Layers Selected", ha="center", va="center", transform=ax_lab.transAxes, fontname="Times New Roman")

        ax_lab.scatter([], [], color="red", edgecolor="black", s=55, label=f"Current Moisture Stage ({moisture_pct}%)")
        ax_lab.set_xlabel("Mobilized Layer Swell Heave Δh (mm)", fontname="Times New Roman", fontweight="bold")
        ax_lab.set_ylabel("Mobilized Swelling Stress σ_swell (kPa)", fontname="Times New Roman", fontweight="bold")
        ax_lab.set_title("Lab Swelling Curve: Swell Stress vs. Layer Heave (Moisture/Time)", fontname="Times New Roman", fontweight="bold")
        ax_lab.grid(True, linestyle="--", alpha=0.5)
        ax_lab.legend(fontsize=7.8, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig_lab)

    st.markdown("---")
    st.subheader("2B. 10-Stage Progressive Top-Down Wetting Simulation")
    run_wet_sim = st.button("Run 10-Stage Top-Down Wetting Progression (0 to L)", type="primary")
    fig_wet10_for_excel = None

    if run_wet_sim or "sim_sw10_df" in st.session_state or work_mode != "Mode 1: Forward Prediction (Lab Swell & Wetting Front Data)":
        wet_depths = np.linspace(0.0, float(L_pile), 11)
        sim_rows = []
        for idx_w, zw_val in enumerate(wet_depths):
            m_tmp = build_swell_mesh(layers_df, zw_val, z_sleeve)
            r_tmp = solve_swelling_pile_equilibrium(
                m_tmp, E, D, gamma_pile, P0_service, zw_val, z_sleeve, moisture_progress
            )
            w0_s_v = float(r_tmp["w_soil"].item(0) * 1000.0)
            w0_p_v = float(r_tmp["w_pile"].item(0) * 1000.0)
            t_max_v = abs(min(float(np.min(r_tmp["P_node"])), 0.0))
            f_up_v = float(np.sum(np.maximum(r_tmp["F_shaft"], 0.0)))
            f_dn_v = abs(float(np.sum(np.minimum(r_tmp["F_shaft"], 0.0))))
            sim_rows.append({
                "Stage": idx_w,
                "Wetting Depth z_wet (m)": round(float(zw_val), 2),
                "Free Soil Heave (mm)": round(w0_s_v, 2),
                "Pile Head Heave w0 (mm)": round(w0_p_v, 2),
                "Max Tension T_max (kN)": round(t_max_v, 1),
                "Uplift Pull Force (kN)": round(f_up_v, 1),
                "Anchor Hold Force (kN)": round(f_dn_v, 1),
            })

        st.session_state["sim_sw10_df"] = pd.DataFrame(sim_rows)
        sim_sw10_df = st.session_state["sim_sw10_df"]
        st.dataframe(sim_sw10_df, use_container_width=True, hide_index=True)

        fig_w10, ax_w10 = plt.subplots(figsize=(10.5, 5.2))
        l_w1 = ax_w10.plot(
            sim_sw10_df["Wetting Depth z_wet (m)"],
            sim_sw10_df["Pile Head Heave w0 (mm)"],
            "o-",
            color="#1f497d",
            linewidth=2.4,
            markersize=7,
            label="Pile Head Heave w0 (mm)",
        )
        clean_fh = field_heave_df.dropna().copy()
        clean_fh = field_heave_df.dropna().copy()
        if work_mode != "Mode 1: Forward Prediction (Lab Swell & Wetting Front Data)" and len(clean_fh) > 0:

            zw_f = clean_fh["Measured Wetting Depth z_wet (m)"].values.astype(float)
            w0_f = clean_fh["Measured Pile Head Heave w0 (mm)"].values.astype(float)
            l_wf = ax_w10.plot(
                zw_f,
                w0_f,
                "D",
                color="#27ae60",
                markersize=8,
                markeredgecolor="black",
                label="Measured Field Heave w0 (mm)",
            )
            l_w1 = l_w1 + l_wf
            w0_interp = np.interp(zw_f, sim_sw10_df["Wetting Depth z_wet (m)"].values, sim_sw10_df["Pile Head Heave w0 (mm)"].values)
            rmse_f = float(np.sqrt(np.mean((w0_interp - w0_f) ** 2)))
            st.info(f"Field Heave Verification Fit RMSE = {rmse_f:.2f} mm across {len(clean_fh)} field points.")

        ax_w10_t = ax_w10.twinx()
        l_w2 = ax_w10_t.plot(
            sim_sw10_df["Wetting Depth z_wet (m)"],
            sim_sw10_df["Max Tension T_max (kN)"],
            "s--",
            color="#c0392b",
            linewidth=2.4,
            markersize=7,
            label="Max Induced Tension T_max (kN)",
        )
        ax_w10.set_xlabel("Top-Down Wetting Depth z_wet (m)", fontname="Times New Roman", fontweight="bold", fontsize=11)
        ax_w10.set_ylabel("Pile Head Heave w0 (mm)", color="#1f497d", fontname="Times New Roman", fontweight="bold", fontsize=11)
        ax_w10_t.set_ylabel("Max Induced Tension T_max (kN)", color="#c0392b", fontname="Times New Roman", fontweight="bold", fontsize=11)
        ax_w10.set_title("Pile Heave & Max Induced Tension vs. Top-Down Wetting Depth", fontname="Times New Roman", fontweight="bold", fontsize=12)
        ax_w10.grid(True, linestyle="--", alpha=0.5)
        lines_w = l_w1 + l_w2
        ax_w10.legend(lines_w, [l.get_label() for l in lines_w], loc="upper left", fontsize=9.5, frameon=True)
        plt.tight_layout()
        st.pyplot(fig_w10)
        fig_wet10_for_excel = fig_w10
    st.subheader("3. Combined Depth Profile: Axial Force P(z) & Soil vs. Pile Heave")
    fig_comb, ax_force = plt.subplots(figsize=(10.5, 5.2))

    for i in range(len(mesh_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(mesh_df.at[i, "Soil Type"]).strip()
        bg_col = SOIL_COLORS.get(s_type, "#f2f4f4")
        ax_force.axhspan(z_top, z_bot, facecolor=bg_col, alpha=0.35)
        if z_bot - z_top >= 0.4:
            ax_force.text(
                min(float(np.min(P_node)) * 0.9, -10.0) if np.min(P_node) < -15 else 5.0,
                0.5 * (z_top + z_bot),
                f"{s_type} (τ={t_mob_seg.item(i):+.1f} kPa)",
                va="center",
                ha="left",
                fontsize=8.0,
                color="#2c3e50",
                alpha=0.85,
                fontname="Times New Roman",
            )

    ax_force.axvline(0.0, color="black", linestyle=":", linewidth=1.0)
    if 0 < z_wet < depths[-1]:
        ax_force.axhline(z_wet, color="#117864", linestyle="--", linewidth=1.5, label=f"Wetting Front z_wet={z_wet:.1f}m")
    if 0 < z_sleeve < depths[-1]:
        ax_force.axhline(z_sleeve, color="#2980b9", linestyle="-.", linewidth=1.5, label=f"Plastic Sleeve End z_sleeve={z_sleeve:.1f}m")

    ax_force.plot(
        P_node,
        depths,
        marker="^",
        markersize=7,
        linewidth=2.6,
        color="#c0392b",
        label="Axial Force P(z) [kN] (+Comp / -Tension)",
    )
    ax_force.set_xlabel("Axial Force P(z) [kN] (Negative = Uplift Tension)", color="#c0392b", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_force.tick_params(axis="x", labelcolor="#c0392b")
    ax_force.set_ylabel("Depth z [m]", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_force.set_ylim(depths[-1], 0.0)
    ax_force.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_force.twiny()
    ax_disp.plot(
        w_soil_node * 1000.0,
        depths,
        "--",
        linewidth=2.0,
        color="#117864",
        label="Free Soil Heave w_soil(z) [mm]",
    )
    ax_disp.plot(
        w_pile_node * 1000.0,
        depths,
        "o-",
        markersize=6,
        linewidth=2.4,
        color="#1f497d",
        label="Pile Upward Displacement w_pile(z) [mm]",
    )
    ax_disp.set_xlabel("Upward Heave Displacement [mm]", color="#1f497d", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")

    ax_force.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax_disp.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
    ax_force.set_title(
        f"Swelling Clay Interaction: Axial Force & Soil-Pile Heave (w0_pile = {w0_pile_mm:+.2f} mm | T_max = {max_tension_kN:,.1f} kN)",
        fontsize=10.8,
        fontweight="bold",
        fontname="Times New Roman",
        pad=14,
    )
    plt.tight_layout()
    st.pyplot(fig_comb)

    st.markdown("---")
    st.subheader("4. Export Full Swelling Clay Pile Report to Excel (Print-Ready)")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        workbook = writer.book

        summary_rows = (
            ("Analysis Mode", "Pile in Swelling Clay (Top-Down Wetting & Sleeve)"),
            ("Pile Material", pile_mat),
            ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
            ("Pile Diameter D (m)", f"{D:.3f}"),
            ("Operator-Set Pile Length L (m)", f"{L_pile:.2f}"),
            ("Upper Plastic Sleeve z_sleeve (m)", f"{z_sleeve:.2f}"),
            ("Sustained Head Load P0 (kN)", f"{P0_service:,.1f}"),
            ("Wetting Front Depth z_wet (m)", f"{z_wet:.2f}"),
            ("Moisture / Time Development (%)", f"{moisture_pct}%"),
            ("Free Soil Surface Heave (mm)", f"{w0_soil_mm:.2f}"),
            ("Pile Head Heave w0_pile (mm)", f"{w0_pile_mm:+.2f}"),
            ("Max Induced Tension T_max (kN)", f"{max_tension_kN:,.1f}"),
            ("Total Uplift Pull Force (kN)", f"{total_uplift_pull:,.1f}"),
            ("Total Anchor Hold Force (kN)", f"{total_anchor_hold:,.1f}"),
                        (
                "Back-Analysis Site Calibration",
                f"λ_swell = {st.session_state['sw_ba_result']['lam_sw']:.3f} (RMSE = {st.session_state['sw_ba_result']['rmse']:.2f} mm)"
                if "sw_ba_result" in st.session_state
                else "Not Applied (Initial Lab Swell Data)",
            ),
        )
        summary_df = pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value"))
        summary_df.to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

        export_seg_df = pd.DataFrame({
            "Segment": range(1, len(mesh_df) + 1),
            "Soil Type": mesh_df["Soil Type"],
            "Depth (m)": [f"{depths[i]:.2f} - {depths[i+1]:.2f}" for i in range(len(mesh_df))],
            "Wetted?": ["Yes" if w else "No" for w in is_wetted_seg],
            "In Sleeve?": ["Yes" if s else "No" for s in in_sleeve_seg],
            "Soil Heave Top (mm)": w_soil_node[:-1] * 1000.0,
            "Pile Heave Top (mm)": w_pile_node[:-1] * 1000.0,
            "Mobilized Shear (kPa)": t_mob_seg,
            "Shaft Force (kN)": F_shaft_seg,
            "Axial Force Top (kN)": P_node[:-1],
            "State": state_seg,
        })
        export_seg_df.to_excel(writer, sheet_name="Summary & Results", startrow=19, index=False)

        ws_res = writer.sheets["Summary & Results"]
        prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
        title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

        ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_res.write(1, 0, "Pile in Swelling Clay Geomechanical Report", title_fmt)
        ws_res.set_column("A:B", 34)
        ws_res.set_column("C:K", 16)
        ws_res.set_landscape()
        ws_res.fit_to_pages(1, 0)

        full_soil_df.to_excel(writer, sheet_name="Lab Swell & Soil Input", startrow=2, index=False)
        ws_in = writer.sheets["Lab Swell & Soil Input"]
        ws_in.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_in.write(1, 0, "Laboratory Swell Curves & Soil Input Parameters", title_fmt)
        ws_in.set_column("A:L", 20)

        if "sim_sw10_df" in st.session_state:
            st.session_state["sim_sw10_df"].to_excel(writer, sheet_name="10-Stage Wetting Sim", startrow=2, index=False)
            ws_sim = writer.sheets["10-Stage Wetting Sim"]
            ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_sim.write(1, 0, "10-Stage Top-Down Wetting Progression Results", title_fmt)
            ws_sim.set_column("A:G", 22)

        ws_charts = workbook.add_worksheet("Engineering Charts")
        ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_charts.write(1, 0, "Swelling Clay Pile Graphical Output (Spaced Layout)", title_fmt)
        ws_charts.set_landscape()
        ws_charts.fit_to_pages(1, 4)

        chart_list = [
            (fig_soil, "A4", 0.62),
            (fig_lab, "J4", 0.62),
            (fig_comb, "A30", 0.62),
        ]
        if fig_wet10_for_excel is not None:
            chart_list.append((fig_wet10_for_excel, "A56", 0.62))

        for idx_c, (fig_obj, cell_pos, scale_val) in enumerate(chart_list):
            img_buf = io.BytesIO()
            fig_obj.savefig(img_buf, format="png", dpi=180, bbox_inches="tight")
            img_buf.seek(0)
            ws_charts.insert_image(
                cell_pos,
                f"chart_sw_{idx_c}.png",
                {
                    "image_data": img_buf,
                    "x_scale": scale_val,
                    "y_scale": scale_val,
                },
            )

    st.download_button(
        label="Download Full Swelling Clay Pile Excel Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"Swelling_Clay_Pile_D{D}_L{L_pile:.1f}m_zwet{z_wet}m.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
