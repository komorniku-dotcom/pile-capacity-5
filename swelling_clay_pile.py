import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pile Geomechanical Model - Swelling Clay & Uplift", layout="wide")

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

st.title("Pile Geomechanical Model (Swelling Clays) - Lab Swell Curve, Wetting Front & Sleeve")
st.markdown("---")

SOIL_COLORS = {
    "Swelling Clay (High)": "#e6b0aa",
    "Swelling Clay (Medium)": "#f5cba7",
    "Swelling Marl": "#fcf3cf",
    "Non-Swelling Fill": "#d5d8dc",
    "Silt": "#d4efdf",
    "Dense Sand (Anchor)": "#f5b041",
    "Kurkar (Anchor)": "#d7bde2",
    "Rock (Anchor)": "#aeb6bf",
}


def calc_shear_stress(w, t_peak, t_res, w_p, w_r):
    """Signed interface shear stress (positive = upward pull on pile, negative = downward anchor resistance)."""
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
    """
    Computes mobilized free soil swell (dh_mob) and mobilized swelling lateral/uplift stress (sig_mob)
    as a function of moisture/time progression (0 to 1):
    Rises smoothly up to peak swelling stress and plateaus at maximum free swell height dh_max.
    """
    p = min(max(moisture_progress, 0.0), 1.0)
    if p <= 1e-6 or dh_max_m <= 0:
        return 0.0, 0.0
    # Hyperbolic / S-curve rise with moisture content over time reaching plateau at dh_max
    dh_mob = dh_max_m * (1.0 - np.exp(-4.5 * p)) / (1.0 - np.exp(-4.5))
    # Stress rises to peak around w_swell_peak_m and stabilizes
    ratio_w = dh_mob / max(w_swell_peak_m, 1e-5)
    if ratio_w <= 1.0:
        sig_mob = sig_swell_max * (2.0 * ratio_w - (ratio_w ** 2))
    else:
        sig_mob = sig_swell_max
    return float(dh_mob), float(sig_mob)


def build_swell_mesh(layers_df, z_wet, z_sleeve):
    """
    Splits soil layers at exact boundaries z_wet (wetting front) and z_sleeve (plastic isolation sleeve)
    so each segment has uniform wetting and sleeve conditions.
    """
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
            # Proportional max swell height for split sub-layer
            r_sub["Max Free Swell Δh_max (mm)"] = orig_dh_max * (sub_dz / orig_dz)
            rows.append(r_sub)

        z_prev = z_bot

    return pd.DataFrame(rows).reset_index(drop=True)


def solve_swelling_pile_equilibrium(
    mesh_df, E, D, gamma_pile, P0_service, z_wet, z_sleeve, moisture_progress
):
    """
    Solves full vertical force and displacement equilibrium of a pile in swelling clay:
    1. Free soil upward heave profile w_soil(z) is integrated from bottom up for wetted swelling layers (z <= z_wet).
    2. Above z_sleeve (z <= z_sleeve), plastic sleeve eliminates interface shear (tau = 0).
    3. Below z_sleeve, relative displacement dw_rel = w_soil(z) - w_pile(z) drives upward pull (where w_soil > w_pile)
       and downward anchor resistance (where w_pile > w_soil).
    4. Bisection finds head displacement w0 such that axial load at pile toe P(L) = 0 (pure uplift/anchor balance).
    """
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

    # Free-field soil upward heave at each node (integrated bottom-up; zero at base)
    w_soil_node = np.zeros(n_s + 1)
    for i in range(n_s - 1, -1, -1):
        w_soil_node[i] = w_soil_node[i + 1] + dh_seg_m[i]

    def integrate_from_head(w0_up_m):
        # Sign convention:
        # w_pile > 0 means upward heave displacement (m)
        # P_node > 0 means COMPRESSION (kN); P_node < 0 means TENSION (kN)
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

            # Estimate mid-segment pile displacement
            dw_el_est = (P_node[i] * dz) / (E * A)
            w_pile_bot_est = w_pile[i] + dw_el_est
            w_pile_mid = 0.5 * (w_pile[i] + w_pile_bot_est)
            w_soil_mid = 0.5 * (w_soil_node[i] + w_soil_node[i + 1])

            dw_rel = w_soil_mid - w_pile_mid  # >0: soil rises faster -> pulls pile UP (tension)

            if in_sleeve_seg[i]:
                tm, st_txt = 0.0, "Plastic Sleeve (τ=0)"
            else:
                tm, st_txt = calc_shear_stress(dw_rel, t_peak_seg[i], t_res_seg[i], w_p_seg[i], w_r_seg[i])
                if tm > 1e-6:
                    st_txt = f"Uplift Pull ({st_txt})"
                elif tm < -1e-6:
                    st_txt = f"Anchor Hold ({st_txt})"

            # Upward shear force from soil onto pile segment (kN)
            f_up = U * dz * tm
            # Equilibrium downwards: P_bot = P_top + dW - f_up
            # (If f_up > 0 upward pull, P becomes more tensile/negative going down)
            P_node[i + 1] = P_node[i] + dW - f_up

            P_avg = 0.5 * (P_node[i] + P_node[i + 1])
            # If P_avg < 0 (tension), pile stretches upwards so w_pile decreases going down
            dw_el = (P_avg * dz) / (E * A)
            dw_el_seg[i] = dw_el
            w_pile[i + 1] = w_pile[i] + dw_el

            t_mob[i] = tm
            F_shaft[i] = f_up
            st_seg[i] = st_txt

        return w_pile, P_node, t_mob, F_shaft, dW_seg, dw_el_seg, st_seg

    # Bisection for head upward displacement w0_up_m such that toe axial force P_node[-1] == 0
    # Note: higher w0_up_m -> smaller dw_rel -> less upward pull (or more downward anchor) -> higher P_node[-1]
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
