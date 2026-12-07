import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar

st.set_page_config(page_title="Pile Geomechanical Model - Mid-Depth Plug", layout="wide")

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
    <div class="sub-title">Pile Geomechanical Model — Hollow Pile with Mid-Depth Plug &amp; Clay Intrusion</div>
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


def get_mid_plug_geometry(D_out, t_wall, D_open_plug):
    D_in_shaft = max(D_out - 2.0 * t_wall, 0.0)
    D_open_eff = min(max(D_open_plug, 0.0), D_in_shaft)
    A_gross = np.pi * (D_out ** 2) / 4.0
    A_inner_shaft = np.pi * (D_in_shaft ** 2) / 4.0
    A_wall_shaft = max(A_gross - A_inner_shaft, 1e-6)
    A_open_plug = np.pi * (D_open_eff ** 2) / 4.0
    A_plug_diaphragm = max(A_inner_shaft - A_open_plug, 0.0)
    A_plug_effective = max(A_wall_shaft + A_plug_diaphragm, 1e-6)
    U_out = np.pi * D_out
    U_in_shaft = np.pi * D_in_shaft
    closure_ratio = (A_plug_effective / A_gross) * 100.0 if A_gross > 0 else 100.0
    return (
        D_in_shaft,
        D_open_eff,
        A_gross,
        A_inner_shaft,
        A_wall_shaft,
        A_open_plug,
        A_plug_diaphragm,
        A_plug_effective,
        U_out,
        U_in_shaft,
        closure_ratio,
    )


def calc_unit_bearing_stress(w_m, model_type, A_ref, B_parab, q_ult_hyp, k_init_hyp, table_df):
    if w_m <= 1e-9 or A_ref <= 1e-9:
        return 0.0
    if model_type == "Parabolic (B * sqrt(w))":
        return (B_parab * np.sqrt(w_m)) / A_ref
    if model_type == "Hyperbolic (Classic Load Test)":
        return w_m / ((1.0 / max(k_init_hyp, 1.0)) + (w_m / max(q_ult_hyp, 1.0)))
    df_sorted = table_df.dropna().sort_values(by="Settlement (mm)")
    return float(np.interp(w_m * 1000.0, df_sorted["Settlement (mm)"].values, df_sorted["Bearing Load (kN)"].values)) / A_ref


def build_mid_plug_mesh(raw_layers_df, L_pile, z_plug, z_clay_top):
    split_pts = set()
    if 1e-4 < z_plug < L_pile - 1e-4:
        split_pts.add(round(float(z_plug), 4))
    if 1e-4 < z_clay_top < z_plug - 1e-4:
        split_pts.add(round(float(z_clay_top), 4))

    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= L_pile - 1e-6:
            break
        z_end = min(z_bot, L_pile)
        cuts = sorted([d for d in split_pts if z_prev + 1e-4 < d < z_end - 1e-4])
        pts = [z_prev] + cuts + [z_end]
        for k in range(len(pts) - 1):
            r_sub = row.copy()
            r_sub["Layer Thickness (m)"] = round(pts[k + 1] - pts[k], 4)
            r_sub["Bottom Depth (m)"] = round(pts[k + 1], 4)
            rows.append(r_sub)
        z_prev = z_end
        if z_bot >= L_pile - 1e-6:
            break

    if len(rows) > 0 and z_prev < L_pile - 1e-6:
        cuts = sorted([d for d in split_pts if z_prev + 1e-4 < d < L_pile - 1e-4])
        pts = [z_prev] + cuts + [L_pile]
        base_r = rows[-1].copy()
        for k in range(len(pts) - 1):
            r_sub = base_r.copy()
            r_sub["Layer Thickness (m)"] = round(pts[k + 1] - pts[k], 4)
            r_sub["Bottom Depth (m)"] = round(pts[k + 1], 4)
            rows.append(r_sub)

    return pd.DataFrame(rows).reset_index(drop=True)
def run_mid_plug_partial(mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, target_P0):
    (
        D_in_shaft,
        D_open_eff,
        A_gross,
        A_inner_shaft,
        A_wall_shaft,
        A_open_plug,
        A_plug_diaphragm,
        A_plug_effective,
        U_out,
        U_in_shaft,
        _,
    ) = get_mid_plug_geometry(D_out, t_wall, D_open_plug)

    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_clay_top = max(z_plug - H_clay_up, 0.0) if (clay_intrusion and D_open_eff > 1e-4) else z_plug
    n_s = len(mesh_df)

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
            np.zeros(n_s),
            ["No Displacement"] * n_s,
            0.0,
            0.0,
            "No Mid-Plug Movement",
        )

    low_w, high_w = 0.0, 0.05
    for _ in range(65):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        P_curr = target_P0
        for idx in range(n_s):
            z_top, z_bot = depths[idx], depths[idx + 1]
            z_mid = 0.5 * (z_top + z_bot)
            if z_mid > z_plug + 1e-5:
                break
            dz_s = max(z_bot - z_top, 0.01)

            has_inner = (z_clay_top - 1e-5 <= z_mid <= z_plug + 1e-5) and clay_intrusion and (D_open_eff > 1e-4)
            sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
            t_r = sig_h * np.tan(np.radians(mesh_df.at[idx, "Residual Friction δ_res (°)"]))
            w_p = mesh_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = mesh_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            w_bot_est = max(w_curr - (P_curr * dz_s) / (E * A_wall_shaft), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)

            f_out = U_out * dz_s * tm
            f_in = U_in_shaft * dz_s * tm if has_inner else 0.0
            P_next = max(P_curr - (f_out + f_in), 0.0)
            P_avg = 0.5 * (P_curr + P_next)
            w_curr = max(w_curr - (P_avg * dz_s) / (E * A_wall_shaft), 0.0)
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
    F_out_seg = np.zeros(n_s)
    F_in_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[0] = 0.5 * (low_w + high_w)
    P_node[0] = target_P0
    for idx in range(n_s):
        z_top, z_bot = depths[idx], depths[idx + 1]
        z_mid = 0.5 * (z_top + z_bot)
        dz_s = max(z_bot - z_top, 0.01)

        sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(mesh_df.at[idx, "Residual Friction δ_res (°)"]))
        w_p = mesh_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = mesh_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        if z_mid > z_plug + 1e-5 or P_node[idx] <= 1e-6:
            tm, st_txt = 0.0, "No Displacement"
            f_out, f_in = 0.0, 0.0
            P_node[idx + 1] = 0.0
            dw_el = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            has_inner = (z_clay_top - 1e-5 <= z_mid <= z_plug + 1e-5) and clay_intrusion and (D_open_eff > 1e-4)
            w_bot_est = max(w_total_node[idx] - (P_node[idx] * dz_s) / (E * A_wall_shaft), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)

            f_out_max = U_out * dz_s * tm
            f_in_max = U_in_shaft * dz_s * tm if has_inner else 0.0
            f_tot_max = f_out_max + f_in_max

            if P_node[idx] < f_tot_max and f_tot_max > 0:
                ratio = P_node[idx] / f_tot_max
                f_out = f_out_max * ratio
                f_in = f_in_max * ratio
                tm = tm * ratio
            else:
                f_out = f_out_max
                f_in = f_in_max

            P_node[idx + 1] = max(P_node[idx] - (f_out + f_in), 0.0)
            P_avg = 0.5 * (P_node[idx] + P_node[idx + 1])
            dw_el = (P_avg * dz_s) / (E * A_wall_shaft)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx] = t_p
        t_res_seg[idx] = t_r
        t_mob_seg[idx] = tm
        F_out_seg[idx] = f_out
        F_in_seg[idx] = f_in
        dw_elastic_seg[idx] = dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg + F_in_seg)

    return (
        depths,
        w_total_node,
        w_elastic_node,
        w_fric_node,
        P_node,
        t_peak_seg,
        t_res_seg,
        t_mob_seg,
        F_out_seg,
        F_in_seg,
        cum_fric_seg,
        dw_elastic_seg,
        state_seg,
        0.0,
        0.0,
        "No Mid-Plug Movement",
    )


def find_max_mid_plug_load_zero_plug_disp(mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up):
    _, D_open_eff, _, _, A_wall_shaft, _, _, _, U_out, U_in_shaft, _ = get_mid_plug_geometry(D_out, t_wall, D_open_plug)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()
    z_clay_top = max(z_plug - H_clay_up, 0.0) if (clay_intrusion and D_open_eff > 1e-4) else z_plug

    max_P = 0.0
    for idx in range(len(mesh_df)):
        z_top, z_bot = depths[idx], depths[idx + 1]
        z_mid = 0.5 * (z_top + z_bot)
        if z_mid > z_plug + 1e-5:
            break
        dz_s = max(z_bot - z_top, 0.01)
        has_inner = (z_clay_top - 1e-5 <= z_mid <= z_plug + 1e-5) and clay_intrusion and (D_open_eff > 1e-4)
        sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
        max_P += (U_out + (U_in_shaft if has_inner else 0.0)) * dz_s * t_p

    if max_P <= 0:
        return 0.0

    low_P, high_P = 0.0, max_P * 1.2
    plug_node_idx = len(depths) - 1
    for k, d_val in enumerate(depths):
        if abs(d_val - z_plug) < 1e-4:
            plug_node_idx = k
            break

    for _ in range(60):
        mid_P = 0.5 * (low_P + high_P)
        res = run_mid_plug_partial(mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, True, mid_P)
        if float(res[4][plug_node_idx]) <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P

    return low_P
def run_mid_plug_from_plug_disp(
    mesh_df,
    E,
    D_out,
    t_wall,
    D_open_plug,
    z_plug,
    clay_intrusion,
    H_clay_up,
    lower_sand_plug,
    w_plug_m,
    base_model_type,
    B_parab,
    q_ult_hyp,
    k_init_hyp,
    base_table_df,
):
    (
        D_in_shaft,
        D_open_eff,
        A_gross,
        A_inner_shaft,
        A_wall_shaft,
        A_open_plug,
        A_plug_diaphragm,
        A_plug_effective,
        U_out,
        U_in_shaft,
        closure_ratio,
    ) = get_mid_plug_geometry(D_out, t_wall, D_open_plug)

    n_s = len(mesh_df)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()
    L_total = depths[-1]
    z_clay_top = max(z_plug - H_clay_up, 0.0) if (clay_intrusion and D_open_eff > 1e-4) else z_plug

    plug_node_idx = n_s
    for k, d_val in enumerate(depths):
        if abs(d_val - z_plug) < 1e-4:
            plug_node_idx = k
            break

    w_total_node = np.zeros(n_s + 1)
    w_elastic_node = np.zeros(n_s + 1)
    P_node = np.zeros(n_s + 1)

    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    t_mob_seg = np.zeros(n_s)
    F_out_seg = np.zeros(n_s)
    F_in_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node[plug_node_idx] = w_plug_m

    # 1. Lower Skirt Integration (from z_plug downward to L_total)
    P_skirt_req = 0.0
    if plug_node_idx < n_s:
        low_Ps, high_Ps = 0.0, 50000.0
        for _ in range(55):
            mid_Ps = 0.5 * (low_Ps + high_Ps)
            w_c = w_plug_m
            P_c = mid_Ps
            for i in range(plug_node_idx, n_s):
                dz = max(depths[i + 1] - depths[i], 0.01)
                sig_h = mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
                t_p = sig_h * np.tan(np.radians(mesh_df.at[i, "Peak Friction δ_peak (°)"]))
                t_r = sig_h * np.tan(np.radians(mesh_df.at[i, "Residual Friction δ_res (°)"]))
                w_p = mesh_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
                w_r = mesh_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

                w_b_est = max(w_c - (P_c * dz) / (E * A_wall_shaft), 0.0)
                tm, _ = calc_shear_stress(0.5 * (w_c + w_b_est), t_p, t_r, w_p, w_r)
                f_s = (U_out + (U_in_shaft if lower_sand_plug else 0.0)) * dz * tm
                P_next = P_c - f_s
                w_c = max(w_c - (0.5 * (P_c + max(P_next, 0.0)) * dz) / (E * A_wall_shaft), 0.0)
                P_c = P_next

            q_toe = calc_unit_bearing_stress(w_c, base_model_type, A_wall_shaft, B_parab, q_ult_hyp, k_init_hyp, base_table_df)
            P_toe_res = A_wall_shaft * q_toe
            if P_c < P_toe_res:
                low_Ps = mid_Ps
            else:
                high_Ps = mid_Ps

        P_skirt_req = 0.5 * (low_Ps + high_Ps)
        P_node[plug_node_idx] = P_skirt_req
        for i in range(plug_node_idx, n_s):
            dz = max(depths[i + 1] - depths[i], 0.01)
            sig_h = mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(mesh_df.at[i, "Peak Friction δ_peak (°)"]))
            t_r = sig_h * np.tan(np.radians(mesh_df.at[i, "Residual Friction δ_res (°)"]))
            w_p = mesh_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = mesh_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

            w_b_est = max(w_total_node[i] - (P_node[i] * dz) / (E * A_wall_shaft), 0.0)
            tm, st_txt = calc_shear_stress(0.5 * (w_total_node[i] + w_b_est), t_p, t_r, w_p, w_r)
            f_out = U_out * dz * tm
            f_in = U_in_shaft * dz * tm if lower_sand_plug else 0.0
            P_node[i + 1] = max(P_node[i] - (f_out + f_in), 0.0)
            dw_el = (0.5 * (P_node[i] + P_node[i + 1]) * dz) / (E * A_wall_shaft)
            w_total_node[i + 1] = max(w_total_node[i] - dw_el, 0.0)

            t_peak_seg[i], t_res_seg[i], t_mob_seg[i] = t_p, t_r, tm
            F_out_seg[i], F_in_seg[i], dw_elastic_seg[i], state_seg[i] = f_out, f_in, dw_el, st_txt

    # 2. Mid-Depth Plug Bearing Resistance at z = z_plug
    q_plug_mob = calc_unit_bearing_stress(
        w_plug_m, base_model_type, A_plug_effective, B_parab, q_ult_hyp, k_init_hyp, base_table_df
    )
    if D_open_eff <= 1e-4:
        P_plug_bearing = A_gross * q_plug_mob
        plug_status = "100% Closed Diaphragm at z_plug (Full Gross Bearing)"
    elif lower_sand_plug:
        P_plug_bearing = A_gross * q_plug_mob
        plug_status = f"Plugged Sand Core Below z_plug ({closure_ratio:.1f}% Diaphragm + Locked Sand)"
    else:
        P_plug_bearing = A_plug_effective * q_plug_mob
        plug_status = f"Unplugged Aperture at z_plug ({closure_ratio:.1f}% Diaphragm Bearing)"

    P_above_plug = P_plug_bearing + P_skirt_req

    # 3. Upper Shaft Integration (from z_plug upward to Ground Surface z = 0)
    P_curr_up = P_above_plug
    for i in range(plug_node_idx - 1, -1, -1):
        z_top, z_bot = depths[i], depths[i + 1]
        z_mid = 0.5 * (z_top + z_bot)
        dz = max(z_bot - z_top, 0.01)
        has_inner = (z_clay_top - 1e-5 <= z_mid <= z_plug + 1e-5) and clay_intrusion and (D_open_eff > 1e-4)

        sig_h = mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[i, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(mesh_df.at[i, "Residual Friction δ_res (°)"]))
        w_p = mesh_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = mesh_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        w_top_est = w_total_node[i + 1] + (P_curr_up * dz) / (E * A_wall_shaft)
        tm, st_txt = calc_shear_stress(0.5 * (w_total_node[i + 1] + w_top_est), t_p, t_r, w_p, w_r)
        f_out = U_out * dz * tm
        f_in = U_in_shaft * dz * tm if has_inner else 0.0

        P_node[i] = P_curr_up + f_out + f_in
        dw_el = (0.5 * (P_node[i] + P_curr_up) * dz) / (E * A_wall_shaft)
        dw_elastic_seg[i] = dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el
        P_curr_up = P_node[i]

        t_peak_seg[i], t_res_seg[i], t_mob_seg[i] = t_p, t_r, tm
        F_out_seg[i], F_in_seg[i], state_seg[i] = f_out, f_in, st_txt

    if plug_node_idx == n_s:
        P_node[n_s] = P_plug_bearing

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg + F_in_seg)

    return (
        depths,
        w_total_node,
        w_elastic_node,
        w_fric_node,
        P_node,
        t_peak_seg,
        t_res_seg,
        t_mob_seg,
        F_out_seg,
        F_in_seg,
        cum_fric_seg,
        dw_elastic_seg,
        state_seg,
        P_plug_bearing,
        P_skirt_req,
        plug_status,
    )
def plot_mid_plug_cross_section(
    full_soil_df,
    pile_length_m,
    D_out,
    t_wall,
    D_open_plug,
    z_plug,
    clay_intrusion,
    H_clay_up,
    lower_sand_plug,
    P_node,
    t_mob_seg,
    state_seg,
    mesh_depths,
    P_plug_bearing,
):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    soil_depths = [0.0] + full_soil_df["Bottom Depth (m)"].tolist()
    max_plot_depth = max(soil_depths[-1], pile_length_m)
    D_in_shaft = max(D_out - 2.0 * t_wall, 0.0)
    D_open_eff = min(max(D_open_plug, 0.0), D_in_shaft)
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
                fontsize=8.2,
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
                    f"τ = {t_mob_seg.item(seg_idx):.1f} kPa\n[{state_seg[seg_idx]}]",
                    va="center",
                    ha="right",
                    fontsize=7.8,
                    color="#1a5276",
                    fontname="Times New Roman",
                )

    outer_half_w = 0.55
    wall_vis_w = max(0.07, outer_half_w * (2.0 * t_wall / max(D_out, 0.1)))
    inner_half_w = max(outer_half_w - wall_vis_w, 0.14)

    rect_void = patches.Rectangle((-inner_half_w, 0.0), inner_half_w * 2, pile_length_m, facecolor="white", edgecolor="none", zorder=4)
    ax.add_patch(rect_void)

    if clay_intrusion and H_clay_up > 0 and D_open_eff > 1e-4:
        z_clay_top = max(z_plug - H_clay_up, 0.0)
        rect_clay = patches.Rectangle(
            (-inner_half_w, z_clay_top), inner_half_w * 2, z_plug - z_clay_top, facecolor="#d98880", alpha=0.72, zorder=5
        )
        ax.add_patch(rect_clay)
        ax.text(
            0,
            z_clay_top + 0.5 * (z_plug - z_clay_top),
            f"Intruded Clay\nH={z_plug - z_clay_top:.1f}m",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#1b2631",
            fontname="Times New Roman",
            zorder=7,
        )

    if lower_sand_plug and z_plug < pile_length_m - 1e-4:
        rect_sand = patches.Rectangle(
            (-inner_half_w, z_plug), inner_half_w * 2, pile_length_m - z_plug, facecolor="#f5b041", alpha=0.72, zorder=5
        )
        ax.add_patch(rect_sand)
        ax.text(
            0,
            z_plug + 0.5 * (pile_length_m - z_plug),
            f"Sand Core\nL_skirt={pile_length_m - z_plug:.1f}m",
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="#1b2631",
            fontname="Times New Roman",
            zorder=7,
        )

    rect_left = patches.Rectangle((-outer_half_w, 0.0), wall_vis_w, pile_length_m, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6)
    rect_right = patches.Rectangle((inner_half_w, 0.0), wall_vis_w, pile_length_m, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6)
    ax.add_patch(rect_left)
    ax.add_patch(rect_right)

    plate_h = pile_length_m * 0.032
    open_half_w = inner_half_w * (D_open_eff / max(D_in_shaft, 1e-4))
    flange_w = max(inner_half_w - open_half_w, 0.0)
    if flange_w > 0:
        ax.add_patch(
            patches.Rectangle((-inner_half_w, z_plug - 0.5 * plate_h), flange_w, plate_h, facecolor="#1f618d", edgecolor="#154360", linewidth=1.2, zorder=8)
        )
        ax.add_patch(
            patches.Rectangle((open_half_w, z_plug - 0.5 * plate_h), flange_w, plate_h, facecolor="#1f618d", edgecolor="#154360", linewidth=1.2, zorder=8)
        )

    ax.axhline(z_plug, color="#1f618d", linestyle=":", linewidth=1.5, zorder=9)
    ax.text(
        -2.9,
        z_plug,
        f"Mid-Plug z={z_plug:.1f}m\nP_plug={P_plug_bearing:,.0f}kN",
        fontsize=7.6,
        fontweight="bold",
        color="#154360",
        fontname="Times New Roman",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#1f618d", alpha=0.88),
        zorder=10,
    )

    p_head_val = float(P_node.item(0))
    ax.annotate(
        f"P0 = {p_head_val:,.0f} kN ↓",
        xy=(0, 0.0),
        xytext=(0, -max_plot_depth * 0.14),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#c0392b",
        fontname="Times New Roman",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8),
    )

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_plot_depth + max_plot_depth * 0.12, -max_plot_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(
        f"Mid-Depth Plug (L={pile_length_m:.1f}m, z_plug={z_plug:.1f}m, D_open={D_open_eff:.2f}m)",
        fontsize=9.8,
        fontweight="bold",
        fontname="Times New Roman",
    )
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


st.sidebar.header("1. Long Hollow Pile & Mid-Plug Geometry")
pile_mat = st.sidebar.selectbox("Pile Material", tuple(MATERIAL_PROPS.keys()), index=1)
default_E = MATERIAL_PROPS[pile_mat]["E"]
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)

D_out = st.sidebar.number_input("Outer Diameter D_out (m)", min_value=0.2, max_value=3.0, value=0.6, step=0.05)
t_wall_mm = st.sidebar.number_input("Wall Thickness t_wall (mm)", min_value=2.0, max_value=500.0, value=16.0, step=1.0)
t_wall = t_wall_mm / 1000.0
L_pile = st.sidebar.number_input("Total Pile Length L (m, for Lateral Loads)", min_value=2.0, max_value=100.0, value=12.0, step=0.5)
z_plug = st.sidebar.number_input(
    "Mid-Depth Plug Elevation z_plug (m):",
    min_value=0.5,
    max_value=float(L_pile),
    value=min(8.0, float(L_pile)),
    step=0.5,
)

D_in_shaft = max(D_out - 2.0 * t_wall, 0.0)
D_open_plug = st.sidebar.number_input(
    f"Plug Aperture Diameter D_open (m) [Max = {D_in_shaft:.3f} m]:",
    min_value=0.0,
    max_value=float(D_in_shaft),
    value=round(D_in_shaft * 0.5, 3),
    step=0.02,
)
(
    D_in_shaft,
    D_open_eff,
    A_gross,
    A_inner_shaft,
    A_wall_shaft,
    A_open_plug,
    A_plug_diaphragm,
    A_plug_effective,
    U_out,
    U_in_shaft,
    closure_ratio,
) = get_mid_plug_geometry(D_out, t_wall, D_open_plug)
st.sidebar.caption(f"D_in = {D_in_shaft:.3f} m | Plug Closure = {closure_ratio:.1f}% | Skirt Below Plug = {max(L_pile - z_plug, 0.0):.1f} m")

st.sidebar.markdown("---")
st.sidebar.header("3. Plug Bearing Model & Load Range")
P_max_user = st.sidebar.number_input("Max Head Load P_max (kN):", min_value=100.0, max_value=50000.0, value=4500.0, step=100.0)
base_model_type = st.sidebar.radio(
    "Mid-Plug & Toe Bearing Model:",
    ("Hyperbolic (Classic Load Test)", "Parabolic (B * sqrt(w))", "Custom Bearing Table"),
)

if "hmp_q_ult" not in st.session_state:
    st.session_state["hmp_q_ult"] = 5000.0
if "hmp_k_init" not in st.session_state:
    st.session_state["hmp_k_init"] = 200000.0
if "hmp_B_parab" not in st.session_state:
    st.session_state["hmp_B_parab"] = 1500.0

B_parab = st.session_state["hmp_B_parab"]
q_ult_hyp = st.session_state["hmp_q_ult"]
k_init_hyp = st.session_state["hmp_k_init"]
default_base_table = pd.DataFrame.from_records(
    ((0.0, 0.0), (2.0, 220.0), (5.0, 460.0), (10.0, 750.0), (20.0, 1080.0), (40.0, 1380.0), (80.0, 1550.0)),
    columns=("Settlement (mm)", "Bearing Load (kN)"),
)
if base_model_type == "Hyperbolic (Classic Load Test)":
    q_ult_hyp = st.sidebar.number_input("Ultimate Bearing Stress q_ult (kPa)", key="hmp_q_ult", step=250.0)
    k_init_hyp = st.sidebar.number_input("Initial Stiffness k_init (kPa/m)", key="hmp_k_init", step=10000.0)
elif base_model_type == "Parabolic (B * sqrt(w))":
    B_parab = st.sidebar.number_input("Parabolic Factor B (kN/m^0.5)", key="hmp_B_parab", step=100.0)
else:
    default_base_table = st.sidebar.data_editor(default_base_table, num_rows="dynamic", hide_index=True)
st.sidebar.markdown("---")
st.sidebar.header("2A. Internal Clay Intrusion & Lower Plug")
clay_intrusion = st.sidebar.checkbox("Upper Clay Intrusion Inside Pipe Above Plug", value=True)
H_clay_up = 0.0
if clay_intrusion and D_open_eff > 1e-4:
    H_clay_up = st.sidebar.number_input(
        "Upper Clay Intrusion Height H_clay (m above z_plug):",
        min_value=0.0,
        max_value=float(z_plug),
        value=min(4.0, float(z_plug)),
        step=0.5,
    )
lower_sand_plug = st.sidebar.checkbox("Lower Sand Plug Below z_plug (Compacted)", value=True)

st.sidebar.markdown("---")
st.sidebar.header("2. Soil Profile Preset")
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
if st.sidebar.checkbox("Show Model Theory & Manual", value=False, key="hmp_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>Governing Physics:</strong><br>
          &bull; <em>Upper Zone (z &le; z<sub>plug</sub>):</em> Soft clay intrusion (H<sub>clay</sub>) mobilizes inner + outer friction.<br>
          &bull; <em>Diaphragm (z = z<sub>plug</sub>):</em> Full cross-section bearing transfers axial load jump into soil core.<br>
          &bull; <em>Lower Skirt (z<sub>plug</sub> &lt; z &le; L):</em> Outer + inner skirt friction + annular tip bearing.<br><br>
          <strong>Data Entry Tips:</strong><br>
          1. Set total length <em>L</em>, diaphragm depth <em>z<sub>plug</sub></em>, and clay height <em>H<sub>clay</sub></em>.<br>
          2. Define diaphragm bearing (<em>q<sub>ult,plug</sub>, k<sub>plug</sub></em>) and lower toe bearing.
        </div>
        """,
        unsafe_allow_html=True,
    )

preset_key = f"{pile_mat}_{soil_preset}"
if "hmp_layers_df" not in st.session_state or st.session_state.get("hmp_preset_key") != preset_key:
    st.session_state["hmp_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
    st.session_state["hmp_preset_key"] = preset_key



st.subheader("1. Soil Profile & Layer Thickness Table (Editable)")
render_shared_soil_toolbar("hmp_layers_df", pile_mat)
btn_c1, btn_c2, btn_c3, _ = st.columns([1.1, 1.2, 1.1, 2.6])
with btn_c1:
    if st.button("+ Add Soil Layer", use_container_width=True):
        cur_df = st.session_state["hmp_layers_df"].copy()
        if len(cur_df) > 0:
            last_row = cur_df.iloc[-1].to_dict()
            last_row["Layer Thickness (m)"] = 1.0
            last_row["Bottom Depth (m)"] = round(float(last_row["Bottom Depth (m)"]) + 1.0, 3)
        else:
            dp_d, wp_d, dr_d, wr_d = get_interface_params(pile_mat, "Dense Sand")
            last_row = {
                "Layer Thickness (m)": 1.0,
                "Bottom Depth (m)": 1.0,
                "Soil Type": "Dense Sand",
                "Initial Pressuremeter σ'h (kPa)": 100.0,
                "Peak Friction δ_peak (°)": dp_d,
                "Peak Disp w_peak (mm)": wp_d,
                "Residual Friction δ_res (°)": dr_d,
                "Residual Disp w_res (mm)": wr_d,
            }
        st.session_state["hmp_layers_df"] = pd.concat([cur_df, pd.DataFrame([last_row])], ignore_index=True)
        st.rerun()

with btn_c2:
    if st.button("- Remove Last Layer", use_container_width=True):
        cur_df = st.session_state["hmp_layers_df"].copy()
        if len(cur_df) > 1:
            st.session_state["hmp_layers_df"] = cur_df.iloc[:-1].reset_index(drop=True)
            st.rerun()

with btn_c3:
    if st.button("Reset Preset Profile", use_container_width=True):
        st.session_state["hmp_layers_df"] = build_layered_profile_df(soil_preset, pile_mat)
        st.rerun()

edited_df = st.data_editor(
    st.session_state["hmp_layers_df"],
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="hmp_soil_editor",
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["hmp_layers_df"], pile_mat)
    if not synced_df.equals(st.session_state["hmp_layers_df"]):
        st.session_state["hmp_layers_df"] = synced_df
        st.rerun()

full_soil_df = st.session_state["hmp_layers_df"].copy().reset_index(drop=True)
z_clay_top_val = max(z_plug - H_clay_up, 0.0) if (clay_intrusion and D_open_eff > 1e-4) else z_plug
mesh_df = build_mid_plug_mesh(full_soil_df, L_pile, z_plug, z_clay_top_val)
if "hmp_field_test_df" not in st.session_state:
    st.session_state["hmp_field_test_df"] = pd.DataFrame.from_records(
        ((0.0, 0.0), (500.0, 1.5), (1000.0, 4.0), (1500.0, 8.8), (2200.0, 18.0)),
        columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"),
    )

if work_mode == "Mode 1: Forward Prediction (Lab & Pressuremeter Data)":
    field_test_df = pd.DataFrame(columns=("Measured Head Load P0 (kN)", "Measured Head Settlement w0 (mm)"))

elif work_mode == "Mode 2: Field Load Test Comparison & Verification":
    st.markdown("### Field Load Test Data (Verification Against Calculated Curve)")
    st.caption("Enter measured field load-settlement points below to overlay on the model curve.")
    st.session_state["hmp_field_test_df"] = st.data_editor(
        st.session_state["hmp_field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="hmp_field_editor_mode2",
    )
    field_test_df = st.session_state["hmp_field_test_df"].copy()

else:
    st.markdown("### Mode 3: Back-Analysis & Site Calibration (Known Stratigraphy & Mid-Plug Pile Properties)")
    st.info(
        "Methodology: Using the known borehole stratigraphy, laboratory direct shear laws (δ_peak -> δ_res), "
        "and test pile geometry (D_out, t_wall, z_plug, L_test), this module calibrates site-specific lateral stress (λ_σ) "
        "and plug/toe bearing resistance (λ_base) against field load test measurements."
    )
    ba_c1, ba_c2, ba_c3, ba_c4 = st.columns(4)
    with ba_c1:
        D_test_ba = st.number_input("Test D_out (m):", min_value=0.2, max_value=3.0, value=float(D_out), step=0.05)
    with ba_c2:
        t_test_mm_ba = st.number_input("Test t_wall (mm):", min_value=2.0, max_value=500.0, value=float(t_wall_mm), step=1.0)
    with ba_c3:
        L_test_ba = st.number_input("Test Length L (m):", min_value=2.0, max_value=100.0, value=float(L_pile), step=0.5)
    with ba_c4:
        cal_base_opt = st.checkbox("Calibrate Plug/Toe Bearing (λ_base)", value=True)

    st.session_state["hmp_field_test_df"] = st.data_editor(
        st.session_state["hmp_field_test_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="hmp_field_editor_mode3",
    )
    field_test_df = st.session_state["hmp_field_test_df"].copy()

    if st.button("Run Mid-Plug Back-Analysis Calibration", type="primary"):
        clean_ba = field_test_df.dropna().copy()
        clean_ba = clean_ba[clean_ba["Measured Head Load P0 (kN)"] > 0]
        z_plug_ba = min(float(z_plug), float(L_test_ba))
        z_clay_ba = max(z_plug_ba - H_clay_up, 0.0) if (clay_intrusion and D_open_eff > 1e-4) else z_plug_ba
        test_mesh_ba = build_mid_plug_mesh(full_soil_df, L_test_ba, z_plug_ba, z_clay_ba)

        if len(clean_ba) == 0 or len(test_mesh_ba) == 0:
            st.warning("Please enter at least one positive field load-settlement point and ensure soil layers exist.")
        else:
            p_meas = clean_ba["Measured Head Load P0 (kN)"].values.astype(float)
            w_meas = clean_ba["Measured Head Settlement w0 (mm)"].values.astype(float)
            t_w_m = t_test_mm_ba / 1000.0

            def _score_hmp_pair(ls_val, lb_val, p_lim_pre):
                df_try = test_mesh_ba.copy()
                df_try["Initial Pressuremeter σ'h (kPa)"] = test_mesh_ba["Initial Pressuremeter σ'h (kPa)"] * ls_val
                err_sq = 0.0
                for pm, wm in zip(p_meas, w_meas):
                    if pm <= p_lim_pre:
                        res_p = run_mid_plug_partial(
                            df_try, E, D_test_ba, t_w_m, D_open_plug, z_plug_ba, clay_intrusion, H_clay_up, lower_sand_plug, pm
                        )
                        w_pred = float(res_p[1].item(0) * 1000.0)
                    else:
                        lw, hw = 0.0, 0.08
                        for _ in range(28):
                            mw = 0.5 * (lw + hw)
                            rt = run_mid_plug_from_plug_disp(
                                df_try, E, D_test_ba, t_w_m, D_open_plug, z_plug_ba, clay_intrusion, H_clay_up, lower_sand_plug, mw,
                                base_model_type, B_parab * lb_val, q_ult_hyp * lb_val, k_init_hyp * lb_val, default_base_table
                            )
                            if float(rt[4].item(0)) < pm:
                                lw = mw
                            else:
                                hw = mw
                        rf = run_mid_plug_from_plug_disp(
                            df_try, E, D_test_ba, t_w_m, D_open_plug, z_plug_ba, clay_intrusion, H_clay_up, lower_sand_plug, 0.5 * (lw + hw),
                            base_model_type, B_parab * lb_val, q_ult_hyp * lb_val, k_init_hyp * lb_val, default_base_table
                        )
                        p_ach = float(rf[4].item(0))
                        w_pred = float(rf[1].item(0) * 1000.0) + (0.15 * (pm - p_ach) if pm > p_ach + 5.0 else 0.0)
                    err_sq += (w_pred - wm) ** 2
                return float(np.sqrt(err_sq / len(p_meas)))

            best_err = 1e18
            best_lam_s = 1.0
            best_lam_b = 1.0
            b_grid = np.linspace(0.4, 2.0, 17) if cal_base_opt else [1.0]

            for ls in np.linspace(0.4, 2.0, 17):
                df_s = test_mesh_ba.copy()
                df_s["Initial Pressuremeter σ'h (kPa)"] = test_mesh_ba["Initial Pressuremeter σ'h (kPa)"] * ls
                p_lim_s = find_max_mid_plug_load_zero_plug_disp(
                    df_s, E, D_test_ba, t_w_m, D_open_plug, z_plug_ba, clay_intrusion, H_clay_up
                )
                for lb in b_grid:
                    err_v = _score_hmp_pair(float(ls), float(lb), p_lim_s)
                    if err_v < best_err:
                        best_err = err_v
                        best_lam_s = float(ls)
                        best_lam_b = float(lb)

            cal_full_df = full_soil_df.copy()
            cal_full_df["Initial Pressuremeter σ'h (kPa)"] = (cal_full_df["Initial Pressuremeter σ'h (kPa)"] * best_lam_s).round(1)
            st.session_state["hmp_ba_result"] = {
                "lam_s": best_lam_s,
                "lam_b": best_lam_b,
                "rmse": best_err,
                "cal_df": cal_full_df,
                "D_test": D_test_ba,
                "L_test": L_test_ba,
            }

    if "hmp_ba_result" in st.session_state:
        ba_res = st.session_state["hmp_ba_result"]
        st.success(
            f"Back-Analysis Complete (Test Pile D_out={ba_res['D_test']}m, L={ba_res['L_test']}m): "
            f"Calibrated Lateral Stress Factor λ_σ = {ba_res['lam_s']:.3f} | "
            f"Bearing Resistance Factor λ_base = {ba_res['lam_b']:.3f} | "
            f"Fit RMSE = {ba_res['rmse']:.2f} mm"
        )
        st.dataframe(ba_res["cal_df"], use_container_width=True, hide_index=True)
        if st.button("Save & Apply Calibrated Site Profile (Shaft + Bearing) to Active Design"):
            st.session_state["hmp_layers_df"] = ba_res["cal_df"].copy()
            lb_val = ba_res["lam_b"]
            st.session_state["hmp_q_ult"] = round(float(st.session_state["hmp_q_ult"]) * lb_val, 1)
            st.session_state["hmp_k_init"] = round(float(st.session_state["hmp_k_init"]) * lb_val, 1)
            st.session_state["hmp_B_parab"] = round(float(st.session_state["hmp_B_parab"]) * lb_val, 1)
            st.rerun()

if len(mesh_df) > 0:
    P_thresh_plug = find_max_mid_plug_load_zero_plug_disp(
        mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up
    )
    P0_list, w0_tot_list, w0_el_list, w0_fr_list = [0.0], [0.0], [0.0], [0.0]
    peak_cap = 0.0
    for wp in np.linspace(0.0001, 0.08, 200):
        rb = run_mid_plug_from_plug_disp(
            mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, wp, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
        )
        pc = float(rb[4].item(0))
        peak_cap = max(peak_cap, pc)
        P0_list.append(pc)
        w0_tot_list.append(float(rb[1].item(0) * 1000.0))
        w0_el_list.append(float(rb[2].item(0) * 1000.0))
        w0_fr_list.append(float(rb[3].item(0) * 1000.0))
        if pc >= P_max_user and wp > 0.01:
            break

    st.markdown("---")
    st.subheader("2. Interactive Mid-Depth Plug Evaluation & Depth Transfer")
    target_P0 = st.slider("Select Evaluation Head Load P0 (kN):", 0.0, float(P_max_user), min(round(P_thresh_plug * 0.65, 1), float(P_max_user)), 10.0)

    if target_P0 <= P_thresh_plug:
        res_ev = run_mid_plug_partial(mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, target_P0)
    else:
        lw, hw = 0.0, 0.08
        for _ in range(55):
            mw = 0.5 * (lw + hw)
            rt = run_mid_plug_from_plug_disp(
                mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, mw, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
            )
            if float(rt[4].item(0)) < target_P0:
                lw = mw
            else:
                hw = mw
        res_ev = run_mid_plug_from_plug_disp(
            mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, 0.5 * (lw + hw), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
        )

    depths, w_tot_n, w_el_n, w_fr_n, P_n, _, _, t_mob_s, F_out_s, F_in_s, _, _, state_s, P_plug_b, P_sk_req, plug_st = res_ev
    p0_ev, w0_ev = float(P_n.item(0)), float(w_tot_n.item(0) * 1000.0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Head Load P0", f"{p0_ev:,.1f} kN", f"Head Settlement: {w0_ev:.2f} mm")
    m2.metric("Mid-Plug Bearing P_plug", f"{P_plug_b:,.1f} kN", f"At z_plug = {z_plug:.1f} m")
    m3.metric("Lower Skirt Load P_skirt", f"{P_sk_req:,.1f} kN", f"Toe Load: {float(P_n.item(-1)):,.1f} kN")
    m4.metric("Ultimate Capacity P_ult", f"{peak_cap:,.1f} kN", f"Upper Friction Limit: {P_thresh_plug:,.0f} kN")

    st.info(f"Active Mid-Plug State: **{plug_st}** | Total Inner Friction Mobilized = {float(np.sum(F_in_s)):,.1f} kN")

    c_vis, c_comb = st.columns([1.0, 1.45])
    with c_vis:
        st.pyplot(
            plot_mid_plug_cross_section(
                full_soil_df, L_pile, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, P_n, t_mob_s, state_s, depths, P_plug_b
            )
        )

        with c_comb:
            fig_c, ax_l = plt.subplots(figsize=(6.8, 5.4))
            for i in range(len(mesh_df)):
                zt_i, zb_i = depths[i], depths[i + 1]
                st_i = str(mesh_df.at[i, "Soil Type"]).strip()
                ax_l.axhspan(zt_i, zb_i, facecolor=SOIL_COLORS.get(st_i, "#f2f4f4"), alpha=0.32)
    
            ax_l.axhline(z_plug, color="#1f618d", linestyle=":", linewidth=1.8, label=f"Mid-Plug z_plug={z_plug:.1f}m")
            if clay_intrusion and H_clay_up > 0 and D_open_eff > 1e-4:
                z_ct = max(z_plug - H_clay_up, 0.0)
                ax_l.axhspan(z_ct, z_plug, facecolor="#d98880", alpha=0.22, label=f"Clay Intrusion ({z_ct:.1f}-{z_plug:.1f}m)")
    
            l1 = ax_l.plot(P_n, depths, marker="s", markersize=6.5, linewidth=2.4, color="#c0392b", label="Axial Load P(z) [kN]")
            ax_l.set_xlabel("Axial Load P(z) [kN]", color="#c0392b", fontweight="bold", fontname="Times New Roman")
            ax_l.tick_params(axis="x", labelcolor="#c0392b")
            ax_l.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
            ax_l.set_ylim(depths[-1], 0.0)
            ax_l.set_xlim(0.0, max(float(P_n.item(0)) * 1.15, 50.0))
            ax_l.grid(True, linestyle="--", alpha=0.45)
    
            ax_d = ax_l.twiny()
            l2 = ax_d.plot(
                w_tot_n * 1000.0, depths, marker="o", markersize=5.5, linestyle="-.", linewidth=2.2, color="#1f497d", label="Settlement w(z) [mm]"
            )
            ax_d.set_xlabel("Settlement w(z) [mm]", color="#1f497d", fontweight="bold", fontname="Times New Roman")
            ax_d.tick_params(axis="x", labelcolor="#1f497d")
            ax_d.set_xlim(0.0, max(float(w_tot_n.item(0)) * 1000.0 * 1.15, 1.0))
    
            lines_c = l1 + l2
            ax_l.legend(lines_c, [ln.get_label() for ln in lines_c], loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=8.5)
            ax_l.set_title(
                f"Mid-Plug Load Transfer & Settlement (P0={p0_ev:,.0f} kN | w0={w0_ev:.2f} mm)",
                fontsize=10.2,
                fontweight="bold",
                fontname="Times New Roman",
                pad=12,
            )
            plt.tight_layout()
            st.pyplot(fig_c)


    st.markdown("---")
    st.subheader("2A. Mid-Depth Plug Load-Settlement Curve")
    fig_ls, ax_a = plt.subplots(figsize=(10.5, 4.8))
    ax_a.plot(w0_tot_list, P0_list, label="Model: Total Head Settlement (w_total)", color="#1f497d", linewidth=2.4)
    ax_a.plot(w0_el_list, P0_list, "--", label="Model: Elastic Wall Shortening (w_elastic)", color="#2e75b6")
    ax_a.plot(w0_fr_list, P0_list, "-.", label="Model: Shaft & Mid-Plug Settlement (w_fric + w_plug)", color="#e67e22")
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
    ax_a.axhline(peak_cap, color="green", linestyle=":", label=f"Ultimate Capacity ({peak_cap:.0f} kN)")

    ax_a.scatter([w0_ev], [p0_ev], color="red", s=80, zorder=6, label="Current Evaluation Point")
    ax_a.set_ylim(0, max(P_max_user, peak_cap) * 1.08)
    ax_a.set_xlim(0, 60)
    ax_a.set_xlabel("Pile Head Settlement w0 (mm)", fontname="Times New Roman", fontweight="bold")
    ax_a.set_ylabel("Pile Head Load P0 (kN)", fontname="Times New Roman", fontweight="bold")
    ax_a.set_title("Mid-Depth Plugged Hollow Pile Load-Settlement Curve", fontname="Times New Roman", fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8.5)
    plt.tight_layout()
    st.pyplot(fig_ls)

    st.markdown("---")
    st.subheader("2B. 10-Increment Simulated Load Test (Mid-Depth Plugged Pile)")
    col_sim1, _ = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Enter Maximum Load for 10-Step Simulation (kN):",
            min_value=50.0,
            max_value=50000.0,
            value=min(round(peak_cap * 1.05, -1) if peak_cap > 100 else float(P_max_user), float(P_max_user)),
            step=100.0,
            key="sim_hmp_max_input",
        )
    run_10_steps_btn = st.button("Run 10-Step Mid-Plug Load Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None

    if run_10_steps_btn or "sim_hmp10_df" in st.session_state:
        step_loads = np.linspace(0.0, sim_max_load, 11)
        sim_records, step_profiles = [], []

        for step_idx, p_req in enumerate(step_loads):
            if p_req <= P_thresh_plug:
                res_s = run_mid_plug_partial(mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, p_req)
                failed_step = False
            else:
                lw, hw = 0.0, 0.08
                for _ in range(55):
                    mw = 0.5 * (lw + hw)
                    rt = run_mid_plug_from_plug_disp(
                        mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, mw, base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                    )
                    if float(rt[4].item(0)) < p_req:
                        lw = mw
                    else:
                        hw = mw
                res_s = run_mid_plug_from_plug_disp(
                    mesh_df, E, D_out, t_wall, D_open_plug, z_plug, clay_intrusion, H_clay_up, lower_sand_plug, 0.5 * (lw + hw), base_model_type, B_parab, q_ult_hyp, k_init_hyp, default_base_table
                )
                failed_step = p_req > float(res_s[4].item(0)) + 5.0

            d_s, wt_s, we_s, _, Pn_s = res_s[0], res_s[1], res_s[2], res_s[3], res_s[4]
            p_act = float(Pn_s.item(0))
            wt_mm = float(wt_s.item(0) * 1000.0)
            we_mm = float(we_s.item(0) * 1000.0)
            st_msg = "OK (Upper Friction)" if p_req <= P_thresh_plug else ("Failure!" if failed_step else str(res_s[15]))

            sim_records.append({
                "Step": step_idx,
                "Target Load (kN)": round(float(p_req), 1),
                "Achieved Load P0 (kN)": round(p_act, 1),
                "Head Settlement w0 (mm)": round(wt_mm, 2),
                "Elastic Shortening (mm)": round(we_mm, 2),
                "Mid-Plug Load P_plug (kN)": round(float(res_s[13]), 1),
                "Skirt Load P_skirt (kN)": round(float(res_s[14]), 1),
                "Status": st_msg,
            })

            if not failed_step:
                step_profiles.append({
                    "step": step_idx,
                    "P0": p_act,
                    "depths": d_s,
                    "w_mm": wt_s * 1000.0,
                    "P_kN": Pn_s,
                })

        st.session_state["sim_hmp10_df"] = pd.DataFrame(sim_records)
        sim_hmp10_df = st.session_state["sim_hmp10_df"]
        st.dataframe(sim_hmp10_df, use_container_width=True, hide_index=True)

        fig_10, ax_10 = plt.subplots(figsize=(10.5, 5.0))
        clean_p = [0.0] + list(sim_hmp10_df["Achieved Load P0 (kN)"])
        clean_w = [0.0] + list(sim_hmp10_df["Head Settlement w0 (mm)"])

        ax_10.plot(clean_p, clean_w, color="#7f8c8d", linestyle="--", linewidth=1.8, label="Theoretical Model Envelope")
        ax_10.plot(
            sim_hmp10_df["Achieved Load P0 (kN)"],
            sim_hmp10_df["Head Settlement w0 (mm)"],
            "s-",
            color="#d35400",
            linewidth=2.5,
            markersize=8,
            label="10-Step Simulated Test",
        )
        max_y_10 = max(float(sim_hmp10_df["Head Settlement w0 (mm)"].max()) * 1.15, 60.0)
        ax_10.set_ylim(max_y_10, 0)
        ax_10.set_xlim(0, max(float(sim_hmp10_df["Achieved Load P0 (kN)"].max()) * 1.15, 200.0))
        ax_10.set_xlabel("Pile Head Load P0 (kN)", fontsize=11, fontweight="bold", fontname="Times New Roman")
        ax_10.set_ylabel("Pile Head Settlement w0 (mm)", fontsize=11, fontweight="bold", fontname="Times New Roman")
        ax_10.set_title("10-Step Simulated Mid-Depth Plugged Pile Load Test", fontsize=12, fontweight="bold", fontname="Times New Roman")
        ax_10.grid(True, linestyle="--", alpha=0.5)
        ax_10.legend(fontsize=9.5, loc="lower left")
        plt.tight_layout()
        st.pyplot(fig_10)
        fig_10_for_excel = fig_10
    st.markdown("---")
    st.subheader("3. Export Full Mid-Depth Plug Pile Report to Excel (Print-Ready)")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:
        workbook = writer.book

        summary_rows = (
            ("Analysis Mode", "Hollow Pile with Mid-Depth Plug & Clay Intrusion"),
            ("Pile Material", pile_mat),
            ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
            ("Outer Diameter D_out (m)", f"{D_out:.3f}"),
            ("Wall Thickness t_wall (mm)", f"{t_wall_mm:.1f}"),
            ("Total Pile Length L (m)", f"{L_pile:.2f}"),
            ("Mid-Depth Plug Elevation z_plug (m)", f"{z_plug:.2f}"),
            ("Plug Aperture Diameter D_open (m)", f"{D_open_eff:.3f}"),
            ("Plug Closure Ratio (%)", f"{closure_ratio:.1f}%"),
            ("Upper Clay Intrusion Height (m)", f"{H_clay_up:.2f}" if clay_intrusion else "0.00 (None)"),
            ("Active Mid-Plug State", plug_st),
            ("Evaluation Head Load P0 (kN)", f"{p0_ev:,.1f}"),
            ("Mid-Plug Bearing Load P_plug (kN)", f"{P_plug_b:,.1f}"),
            ("Lower Skirt Load P_skirt (kN)", f"{P_sk_req:,.1f}"),
            ("Total Head Settlement w0 (mm)", f"{w0_ev:.2f}"),
            ("Ultimate Capacity P_ult (kN)", f"{peak_cap:,.1f}"),
            (
                "Back-Analysis Site Calibration",
                f"λ_σ = {st.session_state['hmp_ba_result']['lam_s']:.3f}, λ_base = {st.session_state['hmp_ba_result']['lam_b']:.3f} (RMSE={st.session_state['hmp_ba_result']['rmse']:.2f} mm)"
                if "hmp_ba_result" in st.session_state
                else "Not Applied (Initial Lab/Pressuremeter Data)",
            ),

        )
        summary_df = pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value"))
        summary_df.to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

        export_seg_df = pd.DataFrame({
            "Segment": range(1, len(mesh_df) + 1),
            "Soil Type": mesh_df["Soil Type"],
            "Depth (m)": [f"{depths[i]:.2f} - {depths[i+1]:.2f}" for i in range(len(mesh_df))],
            "Displacement Top (mm)": w_tot_n[:-1] * 1000.0,
            "Mobilized Shear (kPa)": t_mob_s,
            "Outer Friction (kN)": F_out_s,
            "Inner Friction (kN)": F_in_s,
            "Axial Load Top (kN)": P_n[:-1],
            "State": state_s,
        })
        export_seg_df.to_excel(writer, sheet_name="Summary & Results", startrow=21, index=False)

        ws_res = writer.sheets["Summary & Results"]
        prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
        title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

        ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_res.write(1, 0, "Mid-Depth Plugged Hollow Pile Geomechanical Report", title_fmt)
        ws_res.set_column("A:B", 34)
        ws_res.set_column("C:I", 16)
        ws_res.set_landscape()
        ws_res.fit_to_pages(1, 0)

        full_soil_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
        ws_in = writer.sheets["Soil Input Data"]
        ws_in.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_in.write(1, 0, "Input Soil Profile & Pressuremeter Parameters", title_fmt)

        curve_df = pd.DataFrame({
            "Head Load P0 (kN)": P0_list,
            "Total Head Settlement w0 (mm)": w0_tot_list,
            "Elastic Shortening (mm)": w0_el_list,
            "Shaft & Mid-Plug Settlement (mm)": w0_fr_list,
        })
        curve_df.to_excel(writer, sheet_name="Load-Settlement Curve", startrow=2, index=False)
        ws_curve = writer.sheets["Load-Settlement Curve"]
        ws_curve.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_curve.write(1, 0, "Calculated Mid-Depth Plug Load-Settlement Curve", title_fmt)
        ws_curve.set_column("A:D", 26)

        if "sim_hmp10_df" in st.session_state:
            st.session_state["sim_hmp10_df"].to_excel(writer, sheet_name="10-Step Load Sim", startrow=2, index=False)
            ws_sim = writer.sheets["10-Step Load Sim"]
            ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_sim.write(1, 0, "10-Increment Simulated Mid-Plug Pile Load Test", title_fmt)
            ws_sim.set_column("A:H", 20)

        ws_charts = workbook.add_worksheet("Engineering Charts")
        ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_charts.write(1, 0, "Mid-Depth Plugged Pile Graphical Output", title_fmt)
        ws_charts.set_landscape()
        ws_charts.fit_to_pages(1, 4)

        chart_list = [(fig_c, "A4", 0.62), (fig_ls, "A30", 0.62)]
        if fig_10_for_excel is not None:
            chart_list.append((fig_10_for_excel, "A56", 0.62))

        for idx_c, (fig_obj, cell_pos, scale_val) in enumerate(chart_list):
            img_buf = io.BytesIO()
            fig_obj.savefig(img_buf, format="png", dpi=180, bbox_inches="tight")
            img_buf.seek(0)
            ws_charts.insert_image(
                cell_pos,
                f"chart_hmp_{idx_c}.png",
                {
                    "image_data": img_buf,
                    "x_scale": scale_val,
                    "y_scale": scale_val,
                },
            )

    st.download_button(
        label="Download Full Mid-Depth Plug Pile Excel Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"Hollow_MidPlug_Pile_D{D_out}_zplug{z_plug}m_L{L_pile}m.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
