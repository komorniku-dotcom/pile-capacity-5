import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Pile Geomechanical Model - Hollow Compression with Partial Constriction", layout="wide")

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

st.title("Pile Geomechanical Model (Hollow Compression Pile with Partial Internal Constriction)")
st.markdown("---")

SOIL_COLORS = {
    "Fill": "#d5d8dc",
    "Silt": "#d4efdf",
    "Marl": "#fcf3cf",
    "Loose Sand": "#f9e79f",
    "Dense Sand": "#f5b041",
    "Clay": "#d98880",
    "Kurkar": "#d7bde2",
    "Rock": "#aeb6bf",
}


def calc_shear_stress(w, t_peak, t_res, w_p, w_r):
    if w <= 1e-9 or t_peak <= 0:
        return 0.0, "No Displacement"
    if w <= w_p:
        return (t_peak / w_p) * w, "Elastic"
    if w <= w_r:
        slope = (t_peak - t_res) / max((w_r - w_p), 1e-6)
        return t_peak - slope * (w - w_p), "Softening"
    return t_res, "Residual"


def calc_base_pressure(w_b, base_params):
    if w_b <= 0:
        return 0.0
    m_type = base_params.get("model_type")
    if m_type == "Hyperbolic (Chin-Kondner)":
        q_ult = base_params.get("q_ult", 0.0)
        k_b = base_params.get("k_b", 0.0)
        if q_ult <= 0 or k_b <= 0:
            return 0.0
        return (k_b * w_b) / (1.0 + (k_b * w_b) / q_ult)
    if m_type == "Parabolic (Power Law)":
        q_ult = base_params.get("q_ult", 0.0)
        w_ult = base_params.get("w_ult", 0.05)
        n_exp = base_params.get("n_exp", 0.5)
        if w_b >= w_ult:
            return q_ult
        return q_ult * ((w_b / max(w_ult, 1e-6)) ** n_exp)
    w_arr = base_params.get("w_arr", [0.0])
    q_arr = base_params.get("q_arr", [0.0])
    return float(np.interp(w_b, w_arr, q_arr))


def get_constricted_geometry(D_out, t_wall, D_open):
    D_in = max(D_out - 2.0 * t_wall, 0.0)
    D_open_eff = min(max(D_open, 0.0), D_in)
    A_gross = np.pi * (D_out ** 2) / 4.0
    A_inner = np.pi * (D_in ** 2) / 4.0
    A_wall = max(A_gross - A_inner, 1e-6)
    A_open = np.pi * (D_open_eff ** 2) / 4.0
    A_constr = max(A_inner - A_open, 0.0)
    U_out = np.pi * D_out
    U_in = np.pi * D_in
    occlusion_ratio = (A_constr / A_inner * 100.0) if A_inner > 0 else 0.0
    return D_in, D_open_eff, A_gross, A_inner, A_wall, A_constr, U_out, U_in, occlusion_ratio


def build_calc_mesh(layers_df, z_plug):
    """
    Splits the soil layer containing z_plug so that z_plug is an exact mesh node.
    Returns mesh_df and plug_node_idx (the node index corresponding to z = z_plug).
    """
    rows = []
    z_prev = 0.0
    plug_node_idx = len(layers_df)
    found_plug = False

    for i in range(len(layers_df)):
        z_bot = float(layers_df.at[i, "Bottom Depth (m)"])
        row_dict = layers_df.iloc[i].to_dict()

        if not found_plug and z_prev < z_plug - 1e-4 and z_plug < z_bot - 1e-4:
            r1 = row_dict.copy()
            r1["Bottom Depth (m)"] = round(z_plug, 4)
            rows.append(r1)
            plug_node_idx = len(rows)
            found_plug = True

            r2 = row_dict.copy()
            r2["Bottom Depth (m)"] = z_bot
            rows.append(r2)
        else:
            rows.append(row_dict.copy())
            if not found_plug and abs(z_bot - z_plug) <= 1e-4:
                plug_node_idx = len(rows)
                found_plug = True

        z_prev = z_bot

    if z_plug <= 1e-4:
        plug_node_idx = 0

    mesh_df = pd.DataFrame(rows).reset_index(drop=True)
    return mesh_df, plug_node_idx


def run_constricted_partial(
    mesh_df, plug_node_idx, E, D_out, t_wall, D_open, z_plug, target_P0
):
    """
    Solves partial compression load (w_base = 0, Q_base = 0) from head downwards.
    At z = z_plug (node plug_node_idx), the partial constriction ring does not develop bearing
    until w(z_plug) > 0, and is capped by inner shaft friction below z_plug.
    """
    D_in, D_open_eff, A_gross, A_inner, A_wall, A_constr, U_out, U_in, _ = get_constricted_geometry(D_out, t_wall, D_open)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()
    n_s = len(mesh_df)

    if target_P0 <= 1e-6:
        return {
            "depths": depths,
            "w_total": np.zeros(n_s + 1),
            "w_elastic": np.zeros(n_s + 1),
            "w_fric": np.zeros(n_s + 1),
            "P_node": np.zeros(n_s + 1),
            "t_peak": np.zeros(n_s),
            "t_res": np.zeros(n_s),
            "t_mob": np.zeros(n_s),
            "F_out": np.zeros(n_s),
            "cum_fric": np.zeros(n_s),
            "dw_el": np.zeros(n_s),
            "state": ["No Displacement"] * n_s,
            "Q_base_wall": 0.0,
            "Q_plug": 0.0,
            "plug_mode": "Partial Load (w_base = 0)",
        }

    # Maximum inner shaft capacity below z_plug
    f_in_below_max = 0.0
    for idx in range(plug_node_idx, n_s):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
        f_in_below_max += U_in * dz_s * t_p

    # Soil bearing parameters at z_plug
    idx_plug_soil = min(plug_node_idx, n_s - 1)
    q_plug_ult = float(mesh_df.at[idx_plug_soil, "Initial Pressuremeter σ'h (kPa)"]) * 9.0
    plug_bearing_params = {"model_type": "Hyperbolic (Chin-Kondner)", "q_ult": q_plug_ult, "k_b": q_plug_ult / 0.015}

    low_w, high_w = 0.0, 0.25
    for _ in range(65):
        mid_w = 0.5 * (low_w + high_w)
        w_curr = mid_w
        P_curr = target_P0
        for idx in range(n_s):
            if idx == plug_node_idx and A_constr > 0 and w_curr > 0:
                q_p_mob = calc_base_pressure(w_curr, plug_bearing_params)
                Q_p_est = min(q_p_mob * A_constr, f_in_below_max)
                P_curr = max(P_curr - Q_p_est, 0.0)

            dz_s = max(depths[idx + 1] - depths[idx], 0.01)
            sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
            t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
            t_r = sig_h * np.tan(np.radians(mesh_df.at[idx, "Residual Friction δ_res (°)"]))
            w_p = mesh_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
            w_r = mesh_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

            w_bot_est = max(w_curr - (P_curr * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_curr + w_bot_est)
            tm, _ = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff = U_out * dz_s * tm

            P_next = max(P_curr - ff, 0.0)
            P_avg = 0.5 * (P_curr + P_next)
            w_curr = max(w_curr - (P_avg * dz_s) / (E * A_wall), 0.0)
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
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    w_total_node.put(0, 0.5 * (low_w + high_w))
    P_node.put(0, target_P0)
    Q_plug_actual = 0.0

    for idx in range(n_s):
        P_entering = float(P_node.item(idx))
        if idx == plug_node_idx and A_constr > 0 and w_total_node[idx] > 0 and P_entering > 0:
            q_p_mob = calc_base_pressure(float(w_total_node.item(idx)), plug_bearing_params)
            Q_plug_actual = min(q_p_mob * A_constr, f_in_below_max, P_entering)
            P_entering = max(P_entering - Q_plug_actual, 0.0)

        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(mesh_df.at[idx, "Residual Friction δ_res (°)"]))
        w_p = mesh_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = mesh_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0

        if P_entering <= 1e-6:
            tm, st_txt = 0.0, "No Displacement"
            ff = 0.0
            P_node[idx + 1] = 0.0
            dw_el = 0.0
            w_total_node[idx + 1] = 0.0
        else:
            w_bot_est = max(w_total_node[idx] - (P_entering * dz_s) / (E * A_wall), 0.0)
            w_mid = 0.5 * (w_total_node[idx] + w_bot_est)
            tm, st_txt = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff_max = U_out * dz_s * tm
            ff = min(P_entering, ff_max)
            if ff < ff_max:
                tm = ff / (U_out * dz_s)
            P_node[idx + 1] = max(P_entering - ff, 0.0)
            P_avg = 0.5 * (P_entering + P_node[idx + 1])
            dw_el = (P_avg * dz_s) / (E * A_wall)
            w_total_node[idx + 1] = max(w_total_node[idx] - dw_el, 0.0)

        t_peak_seg[idx] = t_p
        t_res_seg[idx] = t_r
        t_mob_seg[idx] = tm
        F_out_seg[idx] = ff
        dw_elastic_seg[idx] = dw_el
        state_seg[idx] = st_txt

    w_elastic_node = np.append(np.cumsum(dw_elastic_seg[::-1])[::-1], 0.0)
    w_fric_node = np.maximum(w_total_node - w_elastic_node, 0.0)
    cum_fric_seg = np.cumsum(F_out_seg)

    return {
        "depths": depths,
        "w_total": w_total_node,
        "w_elastic": w_elastic_node,
        "w_fric": w_fric_node,
        "P_node": P_node,
        "t_peak": t_peak_seg,
        "t_res": t_res_seg,
        "t_mob": t_mob_seg,
        "F_out": F_out_seg,
