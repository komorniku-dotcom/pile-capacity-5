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
        "cum_fric": cum_fric_seg,
        "dw_el": dw_elastic_seg,
        "state": state_seg,
        "Q_base_wall": 0.0,
        "Q_plug": Q_plug_actual,
        "plug_mode": f"Partial Load (Q_plug={Q_plug_actual:.1f} kN, w_base=0)",
    }

 
def find_max_constricted_zero_base(mesh_df, plug_node_idx, E, D_out, t_wall, D_open, z_plug):
    D_in, D_open_eff, A_gross, A_inner, A_wall, A_constr, U_out, U_in, _ = get_constricted_geometry(D_out, t_wall, D_open)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()
    max_possible_P = 0.0
    for idx in range(len(mesh_df)):
        dz_s = max(depths[idx + 1] - depths[idx], 0.01)
        sig_h = mesh_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[idx, "Peak Friction δ_peak (°)"]))
        max_possible_P += (U_out + U_in) * dz_s * t_p

    if max_possible_P <= 0:
        return 0.0

    low_P, high_P = 0.0, max_possible_P * 1.2
    for _ in range(60):
        mid_P = 0.5 * (low_P + high_P)
        res = run_constricted_partial(mesh_df, plug_node_idx, E, D_out, t_wall, D_open, z_plug, mid_P)
        if float(res["P_node"].item(-1)) <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P
    return low_P


def run_constricted_from_base(
    mesh_df, plug_node_idx, E, D_out, t_wall, D_open, z_plug, base_params, w_base_m
):
    D_in, D_open_eff, A_gross, A_inner, A_wall, A_constr, U_out, U_in, _ = get_constricted_geometry(D_out, t_wall, D_open)
    n_s = len(mesh_df)
    depths = [0.0] + mesh_df["Bottom Depth (m)"].tolist()

    w_total_node = np.zeros(n_s + 1)
    w_elastic_node = np.zeros(n_s + 1)
    P_node = np.zeros(n_s + 1)

    t_peak_seg = np.zeros(n_s)
    t_res_seg = np.zeros(n_s)
    t_mob_seg = np.zeros(n_s)
    F_out_seg = np.zeros(n_s)
    dw_elastic_seg = np.zeros(n_s)
    state_seg = [""] * n_s

    q_b_toe = calc_base_pressure(w_base_m, base_params)
    Q_base_wall = q_b_toe * A_wall
    Q_base_inner_soil = q_b_toe * A_inner

    w_total_node[n_s] = w_base_m
    w_elastic_node[n_s] = 0.0
    P_node[n_s] = Q_base_wall

    F_inner_below = 0.0

    for i in range(n_s - 1, plug_node_idx - 1, -1):
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[i, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(mesh_df.at[i, "Residual Friction δ_res (°)"]))
        w_p = mesh_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = mesh_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        w_top_est = w_total_node[i + 1] + (P_node[i + 1] * dz) / (E * A_wall)
        w_mid = 0.5 * (w_total_node[i + 1] + w_top_est)

        t_mob, state = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        F_out = U_out * dz * t_mob
        F_in = U_in * dz * t_mob
        F_inner_below += F_in

        P_node[i] = P_node[i + 1] + F_out
        P_mean = 0.5 * (P_node[i] + P_node[i + 1])

        dw_el = (P_mean * dz) / (E * A_wall)
        dw_elastic_seg[i] = dw_el
        w_elastic_node[i] = w_elastic_node[i + 1] + dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el

        t_peak_seg[i] = t_p
        t_res_seg[i] = t_r
        t_mob_seg[i] = t_mob
        F_out_seg[i] = F_out
        state_seg[i] = state

    w_at_plug = float(w_total_node.item(plug_node_idx))
    idx_plug_soil = min(plug_node_idx, n_s - 1)
    q_plug_ult = float(mesh_df.at[idx_plug_soil, "Initial Pressuremeter σ'h (kPa)"]) * 9.0
    plug_bearing_params = {"model_type": "Hyperbolic (Chin-Kondner)", "q_ult": q_plug_ult, "k_b": q_plug_ult / 0.015}

    q_plug_mob = calc_base_pressure(w_at_plug, plug_bearing_params)
    Q_plug_bearing = q_plug_mob * A_constr
    Q_core_capacity = F_inner_below + Q_base_inner_soil

    if A_constr <= 1e-6:
        Q_plug = 0.0
        plug_mode = "No Constriction (Open Pipe)"
    elif Q_plug_bearing <= Q_core_capacity:
        Q_plug = Q_plug_bearing
        plug_mode = f"Plugged / Core Locked at z={z_plug:.1f}m (Q_plug={Q_plug:.1f} kN)"
    else:
        Q_plug = Q_core_capacity
        plug_mode = f"Core Slip Through Constriction (Capped at {Q_plug:.1f} kN)"

    P_just_above_plug = float(P_node.item(plug_node_idx)) + Q_plug

    for i in range(plug_node_idx - 1, -1, -1):
        P_below_seg = P_just_above_plug if i == plug_node_idx - 1 else float(P_node.item(i + 1))
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(mesh_df.at[i, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(mesh_df.at[i, "Residual Friction δ_res (°)"]))
        w_p = mesh_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = mesh_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        w_top_est = w_total_node[i + 1] + (P_below_seg * dz) / (E * A_wall)
        w_mid = 0.5 * (w_total_node[i + 1] + w_top_est)

        t_mob, state = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
        F_out = U_out * dz * t_mob

        P_node[i] = P_below_seg + F_out
        P_mean = 0.5 * (P_node[i] + P_below_seg)

        dw_el = (P_mean * dz) / (E * A_wall)
        dw_elastic_seg[i] = dw_el
        w_elastic_node[i] = w_elastic_node[i + 1] + dw_el
        w_total_node[i] = w_total_node[i + 1] + dw_el

        t_peak_seg[i] = t_p
        t_res_seg[i] = t_r
        t_mob_seg[i] = t_mob
        F_out_seg[i] = F_out
        state_seg[i] = state

    if plug_node_idx == 0:
        P_node.put(0, P_just_above_plug)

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
        "cum_fric": cum_fric_seg,
        "dw_el": dw_elastic_seg,
        "state": state_seg,
        "Q_base_wall": Q_base_wall,
        "Q_plug": Q_plug,
        "plug_mode": plug_mode,
    }



def plot_constricted_cross_section(
    mesh_df, depths, D_out, t_wall, D_open, z_plug, P_node, t_mob_seg, state_seg, Q_base_wall, Q_plug, plug_mode
):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    max_depth = depths[-1]
    D_in = max(D_out - 2.0 * t_wall, 0.0)
    fallback_colors = ("#fdebd0", "#fad7a0", "#f5cba7", "#edbb99", "#e59866", "#d5dbdb")

    for i in range(len(mesh_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        dz = z_bot - z_top
        s_type = str(mesh_df.at[i, "Soil Type"]).strip()
        sig_h = mesh_df.at[i, "Initial Pressuremeter σ'h (kPa)"]

        color = SOIL_COLORS.get(s_type, fallback_colors[i % len(fallback_colors)])
        for key, val in SOIL_COLORS.items():
            if key.lower() in s_type.lower():
                color = val
                break

        rect_soil = patches.Rectangle((-3.0, z_top), 6.0, dz, facecolor=color, edgecolor="white", linewidth=1.0, alpha=0.9)
        ax.add_patch(rect_soil)

        if dz >= 0.45:
            z_mid = 0.5 * (z_top + z_bot)
            ax.text(-2.85, z_mid, f"{s_type}\nσ'h = {sig_h:.0f} kPa", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#2c3e50")
            ax.text(2.85, z_mid, f"τ = {t_mob_seg.item(i):.1f} kPa\n[{state_seg[i]}]", va="center", ha="right", fontsize=7.6, color="#1a5276")

    outer_half_w = 0.54
    wall_vis_w = max(0.08, outer_half_w * (2.0 * t_wall / max(D_out, 0.1)))
    inner_half_w = max(outer_half_w - wall_vis_w, 0.14)

    # Inner soil column
    rect_inner = patches.Rectangle((-inner_half_w, 0.0), inner_half_w * 2, max_depth, facecolor="#f4f6f7", edgecolor="none", zorder=4)
    ax.add_patch(rect_inner)

    if z_plug > 0 and z_plug < max_depth:
        rect_trapped = patches.Rectangle(
            (-inner_half_w, z_plug), inner_half_w * 2, max_depth - z_plug, facecolor="#d5dbdb", alpha=0.75, zorder=5
        )
        ax.add_patch(rect_trapped)
        ax.text(
            0,
            z_plug + 0.52 * (max_depth - z_plug),
            f"Trapped Soil Core\nQ_plug = {Q_plug:.1f} kN",
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="bold",
            color="#1b2631",
            zorder=7,
        )

    # Outer hollow pile walls
    rect_left = patches.Rectangle((-outer_half_w, 0.0), wall_vis_w, max_depth, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6)
    rect_right = patches.Rectangle((inner_half_w, 0.0), wall_vis_w, max_depth, facecolor="#566573", edgecolor="#1c2833", linewidth=1.5, zorder=6)
    ax.add_patch(rect_left)
    ax.add_patch(rect_right)

    # Partial constriction ring at z = z_plug
    open_half_w = inner_half_w * (D_open / max(D_in, 1e-4)) if D_in > 0 else 0.0
    ring_vis_w = max(inner_half_w - open_half_w, 0.0)
    ring_h = max(max_depth * 0.032, 0.22)
    if ring_vis_w > 0.005:
        ring_l = patches.Rectangle(
            (-inner_half_w, z_plug - 0.5 * ring_h), ring_vis_w, ring_h, facecolor="#d35400", edgecolor="#1c2833", linewidth=1.3, zorder=8
        )
        ring_r = patches.Rectangle(
            (open_half_w, z_plug - 0.5 * ring_h), ring_vis_w, ring_h, facecolor="#d35400", edgecolor="#1c2833", linewidth=1.3, zorder=8
        )
        ax.add_patch(ring_l)
        ax.add_patch(ring_r)
        ax.text(
            0,
            z_plug - ring_h * 0.95,
            f"Constriction z={z_plug:.1f}m (D_open={D_open:.2f}m)",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
            color="#a04000",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#d35400", alpha=0.9),
            zorder=9,
        )

    p_head_val = float(P_node.item(0))
    ax.annotate(
        f"P0 = {p_head_val:,.0f} kN ↓",
        xy=(0, 0.0),
        xytext=(0, -max_depth * 0.13),
        ha="center",
        va="bottom",
        fontsize=9.5,
        fontweight="bold",
        color="#c0392b",
        arrowprops=dict(facecolor="#c0392b", edgecolor="#c0392b", width=2.5, headwidth=8),
    )

    ax.annotate(
        f"Q_wall_toe = {Q_base_wall:,.0f} kN | Q_plug = {Q_plug:,.0f} kN",
        xy=(0, max_depth),
        xytext=(0, max_depth + max_depth * 0.13),
        ha="center",
        va="top",
        fontsize=8.2,
        fontweight="bold",
        color="#117864",
        arrowprops=dict(facecolor="#117864", edgecolor="#117864", width=2.0, headwidth=7),
    )

    ax.set_xlim(-3.0, 3.0)
    ax.set_ylim(max_depth + max_depth * 0.18, -max_depth * 0.18)
    ax.set_xticks([])
    ax.set_ylabel("Depth (m)", fontname="Times New Roman")
    ax.set_title(
        f"Hollow Pile with Partial Constriction (D_out={D_out}m, t={t_wall*1000:.0f}mm, D_open={D_open:.2f}m)",
        fontsize=9.8,
        fontweight="bold",
        fontname="Times New Roman",
    )

    plt.tight_layout()
    return fig


def build_preset_df(preset_name, f_peak, f_res):
    cols = (
        "Bottom Depth (m)",
        "Soil Type",
        "Initial Pressuremeter σ'h (kPa)",
        "Peak Friction δ_peak (°)",
        "Peak Disp w_peak (mm)",
        "Residual Friction δ_res (°)",
        "Residual Disp w_res (mm)",
    )
    if preset_name == "Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)":
        rows = (
            (1.0, "Fill", 40.0, round(25.0 * f_peak, 1), 4.0, round(24.0 * f_res, 1), 9.0),
            (2.0, "Fill", 45.0, round(25.0 * f_peak, 1), 4.0, round(24.0 * f_res, 1), 9.0),
            (3.0, "Silt", 55.0, round(27.0 * f_peak, 1), 3.5, round(23.0 * f_res, 1), 8.5),
            (4.0, "Silt", 65.0, round(27.0 * f_peak, 1), 3.5, round(23.0 * f_res, 1), 8.5),
            (5.0, "Marl", 85.0, round(29.0 * f_peak, 1), 3.0, round(22.0 * f_res, 1), 9.0),
            (6.0, "Marl", 95.0, round(29.0 * f_peak, 1), 3.0, round(22.0 * f_res, 1), 9.0),
            (7.0, "Clay", 105.0, round(24.0 * f_peak, 1), 3.0, round(16.0 * f_res, 1), 10.0),
            (8.0, "Dense Sand", 130.0, round(35.8 * f_peak, 1), 2.0, round(30.1 * f_res, 1), 6.0),
            (9.0, "Dense Sand", 145.0, round(35.8 * f_peak, 1), 2.0, round(30.1 * f_res, 1), 6.0),
            (10.0, "Dense Sand", 160.0, round(35.8 * f_peak, 1), 2.0, round(30.1 * f_res, 1), 6.0),
        )
        return pd.DataFrame.from_records(rows, columns=cols)

    params = {
        "Dense Sand": (80.0, 10.0, 35.8, 2.0, 30.1, 6.0),
        "Loose Sand": (50.0, 5.0, 28.0, 3.5, 26.5, 8.0),
        "Marl": (75.0, 8.0, 29.0, 3.0, 22.0, 9.0),
        "Silt": (55.0, 6.0, 27.0, 3.5, 23.0, 8.5),
        "Clay": (60.0, 5.0, 24.0, 3.0, 16.0, 10.0),
    }
    s0, ds, dp, wp, dr, wr = params.get(preset_name)
    rows = tuple(
        (float(i + 1), preset_name, s0 + i * ds, round(dp * f_peak, 1), wp, round(dr * f_res, 1), wr)
        for i in range(10)
    )
    return pd.DataFrame.from_records(rows, columns=cols)


st.sidebar.header("1. Hollow Pile Geometry & Material")
pile_mat = st.sidebar.selectbox("Pile Material", ("Steel Pipe", "Spun Concrete", "HDPE Pipe", "Composite / Custom"))
mat_props = {
    "Steel Pipe": (210000000, 0.67, 0.76),
    "Spun Concrete": (35000000, 1.0, 1.0),
    "HDPE Pipe": (1500000, 0.45, 0.55),
    "Composite / Custom": (50000000, 1.0, 1.0),
}
default_E, f_peak, f_res = mat_props.get(pile_mat)
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)

D_out = st.sidebar.number_input("Outer Diameter D_out (m)", min_value=0.2, max_value=3.0, value=0.6, step=0.05)
t_wall_mm = st.sidebar.number_input("Wall Thickness t_wall (mm)", min_value=2.0, max_value=500.0, value=16.0, step=1.0)
t_wall = t_wall_mm / 1000.0
L_pile = st.sidebar.number_input("Pile Length L (m)", min_value=1.0, max_value=100.0, value=10.0, step=0.5)

D_in_raw = max(D_out - 2.0 * t_wall, 0.01)

st.sidebar.markdown("---")
st.sidebar.header("2. Partial Internal Constriction (Single Depth)")
z_plug = st.sidebar.number_input(
    "Constriction Depth z_plug (m from head):",
    min_value=0.0,
    max_value=float(L_pile),
    value=round(float(L_pile) * 0.6, 2),
    step=0.5,
)
D_open = st.sidebar.number_input(
    f"Open Inner Diameter at Constriction D_open (m, max D_in={D_in_raw:.3f}m):",
    min_value=0.0,
    max_value=float(round(D_in_raw, 4)),
    value=round(float(D_in_raw) * 0.5, 3),
    step=0.02,
)

D_in, D_open_eff, A_gross, A_inner, A_wall, A_constr, U_out, U_in, occ_ratio = get_constricted_geometry(D_out, t_wall, D_open)
st.sidebar.caption(
    f"D_in = {D_in:.3f} m | A_wall = {A_wall:.4f} m² | A_constr = {A_constr:.4f} m² ({occ_ratio:.1f}% inner area)"
)

soil_preset = st.sidebar.selectbox(
    "Soil Profile Preset",
    ("Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)", "Dense Sand", "Loose Sand", "Clay", "Marl", "Silt"),
)
default_layers = build_preset_df(soil_preset, f_peak, f_res)
default_layers["Bottom Depth (m)"] = (default_layers["Bottom Depth (m)"] * (L_pile / 10.0)).round(2)

st.sidebar.markdown("---")
st.sidebar.header("3. End-Bearing Curve & Max Load")
P_max_user = st.sidebar.number_input("Max Load for Simulation P_max (kN):", min_value=200.0, max_value=100000.0, value=4500.0, step=250.0)
base_model_type = st.sidebar.selectbox(
    "Toe End-Bearing Curve Type",
    ("Hyperbolic (Chin-Kondner)", "Parabolic (Power Law)", "Free Table (Manual Input)"),
)

base_params = {"model_type": base_model_type}
if base_model_type == "Hyperbolic (Chin-Kondner)":
    base_params["q_ult"] = st.sidebar.number_input("Ultimate Toe Bearing q_ult (kPa)", value=3500.0, step=250.0)
    base_params["k_b"] = st.sidebar.number_input("Initial Toe Stiffness k_b (kPa/m)", value=180000.0, step=10000.0)
elif base_model_type == "Parabolic (Power Law)":
    base_params["q_ult"] = st.sidebar.number_input("Ultimate Toe Bearing q_ult (kPa)", value=3500.0, step=250.0)
    base_params["w_ult"] = st.sidebar.number_input("Displacement at q_ult (mm)", value=50.0, step=5.0) / 1000.0
elif base_model_type == "Parabolic (Power Law)":
    base_params["q_ult"] = st.sidebar.number_input("Ultimate Toe Bearing q_ult (kPa)", value=3500.0, step=250.0)
    base_params["w_ult"] = st.sidebar.number_input("Displacement at q_ult (mm)", value=50.0, step=5.0) / 1000.0
    base_params["n_exp"] = st.sidebar.slider("Parabola Exponent n", 0.2, 1.0, 0.5, 0.05)
else:
    st.sidebar.markdown("**Toe Bearing Table (w_base vs q_base):**")
    default_base_tbl = pd.DataFrame.from_records(
        ((0.0, 0.0), (5.0, 900.0), (15.0, 2000.0), (30.0, 2900.0), (50.0, 3500.0), (80.0, 3800.0)),
        columns=("w_base (mm)", "q_base (kPa)"),
    )
    edited_base_tbl = st.sidebar.data_editor(default_base_tbl, num_rows="dynamic", hide_index=True)
    clean_bt = edited_base_tbl.dropna().sort_values(by="w_base (mm)")
    base_params["w_arr"] = (clean_bt["w_base (mm)"].values / 1000.0).tolist()
    base_params["q_arr"] = clean_bt["q_base (kPa)"].values.tolist()

st.subheader("1. Soil Layers Input Table (Editable)")
edited_df = st.data_editor(
    default_layers,
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    column_config={
        "Soil Type": st.column_config.SelectboxColumn("Soil Type", options=list(SOIL_COLORS.keys()), required=True)
    },
)

with st.expander("Optional: Field Load Test Data for Comparison on Graph"):
    field_rows = ((0.0, 0.0), (450.0, 1.8), (900.0, 4.3), (1400.0, 9.1), (1900.0, 18.5))
    field_test_df = st.data_editor(
        pd.DataFrame.from_records(field_rows, columns=("Measured Load P0 (kN)", "Measured Settlement w0 (mm)")),
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
    )

layers_df = (
    edited_df.dropna(subset=["Bottom Depth (m)", "Initial Pressuremeter σ'h (kPa)"])
    .sort_values(by="Bottom Depth (m)")
    .reset_index(drop=True)
)

if len(layers_df) > 0:
    mesh_df, plug_node_idx = build_calc_mesh(layers_df, z_plug)

    P_threshold_zero_base = find_max_constricted_zero_base(
        mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug
    )
    P0_list, w0_tot_list, w0_el_list, w0_fr_list, cum_fric_list = [], [], [], [], []
    partial_loads = np.linspace(0.0, min(P_threshold_zero_base, P_max_user), 40) if P_threshold_zero_base > 0 else []

    for p_val in partial_loads:
        res_p = run_constricted_partial(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, p_val)
        P0_list.append(float(res_p["P_node"].item(0)))
        w0_tot_list.append(float(res_p["w_total"].item(0) * 1000.0))
        w0_el_list.append(float(res_p["w_elastic"].item(0) * 1000.0))
        w0_fr_list.append(float(res_p["w_fric"].item(0) * 1000.0))
        cum_fric_list.append(float(res_p["cum_fric"].item(-1)))

    wb_grid = np.linspace(0.0001, 0.08, 220)
    max_model_capacity = max(P0_list) if len(P0_list) > 0 else 0.0
    for wb in wb_grid:
        res_b = run_constricted_from_base(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, base_params, wb)
        p_curr = float(res_b["P_node"].item(0))
        w_curr_mm = float(res_b["w_total"].item(0) * 1000.0)
        max_model_capacity = max(max_model_capacity, p_curr)
        P0_list.append(p_curr)
        w0_tot_list.append(w_curr_mm)
        w0_el_list.append(float(res_b["w_elastic"].item(0) * 1000.0))
        w0_fr_list.append(float(res_b["w_fric"].item(0) * 1000.0))
        cum_fric_list.append(float(res_b["cum_fric"].item(-1)))
        if p_curr >= P_max_user and wb > 0.01:
            break

    st.markdown("---")
    st.subheader("2. Interactive Constricted Hollow Pile Evaluation")

    target_P0 = st.slider(
        "Select Evaluation Head Load P0 (kN):",
        min_value=0.0,
        max_value=float(P_max_user),
        value=min(round(P_threshold_zero_base * 0.7, 1), float(P_max_user)),
        step=25.0,
    )

    if target_P0 <= P_threshold_zero_base:
        eval_res = run_constricted_partial(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, target_P0)
    else:
        low_wb, high_wb = 0.0, 0.08
        for _ in range(55):
            mid_wb = 0.5 * (low_wb + high_wb)
            res_tmp = run_constricted_from_base(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, base_params, mid_wb)
            if float(res_tmp["P_node"].item(0)) < target_P0:
                low_wb = mid_wb
            else:
                high_wb = mid_wb
        eval_res = run_constricted_from_base(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, base_params, 0.5 * (low_wb + high_wb))

    depths = eval_res["depths"]
    w_total_node = eval_res["w_total"]
    w_elastic_node = eval_res["w_elastic"]
    w_fric_node = eval_res["w_fric"]
    P_node = eval_res["P_node"]
    t_peak_seg = eval_res["t_peak"]
    t_res_seg = eval_res["t_res"]
    t_mob_seg = eval_res["t_mob"]
    F_out_seg = eval_res["F_out"]
    dw_elastic_seg = eval_res["dw_el"]
    state_seg = eval_res["state"]
    Q_base_wall_eval = float(eval_res["Q_base_wall"])
    Q_plug_eval = float(eval_res["Q_plug"])
    plug_mode_eval = str(eval_res["plug_mode"])

    p0_eval = float(P_node.item(0))
    w0_tot_eval = float(w_total_node.item(0) * 1000.0)
    w0_el_eval = float(w_elastic_node.item(0) * 1000.0)
    w0_fr_eval = float(w_fric_node.item(0) * 1000.0)
    wall_stress_mpa = (p0_eval / A_wall) / 1000.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Applied Head Load P0", f"{p0_eval:,.1f} kN", f"Wall Stress: {wall_stress_mpa:.1f} MPa")
    m2.metric("Total Head Settlement w0", f"{w0_tot_eval:.2f} mm")
    m3.metric("Constriction Resistance Q_plug", f"{Q_plug_eval:,.1f} kN", f"At z = {z_plug:.1f} m ({occ_ratio:.0f}% blocked)")
    m4.metric("Toe Wall End-Bearing Q_wall", f"{Q_base_wall_eval:,.1f} kN", f"Total Outer Shaft: {np.sum(F_out_seg):,.1f} kN")

    if target_P0 > p0_eval + 5.0:
        st.error(f"כשל גיאוטכני בכלונס החלול: העומס המבוקש ({target_P0:,.0f} kN) עובר את התסבולת המרבית ({max_model_capacity:,.1f} kN).")

    st.info(
        f"Constriction Status: **{plug_mode_eval}** | Elastic Wall Compression = {w0_el_eval:.2f} mm | Soil/Toe Slip = {w0_fr_eval:.2f} mm"
    )

    c_vis, c_curve = st.columns([1.0, 1.45])
    with c_vis:
        fig_soil = plot_constricted_cross_section(
            mesh_df, depths, D_out, t_wall, D_open_eff, z_plug, P_node, t_mob_seg, state_seg, Q_base_wall_eval, Q_plug_eval, plug_mode_eval
        )
        st.pyplot(fig_soil)

    with c_curve:
        fig_ls, ax_a = plt.subplots(figsize=(6.8, 5.2))
        ax_a.plot(w0_tot_list, P0_list, label="Model: Total Settlement (w_total)", color="#1f497d", linewidth=2.4)
        ax_a.plot(w0_el_list, P0_list, "--", label="Model: Elastic Wall Compression (w_elastic)", color="#2e75b6")
        ax_a.plot(w0_fr_list, P0_list, "-.", label="Model: Soil/Toe Slip (w_fric)", color="#e67e22")

        clean_field = field_test_df.dropna()
        if len(clean_field) > 0:
            ax_a.plot(
                clean_field["Measured Settlement w0 (mm)"],
                clean_field["Measured Load P0 (kN)"],
                "o-",
                color="#8e44ad",
                linewidth=1.8,
                markersize=6,
                label="Field Load Test (Measured)",
            )

        ax_a.axhline(P_threshold_zero_base, color="green", linestyle=":", label=f"Zero-Toe-Disp Limit ({P_threshold_zero_base:.0f} kN)")
        ax_a.scatter([w0_tot_eval], [p0_eval], color="red", s=80, zorder=6, label="Current Evaluation Point")
        ax_a.set_ylim(0, max(P_max_user, max_model_capacity) * 1.08)
        ax_a.set_xlim(0, 60)
        ax_a.set_xlabel("Pile Head Settlement w0 (mm)", fontname="Times New Roman")
        ax_a.set_ylabel("Pile Head Load P0 (kN)", fontname="Times New Roman")
        ax_a.set_title("Constricted Hollow Pile Load-Settlement Curve", fontname="Times New Roman", fontweight="bold")
        ax_a.grid(True, linestyle="--", alpha=0.5)
        ax_a.legend(fontsize=8)
        plt.tight_layout()
        st.pyplot(fig_ls)

    st.markdown("---")
    st.subheader("2B. 10-Increment Simulated Load Test (Instrumented Constricted Hollow Pile)")

    col_sim1, _ = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Enter Maximum Load for 10-Step Simulation (kN):",
            min_value=100.0,
            max_value=100000.0,
            value=float(P_max_user),
            step=250.0,
            key="sim_hc_max_input",
        )
    run_10_steps_btn = st.button("Run 10-Step Constricted Hollow Pile Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn or "sim_hc10_df" in st.session_state:
        step_loads = np.linspace(0.0, sim_max_load, 11)
        sim_records = []
        step_profiles = []

        for step_idx, p_req in enumerate(step_loads):
            if p_req <= P_threshold_zero_base:
                res_s = run_constricted_partial(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, p_req)
                failed_step = False
            else:
                low_wb, high_wb = 0.0, 0.08
                for _ in range(55):
                    mid_wb = 0.5 * (low_wb + high_wb)
                    res_tmp = run_constricted_from_base(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, base_params, mid_wb)
                    if float(res_tmp["P_node"].item(0)) < p_req:
                        low_wb = mid_wb
                    else:
                        high_wb = mid_wb
                res_s = run_constricted_from_base(mesh_df, plug_node_idx, E, D_out, t_wall, D_open_eff, z_plug, base_params, 0.5 * (low_wb + high_wb))
                failed_step = p_req > float(res_s["P_node"].item(0)) + 5.0

            p_act = float(res_s["P_node"].item(0))
            wt_mm = float(res_s["w_total"].item(0) * 1000.0)
            we_mm = float(res_s["w_elastic"].item(0) * 1000.0)
            qp_s = float(res_s["Q_plug"])
            qb_s = float(res_s["Q_base_wall"])
            st_msg = "OK (Partial)" if p_req <= P_threshold_zero_base else ("Bearing Failure!" if failed_step else str(res_s["plug_mode"]))

            sim_records.append({
                "Step": step_idx,
                "Target Load (kN)": round(float(p_req), 1),
                "Achieved P0 (kN)": round(p_act, 1),
                "Head w0 (mm)": round(wt_mm, 2),
                "Elastic (mm)": round(we_mm, 2),
                "Q_plug (kN)": round(qp_s, 1),
                "Q_wall_toe (kN)": round(qb_s, 1),
                "Status": st_msg,
            })

            if not failed_step:
                step_profiles.append({
                    "step": step_idx,
                    "P0": p_act,
                    "depths": res_s["depths"],
                    "w_mm": res_s["w_total"] * 1000.0,
                    "sigma_wall_kPa": res_s["P_node"] / A_wall,
                    "P_kN": res_s["P_node"],
                })

        st.session_state["sim_hc10_df"] = pd.DataFrame(sim_records)
        st.session_state["sim_hc10_profiles"] = step_profiles

        sim_hc10_df = st.session_state["sim_hc10_df"]
        c_tbl10, c_plt10 = st.columns([1.25, 1.15])
        with c_tbl10:
            st.dataframe(sim_hc10_df, use_container_width=True, hide_index=True)

        with c_plt10:
            fig_10, ax_10 = plt.subplots(figsize=(6.2, 4.5))
            ax_10.plot(P0_list, w0_tot_list, color="#aeb6bf", linestyle="--", linewidth=1.5, label="Continuous Model Curve")
            ax_10.plot(
                sim_hc10_df["Achieved P0 (kN)"],
                sim_hc10_df["Head w0 (mm)"],
                "s-",
                color="#d35400",
                linewidth=2.2,
                markersize=7,
                label="10-Step Simulated Test",
            )
            ax_10.set_xlabel("Pile Head Load P0 (kN)", fontname="Times New Roman")
            ax_10.set_ylabel("Pile Head Settlement w0 (mm)", fontname="Times New Roman")
            ax_10.set_title("10-Step Simulated Constricted Pile Test", fontname="Times New Roman", fontweight="bold")
            ax_10.grid(True, linestyle="--", alpha=0.5)
            ax_10.legend(fontsize=8.5)
            plt.tight_layout()
            st.pyplot(fig_10)
            fig_10_for_excel = fig_10

        if len(step_profiles) > 0:
            st.markdown("#### Depth Profiles Across Pre-Failure Load Steps (Showing Jump at z_plug)")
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
                if 0 < z_plug < L_pile:
                    ax_10w.axhline(z_plug, color="#d35400", linestyle=":", linewidth=1.3, label=f"Constriction z={z_plug:.1f}m")
                ax_10w.invert_yaxis()
                ax_10w.set_xlabel("Axial Displacement w(z) [mm]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10w.set_title("Axial Displacement Along Pile & Toe", fontweight="bold", fontname="Times New Roman")
                ax_10w.grid(True, linestyle="--", alpha=0.5)
                ax_10w.legend(fontsize=7.5, loc="lower right")
                plt.tight_layout()
                st.pyplot(fig_10w)
                fig_10w_for_excel = fig_10w

            with col_10s:
                fig_10s, ax_10s = plt.subplots(figsize=(6.2, 5.2))
                for idx_p, prof in enumerate(step_profiles):
                    ax_10s.plot(
                        prof["sigma_wall_kPa"],
                        prof["depths"],
                        marker="^",
                        markersize=4.5,
                        linewidth=1.8,
                        color=cmap_steps(idx_p),
                        label=f"Step {prof['step']}: P0={prof['P0']:.0f} kN",
                    )
                if 0 < z_plug < L_pile:
                    ax_10s.axhline(z_plug, color="#d35400", linestyle=":", linewidth=1.3, label=f"Constriction z={z_plug:.1f}m")
                ax_10s.invert_yaxis()
                ax_10s.set_xlabel("Wall Compressive Stress σ_wall(z) = P(z)/A_wall [kPa]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_ylabel("Depth z [m]", fontweight="bold", fontname="Times New Roman")
                ax_10s.set_title("Wall Compressive Stress Along Pile & Toe", fontweight="bold", fontname="Times New Roman")
                ax_10s.grid(True, linestyle="--", alpha=0.5)
                ax_10s.legend(fontsize=7.5, loc="lower right")
                plt.tight_layout()
                st.pyplot(fig_10s)
                fig_10s_for_excel = fig_10s

    st.subheader("3. Combined Depth Profile: Wall Axial Load P(z) & Settlement w(z)")
    fig_comb, ax_load = plt.subplots(figsize=(10.5, 5.2))

    for i in range(len(mesh_df)):
        z_top, z_bot = depths[i], depths[i + 1]
        s_type = str(mesh_df.at[i, "Soil Type"]).strip()
        bg_col = SOIL_COLORS.get(s_type, "#f2f4f4")
        ax_load.axhspan(z_top, z_bot, facecolor=bg_col, alpha=0.35)
        if z_bot - z_top >= 0.45:
            ax_load.text(
                max(float(P_node.item(0)) * 0.02, 5.0),
                0.5 * (z_top + z_bot),
                f"{s_type} (τ_out={t_mob_seg.item(i):.1f} kPa)",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#2c3e50",
                alpha=0.85,
            )

    if 0 < z_plug < depths[-1]:
        ax_load.axhline(z_plug, color="#d35400", linestyle="--", linewidth=1.6, label=f"Partial Constriction at z={z_plug:.1f}m (Q_plug={Q_plug_eval:.1f} kN)")

    line1 = ax_load.plot(P_node, depths, marker="^", markersize=7, linewidth=2.6, color="#c0392b", label="Wall Axial Load P(z) [kN]")
    ax_load.set_xlabel("Wall Axial Load Along Pile P(z) [kN]", color="#c0392b", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_load.tick_params(axis="x", labelcolor="#c0392b")
    ax_load.set_ylabel("Depth z [m]", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_load.set_ylim(depths[-1], 0.0)
    ax_load.set_xlim(0.0, max(float(P_node.item(0)) * 1.15, 50.0))
    ax_load.grid(True, linestyle="--", alpha=0.45)

    ax_disp = ax_load.twiny()
    line2 = ax_disp.plot(
        w_total_node * 1000.0, depths, marker="o", markersize=6, linestyle="-.", linewidth=2.4, color="#1f497d", label="Axial Settlement w(z) [mm]"
    )
    ax_disp.set_xlabel("Axial Settlement Along Pile w(z) [mm]", color="#1f497d", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_disp.tick_params(axis="x", labelcolor="#1f497d")
    ax_disp.set_xlim(0.0, max(float(w_total_node.item(0)) * 1000.0 * 1.15, 1.0))

    ax_load.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9.0)
    ax_load.set_title(
        f"Constricted Hollow Pile Load Transfer & Settlement (P0 = {p0_eval:,.1f} kN | Q_plug = {Q_plug_eval:,.1f} kN | w0 = {w0_tot_eval:.2f} mm)",
        fontsize=10.8,
        fontweight="bold",
        fontname="Times New Roman",
        pad=14,
    )
    plt.tight_layout()
    st.pyplot(fig_comb)

    st.markdown("---")
    st.subheader("4. Direct Shear Curves (τ - Δx) & Current Segment Operating Points")
    fig_ds, ax_ds = plt.subplots(figsize=(10.5, 5.2))
    cmap = plt.get_cmap("tab10")

    max_w_plot = max(
        float(mesh_df["Residual Disp w_res (mm)"].max()) * 1.4,
        float(np.max(w_total_node) * 1000.0 * 1.1),
        12.0,
    )
    w_grid_mm = np.linspace(0.0, max_w_plot, 250)

    for i in range(len(mesh_df)):
        s_type = str(mesh_df.at[i, "Soil Type"]).strip()
        z_top, z_bot = depths[i], depths[i + 1]
        t_p = float(t_peak_seg.item(i))
        t_r = float(t_res_seg.item(i))
        w_p = float(mesh_df.at[i, "Peak Disp w_peak (mm)"]) / 1000.0
        w_r = float(mesh_df.at[i, "Residual Disp w_res (mm)"]) / 1000.0

        tau_curve = [calc_shear_stress(wm / 1000.0, t_p, t_r, w_p, w_r).__getitem__(0) for wm in w_grid_mm]
        line_col = cmap(i % 10)
        lbl = f"S{i+1}: {s_type} ({z_top:.1f}-{z_bot:.1f}m) | τ_mob={t_mob_seg.item(i):.1f} kPa"
        ax_ds.plot(w_grid_mm, tau_curve, color=line_col, linewidth=2.0, label=lbl)

        w_op_mm = 0.5 * (float(w_total_node.item(i)) + float(w_total_node.item(i + 1))) * 1000.0
        t_op = float(t_mob_seg.item(i))
        ax_ds.scatter([w_op_mm], [t_op], color="red", edgecolor="black", s=65, zorder=6)

    ax_ds.scatter([], [], color="red", edgecolor="black", s=65, label="Current Operating Point (Segment Mid-Depth)")
    ax_ds.set_xlabel("Interface Shear Displacement Δx [mm]", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_ds.set_ylabel("Mobilized Shear Stress τ [kPa]", fontweight="bold", fontsize=10.5, fontname="Times New Roman")
    ax_ds.set_title("Direct Shear Stress-Displacement Curves by Segment", fontsize=11.5, fontweight="bold", fontname="Times New Roman")
    ax_ds.set_xlim(0.0, max_w_plot)
    ax_ds.set_ylim(bottom=0.0)
    ax_ds.grid(True, linestyle="--", alpha=0.45)
    ax_ds.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", fontsize=8.5, frameon=True)
    plt.tight_layout()
    st.pyplot(fig_ds)

    st.markdown("---")
    st.subheader("5. Export Full Constricted Hollow Pile Report to Excel (Print-Ready)")

    excel_buffer = io.BytesIO()
    with pd.ExcelWriter(excel_buffer, engine="xlsxwriter") as writer:

        workbook = writer.book

        summary_rows = (
            ("Analysis Mode", "Hollow Pile - Compression with Partial Internal Constriction"),
            ("Pile Material", pile_mat),
            ("Elastic Modulus E (kPa)", f"{E:,.0f}"),
            ("Outer Diameter D_out (m)", f"{D_out:.3f}"),
            ("Wall Thickness t_wall (mm)", f"{t_wall_mm:.1f}"),
            ("Inner Diameter D_in (m)", f"{D_in:.3f}"),
            ("Annular Wall Area A_wall (m²)", f"{A_wall:.4f}"),
            ("Constriction Depth z_plug (m)", f"{z_plug:.2f}"),
            ("Open Inner Diameter D_open (m)", f"{D_open_eff:.3f}"),
            ("Constriction Bearing Area A_constr (m²)", f"{A_constr:.4f} ({occ_ratio:.1f}%)"),
            ("Active Constriction Mode", plug_mode_eval),
            ("Applied Head Load P0 (kN)", f"{p0_eval:,.1f}"),
            ("Total Head Settlement w0 (mm)", f"{w0_tot_eval:.2f}"),
            ("Constriction Resistance Q_plug (kN)", f"{Q_plug_eval:,.1f}"),
            ("Toe Wall End-Bearing Q_wall (kN)", f"{Q_base_wall_eval:,.1f}"),
            ("Outer Shaft Friction Sum (kN)", f"{np.sum(F_out_seg):,.1f}"),
        )
        summary_df = pd.DataFrame.from_records(summary_rows, columns=("Parameter", "Value"))
        summary_df.to_excel(writer, sheet_name="Summary & Results", startrow=2, index=False)

        export_layers_df = pd.DataFrame({
            "Segment": range(1, len(mesh_df) + 1),
            "Soil Type": mesh_df["Soil Type"],
            "Depth (m)": [f"{depths[i]:.2f} - {depths[i+1]:.2f}" for i in range(len(mesh_df))],
            "Settlement (mm)": w_total_node[:-1] * 1000.0,
            "Elastic Comp. (mm)": dw_elastic_seg * 1000.0,
            "Mobilized Shear (kPa)": t_mob_seg,
            "Outer Friction (kN)": F_out_seg,
            "Wall Load at Top (kN)": P_node[:-1],
            "Wall Stress (MPa)": (P_node[:-1] / A_wall) / 1000.0,
            "State": state_seg,
        })
        export_layers_df.to_excel(writer, sheet_name="Summary & Results", startrow=21, index=False)

        ws_res = writer.sheets["Summary & Results"]
        prof_fmt = workbook.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
        title_fmt = workbook.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

        ws_res.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_res.write(1, 0, "Hollow Compression Pile with Partial Constriction Report", title_fmt)
        ws_res.set_column("A:B", 34)
        ws_res.set_column("C:J", 16)
        ws_res.set_landscape()
        ws_res.fit_to_pages(1, 0)

        layers_df.to_excel(writer, sheet_name="Soil Input Data", startrow=2, index=False)
        ws_in = writer.sheets["Soil Input Data"]
        ws_in.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_in.write(1, 0, "Input Soil Profile & Pressuremeter Parameters", title_fmt)
        ws_in.set_column("A:G", 22)

        curve_df = pd.DataFrame({
            "Head Load P0 (kN)": P0_list,
            "Total Settlement w0 (mm)": w0_tot_list,
            "Elastic Compression (mm)": w0_el_list,
            "Soil/Toe Slip (mm)": w0_fr_list,
            "Cumulative Outer Friction (kN)": cum_fric_list,
        })
        curve_df.to_excel(writer, sheet_name="Load-Settlement Curve", startrow=2, index=False)
        ws_curve = writer.sheets["Load-Settlement Curve"]
        ws_curve.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_curve.write(1, 0, "Calculated Constricted Hollow Pile Load-Settlement Curve", title_fmt)
        ws_curve.set_column("A:E", 24)

        if "sim_hc10_df" in st.session_state:
            st.session_state["sim_hc10_df"].to_excel(writer, sheet_name="10-Step Load Sim", startrow=2, index=False)
            ws_sim = writer.sheets["10-Step Load Sim"]
            ws_sim.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_sim.write(1, 0, "10-Increment Simulated Constricted Hollow Pile Test", title_fmt)
            ws_sim.set_column("A:H", 18)

        if "sim_hc10_profiles" in st.session_state and len(st.session_state["sim_hc10_profiles"]) > 0:
            prof_rows = []
            for prof in st.session_state["sim_hc10_profiles"]:
                for z_val, w_val, sig_val, p_val in zip(prof["depths"], prof["w_mm"], prof["sigma_wall_kPa"], prof["P_kN"]):
                    prof_rows.append({
                        "Step": prof["step"],
                        "Head Load P0 (kN)": round(prof["P0"], 1),
                        "Depth z (m)": round(float(z_val), 2),
                        "Settlement w(z) (mm)": round(float(w_val), 3),
                        "Wall Stress σ_wall(z) (kPa)": round(float(sig_val), 1),
                        "Wall Load P(z) (kN)": round(float(p_val), 1),
                    })
            pd.DataFrame(prof_rows).to_excel(writer, sheet_name="10-Step Depth Profiles", startrow=2, index=False)
            ws_p10 = writer.sheets["10-Step Depth Profiles"]
            ws_p10.write(0, 0, "Prof. Uri Komornik", prof_fmt)
            ws_p10.write(1, 0, "Depth Profiles Across Pre-Failure Steps", title_fmt)
            ws_p10.set_column("A:F", 22)

        ws_charts = workbook.add_worksheet("Engineering Charts")
        ws_charts.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_charts.write(1, 0, "Constricted Hollow Pile Graphical Output (Spaced Layout)", title_fmt)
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
                f"chart_hc_{idx_c}.png",
                {
                    "image_data": img_buf,
                    "x_scale": scale_val,
                    "y_scale": scale_val,
                },
            )

    st.download_button(
        label="Download Full Constricted Hollow Pile Excel Report (.xlsx)",
        data=excel_buffer.getvalue(),
        file_name=f"Hollow_Constricted_Pile_D{D_out}_zplug{z_plug}m.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
