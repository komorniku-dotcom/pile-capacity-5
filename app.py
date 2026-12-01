import io
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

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

    w_total_node.put(0, 0.5 * (low_w + high_w))
    P_node.put(0, target_P0)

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
    q_base = float(P_node.item(-1)) / A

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
        if float(P_node_res.item(-1)) <= 1e-3:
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
    q_base = float(P_node.item(-1)) / A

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


def plot_pile_soil_cross_section(layers_df, depths, D, P_node, t_mob_seg, state_seg, q_base):
    fig, ax = plt.subplots(figsize=(5.6, 6.2))
    max_depth = depths[-1]
    fallback_colors = ("#fdebd0", "#fad7a0", "#f5cba7", "#edbb99", "#e59866", "#d5dbdb")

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
        if float(P_node_res.item(-1)) <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P

    return low_P


if len(layers_df) > 0:
    F_fric_at_zero_base = find_max_friction_load_zero_base(layers_df, E, D)
    P0_list, w0_tot_list, w0_el_list, w0_fr_list, Pbase_list, cum_fric_list = [], [], [], [], [], []
    partial_loads = []

    if F_fric_at_zero_base > 0:
        partial_loads = np.linspace(0.0, min(F_fric_at_zero_base, P_max_user), 40)

    for p_val in partial_loads:
        _, wt, we, wf, Pn, _, _, _, _, cf, _, _, _ = run_pile_model_partial_load(layers_df, E, D, p_val)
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

    st.markdown("---")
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
    fig_soil = plot_pile_soil_cross_section(layers_df, depths, D, P_node, t_mob_seg, state_seg, q_base)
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
    ax_a.set_xlabel("Pile Head Settlement w0 (mm)", fontname="Times New Roman")
    ax_a.set_ylabel("Pile Head Load P0 (kN)", fontname="Times New Roman")
    ax_a.set_title(f"Load-Settlement Curve (0 to {P_max_user:,.0f} kN)", fontname="Times New Roman", fontweight="bold")
    ax_a.grid(True, linestyle="--", alpha=0.5)
    ax_a.legend(fontsize=8)
    plt.tight_layout()
    c_curve.pyplot(fig_ls)

    st.markdown("---")
    st.subheader("2B. 10-Increment Simulated Load Test vs. Field Test (Instrumented Pile)")

    col_sim1, _ = st.columns([1.2, 1.8])
    with col_sim1:
        sim_max_load = st.number_input(
            "Enter Maximum Load for 10-Step Simulation (kN):",
            min_value=50.0,
            max_value=50000.0,
            value=float(P_max_user),
            step=100.0,
            key="sim_max_load_input",
        )
    run_10_steps_btn = st.button("Run 10-Step Load Test Simulation", type="primary")
    fig_10_for_excel = None
    fig_10w_for_excel = None
    fig_10s_for_excel = None

    if run_10_steps_btn or "sim_10_df" in st.session_state:
        A_pile = np.pi * (D ** 2) / 4.0
        step_loads = np.linspace(0.0, sim_max_load, 11)
        sim_records = []
        step_profiles = []

        for step_idx, p_req in enumerate(step_loads):
            if p_req <= F_fric_at_zero_base:
                res_s = run_pile_model_partial_load(layers_df, E, D, p_req)
            else:
                low_wb, high_wb = 0.0, 0.5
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

            d_s = res_s[0]
            wt_s = res_s[1]
            we_s = res_s[2]
            wf_s = res_s[3]
            Pn_s = res_s[4]
            qb_s = res_s[11]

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
                "depths": d_s,
                "w_mm": wt_s * 1000.0,
                "sigma_kPa": Pn_s / A_pile,
                "P_kN": Pn_s,
            })

        st.session_state["sim_10_df"] = pd.DataFrame(sim_records)
