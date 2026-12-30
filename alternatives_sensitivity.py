import io
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import interface_lab_library as ill

st.markdown(
    "<style>html, body, [class*='css'], .stApp { font-family: 'Times New Roman', Times, serif !important; }</style>",
    unsafe_allow_html=True,
)
if hasattr(ill, "init_shared_state"):
    ill.init_shared_state()

ALL_SOIL_OPTIONS = list(getattr(ill, "SOIL_COLORS", {}).keys())
for extra_rock in ("Chalk", "Soft Limestone", "Hard Limestone / Dolomite", "Rock"):
    if extra_rock not in ALL_SOIL_OPTIONS:
        ALL_SOIL_OPTIONS.append(extra_rock)

def _get_soil_params_for_alt(stype, pile_mat="Concrete"):
    if hasattr(ill, "get_interface_params"):
        try:
            dp, wp, dr, wr = ill.get_interface_params(pile_mat, stype)
            return float(dp), float(dr), float(wp), float(wr)
        except Exception:
            pass
    fallback_map = {
        "Dense Sand": (34.0, 29.0, 3.5, 10.0),
        "Loose Sand": (28.0, 24.0, 5.0, 14.0),
        "Sand": (32.0, 28.0, 4.0, 12.0),
        "Clay": (22.0, 15.0, 6.0, 20.0),
        "Marl": (26.0, 19.0, 5.0, 16.0),
        "Silt": (24.0, 18.0, 5.0, 15.0),
        "Fill": (20.0, 16.0, 8.0, 25.0),
        "Kurkar": (38.0, 32.0, 3.0, 10.0),
        "Chalk": (36.0, 30.0, 3.0, 9.0),
        "Soft Limestone": (42.0, 35.0, 2.5, 8.0),
        "Hard Limestone / Dolomite": (48.0, 40.0, 2.0, 6.0),
        "Rock": (45.0, 38.0, 2.0, 7.0),
    }
    return fallback_map.get(stype, (30.0, 25.0, 4.0, 12.0))

def render_soil_profile_widget(key_prefix="alt_sens_soil", default_depth=25.0):
    sk = f"{key_prefix}_df"
    ver_key = f"{key_prefix}_ver"
    if ver_key not in st.session_state:
        st.session_state[ver_key] = 0

    if sk not in st.session_state:
        default_soils = [
            ("Dense Sand" if "Dense Sand" in ALL_SOIL_OPTIONS else ALL_SOIL_OPTIONS[0], 6.0, 60.0),
            ("Clay" if "Clay" in ALL_SOIL_OPTIONS else ALL_SOIL_OPTIONS[0], 14.0, 110.0),
            ("Marl" if "Marl" in ALL_SOIL_OPTIONS else ALL_SOIL_OPTIONS[0], float(default_depth), 180.0),
        ]
        init_rows = []
        for s_name, z_b, sig_h in default_soils:
            dp, dr, wp, wr = _get_soil_params_for_alt(s_name, "Concrete")
            init_rows.append((s_name, z_b, sig_h, dp, dr, wp, wr))

        st.session_state[sk] = pd.DataFrame.from_records(
            init_rows,
            columns=(
                "Soil Type",
                "Bottom Depth (m)",
                "Horizontal Stress sigma'_h (kPa)",
                "Peak Friction Angle delta_peak (deg)",
                "Residual Friction Angle delta_res (deg)",
                "Peak Displacement w_peak (mm)",
                "Residual Displacement w_res (mm)",
            ),
        )

    prev_df = st.session_state[sk].copy().reset_index(drop=True)
    with st.form(f"{key_prefix}_soil_form", clear_on_submit=False):
        edited = st.data_editor(
            prev_df,
            num_rows="dynamic",
            use_container_width=True,
            hide_index=True,
            key=f"{key_prefix}_editor_{st.session_state[ver_key]}",
            column_config={
                "Soil Type": st.column_config.SelectboxColumn("Soil Type", options=tuple(ALL_SOIL_OPTIONS), required=True),
                "Bottom Depth (m)": st.column_config.NumberColumn("Bottom Depth (m)", min_value=0.5, max_value=150.0, step=0.5),
                "Horizontal Stress sigma'_h (kPa)": st.column_config.NumberColumn("Horizontal Stress sigma'_h (kPa)", min_value=0.0, max_value=5000.0, step=5.0),
                "Peak Friction Angle delta_peak (deg)": st.column_config.NumberColumn("Peak Friction Angle delta_peak (deg)", min_value=0.0, max_value=60.0, step=0.5),
                "Residual Friction Angle delta_res (deg)": st.column_config.NumberColumn("Residual Friction Angle delta_res (deg)", min_value=0.0, max_value=60.0, step=0.5),
                "Peak Displacement w_peak (mm)": st.column_config.NumberColumn("Peak Displacement w_peak (mm)", min_value=0.5, max_value=100.0, step=0.5),
                "Residual Displacement w_res (mm)": st.column_config.NumberColumn("Residual Displacement w_res (mm)", min_value=1.0, max_value=200.0, step=1.0),
            },
        )
        apply_soil_btn = st.form_submit_button(
            "Apply Soil Profile & Run Analysis",
            type="primary",
            use_container_width=True,
        )

    if apply_soil_btn:
        edited_clean = edited.copy().reset_index(drop=True)
        for idx in range(len(edited_clean)):
            stype = str(edited_clean.loc[idx, "Soil Type"]).strip()
            if not stype or stype == "None" or stype == "nan":
                stype = ALL_SOIL_OPTIONS[0]
                edited_clean.loc[idx, "Soil Type"] = stype

            is_new_row = idx >= len(prev_df)
            is_type_changed = (not is_new_row) and (stype != str(prev_df.loc[idx, "Soil Type"]).strip())

            if is_new_row or is_type_changed:
                dp, dr, wp, wr = _get_soil_params_for_alt(stype, "Concrete")
                edited_clean.loc[idx, "Peak Friction Angle delta_peak (deg)"] = dp
                edited_clean.loc[idx, "Residual Friction Angle delta_res (deg)"] = dr
                edited_clean.loc[idx, "Peak Displacement w_peak (mm)"] = wp
                edited_clean.loc[idx, "Residual Displacement w_res (mm)"] = wr
                if is_new_row and pd.isna(edited_clean.loc[idx, "Horizontal Stress sigma'_h (kPa)"]):
                    edited_clean.loc[idx, "Horizontal Stress sigma'_h (kPa)"] = 150.0

        st.session_state[sk] = edited_clean
        st.session_state[ver_key] += 1
        st.rerun()

    return st.session_state[sk]


render_comparison_report_builder = getattr(ill, "render_comparison_report_builder", lambda **kwargs: None)
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]
st.markdown(
    """
    <style>
    .prof-header {
        color: #2e86c1;
        font-size: 36px;
        font-weight: bold;
        text-align: center;
        line-height: 1.15;
        margin-bottom: 2px;
    }
    .sub-title {
        color: #1f497d;
        font-size: 28px;
        font-weight: bold;
        text-align: center;
        line-height: 1.2;
        margin-bottom: 8px;
    }
    </style>
    <div class="prof-header">Prof. Uri Komornik</div>
    <div class="sub-title">Foundation Alternatives Comparison &amp; Parametric Sensitivity Optimization</div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")


def calc_shear_stress(w, t_peak, t_res, w_p, w_r):
    if w <= 1e-9 or t_peak <= 0:
        return 0.0
    if w <= w_p:
        return (t_peak / w_p) * w
    if w <= w_r:
        slope = (t_peak - t_res) / max((w_r - w_p), 1e-6)
        return t_peak - slope * (w - w_p)
    return t_res


def calc_base_load(w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp):
    if w_base_m <= 1e-9:
        return 0.0
    if "Parabolic" in str(base_model_type):
        return float(B_parab) * np.sqrt(w_base_m)
    q_b = w_base_m / ((1.0 / max(float(k_init_hyp), 1.0)) + (w_base_m / max(float(q_ult_hyp), 1.0)))
    return q_b * A


def slice_layers_to_length(raw_layers_df, L_elem):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_bot <= z_prev:
            continue
        if z_prev >= L_elem:
            break
        z_eff_bot = min(z_bot, L_elem)
        row["Bottom Depth (m)"] = z_eff_bot
        rows.append(row)
        z_prev = z_eff_bot
    if len(rows) > 0 and z_prev < L_elem:
        last_row = dict(rows[-1])
        last_row["Bottom Depth (m)"] = float(L_elem)
        rows[-1] = last_row
    return pd.DataFrame(rows)


def run_element_partial_load(layers_df, E, A, U, P_target):
    if len(layers_df) == 0 or P_target <= 1e-6:
        return 0.0, 0.0
    sub_layers = []
    z_prev = 0.0
    for i in range(len(layers_df)):
        z_bot = float(layers_df["Bottom Depth (m)"].iloc[i])
        dz_tot = z_bot - z_prev
        if dz_tot <= 0:
            continue
        n_sub = max(int(np.ceil(dz_tot / 0.25)), 1)
        dz = dz_tot / n_sub
        sig_h = float(layers_df["Horizontal Stress sigma'_h (kPa)"].iloc[i])
        t_peak = sig_h * np.tan(np.radians(float(layers_df["Peak Friction Angle delta_peak (deg)"].iloc[i])))
        t_res = sig_h * np.tan(np.radians(float(layers_df["Residual Friction Angle delta_res (deg)"].iloc[i])))
        w_p = float(layers_df["Peak Displacement w_peak (mm)"].iloc[i]) / 1000.0
        w_r = float(layers_df["Residual Displacement w_res (mm)"].iloc[i]) / 1000.0
        for _ in range(n_sub):
            sub_layers.append({"dz": dz, "t_peak": t_peak, "t_res": t_res, "w_p": w_p, "w_r": w_r})
        z_prev = z_bot

    N = len(sub_layers)
    if N == 0:
        return 0.0, 0.0

    def eval_top_force(w_0):
        P_cur = P_target
        w_top = w_0
        for idx in range(N):
            sl = sub_layers[idx]
            dz = sl["dz"]
            w_mid = max(w_top - (P_cur * dz) / (2.0 * E * A), 0.0)
            tau = calc_shear_stress(w_mid, sl["t_peak"], sl["t_res"], sl["w_p"], sl["w_r"])
            dP = tau * U * dz
            P_bot = P_cur - dP
            if P_bot <= 0.0:
                return 0.0
            P_avg = 0.5 * (P_cur + P_bot)
            w_bot = w_top - (P_avg * dz) / (E * A)
            if w_bot <= 0.0:
                return P_bot
            P_cur = P_bot
            w_top = w_bot
        return P_cur

    w_low, w_high = 0.0, 0.0005
    while eval_top_force(w_high) > 0.0 and w_high < 0.5:
        w_low = w_high
        w_high *= 2.0

    for _ in range(45):
        w_mid_g = 0.5 * (w_low + w_high)
        if eval_top_force(w_mid_g) > 0.0:
            w_low = w_mid_g
        else:
            w_high = w_mid_g

    w_final = 0.5 * (w_low + w_high)
    return P_target, w_final * 1000.0


def run_element_from_base(layers_df, E, A, U, w_base_m, base_model_type, B_parab, q_ult_hyp, k_init_hyp):
    P_base = calc_base_load(w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp)
    P_cur = P_base
    w_bot = w_base_m
    z_prev = 0.0
    sub_layers = []
    for i in range(len(layers_df)):
        z_bot = float(layers_df["Bottom Depth (m)"].iloc[i])
        dz_tot = z_bot - z_prev
        if dz_tot <= 0:
            continue
        n_sub = max(int(np.ceil(dz_tot / 0.25)), 1)
        dz = dz_tot / n_sub
        sig_h = float(layers_df["Horizontal Stress sigma'_h (kPa)"].iloc[i])
        t_peak = sig_h * np.tan(np.radians(float(layers_df["Peak Friction Angle delta_peak (deg)"].iloc[i])))
        t_res = sig_h * np.tan(np.radians(float(layers_df["Residual Friction Angle delta_res (deg)"].iloc[i])))
        w_p = float(layers_df["Peak Displacement w_peak (mm)"].iloc[i]) / 1000.0
        w_r = float(layers_df["Residual Displacement w_res (mm)"].iloc[i]) / 1000.0
        for _ in range(n_sub):
            sub_layers.append({"dz": dz, "t_peak": t_peak, "t_res": t_res, "w_p": w_p, "w_r": w_r})
        z_prev = z_bot

    for sl in reversed(sub_layers):
        dz = sl["dz"]
        w_mid = w_bot + (P_cur * dz) / (2.0 * E * A)
        tau = calc_shear_stress(w_mid, sl["t_peak"], sl["t_res"], sl["w_p"], sl["w_r"])
        dP = tau * U * dz
        P_top = P_cur + dP
        P_avg = 0.5 * (P_cur + P_top)
        w_top = w_bot + (P_avg * dz) / (E * A)
        P_cur = P_top
        w_bot = w_top

    return P_cur, w_bot * 1000.0
def find_max_friction_zero_base(layers_df, E, A, U):
    best_p = 0.0
    for wb in np.linspace(0.00005, 0.030, 80):
        pa, _ = run_element_from_base(layers_df, E, A, U, wb, "Parabolic (B * sqrt(w))", 0.0, 1.0, 1.0)
        if pa > best_p:
            best_p = pa
    return best_p

@st.cache_data(show_spinner=False)
def compute_full_curve(layers_df, E, A, U, P_max, base_model_type, B_parab, q_ult_hyp, k_init_hyp, max_w_mm=50.0):
    f_lim = find_max_friction_zero_base(layers_df, E, A, U)
    p_list, w_list = [0.0], [0.0]

    b_eff = float(B_parab)
    if "Parabolic" in str(base_model_type) and b_eff <= 0.0:
        b_eff = 6000.0 * A

    max_wb_m = max(max_w_mm / 1000.0, 0.05)
    for wb in np.linspace(0.0002, max_wb_m, 70):
        pa, wa = run_element_from_base(layers_df, E, A, U, wb, base_model_type, b_eff, q_ult_hyp, k_init_hyp)
        if wa > w_list[-1]:
            p_list.append(pa)
            w_list.append(wa)
        if pa >= P_max or wa >= max_w_mm:
            break

    return np.array(p_list), np.array(w_list), f_lim
def eval_settlement_at_load(p_arr, w_arr, P_target):
    if len(p_arr) < 2 or P_target <= 0:
        return 0.0, True
    if P_target > float(np.max(p_arr)):
        return np.nan, False
    for i in range(len(p_arr) - 1):
        if p_arr[i] <= P_target <= p_arr[i + 1]:
            dp = p_arr[i + 1] - p_arr[i]
            if dp <= 1e-9:
                return float(w_arr[i]), True
            ratio = (P_target - p_arr[i]) / dp
            return float(w_arr[i] + ratio * (w_arr[i + 1] - w_arr[i])), True
    return float(w_arr[-1]), True


st.subheader("1. Shared Site Soil Profile & Concrete Properties")
full_soil_df = render_soil_profile_widget(key_prefix="alt_sens_soil", default_depth=25.0)

c_m1, c_m2, c_m3 = st.columns(3)
with c_m1:
    E_gpa = st.number_input("Concrete Modulus E (GPa):", min_value=5.0, max_value=60.0, value=30.0, step=1.0)
    E = E_gpa * 1e6
with c_m2:
    base_model_type = st.selectbox("Base Resistance Law:", ("Parabolic (B * sqrt(w))", "Hyperbolic (Chin-Kondner)"))
with c_m3:
    if base_model_type == "Parabolic (B * sqrt(w))":
        B_parab_unit = st.number_input("Unit Base Parameter B / Area (kN/(m²·√m)):", min_value=0.0, max_value=100000.0, value=6000.0, step=250.0)
        q_ult_hyp, k_init_hyp = 5000.0, 150000.0
    else:
        q_ult_hyp = st.number_input("Ultimate Base Pressure q_ult (kPa):", min_value=100.0, max_value=50000.0, value=4500.0, step=250.0)
        k_init_hyp = st.number_input("Initial Base Stiffness k_init (kPa/m):", min_value=5000.0, max_value=2000000.0, value=180000.0, step=10000.0)
        B_parab_unit = 0.0

st.markdown("---")
tab_alt, tab_sens = st.tabs(["Tab 1: Multi-Alternative Comparison", "Tab 2: Parametric Sensitivity Sweep"])

with tab_alt:
    st.subheader("2A. Define Foundation Alternatives & Design Service Load")
    c_srv1, c_srv2 = st.columns(2)
    with c_srv1:
        P_service = st.number_input("Target Service Head Load P_service (kN):", min_value=50.0, max_value=100000.0, value=2500.0, step=100.0)
    with c_srv2:
        P_curve_max = st.number_input("Max Load for Comparison Curves P_max (kN):", min_value=200.0, max_value=150000.0, value=8000.0, step=250.0)

    if "alt_options_df" not in st.session_state:
        st.session_state["alt_options_df"] = pd.DataFrame.from_records(
            (
                ("Alt 1: Pile D=0.6m, L=12m", "Circular Pile", 0.60, 0.00, 12.0),
                ("Alt 2: Pile D=0.8m, L=10m", "Circular Pile", 0.80, 0.00, 10.0),
                ("Alt 3: Pile D=1.0m, L=9m", "Circular Pile", 1.00, 0.00, 9.0),
                ("Alt 4: Barrette 0.8m×2.0m, H=10m", "Rectangular Barrette", 0.80, 2.00, 10.0),
            ),
            columns=("Alternative Name", "Element Type", "D or Width B (m)", "Plan Length Lw (m, Barrette)", "Embedded Length: L or H (m)"),
        )

    st.session_state["alt_options_df"] = st.data_editor(
        st.session_state["alt_options_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="alt_options_editor",
        column_config={
            "Element Type": st.column_config.SelectboxColumn("Element Type", options=("Circular Pile", "Rectangular Barrette"), required=True),
            "D or Width B (m)": st.column_config.NumberColumn("D or Width B (m)", min_value=0.2, max_value=10.0, step=0.05, format="%.2f"),
            "Plan Length Lw (m, Barrette)": st.column_config.NumberColumn("Plan Length Lw (m, Barrette)", min_value=0.0, max_value=15.0, step=0.1, format="%.2f"),
            "Embedded Length: L or H (m)": st.column_config.NumberColumn("Embedded Length: L or H (m)", min_value=1.0, max_value=100.0, step=0.5, format="%.1f"),
        },
    )
    if st.button("Run Foundation Alternatives Comparison", type="primary"):
        opts_df = st.session_state["alt_options_df"].dropna(subset=["Alternative Name", "Element Type"]).copy()
        if len(opts_df) == 0:
            st.warning("Please define at least one foundation alternative.")
        else:
            alt_results = []
            alt_curves = []
            for _, row in opts_df.iterrows():
                name = str(row["Alternative Name"]).strip()
                etype = str(row["Element Type"]).strip()
                dim1 = float(row["D or Width B (m)"])
                dim2 = float(row["Plan Length Lw (m, Barrette)"])
                L_el = float(row.get("Embedded Length: L or H (m)", row.get("Embedded Length L/H (m)", 10.0)))

                if etype == "Circular Pile":
                    A_el = np.pi * (dim1 ** 2) / 4.0
                    U_el = np.pi * dim1
                else:
                    lw_val = max(dim2, 0.3)
                    A_el = dim1 * lw_val
                    U_el = 2.0 * (dim1 + lw_val)
 
                vol_m3 = A_el * L_el
                B_parab_el = B_parab_unit * A_el
                sub_layers = slice_layers_to_length(full_soil_df, L_el)

                p_arr, w_arr, f_lim = compute_full_curve(
                    sub_layers, E, A_el, U_el, P_curve_max, base_model_type, B_parab_el, q_ult_hyp, k_init_hyp
                )
                w_srv, ok_srv = eval_settlement_at_load(p_arr, w_arr, P_service)
                p_ult_est = float(np.max(p_arr)) if len(p_arr) > 0 else 0.0
                eff_vol = p_ult_est / max(vol_m3, 0.01)

                alt_results.append({
                    "Alternative": name,
                    "Type": etype,
                    "Area A (m²)": round(A_el, 3),
                    "Perimeter U (m)": round(U_el, 2),
                    "Concrete Vol. (m³)": round(vol_m3, 2),
                    "Shaft Friction Limit (kN)": round(f_lim, 1),
                    "Total Capacity Q_total (kN)": round(p_ult_est, 1),
                    f"Settlement @ {P_service:,.0f} kN (mm)": round(w_srv, 2) if ok_srv else "Failure!",
                    "Capacity / Vol (kN/m³)": round(eff_vol, 1),
                })
                alt_curves.append({"name": name, "p": p_arr, "w": w_arr})

            st.session_state["alt_comp_table"] = pd.DataFrame(alt_results)
            st.session_state["alt_comp_curves"] = alt_curves

    if "alt_comp_table" in st.session_state:
        comp_df = st.session_state["alt_comp_table"]
        st.markdown("#### Quantitative Comparison & Concrete Volume Efficiency")
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        fig_alt, ax_alt = plt.subplots(figsize=(10.5, 5.2))
        cmap_alt = plt.get_cmap("tab10")
        for idx_c, item in enumerate(st.session_state["alt_comp_curves"]):
            ax_alt.plot(item["w"], item["p"], linewidth=2.4, color=cmap_alt(idx_c % 10), label=item["name"])

        ax_alt.axhline(P_service, color="#c0392b", linestyle="--", linewidth=1.6, label=f"Target Service Load ({P_service:,.0f} kN)")
        ax_alt.set_xlim(0, 50)
        ax_alt.set_ylim(0, P_curve_max * 1.05)
        ax_alt.set_xlabel("Head Settlement w0 (mm)", fontweight="bold", fontname="Times New Roman")
        ax_alt.set_ylabel("Axial Head Load P0 (kN)", fontweight="bold", fontname="Times New Roman")
        ax_alt.set_title("Load-Settlement Comparison Across Foundation Alternatives", fontweight="bold", fontname="Times New Roman")
        ax_alt.grid(True, linestyle="--", alpha=0.5)
        ax_alt.legend(fontsize=9.5, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig_alt)

        alt_img_buf = io.BytesIO()
        fig_alt.savefig(alt_img_buf, format="png", dpi=200, bbox_inches="tight")
        alt_img_buf.seek(0)
        st.session_state["alt_chart_png"] = alt_img_buf.getvalue()
        plt.close(fig_alt)
with tab_sens:
    st.subheader("2B. Parametric Sensitivity Sweep (Element Length or Diameter/Width Optimization)")
    s_c1, s_c2, s_c3 = st.columns(3)
    with s_c1:
        sens_elem_type = st.selectbox("Element Geometry Type:", ("Circular Pile", "Rectangular Barrette"))
        sens_param = st.selectbox("Parameter to Sweep:", ("Embedded Length: L or H (m)", "Diameter D or Width B (m)"))
    with s_c2:
        if sens_elem_type == "Circular Pile":
            fixed_dim = st.number_input("Base Pile Diameter D (m):", min_value=0.2, max_value=3.0, value=0.8, step=0.05)
            fixed_lw = 0.0
        else:
            fixed_dim = st.number_input("Base Barrette Width B (m):", min_value=0.3, max_value=5.0, value=1.0, step=0.1)
            fixed_lw = st.number_input("Barrette Plan Length Lw (m):", min_value=0.5, max_value=15.0, value=2.0, step=0.1)
        fixed_len = st.number_input("Base Embedded Length: L or H (m):", min_value=2.0, max_value=80.0, value=12.0, step=0.5)
    with s_c3:
        sweep_min = st.number_input("Sweep Start Value (m):", min_value=0.2, max_value=80.0, value=6.0 if "Length" in sens_param else 0.4, step=0.5)
        sweep_max = st.number_input("Sweep End Value (m):", min_value=0.4, max_value=100.0, value=20.0 if "Length" in sens_param else 1.6, step=0.5)
        sweep_steps = st.number_input("Number of Points:", min_value=4, max_value=20, value=8, step=1)

    sens_service_load = st.number_input("Evaluation Service Head Load P_eval (kN):", min_value=50.0, max_value=100000.0, value=2500.0, step=100.0, key="sens_p_eval")

    if st.button("Run Parametric Sensitivity Sweep", type="primary"):
        if sweep_max <= sweep_min:
            st.warning("Sweep End Value must be greater than Sweep Start Value.")
        else:
            sweep_vals = np.linspace(sweep_min, sweep_max, int(sweep_steps))
            sens_rows = []
            for val in sweep_vals:
                if "Length" in sens_param:
                    cur_L = float(val)
                    cur_dim = fixed_dim
                else:
                    cur_L = fixed_len
                    cur_dim = float(val)

                if sens_elem_type == "Circular Pile":
                    A_s = np.pi * (cur_dim ** 2) / 4.0
                    U_s = np.pi * cur_dim
                else:
                    A_s = cur_dim * fixed_lw
                    U_s = 2.0 * (cur_dim + fixed_lw)

                vol_s = A_s * cur_L
                B_parab_s = B_parab_unit * A_s
                sub_l = slice_layers_to_length(full_soil_df, cur_L)
                p_max_scan = max(sens_service_load * 4.0, 25000.0)
                p_arr, w_arr, f_lim = compute_full_curve(
                    sub_l, E, A_s, U_s, p_max_scan, base_model_type, B_parab_s, q_ult_hyp, k_init_hyp
                )
                w_eval, ok_eval = eval_settlement_at_load(p_arr, w_arr, sens_service_load)
                p_total_cap = float(np.max(p_arr)) if len(p_arr) > 0 else 0.0
                q_base_cap = max(p_total_cap - f_lim, 0.0)

                sens_rows.append({
                    sens_param: round(float(val), 2),
                    "Concrete Vol. (m³)": round(vol_s, 2),
                    "Shaft Friction Q_shaft (kN)": round(f_lim, 1),
                    "Base Resistance Q_base (kN)": round(q_base_cap, 1),
                    "Total Capacity Q_total (kN)": round(p_total_cap, 1),
                    f"Settlement @ {sens_service_load:,.0f} kN (mm)": round(w_eval, 2) if ok_eval else np.nan,
                    "Status": "OK" if ok_eval else "Bearing Failure",
                    "Total Cap. / Vol (kN/m³)": round(p_total_cap / max(vol_s, 0.01), 1),
                })

            st.session_state["sens_results_df"] = pd.DataFrame(sens_rows)
            st.session_state["sens_param_saved"] = sens_param

    if "sens_results_df" in st.session_state:
        sdf = st.session_state["sens_results_df"]
        active_param = st.session_state.get("sens_param_saved", sens_param)
        st.dataframe(sdf, use_container_width=True, hide_index=True)

        fig_s, ax_s1 = plt.subplots(figsize=(10.5, 5.5))
        x_vals = sdf[active_param]
        col_w_name = f"Settlement @ {sens_service_load:,.0f} kN (mm)"

        l1 = ax_s1.plot(x_vals, sdf["Total Capacity Q_total (kN)"], "s-", color="#1f497d", linewidth=2.5, markersize=7, label="Total Capacity Q_total = Q_shaft + Q_base [kN]")
        l1b = ax_s1.plot(x_vals, sdf["Shaft Friction Q_shaft (kN)"], "^:", color="#2e86c1", linewidth=1.8, markersize=6, label="Shaft Friction Component Q_shaft [kN]")
        ax_s1.set_xlabel(active_param, fontweight="bold", fontname="Times New Roman")
        ax_s1.set_ylabel("Axial Capacity [kN]", color="#1f497d", fontweight="bold", fontname="Times New Roman")
        ax_s1.grid(True, linestyle="--", alpha=0.5)

        ax_s2 = ax_s1.twinx()
        l2 = ax_s2.plot(x_vals, sdf[col_w_name], "o--", color="#c0392b", linewidth=2.4, markersize=7, label=f"Head Settlement @ {sens_service_load:,.0f} kN [mm]")
        ax_s2.set_ylabel("Head Settlement w0 [mm]", color="#c0392b", fontweight="bold", fontname="Times New Roman")

        lines = l1 + l1b + l2
        ax_s1.legend(
            lines,
            [l.get_label() for l in lines],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            frameon=True,
            fontsize=9.0,
        )
        ax_s1.set_title(f"Parametric Design Sensitivity (Total Capacity & Settlement): {sens_elem_type} ({active_param})", fontweight="bold", fontname="Times New Roman")
        plt.tight_layout()
        st.pyplot(fig_s, bbox_inches="tight")

        sens_img_buf = io.BytesIO()
        fig_s.savefig(sens_img_buf, format="png", dpi=200, bbox_inches="tight")
        sens_img_buf.seek(0)
        st.session_state["sens_chart_png"] = sens_img_buf.getvalue()
        plt.close(fig_s)

st.markdown("---")
st.subheader("3. Export Comparison & Sensitivity Report to Excel (Tables + Charts)")
excel_buf = io.BytesIO()
with pd.ExcelWriter(excel_buf, engine="xlsxwriter") as writer:
    wb = writer.book
    prof_fmt = wb.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
    title_fmt = wb.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

    full_soil_df.to_excel(writer, sheet_name="Shared Soil Profile", startrow=2, index=False)
    ws_s = writer.sheets["Shared Soil Profile"]
    ws_s.write(0, 0, "Prof. Uri Komornik", prof_fmt)
    ws_s.write(1, 0, "Shared Site Soil Profile & Pressuremeter Parameters", title_fmt)
    for col_i, col_name in enumerate(full_soil_df.columns):
        ws_s.set_column(col_i, col_i, max(16, len(str(col_name)) + 4))

    if "alt_comp_table" in st.session_state:
        alt_df_xl = st.session_state["alt_comp_table"]
        alt_df_xl.to_excel(writer, sheet_name="Alternatives Comparison", startrow=2, index=False)
        ws_a = writer.sheets["Alternatives Comparison"]
        ws_a.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_a.write(1, 0, "Foundation Alternatives Comparison & Concrete Efficiency", title_fmt)
        for col_i, col_name in enumerate(alt_df_xl.columns):
            ws_a.set_column(col_i, col_i, max(16, len(str(col_name)) + 4))
        if "alt_chart_png" in st.session_state:
            ws_a.insert_image(
                len(alt_df_xl) + 5,
                0,
                "alternatives_chart.png",
                {"image_data": io.BytesIO(st.session_state["alt_chart_png"]), "x_scale": 0.72, "y_scale": 0.72},
            )

    if "sens_results_df" in st.session_state:
        sens_df_xl = st.session_state["sens_results_df"]
        active_p_xl = st.session_state.get("sens_param_saved", sens_param)
        sens_df_xl.to_excel(writer, sheet_name="Parametric Sensitivity", startrow=2, index=False)
        ws_p = writer.sheets["Parametric Sensitivity"]
        ws_p.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_p.write(1, 0, f"Parametric Sensitivity Sweep ({active_p_xl})", title_fmt)
        for col_i, col_name in enumerate(sens_df_xl.columns):
            ws_p.set_column(col_i, col_i, max(18, len(str(col_name)) + 4))
        if "sens_chart_png" in st.session_state:
            ws_p.insert_image(
                len(sens_df_xl) + 5,
                0,
                "sensitivity_chart.png",
                {"image_data": io.BytesIO(st.session_state["sens_chart_png"]), "x_scale": 0.72, "y_scale": 0.72},
            )

st.download_button(
    label="Download Comparison & Sensitivity Excel Report (.xlsx)",
    data=excel_buf.getvalue(),
    file_name="Foundation_Alternatives_Sensitivity_Report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
batch_alt_rows = (
    st.session_state["alt_comp_table"].to_dict(orient="records")
    if "alt_comp_table" in st.session_state
    else []
)
render_comparison_report_builder(soil_df=full_soil_df, batch_rows=batch_alt_rows)
