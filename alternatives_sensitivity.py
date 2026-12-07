import io
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar, render_comparison_report_builder
from interface_lab_library import MATERIAL_PROPS, SOIL_COLORS, build_layered_profile_df, get_interface_params, render_shared_soil_toolbar
st.set_page_config(page_title="Foundation Alternatives & Sensitivity Analysis", layout="wide")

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
    if base_model_type == "Parabolic (B * sqrt(w))":
        return B_parab * np.sqrt(w_base_m)
    q_b = w_base_m / ((1.0 / max(k_init_hyp, 1.0)) + (w_base_m / max(q_ult_hyp, 1.0)))
    return q_b * A


def slice_layers_to_length(raw_layers_df, L_elem):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= L_elem - 1e-6:
            break
        if z_bot > L_elem + 1e-6:
            row["Bottom Depth (m)"] = round(L_elem, 3)
            row["Layer Thickness (m)"] = round(L_elem - z_prev, 3)
            rows.append(row)
            z_prev = L_elem
            break
        row["Layer Thickness (m)"] = round(z_bot - z_prev, 3)
        rows.append(row)
        z_prev = z_bot

    if len(rows) > 0 and z_prev < L_elem - 1e-6:
        ext_row = rows[-1].copy()
        ext_row["Layer Thickness (m)"] = round(L_elem - z_prev, 3)
        ext_row["Bottom Depth (m)"] = round(L_elem, 3)
        rows.append(ext_row)

    return pd.DataFrame(rows).reset_index(drop=True)


def run_element_partial_load(layers_df, E, A, U, target_P0):
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)
    if target_P0 <= 1e-6:
        return 0.0, 0.0

    low_w, high_w = 0.0, 0.25
    for _ in range(55):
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
            tm = calc_shear_stress(w_mid, t_p, t_r, w_p, w_r)
            ff = U * dz_s * tm
            P_next = max(P_curr - ff, 0.0)
            P_avg = 0.5 * (P_curr + P_next)
            w_curr = max(w_curr - (P_avg * dz_s) / (E * A), 0.0)
            P_curr = P_next

        if P_curr > 1e-4:
            low_w = mid_w
        else:
            high_w = mid_w

    return target_P0, 0.5 * (low_w + high_w) * 1000.0


def find_max_friction_zero_base(layers_df, E, A, U):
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
    for _ in range(50):
        mid_P = 0.5 * (low_P + high_P)
        w_curr = 0.0
        low_w, high_w = 0.0, 0.25
        for _ in range(45):
            mid_w = 0.5 * (low_w + high_w)
            w_curr = mid_w
            P_curr = mid_P
            for idx in range(n_s):
                dz_s = max(depths[idx + 1] - depths[idx], 0.01)
                sig_h = layers_df.at[idx, "Initial Pressuremeter σ'h (kPa)"]
                t_p = sig_h * np.tan(np.radians(layers_df.at[idx, "Peak Friction δ_peak (°)"]))
                t_r = sig_h * np.tan(np.radians(layers_df.at[idx, "Residual Friction δ_res (°)"]))
                w_p = layers_df.at[idx, "Peak Disp w_peak (mm)"] / 1000.0
                w_r = layers_df.at[idx, "Residual Disp w_res (mm)"] / 1000.0
                w_bot_est = max(w_curr - (P_curr * dz_s) / (E * A), 0.0)
                tm = calc_shear_stress(0.5 * (w_curr + w_bot_est), t_p, t_r, w_p, w_r)
                P_next = max(P_curr - U * dz_s * tm, 0.0)
                w_curr = max(w_curr - (0.5 * (P_curr + P_next) * dz_s) / (E * A), 0.0)
                P_curr = P_next
            if P_curr > 1e-4:
                low_w = mid_w
            else:
                high_w = mid_w
        if P_curr <= 1e-3:
            low_P = mid_P
        else:
            high_P = mid_P
    return low_P


def run_element_from_base(layers_df, E, A, U, w_base_m, base_model_type, B_parab, q_ult_hyp, k_init_hyp):
    num_layers = len(layers_df)
    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    w_curr = w_base_m
    P_curr = calc_base_load(w_base_m, base_model_type, A, B_parab, q_ult_hyp, k_init_hyp)

    for i in range(num_layers - 1, -1, -1):
        dz = max(depths[i + 1] - depths[i], 0.01)
        sig_h = layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"]
        t_p = sig_h * np.tan(np.radians(layers_df.at[i, "Peak Friction δ_peak (°)"]))
        t_r = sig_h * np.tan(np.radians(layers_df.at[i, "Residual Friction δ_res (°)"]))
        w_p = layers_df.at[i, "Peak Disp w_peak (mm)"] / 1000.0
        w_r = layers_df.at[i, "Residual Disp w_res (mm)"] / 1000.0

        w_top_est = w_curr + (P_curr * dz) / (E * A)
        tm = calc_shear_stress(0.5 * (w_curr + w_top_est), t_p, t_r, w_p, w_r)
        P_next = P_curr + U * dz * tm
        dw_el = (0.5 * (P_next + P_curr) * dz) / (E * A)
        w_curr += dw_el
        P_curr = P_next

    return P_curr, w_curr * 1000.0
def compute_full_curve(layers_df, E, A, U, P_max, base_model_type, B_parab, q_ult_hyp, k_init_hyp):
    f_lim = find_max_friction_zero_base(layers_df, E, A, U)
    p_list, w_list = [], []

    if f_lim > 0:
        for pv in np.linspace(0.0, min(f_lim, P_max), 25):
            pa, wa = run_element_partial_load(layers_df, E, A, U, pv)
            p_list.append(pa)
            w_list.append(wa)

    last_w = w_list[-1] if len(w_list) > 0 else 0.0
    for wb in np.linspace(0.0001, 0.15, 200):
        pa, wa = run_element_from_base(layers_df, E, A, U, wb, base_model_type, B_parab, q_ult_hyp, k_init_hyp)
        if wa > last_w:
            p_list.append(pa)
            w_list.append(wa)
            last_w = wa
        if pa >= P_max:
            break

    return np.array(p_list), np.array(w_list), f_lim


def eval_settlement_at_load(p_arr, w_arr, p_target):
    if len(p_arr) == 0 or p_target <= 0:
        return 0.0, True
    if p_target > float(np.max(p_arr)) + 1.0:
        return float(np.max(w_arr)), False
    return float(np.interp(p_target, p_arr, w_arr)), True


def sync_depths_and_thickness(df, prev_df=None, mat_name="Concrete"):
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
                dp, wp, dr, wr = get_interface_params(mat_name, new_soil)
                df.at[i, "Peak Friction δ_peak (°)"] = dp
                df.at[i, "Peak Disp w_peak (mm)"] = wp
                df.at[i, "Residual Friction δ_res (°)"] = dr
                df.at[i, "Residual Disp w_res (mm)"] = wr
    return df


st.sidebar.header("1. Shared Material & Soil Preset")
mat_name = st.sidebar.selectbox("Structural Material", tuple(MATERIAL_PROPS.keys()))
default_E = MATERIAL_PROPS[mat_name]["E"]
E = st.sidebar.number_input("Elastic Modulus E (kPa)", value=default_E, step=1000000)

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
st.sidebar.header("2. Shared Base Resistance Law")
base_model_type = st.sidebar.radio(
    "Base Resistance Model:",
    ("Hyperbolic (Classic Load Test)", "Parabolic (B * sqrt(w))"),
)
q_ult_hyp = 3500.0
k_init_hyp = 150000.0
B_parab_unit = 3000.0

if base_model_type == "Hyperbolic (Classic Load Test)":
    q_ult_hyp = st.sidebar.number_input("Ultimate Base Stress q_ult (kPa)", value=3500.0, step=250.0)
    k_init_hyp = st.sidebar.number_input("Initial Base Stiffness k_init (kPa/m)", value=150000.0, step=10000.0)
else:
    B_parab_unit = st.sidebar.number_input("Unit Parabolic Base Factor b_unit (kN / (m²·m^0.5))", value=3000.0, step=250.0)

st.sidebar.markdown("---")
if st.sidebar.checkbox("Show Tool Guide & Formulas", value=False, key="alt_help_cb"):
    st.sidebar.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 13.5px; line-height: 1.45; background-color: #f8f9f9; padding: 10px; border-left: 3px solid #2e86c1; border-radius: 4px;">
          <strong>1. Alternatives Comparison:</strong><br>
          Compare up to 4 foundation options (Circular Piles vs. Rectangular Barrettes) on the exact same soil profile, including <em>Capacity per Concrete Volume (kN/m³)</em>.<br><br>
          <strong>2. Parametric Sensitivity:</strong><br>
          Automatically sweep element length <em>L</em> or width/diameter <em>D/B</em> across a user-defined range to generate design optimization curves.
        </div>
        """,
        unsafe_allow_html=True,
    )

preset_key = f"alt_{mat_name}_{soil_preset}"
if "alt_layers_df" not in st.session_state or st.session_state.get("alt_preset_key") != preset_key:
    st.session_state["alt_layers_df"] = build_layered_profile_df(soil_preset, mat_name)
    st.session_state["alt_preset_key"] = preset_key

st.subheader("1. Shared Site Soil Profile (Applied Across All Alternatives & Sweeps)")
render_shared_soil_toolbar("alt_layers_df", mat_name)
edited_df = st.data_editor(
    st.session_state["alt_layers_df"],
    num_rows="dynamic",
    use_container_width=True,
    hide_index=True,
    key="alt_soil_editor",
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
    synced_df = sync_depths_and_thickness(cleaned_edit, st.session_state["alt_layers_df"], mat_name)
    if not synced_df.equals(st.session_state["alt_layers_df"]):
        st.session_state["alt_layers_df"] = synced_df
        st.rerun()

full_soil_df = st.session_state["alt_layers_df"].copy().reset_index(drop=True)

st.markdown("---")
tab_alt, tab_sens = st.tabs([
    "Tab 1: Foundation Alternatives Comparison (Piles vs. Barrettes)",
    "Tab 2: Parametric Sensitivity Sweep (Length & Diameter Optimization)",
])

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
            columns=("Alternative Name", "Element Type", "D or Width B (m)", "Plan Length Lw (m, Barrette)", "Embedded Length L/H (m)"),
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
            "Embedded Length L/H (m)": st.column_config.NumberColumn("Embedded Length L/H (m)", min_value=1.0, max_value=100.0, step=0.5, format="%.1f"),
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
                L_el = float(row["Embedded Length L/H (m)"])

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
                    "Friction Limit q_base=0 (kN)": round(f_lim, 1),
                    "Max Curve Load (kN)": round(p_ult_est, 1),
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
with tab_sens:
    st.subheader("2B. Parametric Sensitivity Sweep (Element Length or Diameter Optimization)")
    s_c1, s_c2, s_c3 = st.columns(3)
    with s_c1:
        sens_elem_type = st.selectbox("Element Geometry Type:", ("Circular Pile", "Rectangular Barrette"))
        sens_param = st.selectbox("Parameter to Sweep:", ("Embedded Length L / H (m)", "Diameter D / Width B (m)"))
    with s_c2:
        if sens_elem_type == "Circular Pile":
            fixed_dim = st.number_input("Base Pile Diameter D (m):", min_value=0.2, max_value=3.0, value=0.8, step=0.05)
            fixed_lw = 0.0
        else:
            fixed_dim = st.number_input("Base Barrette Width B (m):", min_value=0.3, max_value=5.0, value=1.0, step=0.1)
            fixed_lw = st.number_input("Barrette Plan Length Lw (m):", min_value=0.5, max_value=15.0, value=2.0, step=0.1)
        fixed_len = st.number_input("Base Embedded Length L / H (m):", min_value=2.0, max_value=80.0, value=12.0, step=0.5)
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
                p_max_scan = max(sens_service_load * 2.5, 5000.0)
                p_arr, w_arr, f_lim = compute_full_curve(
                    sub_l, E, A_s, U_s, p_max_scan, base_model_type, B_parab_s, q_ult_hyp, k_init_hyp
                )
                w_eval, ok_eval = eval_settlement_at_load(p_arr, w_arr, sens_service_load)
                p_cap = float(np.max(p_arr)) if len(p_arr) > 0 else 0.0

                sens_rows.append({
                    sens_param: round(float(val), 2),
                    "Concrete Vol. (m³)": round(vol_s, 2),
                    "Friction Limit q_base=0 (kN)": round(f_lim, 1),
                    "Max Evaluated Load (kN)": round(p_cap, 1),
                    f"Settlement @ {sens_service_load:,.0f} kN (mm)": round(w_eval, 2) if ok_eval else np.nan,
                    "Status": "OK" if ok_eval else "Bearing Failure",
                    "Capacity / Vol (kN/m³)": round(p_cap / max(vol_s, 0.01), 1),
                })

            st.session_state["sens_results_df"] = pd.DataFrame(sens_rows)

    if "sens_results_df" in st.session_state:
        sdf = st.session_state["sens_results_df"]
        st.dataframe(sdf, use_container_width=True, hide_index=True)

        fig_s, ax_s1 = plt.subplots(figsize=(10.5, 5.0))
        x_vals = sdf[sens_param]
        col_w_name = f"Settlement @ {sens_service_load:,.0f} kN (mm)"

        l1 = ax_s1.plot(x_vals, sdf["Friction Limit q_base=0 (kN)"], "s-", color="#1f497d", linewidth=2.4, markersize=7, label="Pure Shaft Friction Capacity (q_base=0) [kN]")
        ax_s1.set_xlabel(sens_param, fontweight="bold", fontname="Times New Roman")
        ax_s1.set_ylabel("Pure Shaft Friction Capacity [kN]", color="#1f497d", fontweight="bold", fontname="Times New Roman")
        ax_s1.grid(True, linestyle="--", alpha=0.5)

        ax_s2 = ax_s1.twinx()
        l2 = ax_s2.plot(x_vals, sdf[col_w_name], "o--", color="#c0392b", linewidth=2.4, markersize=7, label=f"Head Settlement @ {sens_service_load:,.0f} kN [mm]")
        ax_s2.set_ylabel("Head Settlement w0 [mm]", color="#c0392b", fontweight="bold", fontname="Times New Roman")

        lines = l1 + l2
        ax_s1.legend(lines, [l.get_label() for l in lines], loc="center right", fontsize=9.5)
        ax_s1.set_title(f"Parametric Design Sensitivity: {sens_elem_type} ({sens_param})", fontweight="bold", fontname="Times New Roman")
        plt.tight_layout()
        st.pyplot(fig_s)

st.markdown("---")
st.subheader("3. Export Comparison & Sensitivity Report to Excel")
excel_buf = io.BytesIO()
with pd.ExcelWriter(excel_buf, engine="xlsxwriter") as writer:
    wb = writer.book
    prof_fmt = wb.add_format({"bold": True, "font_size": 16, "font_color": "#2e86c1", "font_name": "Times New Roman"})
    title_fmt = wb.add_format({"bold": True, "font_size": 13, "font_color": "#1f497d", "font_name": "Times New Roman"})

    full_soil_df.to_excel(writer, sheet_name="Shared Soil Profile", startrow=2, index=False)
    ws_s = writer.sheets["Shared Soil Profile"]
    ws_s.write(0, 0, "Prof. Uri Komornik", prof_fmt)
    ws_s.write(1, 0, "Shared Site Soil Profile & Pressuremeter Parameters", title_fmt)

    if "alt_comp_table" in st.session_state:
        st.session_state["alt_comp_table"].to_excel(writer, sheet_name="Alternatives Comparison", startrow=2, index=False)
        ws_a = writer.sheets["Alternatives Comparison"]
        ws_a.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_a.write(1, 0, "Foundation Alternatives Comparison & Concrete Efficiency", title_fmt)

    if "sens_results_df" in st.session_state:
        st.session_state["sens_results_df"].to_excel(writer, sheet_name="Parametric Sensitivity", startrow=2, index=False)
        ws_p = writer.sheets["Parametric Sensitivity"]
        ws_p.write(0, 0, "Prof. Uri Komornik", prof_fmt)
        ws_p.write(1, 0, f"Parametric Sensitivity Sweep ({sens_param})", title_fmt)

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
def render_comparison_report_builder(
    soil_df: pd.DataFrame = None,
    batch_rows: list = None,
):
    if "project_comparison_items" not in st.session_state:
        st.session_state["project_comparison_items"] = []

    st.markdown("---")
    st.subheader("4. Multi-Method Objective Comparison Report Builder")

    c_btn1, c_btn2 = st.columns([1.5, 1.0])
    with c_btn1:
        if batch_rows:
            if st.button("Add Evaluated Methods to Comparison Report", type="primary", use_container_width=True):
                for item in batch_rows:
                    row_copy = dict(item)
                    if "Engineer Notes" not in row_copy:
                        row_copy["Engineer Notes"] = ""
                    st.session_state["project_comparison_items"].append(row_copy)
                st.success(f"Added {len(batch_rows)} evaluated method(s) to the comparison table.")
    with c_btn2:
        if st.session_state["project_comparison_items"]:
            if st.button("Clear Comparison List", use_container_width=True):
                st.session_state["project_comparison_items"] = []
                st.rerun()

    items = st.session_state["project_comparison_items"]
    if not items:
        st.info("Click 'Add Evaluated Methods to Comparison Report' above to include calculation results in the unified report.")
        return

    comp_df = pd.DataFrame(items)
    edited_comp_df = st.data_editor(
        comp_df,
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        key="project_comp_report_editor",
    )
    st.session_state["project_comparison_items"] = edited_comp_df.to_dict(orient="records")

    xl_buf = io.BytesIO()
    with pd.ExcelWriter(xl_buf, engine="xlsxwriter") as writer:
        wb = writer.book
        f_title = wb.add_format({"font_name": "Times New Roman", "font_size": 14, "bold": True, "font_color": "#1F497D"})
        f_note = wb.add_format({"font_name": "Times New Roman", "font_size": 10, "italic": True, "font_color": "#333333"})
        f_hdr = wb.add_format({"font_name": "Times New Roman", "font_size": 11, "bold": True, "bg_color": "#D9E1F2", "border": 1, "align": "center"})
        f_cell = wb.add_format({"font_name": "Times New Roman", "font_size": 11, "border": 1, "align": "center"})

        ws1 = wb.add_worksheet("Methods_Comparison")
        ws1.write(0, 0, "Objective Geotechnical Foundation Calculation Comparison", f_title)
        ws1.write(1, 0, "Note: This sheet presents objective calculation results only. Foundation selection is determined solely by the designing engineer.", f_note)

        start_r = 3
        for col_i, col_name in enumerate(edited_comp_df.columns):
            ws1.write(start_r, col_i, str(col_name), f_hdr)
            ws1.set_column(col_i, col_i, max(16, len(str(col_name)) + 4))

        for r_i, row_vals in enumerate(edited_comp_df.itertuples(index=False)):
            for c_i, val in enumerate(row_vals):
                ws1.write(start_r + 1 + r_i, c_i, val, f_cell)

        if soil_df is not None and len(soil_df) > 0:
            ws2 = wb.add_worksheet("Site_Soil_Profile")
            ws2.write(0, 0, "Site Soil Stratigraphy & Pressuremeter Data", f_title)
            for col_i, col_name in enumerate(soil_df.columns):
                ws2.write(2, col_i, str(col_name), f_hdr)
                ws2.set_column(col_i, col_i, max(16, len(str(col_name)) + 4))
            for r_i, row_vals in enumerate(soil_df.itertuples(index=False)):
                for c_i, val in enumerate(row_vals):
                    ws2.write(3 + r_i, c_i, val, f_cell)

    st.download_button(
        label="Download Objective Methods Comparison Report (.xlsx)",
        data=xl_buf.getvalue(),
        file_name="Objective_Foundation_Methods_Comparison.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
