import base64
import io
import json
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# =========================================================================
# CENTRAL INTERFACE DIRECT SHEAR LIBRARY (SOILS & ROCKS)
# Anchored to sigma_n = 100 kPa direct shear curves: delta = arctan(tau / sigma_n)
# =========================================================================

SOIL_COLORS = {
    "Fill": "#d5d8dc",
    "Organic Soil / Peat": "#a04000",
    "Silt": "#d4efdf",
    "Marl": "#fcf3cf",
    "Loose Sand": "#f9e79f",
    "Dense Sand": "#f5b041",
    "Soft Clay": "#f5b7b1",
    "Medium Clay": "#e6b0aa",
    "Clay": "#d98880",
    "Stiff Clay": "#cd6155",
    "Kurkar": "#d7bde2",
    "Sandstone": "#f0b27a",
    "Chalk": "#ebdef0",
    "Soft Limestone": "#d6eaf8",
    "Hard Limestone / Dolomite": "#aeb6bf",
    "Weathered Basalt": "#85929e",
}

MATERIAL_PROPS = {
    "Concrete": {"E": 30000000, "gamma": 24.5},
    "Rough Steel": {"E": 210000000, "gamma": 78.5},
    "Smooth Steel": {"E": 210000000, "gamma": 78.5},
    "Wood": {"E": 11000000, "gamma": 8.0},
    "HDPE Plastic": {"E": 1500000, "gamma": 9.5},
}

INTERFACE_SHEAR_DB = {
    "Concrete": {
        "Dense Sand": (38.0, 2.5, 31.8, 12.0),
        "Loose Sand": (31.0, 3.5, 29.0, 10.0),
        "Soft Clay": (14.5, 6.0, 11.0, 14.0),
        "Medium Clay": (20.0, 5.0, 15.5, 12.0),
        "Clay": (25.6, 5.0, 20.8, 12.0),
        "Stiff Clay": (28.5, 3.5, 22.0, 10.0),
        "Organic Soil / Peat": (11.5, 7.5, 9.0, 16.0),
        "Marl": (29.5, 3.5, 23.0, 10.0),
        "Silt": (27.5, 4.0, 23.5, 10.0),
        "Fill": (25.0, 4.0, 24.0, 9.0),
        "Kurkar": (39.0, 2.0, 33.0, 10.0),
        "Sandstone": (40.0, 1.8, 34.0, 9.0),
        "Chalk": (35.0, 1.5, 27.0, 6.0),
        "Soft Limestone": (39.5, 1.2, 32.0, 5.0),
        "Hard Limestone / Dolomite": (44.0, 0.8, 36.0, 4.0),
        "Weathered Basalt": (41.0, 1.0, 34.0, 4.5),
    },
    "Rough Steel": {
        "Dense Sand": (31.8, 2.5, 27.5, 12.0),
        "Loose Sand": (26.5, 3.5, 24.5, 10.0),
        "Soft Clay": (11.5, 5.5, 9.0, 14.0),
        "Medium Clay": (16.0, 4.8, 12.5, 12.0),
        "Clay": (19.8, 4.5, 16.2, 12.0),
        "Stiff Clay": (22.5, 3.2, 17.5, 10.0),
        "Organic Soil / Peat": (9.5, 7.0, 7.5, 16.0),
        "Marl": (23.5, 3.5, 19.0, 10.0),
        "Silt": (22.0, 4.0, 18.5, 10.0),
        "Fill": (20.5, 4.0, 19.0, 9.0),
        "Kurkar": (33.0, 2.0, 28.5, 10.0),
        "Sandstone": (34.0, 1.8, 29.0, 9.0),
        "Chalk": (28.5, 1.5, 22.5, 6.0),
        "Soft Limestone": (32.0, 1.2, 26.5, 5.0),
        "Hard Limestone / Dolomite": (35.5, 0.8, 29.0, 4.0),
        "Weathered Basalt": (33.5, 1.0, 27.5, 4.5),
    },
    "Smooth Steel": {
        "Dense Sand": (23.7, 1.5, 21.8, 12.0),
        "Loose Sand": (20.5, 2.0, 19.5, 10.0),
        "Soft Clay": (11.0, 5.0, 8.8, 14.0),
        "Medium Clay": (15.5, 4.5, 12.2, 12.0),
        "Clay": (19.8, 4.5, 16.2, 12.0),
        "Stiff Clay": (21.5, 3.0, 17.0, 10.0),
        "Organic Soil / Peat": (9.0, 6.5, 7.0, 16.0),
        "Marl": (19.0, 2.5, 16.5, 10.0),
        "Silt": (18.5, 2.5, 16.5, 10.0),
        "Fill": (17.5, 3.0, 16.5, 9.0),
        "Kurkar": (25.0, 1.5, 22.5, 10.0),
        "Sandstone": (25.5, 1.4, 23.0, 9.0),
        "Chalk": (22.0, 1.2, 18.5, 6.0),
        "Soft Limestone": (24.5, 1.0, 21.0, 5.0),
        "Hard Limestone / Dolomite": (27.0, 0.8, 23.0, 4.0),
        "Weathered Basalt": (25.5, 1.0, 21.5, 4.5),
    },
    "Wood": {
        "Dense Sand": (34.2, 3.0, 29.2, 12.0),
        "Loose Sand": (28.5, 3.8, 26.5, 10.0),
        "Soft Clay": (13.5, 6.5, 10.5, 14.0),
        "Medium Clay": (18.5, 5.5, 14.5, 12.0),
        "Clay": (23.3, 5.5, 19.3, 12.0),
        "Stiff Clay": (26.0, 4.0, 20.5, 10.0),
        "Organic Soil / Peat": (10.5, 8.0, 8.2, 16.0),
        "Marl": (26.5, 4.0, 21.5, 10.0),
        "Silt": (25.0, 4.2, 21.5, 10.0),
        "Fill": (23.0, 4.5, 21.5, 9.0),
        "Kurkar": (35.5, 2.5, 30.5, 10.0),
        "Sandstone": (36.5, 2.2, 31.0, 9.0),
        "Chalk": (31.0, 1.8, 24.5, 6.0),
        "Soft Limestone": (34.5, 1.5, 28.0, 5.0),
        "Hard Limestone / Dolomite": (38.0, 1.0, 31.0, 4.0),
        "Weathered Basalt": (36.0, 1.2, 29.5, 4.5),
    },
    "HDPE Plastic": {
        "Dense Sand": (18.8, 1.5, 17.2, 12.0),
        "Loose Sand": (16.5, 2.0, 15.5, 10.0),
        "Soft Clay": (9.5, 5.0, 7.5, 14.0),
        "Medium Clay": (12.0, 4.5, 10.0, 12.0),
        "Clay": (14.6, 4.0, 12.4, 12.0),
        "Stiff Clay": (16.5, 3.0, 13.5, 10.0),
        "Organic Soil / Peat": (7.5, 6.0, 6.0, 16.0),
        "Marl": (15.5, 2.5, 13.5, 10.0),
        "Silt": (15.0, 2.5, 13.5, 10.0),
        "Fill": (14.0, 3.0, 13.0, 9.0),
        "Kurkar": (20.0, 1.5, 18.0, 10.0),
        "Sandstone": (20.5, 1.4, 18.5, 9.0),
        "Chalk": (18.0, 1.2, 15.0, 6.0),
        "Soft Limestone": (20.0, 1.0, 17.0, 5.0),
        "Hard Limestone / Dolomite": (22.5, 0.8, 19.0, 4.0),
        "Weathered Basalt": (21.0, 1.0, 17.5, 4.5),
    },
}


def get_interface_params(material_name, soil_type):
    mat_dict = INTERFACE_SHEAR_DB.get(material_name, INTERFACE_SHEAR_DB["Concrete"])
    return mat_dict.get(soil_type, mat_dict["Dense Sand"])


def build_layered_profile_df(preset_name, material_name):
    cols = (
        "Layer Thickness (m)",
        "Bottom Depth (m)",
        "Soil Type",
        "Initial Pressuremeter σ'h (kPa)",
        "Peak Friction δ_peak (°)",
        "Peak Disp w_peak (mm)",
        "Residual Friction δ_res (°)",
        "Residual Disp w_res (mm)",
    )
    if preset_name == "Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)":
        stratigraphy = (
            (1.0, 1.0, "Fill", 40.0),
            (1.0, 2.0, "Fill", 45.0),
            (1.0, 3.0, "Silt", 55.0),
            (1.0, 4.0, "Silt", 65.0),
            (1.0, 5.0, "Marl", 85.0),
            (1.0, 6.0, "Marl", 95.0),
            (1.0, 7.0, "Clay", 105.0),
            (1.0, 8.0, "Dense Sand", 130.0),
            (1.0, 9.0, "Dense Sand", 145.0),
            (1.0, 10.0, "Dense Sand", 160.0),
        )
        rows = []
        for th, z_bot, s_type, sig_h in stratigraphy:
            dp, wp, dr, wr = get_interface_params(material_name, s_type)
            rows.append((th, z_bot, s_type, sig_h, dp, wp, dr, wr))
        return pd.DataFrame.from_records(rows, columns=cols)

    if preset_name == "Soil Over Rock Socket (Clay, Marl, Chalk, Limestone)":
        stratigraphy = (
            (1.5, 1.5, "Fill", 45.0),
            (2.0, 3.5, "Clay", 75.0),
            (2.0, 5.5, "Marl", 110.0),
            (2.0, 7.5, "Chalk", 250.0),
            (2.5, 10.0, "Soft Limestone", 450.0),
        )
        rows = []
        for th, z_bot, s_type, sig_h in stratigraphy:
            dp, wp, dr, wr = get_interface_params(material_name, s_type)
            rows.append((th, z_bot, s_type, sig_h, dp, wp, dr, wr))
        return pd.DataFrame.from_records(rows, columns=cols)

    stress_map = {
        "Dense Sand": (80.0, 10.0),
        "Loose Sand": (50.0, 5.0),
        "Soft Clay": (30.0, 3.0),
        "Medium Clay": (55.0, 5.0),
        "Clay": (60.0, 5.0),
        "Stiff Clay": (110.0, 10.0),
        "Organic Soil / Peat": (20.0, 2.0),
        "Marl": (75.0, 8.0),
        "Silt": (55.0, 6.0),
        "Chalk": (200.0, 25.0),
        "Soft Limestone": (350.0, 40.0),
        "Hard Limestone / Dolomite": (600.0, 60.0),
    }
    s0, ds = stress_map.get(preset_name, (80.0, 10.0))
    dp, wp, dr, wr = get_interface_params(material_name, preset_name)
    rows = tuple(
        (1.0, float(i + 1), preset_name, s0 + i * ds, dp, wp, dr, wr)
        for i in range(10)
    )
    return pd.DataFrame.from_records(rows, columns=cols)
def _parse_direct_shear_file(uploaded_file):
    fname = uploaded_file.name.lower()
    if fname.endswith(".csv"):
        raw_sheets = {"Sheet1": pd.read_csv(uploaded_file, header=None)}
    else:
        xl = pd.ExcelFile(uploaded_file)
        raw_sheets = {s: pd.read_excel(xl, sheet_name=s, header=None) for s in xl.sheet_names}

    best_curves = []
    for s_name, df_raw in raw_sheets.items():
        if df_raw is None or df_raw.empty:
            continue
        for r_idx in range(min(40, len(df_raw))):
            row_vals = [str(v).strip() if pd.notna(v) else "" for v in df_raw.iloc[r_idx].tolist()]
            row_lower = [v.lower() for v in row_vals]

            disp_cols = [
                c for c, txt in enumerate(row_lower)
                if any(k in txt for k in ("disp", "delta", "dl", "תזוזה"))
            ]
            tau_cols = [
                c for c, txt in enumerate(row_lower)
                if any(k in txt for k in ("shear", "tau", "גזירה"))
            ]
            if not disp_cols and len(row_lower) >= 2:
                if "mm" in row_lower[0] and ("kpa" in row_lower[1] or "kg" in row_lower[1]):
                    disp_cols = [0]
                    tau_cols = [1]

            if disp_cols and tau_cols:
                for d_col in disp_cols:
                    cand_taus = [t for t in tau_cols if t > d_col]
                    if not cand_taus:
                        continue
                    t_col = cand_taus[0]
                    hdr_t = row_lower[t_col]
                    is_kgcm2 = ("kg" in hdr_t and "cm" in hdr_t)

                    sig_n_val = 100.0
                    for look_r in range(max(0, r_idx - 4), r_idx + 1):
                        for look_c in range(max(0, d_col - 1), min(len(df_raw.columns), t_col + 2)):
                            cell_s = str(df_raw.iat[look_r, look_c]) if pd.notna(df_raw.iat[look_r, look_c]) else ""
                            m_sig = re.search(r"(?:sigma|normal|נורמלי)[^\d]{0,12}(\d+(?:\.\d+)?)", cell_s, re.IGNORECASE)
                            if m_sig:
                                val_found = float(m_sig.group(1))
                                sig_n_val = val_found * 98.0665 if ("kg" in cell_s.lower() or val_found <= 10.0) else val_found

                    sub_df = df_raw.iloc[r_idx + 1 :, [d_col, t_col]].copy()
                    sub_df.columns = ["disp", "tau"]
                    sub_df["disp"] = pd.to_numeric(sub_df["disp"], errors="coerce")
                    sub_df["tau"] = pd.to_numeric(sub_df["tau"], errors="coerce")
                    sub_df = sub_df.dropna().reset_index(drop=True)
                    sub_df = sub_df[(sub_df["disp"] >= 0.0) & (sub_df["tau"] >= 0.0)].reset_index(drop=True)

                    if len(sub_df) >= 4:
                        if is_kgcm2 or (sub_df["tau"].max() < 15.0 and "kpa" not in hdr_t):
                            sub_df["tau"] = sub_df["tau"] * 98.0665
                        best_curves.append({
                            "label": f"{s_name} (sigma_n = {sig_n_val:.1f} kPa)",
                            "sigma_n": sig_n_val,
                            "disp_mm": sub_df["disp"].values.astype(float),
                            "tau_kpa": sub_df["tau"].values.astype(float),
                        })
        if best_curves:
            break

    if not best_curves:
        return None

    sig_list, t_peak_list, t_res_list, wp_list, wr_list = [], [], [], [], []
    for c in best_curves:
        d_arr = c["disp_mm"]
        t_arr = c["tau_kpa"]
        idx_pk = int(np.argmax(t_arr))
        t_pk = float(t_arr[idx_pk])
        w_pk = max(float(d_arr[idx_pk]), 0.3)

        tail_mask = d_arr >= max(w_pk * 1.3, d_arr[-1] * 0.75)
        t_rs = float(np.mean(t_arr[tail_mask])) if np.any(tail_mask) else float(t_arr[-1])
        t_rs = min(t_rs, t_pk)
        if np.any(tail_mask):
            w_rs = max(float(d_arr[tail_mask][0]), w_pk + 1.0)
        else:
            w_rs = max(float(d_arr[-1]), w_pk + 2.0)

        sig_list.append(c["sigma_n"])
        t_peak_list.append(t_pk)
        t_res_list.append(t_rs)
        wp_list.append(w_pk)
        wr_list.append(w_rs)

    sig_arr = np.array(sig_list, dtype=float)
    tp_arr = np.array(t_peak_list, dtype=float)
    tr_arr = np.array(t_res_list, dtype=float)

    if len(sig_arr) >= 2 and np.std(sig_arr) > 1.0:
        slope_p, _ = np.polyfit(sig_arr, tp_arr, 1)
        slope_r, _ = np.polyfit(sig_arr, tr_arr, 1)
        delta_peak = float(np.clip(np.degrees(np.arctan(max(slope_p, 0.05))), 5.0, 55.0))
        delta_res = float(np.clip(np.degrees(np.arctan(max(slope_r, 0.04))), 4.0, delta_peak))
    else:
        delta_peak = float(np.clip(np.degrees(np.arctan(tp_arr[0] / max(sig_arr[0], 1.0))), 5.0, 55.0))
        delta_res = float(np.clip(np.degrees(np.arctan(tr_arr[0] / max(sig_arr[0], 1.0))), 4.0, delta_peak))

    return {
        "curves": best_curves,
        "delta_peak": round(delta_peak, 1),
        "w_peak": round(float(np.mean(wp_list)), 2),
        "delta_res": round(delta_res, 1),
        "w_res": round(float(np.mean(wr_list)), 2),
    }


def render_shared_soil_toolbar(
    local_df_key: str,
    mat_name: str,
    is_swelling_model: bool = False,
    project_prefix: str = "sc",
):
    if "master_soil_df" not in st.session_state:
        st.session_state["master_soil_df"] = st.session_state[local_df_key].copy()

    st.markdown(
        '<div style="font-family:\'Times New Roman\', serif; font-size:14.5px; color:#1f497d; font-weight:bold; margin-bottom:6px;">'
        'Shared Site Soil Profile, Direct Shear Lab Import &amp; Full Project Manager'
        '</div>',
        unsafe_allow_html=True,
    )

    p_c1, p_c2 = st.columns([1.4, 2.6])
    with p_c1:
        proj_name = st.text_input(
            "Project File Name:",
            value=st.session_state.get("active_project_name", "Geotech_Pile_Project"),
            key=f"{local_df_key}_proj_name_in",
        ).strip()
        if not proj_name:
            proj_name = "Geotech_Pile_Project"
        st.session_state["active_project_name"] = proj_name
    with p_c2:
        st.caption(
            "Tip: To always choose your exact folder on your computer when saving, enable "
            "'Ask where to save each file before downloading' in Chrome/Edge Downloads settings."
        )

    tb_c1, tb_c2, tb_c3, tb_c4, tb_c5 = st.columns([0.95, 0.95, 1.1, 1.0, 1.15])

    with tb_c1:
        if st.button("Save Shared Profile", key=f"{local_df_key}_save_master", use_container_width=True):
            st.session_state["master_soil_df"] = st.session_state[local_df_key].copy()
            st.success("Saved as Master Site Soil Profile for all models.")

    with tb_c2:
        if st.button("Load Shared Profile", key=f"{local_df_key}_load_master", use_container_width=True):
            master_copy = st.session_state["master_soil_df"].copy()
            if is_swelling_model:
                if "Swelling Layer?" not in master_copy.columns:
                    master_copy["Swelling Layer?"] = master_copy["Soil Type"].astype(str).str.lower().str.contains("clay|marl")
                if "Max Free Swell Δh_max (mm)" not in master_copy.columns:
                    master_copy["Max Free Swell Δh_max (mm)"] = 25.0
                if "Max Swell Pressure σ_swell (kPa)" not in master_copy.columns:
                    master_copy["Max Swell Pressure σ_swell (kPa)"] = 150.0
            else:
                keep_cols = [
                    "Layer Thickness (m)",
                    "Bottom Depth (m)",
                    "Soil Type",
                    "Initial Pressuremeter σ'h (kPa)",
                    "Peak Friction δ_peak (°)",
                    "Peak Disp w_peak (mm)",
                    "Residual Friction δ_res (°)",
                    "Residual Disp w_res (mm)",
                ]
                avail_cols = [c for c in keep_cols if c in master_copy.columns]
                master_copy = master_copy[avail_cols].copy()

            st.session_state[local_df_key] = master_copy.reset_index(drop=True)
            st.session_state[f"{project_prefix}_editor_ver"] = st.session_state.get(f"{project_prefix}_editor_ver", 0) + 1
            st.rerun()
    sidebar_params = {}
    sb_map = (
        (f"{project_prefix}_pile_mat", "Material"),
        (f"{project_prefix}_E", "E_kPa"),
        (f"{project_prefix}_D", "D_m"),
        (f"{project_prefix}_L", "L_m"),
        (f"{project_prefix}_P_max", "P_max_kN"),
        (f"{project_prefix}_T_max", "T_max_kN"),
        (f"{project_prefix}_base_model", "Base_Model"),
        (f"{project_prefix}_q_ult", "q_ult_kPa"),
        (f"{project_prefix}_k_init", "k_init_kPa_m"),
        (f"{project_prefix}_B_parab", "B_parab"),
        (f"{project_prefix}_pm_mode", "PM_Mode"),
        (f"{project_prefix}_gwt_depth", "GWT_Depth_m"),
    )
    for k_sb, k_meta in sb_map:
        if k_sb in st.session_state:
            sidebar_params[k_meta] = st.session_state[k_sb]

    xl_out = io.BytesIO()
    with pd.ExcelWriter(xl_out, engine="xlsxwriter") as writer:
        st.session_state[local_df_key].to_excel(
            writer, sheet_name="Soil_Profile", index=False
        )
        head_cands = (
            "field_test_df",
            f"{project_prefix}_field_test_df",
            f"{project_prefix}_field_df",
        )
        for cand_key in head_cands:
            if cand_key in st.session_state:
                val_df = st.session_state[cand_key]
                if isinstance(val_df, pd.DataFrame):
                    val_df.to_excel(writer, sheet_name="Head_Load_Test", index=False)
                    break
        multi_key = f"{project_prefix}_multi_stage_sensors_df"
        if multi_key in st.session_state:
            m_df = st.session_state[multi_key]
            if isinstance(m_df, pd.DataFrame):
                m_df.to_excel(writer, sheet_name="Depth_Sensors_By_Load", index=False)
        meta_row = {
            "Project_Name": proj_name,
            "Material": mat_name,
            "Prefix": project_prefix,
        }
        meta_row.update(sidebar_params)
        pd.DataFrame([meta_row]).to_excel(writer, sheet_name="Project_Meta", index=False)

    xl_bytes = xl_out.getvalue()
    clean_chars = [c if c.isalnum() or c in ("_", "-") else "_" for c in proj_name]
    safe_fname = "".join(clean_chars) + ".xlsx"

    with tb_c3:
        st.download_button(
            label="Save Full Project (.xlsx)",
            data=xl_bytes,
            file_name=safe_fname,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{local_df_key}_dl_xl",
            use_container_width=True,
        )

    with tb_c4:
        show_imp = st.toggle(
            "Load Project (.xlsx)", value=False, key=f"{local_df_key}_imp_toggle"
        )

    with tb_c5:
        show_lab_imp = st.toggle(
            "Direct Shear Lab (.xlsx)", value=False, key=f"{local_df_key}_lab_toggle"
        )

    b64_xl = base64.b64encode(xl_bytes).decode("ascii")
    js_code = (
        f'<div style="margin-top:-6px; margin-bottom:4px;">'
        f'<button id="saveAsBtn_{local_df_key}" style="font-family:\'Times New Roman\',serif;'
        f'font-size:13.5px;background-color:#ebf5fb;color:#1f497d;border:1px solid #2e86c1;'
        f'border-radius:5px;padding:4px 12px;cursor:pointer;font-weight:bold;">'
        f'Choose Folder on PC &amp; Save Project As... ({safe_fname})</button>'
        f'<span id="saveStatus_{local_df_key}" style="font-family:\'Times New Roman\',serif;'
        f'font-size:12.5px;color:#117864;margin-left:8px;"></span></div>'
        f'<script>document.getElementById("saveAsBtn_{local_df_key}").onclick=async function(){{'
        f'const b64="{b64_xl}";const bin=atob(b64);const bytes=new Uint8Array(bin.length);'
        f'for(let i=0;i<bin.length;i++)bytes[i]=bin.charCodeAt(i);'
        f'const blob=new Blob([bytes],{{type:"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}});'
        f'if(window.showSaveFilePicker){{try{{const h=await window.showSaveFilePicker({{'
        f'suggestedName:{json.dumps(safe_fname)},types:[{{description:"Excel Project",'
        f'accept:{{"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet":[".xlsx"]}}}}]}});'
        f'const w=await h.createWritable();await w.write(blob);await w.close();'
        f'document.getElementById("saveStatus_{local_df_key}").innerText="Saved!";}}catch(e){{}}}}'
        f'else{{const a=document.createElement("a");a.href=URL.createObjectURL(blob);'
        f'a.download={json.dumps(safe_fname)};a.click();}}}};</script>'
    )
    components.html(js_code, height=38)
    if show_lab_imp:
        with st.container(border=True):
            st.markdown("#### Direct Shear Laboratory Curve Import & Layer Calibration")
            st.caption("Upload Direct Shear test Excel/CSV (Displacement [mm] & Shear Stress [kg/cm2 or kPa]).")
            lab_file = st.file_uploader(
                "Select Direct Shear Lab File (.xlsx / .xls / .csv):",
                type=["xlsx", "xls", "csv"],
                key=f"{local_df_key}_lab_file_up",
            )
            if lab_file is not None:
                parsed_lab = _parse_direct_shear_file(lab_file)
                if parsed_lab is None:
                    st.error("Could not detect Displacement (mm) and Shear Stress columns.")
                else:
                    lc1, lc2 = st.columns([1.2, 1.3])
                    with lc1:
                        st.success(
                            f"Extracted Interface Law:\n"
                            f"• δ_peak = {parsed_lab['delta_peak']}° | w_peak = {parsed_lab['w_peak']} mm\n"
                            f"• δ_res = {parsed_lab['delta_res']}° | w_res = {parsed_lab['w_res']} mm"
                        )
                        cur_layers = st.session_state[local_df_key]
                        if len(cur_layers) > 0:
                            layer_opts = [
                                f"Layer {i+1}: {cur_layers.at[i, 'Soil Type']} ({cur_layers.at[i, 'Bottom Depth (m)']} m)"
                                for i in range(len(cur_layers))
                            ]
                            sel_l = st.selectbox("Target Soil Layer:", options=layer_opts, key=f"{local_df_key}_lab_tgt")
                            t_idx = layer_opts.index(sel_l)
                            if st.button("Apply Lab Parameters to Layer", type="primary", key=f"{local_df_key}_apply_lab", use_container_width=True):
                                upd_df = st.session_state[local_df_key].copy()
                                upd_df.at[t_idx, "Peak Friction δ_peak (°)"] = parsed_lab["delta_peak"]
                                upd_df.at[t_idx, "Peak Disp w_peak (mm)"] = parsed_lab["w_peak"]
                                upd_df.at[t_idx, "Residual Friction δ_res (°)"] = parsed_lab["delta_res"]
                                upd_df.at[t_idx, "Residual Disp w_res (mm)"] = parsed_lab["w_res"]
                                st.session_state[local_df_key] = upd_df
                                st.session_state[f"{project_prefix}_editor_ver"] = st.session_state.get(f"{project_prefix}_editor_ver", 0) + 1
                                st.rerun()
                    with lc2:
                        fig_lab, ax_lab = plt.subplots(figsize=(5.2, 3.3))
                        cmap_l = plt.get_cmap("tab10")
                        for idx_c, c_item in enumerate(parsed_lab["curves"]):
                            col_l = cmap_l(idx_c % 10)
                            ax_lab.plot(c_item["disp_mm"], c_item["tau_kpa"], "o-", markersize=3.5, linewidth=1.4, color=col_l, label=f"Lab: {c_item['label']}")
                            sig_v = c_item["sigma_n"]
                            tp_f = sig_v * np.tan(np.radians(parsed_lab["delta_peak"]))
                            tr_f = sig_v * np.tan(np.radians(parsed_lab["delta_res"]))
                            wp_f, wr_f = parsed_lab["w_peak"], max(parsed_lab["w_res"], parsed_lab["w_peak"] + 0.5)
                            w_mx = max(float(np.max(c_item["disp_mm"])), wr_f * 1.1)
                            ax_lab.plot([0.0, wp_f, wr_f, w_mx], [0.0, tp_f, tr_f, tr_f], "--", linewidth=2.0, color=col_l, label=f"Fit (σ_n={sig_v:.0f})")
                        ax_lab.set_xlabel("Displacement ΔL (mm)", fontname="Times New Roman", fontsize=9.5, fontweight="bold")
                        ax_lab.set_ylabel("Shear Stress τ (kPa)", fontname="Times New Roman", fontsize=9.5, fontweight="bold")
                        ax_lab.set_title("Direct Shear Lab Data vs. Fitted t-z Law", fontname="Times New Roman", fontsize=10.5, fontweight="bold")
                        ax_lab.grid(True, linestyle="--", alpha=0.5)
                        ax_lab.legend(fontsize=7.5, loc="best")
                        plt.tight_layout()
                        st.pyplot(fig_lab)

    if show_imp:
        up_file = st.file_uploader("Select Saved Project Excel (.xlsx):", type=["xlsx", "xls"], key=f"{local_df_key}_up_xl")
        if up_file is not None:
            file_sig = f"{up_file.name}_{up_file.size}"
            if st.session_state.get(f"{local_df_key}_last_up") != file_sig:
                try:
                    xl_file = pd.ExcelFile(up_file)
                    s_names = xl_file.sheet_names
                    imp_df = pd.read_excel(xl_file, sheet_name="Soil_Profile") if "Soil_Profile" in s_names else (pd.read_excel(xl_file, sheet_name="Soil Input Data", skiprows=2) if "Soil Input Data" in s_names else pd.read_excel(xl_file, sheet_name=s_names[0]))
                    if "Layer Thickness (m)" in imp_df.columns and "Soil Type" in imp_df.columns:
                        imp_df = imp_df.dropna(subset=["Layer Thickness (m)", "Soil Type"]).reset_index(drop=True)
                        th_col = pd.to_numeric(imp_df["Layer Thickness (m)"], errors="coerce").fillna(1.0).clip(lower=0.05)
                        imp_df["Layer Thickness (m)"] = th_col.round(3)
                        imp_df["Bottom Depth (m)"] = th_col.cumsum().round(3)
                        for idx_r in range(len(imp_df)):
                            dp, wp, dr, wr = get_interface_params(mat_name, str(imp_df.at[idx_r, "Soil Type"]).strip())
                            for c_n, v_d in (("Peak Friction δ_peak (°)", dp), ("Peak Disp w_peak (mm)", wp), ("Residual Friction δ_res (°)", dr), ("Residual Disp w_res (mm)", wr)):
                                if c_n not in imp_df.columns or pd.isna(imp_df.at[idx_r, c_n]):
                                    imp_df.at[idx_r, c_n] = v_d
                        st.session_state[local_df_key] = imp_df.reset_index(drop=True)
                        st.session_state["master_soil_df"] = imp_df.reset_index(drop=True)
                        st.session_state[f"{project_prefix}_editor_ver"] = st.session_state.get(f"{project_prefix}_editor_ver", 0) + 1
                        if "Head_Load_Test" in s_names:
                            h_df = pd.read_excel(xl_file, sheet_name="Head_Load_Test")
                            for ck in ("field_test_df", f"{project_prefix}_field_test_df", f"{project_prefix}_field_df"):
                                st.session_state[ck] = h_df.copy()
                        if "Depth_Sensors_By_Load" in s_names:
                            st.session_state[f"{project_prefix}_multi_stage_sensors_df"] = pd.read_excel(xl_file, sheet_name="Depth_Sensors_By_Load").copy()
                        pending_sb = {}
                        if "Project_Meta" in s_names:
                            m_in = pd.read_excel(xl_file, sheet_name="Project_Meta")
                            if len(m_in) > 0:
                                if "Project_Name" in m_in.columns and pd.notna(m_in.at[0, "Project_Name"]):
                                    st.session_state["active_project_name"] = str(m_in.at[0, "Project_Name"])
                                for cm, ks in (("Material", f"{project_prefix}_pile_mat"), ("E_kPa", f"{project_prefix}_E"), ("D_m", f"{project_prefix}_D"), ("L_m", f"{project_prefix}_L"), ("P_max_kN", f"{project_prefix}_P_max"), ("T_max_kN", f"{project_prefix}_T_max"), ("Base_Model", f"{project_prefix}_base_model"), ("q_ult_kPa", f"{project_prefix}_q_ult"), ("k_init_kPa_m", f"{project_prefix}_k_init"), ("B_parab", f"{project_prefix}_B_parab"), ("PM_Mode", f"{project_prefix}_pm_mode"), ("GWT_Depth_m", f"{project_prefix}_gwt_depth")):
                                    if cm in m_in.columns and pd.notna(m_in.at[0, cm]):
                                        pending_sb[ks] = m_in.at[0, cm]
                        if pending_sb:
                            st.session_state["pending_loaded_sidebar"] = pending_sb
                        st.session_state[f"{local_df_key}_last_up"] = file_sig
                        st.rerun()
                    else:
                        st.error("Excel must contain 'Layer Thickness (m)' and 'Soil Type' columns.")
                except Exception as exc:
                    st.error(f"Failed to read Project Excel: {exc}")
def render_comparison_report_builder(soil_df: pd.DataFrame = None, batch_rows: list = None):
    if "project_comparison_items" not in st.session_state:
        st.session_state["project_comparison_items"] = []
    st.markdown("---")
    st.subheader("4. Multi-Method Objective Comparison Report Builder")
    c_btn1, c_btn2 = st.columns([1.5, 1.0])
    with c_btn1:
        if batch_rows and st.button("Add Evaluated Methods to Comparison Report", type="primary", use_container_width=True):
            for item in batch_rows:
                row_copy = dict(item)
                row_copy.setdefault("Engineer Notes", "")
                st.session_state["project_comparison_items"].append(row_copy)
            st.success(f"Added {len(batch_rows)} evaluated method(s).")
    with c_btn2:
        if st.session_state["project_comparison_items"] and st.button("Clear Comparison List", use_container_width=True):
            st.session_state["project_comparison_items"] = []
            st.rerun()
    items = st.session_state["project_comparison_items"]
    if not items:
        st.info("Click 'Add Evaluated Methods to Comparison Report' above to include calculation results.")
        return
    edited_comp_df = st.data_editor(pd.DataFrame(items), num_rows="dynamic", use_container_width=True, hide_index=True, key="project_comp_report_editor")
    st.session_state["project_comparison_items"] = edited_comp_df.to_dict(orient="records")
