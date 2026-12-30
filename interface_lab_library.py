import numpy as np
import pandas as pd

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

# Tuple format: (delta_peak_deg, w_peak_mm, delta_res_deg, w_res_mm)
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
import io
import pandas as pd
import streamlit as st

def render_shared_soil_toolbar(
    local_df_key: str,
    mat_name: str,
    is_swelling_model: bool = False,
    project_prefix: str = "sc",
):
    import base64
    import json
    import streamlit.components.v1 as components

    if "master_soil_df" not in st.session_state:
        st.session_state["master_soil_df"] = st.session_state[local_df_key].copy()

    st.markdown(
        """
        <div style="font-family:'Times New Roman', serif; font-size:14.5px; color:#1f497d; font-weight:bold; margin-bottom:6px;">
            Shared Site Soil Profile &amp; Full Project Save/Load Manager
        </div>
        """,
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

    tb_c1, tb_c2, tb_c3, tb_c4 = st.columns([1.0, 1.0, 1.15, 1.05])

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
            st.rerun()

    sidebar_params = {}
    for k_sb, k_meta in (
        ("sc_pile_mat", "Material"),
        ("sc_E", "E_kPa"),
        ("sc_D", "D_m"),
        ("sc_L", "L_m"),
        ("sc_P_max", "P_max_kN"),
        ("sc_base_model", "Base_Model"),
        ("sc_q_ult", "q_ult_kPa"),
        ("sc_k_init", "k_init_kPa_m"),
        ("sc_B_parab", "B_parab"),
        ("sc_pm_mode", "PM_Mode"),
        ("sc_gwt_depth", "GWT_Depth_m"),
    ):

        if k_sb in st.session_state:
            sidebar_params[k_meta] = st.session_state[k_sb]

    xl_out = io.BytesIO()
    with pd.ExcelWriter(xl_out, engine="xlsxwriter") as writer:
        st.session_state[local_df_key].to_excel(writer, sheet_name="Soil_Profile", index=False)
        for cand_key in ("field_test_df", f"{project_prefix}_field_test_df", f"{project_prefix}_field_df"):
            if cand_key in st.session_state and isinstance(st.session_state[cand_key], pd.DataFrame):
                st.session_state[cand_key].to_excel(writer, sheet_name="Head_Load_Test", index=False)
                break
        multi_key = f"{project_prefix}_multi_stage_sensors_df"
        if multi_key in st.session_state and isinstance(st.session_state[multi_key], pd.DataFrame):
            st.session_state[multi_key].to_excel(writer, sheet_name="Depth_Sensors_By_Load", index=False)
        meta_row = {"Project_Name": proj_name, "Material": mat_name, "Prefix": project_prefix}
        meta_row.update(sidebar_params)
        pd.DataFrame([meta_row]).to_excel(writer, sheet_name="Project_Meta", index=False)

    xl_bytes = xl_out.getvalue()
    safe_fname = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in proj_name) + ".xlsx"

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
        show_imp = st.toggle("Load Project (.xlsx)", value=False, key=f"{local_df_key}_imp_toggle")

    b64_xl = base64.b64encode(xl_bytes).decode("ascii")
    components.html(
        f"""
        <div style="margin-top:-6px; margin-bottom:4px;">
            <button id="saveAsBtn_{local_df_key}" style="
                font-family: 'Times New Roman', serif; font-size: 13.5px;
                background-color: #ebf5fb; color: #1f497d; border: 1px solid #2e86c1;
                border-radius: 5px; padding: 4px 12px; cursor: pointer; font-weight: bold;
            ">Choose Folder on PC &amp; Save Project As... ({safe_fname})</button>
            <span id="saveStatus_{local_df_key}" style="font-family:'Times New Roman', serif; font-size:12.5px; color:#117864; margin-left:8px;"></span>
        </div>
        <script>
        document.getElementById("saveAsBtn_{local_df_key}").onclick = async function() {{
            const b64 = "{b64_xl}";
            const binStr = atob(b64);
            const bytes = new Uint8Array(binStr.length);
            for (let i = 0; i < binStr.length; i++) bytes[i] = binStr.charCodeAt(i);
            const blob = new Blob([bytes], {{type: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}});
            if (window.showSaveFilePicker) {{
                try {{
                    const handle = await window.showSaveFilePicker({{
                        suggestedName: {json.dumps(safe_fname)},
                        types: [{{description: "Excel Project File", accept: {{"application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": [".xlsx"]}}}}]
                    }});
                    const writable = await handle.createWritable();
                    await writable.write(blob);
                    await writable.close();
                    document.getElementById("saveStatus_{local_df_key}").innerText = "Saved to selected folder!";
                }} catch (err) {{}}
            }} else {{
                const a = document.createElement("a");
                a.href = URL.createObjectURL(blob);
                a.download = {json.dumps(safe_fname)};
                a.click();
            }}
        }};
        </script>
        """,
        height=38,
    )
    if show_imp:
        up_file = st.file_uploader(
            "Select Saved Project or Soil Profile Excel File (.xlsx):",
            type=["xlsx", "xls"],
            key=f"{local_df_key}_up_xl",
        )
        if up_file is not None:
            file_sig = f"{up_file.name}_{up_file.size}"
            if st.session_state.get(f"{local_df_key}_last_up") != file_sig:
                try:
                    xl_file = pd.ExcelFile(up_file)
                    sheet_names = xl_file.sheet_names
                    if "Soil_Profile" in sheet_names:
                        imp_df = pd.read_excel(xl_file, sheet_name="Soil_Profile")
                    elif "Soil Input Data" in sheet_names:
                        imp_df = pd.read_excel(xl_file, sheet_name="Soil Input Data", skiprows=2)
                    else:
                        imp_df = pd.read_excel(xl_file, sheet_name=sheet_names[0])

                    if "Layer Thickness (m)" in imp_df.columns and "Soil Type" in imp_df.columns:
                        imp_df = imp_df.dropna(subset=["Layer Thickness (m)", "Soil Type"]).reset_index(drop=True)
                        th_col = pd.to_numeric(imp_df["Layer Thickness (m)"], errors="coerce").fillna(1.0).clip(lower=0.05)
                        imp_df["Layer Thickness (m)"] = th_col.round(3)
                        imp_df["Bottom Depth (m)"] = th_col.cumsum().round(3)
                        for idx_r in range(len(imp_df)):
                            s_name = str(imp_df.at[idx_r, "Soil Type"]).strip()
                            dp, wp, dr, wr = get_interface_params(mat_name, s_name)
                            if "Peak Friction δ_peak (°)" not in imp_df.columns or pd.isna(imp_df.at[idx_r, "Peak Friction δ_peak (°)"]):
                                imp_df.at[idx_r, "Peak Friction δ_peak (°)"] = dp
                            if "Peak Disp w_peak (mm)" not in imp_df.columns or pd.isna(imp_df.at[idx_r, "Peak Disp w_peak (mm)"]):
                                imp_df.at[idx_r, "Peak Disp w_peak (mm)"] = wp
                            if "Residual Friction δ_res (°)" not in imp_df.columns or pd.isna(imp_df.at[idx_r, "Residual Friction δ_res (°)"]):
                                imp_df.at[idx_r, "Residual Friction δ_res (°)"] = dr
                            if "Residual Disp w_res (mm)" not in imp_df.columns or pd.isna(imp_df.at[idx_r, "Residual Disp w_res (mm)"]):
                                imp_df.at[idx_r, "Residual Disp w_res (mm)"] = wr

                        st.session_state[local_df_key] = imp_df.reset_index(drop=True)
                        st.session_state["master_soil_df"] = imp_df.reset_index(drop=True)

                        if "Head_Load_Test" in sheet_names:
                            head_df = pd.read_excel(xl_file, sheet_name="Head_Load_Test")
                            for cand_key in ("field_test_df", f"{project_prefix}_field_test_df", f"{project_prefix}_field_df"):
                                st.session_state[cand_key] = head_df.copy()
                        if "Depth_Sensors_By_Load" in sheet_names:
                            sens_df = pd.read_excel(xl_file, sheet_name="Depth_Sensors_By_Load")
                            st.session_state[f"{project_prefix}_multi_stage_sensors_df"] = sens_df.copy()

                        pending_sb = {}
                        if "Project_Meta" in sheet_names:
                            meta_in = pd.read_excel(xl_file, sheet_name="Project_Meta")
                            if len(meta_in) > 0:
                                if "Project_Name" in meta_in.columns and pd.notna(meta_in.at[0, "Project_Name"]):
                                    st.session_state["active_project_name"] = str(meta_in.at[0, "Project_Name"])
                                for col_m, key_s in (
                                    ("Material", "sc_pile_mat"), ("E_kPa", "sc_E"), ("D_m", "sc_D"),
                                    ("L_m", "sc_L"), ("P_max_kN", "sc_P_max"), ("Base_Model", "sc_base_model"),
                                    ("q_ult_kPa", "sc_q_ult"), ("k_init_kPa_m", "sc_k_init"), ("B_parab", "sc_B_parab"),
                                    ("PM_Mode", "sc_pm_mode"), ("GWT_Depth_m", "sc_gwt_depth"),
                                ):
                                    if col_m in meta_in.columns and pd.notna(meta_in.at[0, col_m]):
                                        pending_sb[key_s] = meta_in.at[0, col_m]
                        elif "Summary & Results" in sheet_names:
                            sum_in = pd.read_excel(xl_file, sheet_name="Summary & Results", skiprows=2)
                            if "Parameter" in sum_in.columns and "Value" in sum_in.columns:
                                p_map = dict(zip(sum_in["Parameter"].astype(str), sum_in["Value"].astype(str)))
                                for lbl_p, key_s, is_str in (
                                    ("Pile Material", "sc_pile_mat", True),
                                    ("Elastic Modulus E (kPa)", "sc_E", False),
                                    ("Pile Diameter D (m)", "sc_D", False),
                                    ("Operator-Set Pile Length L (m)", "sc_L", False),
                                    ("Evaluation Head Load P0 (kN)", "sc_P_max", False),
                                    ("Ultimate Base Stress q_ult (kPa)", "sc_q_ult", False),
                                    ("Initial Base Stiffness k_init (kPa/m)", "sc_k_init", False),
                                ):

                                    if lbl_p in p_map:
                                        raw_v = p_map[lbl_p].replace(",", "").strip()
                                        pending_sb[key_s] = raw_v if is_str else float(raw_v)

                        if pending_sb:
                            st.session_state["pending_loaded_sidebar"] = pending_sb
                        st.session_state[f"{local_df_key}_last_up"] = file_sig
                        st.rerun()
                    else:
                        st.error("Excel must contain 'Layer Thickness (m)' and 'Soil Type' columns.")
                except Exception as exc:
                    st.error(f"Failed to read Project Excel: {exc}")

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
                if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                    clean_val = ""
                elif isinstance(val, (int, float, str, bool)):
                    clean_val = val
                else:
                    clean_val = str(val)
                ws1.write(start_r + 1 + r_i, c_i, clean_val, f_cell)

        if soil_df is not None and len(soil_df) > 0:
            ws2 = wb.add_worksheet("Site_Soil_Profile")
            ws2.write(0, 0, "Site Soil Stratigraphy & Pressuremeter Data", f_title)
            for col_i, col_name in enumerate(soil_df.columns):
                ws2.write(2, col_i, str(col_name), f_hdr)
                ws2.set_column(col_i, col_i, max(16, len(str(col_name)) + 4))
            for r_i, row_vals in enumerate(soil_df.itertuples(index=False)):
                for c_i, val in enumerate(row_vals):
                    if val is None or (isinstance(val, float) and (np.isnan(val) or np.isinf(val))):
                        clean_val = ""
                    elif isinstance(val, (int, float, str, bool)):
                        clean_val = val
                    else:
                        clean_val = str(val)
                    ws2.write(3 + r_i, c_i, clean_val, f_cell)
    st.download_button(
        label="Download Objective Methods Comparison Report (.xlsx)",
        data=xl_buf.getvalue(),
        file_name="Objective_Foundation_Methods_Comparison.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
