import numpy as np
import pandas as pd

# =========================================================================
# CENTRAL INTERFACE DIRECT SHEAR LIBRARY (SOILS & ROCKS)
# Anchored to sigma_n = 100 kPa direct shear curves: delta = arctan(tau / sigma_n)
# =========================================================================

SOIL_COLORS = {
    "Fill": "#d5d8dc",
    "Silt": "#d4efdf",
    "Marl": "#fcf3cf",
    "Loose Sand": "#f9e79f",
    "Dense Sand": "#f5b041",
    "Clay": "#d98880",
    "Kurkar": "#d7bde2",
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
        "Clay": (25.6, 5.0, 20.8, 12.0),
        "Marl": (29.5, 3.5, 23.0, 10.0),
        "Silt": (27.5, 4.0, 23.5, 10.0),
        "Fill": (25.0, 4.0, 24.0, 9.0),
        "Kurkar": (39.0, 2.0, 33.0, 10.0),
        "Chalk": (35.0, 1.5, 27.0, 6.0),
        "Soft Limestone": (39.5, 1.2, 32.0, 5.0),
        "Hard Limestone / Dolomite": (44.0, 0.8, 36.0, 4.0),
        "Weathered Basalt": (41.0, 1.0, 34.0, 4.5),
    },
    "Rough Steel": {
        "Dense Sand": (31.8, 2.5, 27.5, 12.0),
        "Loose Sand": (26.5, 3.5, 24.5, 10.0),
        "Clay": (19.8, 4.5, 16.2, 12.0),
        "Marl": (23.5, 3.5, 19.0, 10.0),
        "Silt": (22.0, 4.0, 18.5, 10.0),
        "Fill": (20.5, 4.0, 19.0, 9.0),
        "Kurkar": (33.0, 2.0, 28.5, 10.0),
        "Chalk": (28.5, 1.5, 22.5, 6.0),
        "Soft Limestone": (32.0, 1.2, 26.5, 5.0),
        "Hard Limestone / Dolomite": (35.5, 0.8, 29.0, 4.0),
        "Weathered Basalt": (33.5, 1.0, 27.5, 4.5),
    },
    "Smooth Steel": {
        "Dense Sand": (23.7, 1.5, 21.8, 12.0),
        "Loose Sand": (20.5, 2.0, 19.5, 10.0),
        "Clay": (19.8, 4.5, 16.2, 12.0),
        "Marl": (19.0, 2.5, 16.5, 10.0),
        "Silt": (18.5, 2.5, 16.5, 10.0),
        "Fill": (17.5, 3.0, 16.5, 9.0),
        "Kurkar": (25.0, 1.5, 22.5, 10.0),
        "Chalk": (22.0, 1.2, 18.5, 6.0),
        "Soft Limestone": (24.5, 1.0, 21.0, 5.0),
        "Hard Limestone / Dolomite": (27.0, 0.8, 23.0, 4.0),
        "Weathered Basalt": (25.5, 1.0, 21.5, 4.5),
    },
    "Wood": {
        "Dense Sand": (34.2, 3.0, 29.2, 12.0),
        "Loose Sand": (28.5, 3.8, 26.5, 10.0),
        "Clay": (23.3, 5.5, 19.3, 12.0),
        "Marl": (26.5, 4.0, 21.5, 10.0),
        "Silt": (25.0, 4.2, 21.5, 10.0),
        "Fill": (23.0, 4.5, 21.5, 9.0),
        "Kurkar": (35.5, 2.5, 30.5, 10.0),
        "Chalk": (31.0, 1.8, 24.5, 6.0),
        "Soft Limestone": (34.5, 1.5, 28.0, 5.0),
        "Hard Limestone / Dolomite": (38.0, 1.0, 31.0, 4.0),
        "Weathered Basalt": (36.0, 1.2, 29.5, 4.5),
    },
    "HDPE Plastic": {
        "Dense Sand": (18.8, 1.5, 17.2, 12.0),
        "Loose Sand": (16.5, 2.0, 15.5, 10.0),
        "Clay": (14.6, 4.0, 12.4, 12.0),
        "Marl": (15.5, 2.5, 13.5, 10.0),
        "Silt": (15.0, 2.5, 13.5, 10.0),
        "Fill": (14.0, 3.0, 13.0, 9.0),
        "Kurkar": (20.0, 1.5, 18.0, 10.0),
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
        "Marl": (75.0, 8.0),
        "Silt": (55.0, 6.0),
        "Clay": (60.0, 5.0),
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


def render_shared_soil_toolbar(local_df_key: str, mat_name: str, is_swelling_model: bool = False):
    """
    Shared Soil Profile Manager & Excel Import/Export Toolbar for all models.
    - Stores/loads 'master_soil_df' across the entire suite.
    - Imports/exports clean Excel (.xlsx) soil profiles.
    """
    if "master_soil_df" not in st.session_state:
        st.session_state["master_soil_df"] = st.session_state[local_df_key].copy()

    st.markdown(
        """
        <div style="font-family:'Times New Roman', serif; font-size:14px; color:#1f497d; font-weight:bold; margin-bottom:4px;">
            Shared Site Soil Profile &amp; Excel Manager (Cross-Model Sync)
        </div>
        """,
        unsafe_allow_html=True,
    )

    tb_c1, tb_c2, tb_c3, tb_c4 = st.columns([1.25, 1.25, 1.25, 1.55])

    with tb_c1:
        if st.button("Save to Shared Site Profile", key=f"{local_df_key}_save_master", use_container_width=True):
            st.session_state["master_soil_df"] = st.session_state[local_df_key].copy()
            st.success("Saved as Master Site Soil Profile for all models.")

    with tb_c2:
        if st.button("Load Shared Site Profile", key=f"{local_df_key}_load_master", use_container_width=True):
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

    with tb_c3:
        xl_out = io.BytesIO()
        with pd.ExcelWriter(xl_out, engine="xlsxwriter") as writer:
            st.session_state[local_df_key].to_excel(writer, sheet_name="Soil_Profile", index=False)
        st.download_button(
            label="Export Soil Excel (.xlsx)",
            data=xl_out.getvalue(),
            file_name="Site_Soil_Profile.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"{local_df_key}_dl_xl",
            use_container_width=True,
        )

    with tb_c4:
        up_file = st.file_uploader(
            "Import Soil Excel (.xlsx)",
            type=["xlsx", "xls"],
            key=f"{local_df_key}_up_xl",
            label_visibility="collapsed",
        )
        if up_file is not None:
            file_sig = f"{up_file.name}_{up_file.size}"
            if st.session_state.get(f"{local_df_key}_last_up") != file_sig:
                try:
                    imp_df = pd.read_excel(up_file)
                    if "Layer Thickness (m)" in imp_df.columns and "Soil Type" in imp_df.columns:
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
                        st.session_state[f"{local_df_key}_last_up"] = file_sig
                        st.rerun()
                    else:
                        st.error("Excel must contain 'Layer Thickness (m)' and 'Soil Type' columns.")
                except Exception as exc:
                    st.error(f"Failed to read Excel: {exc}")
