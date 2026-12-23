import io
import re
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from interface_lab_library import (
    MATERIAL_PROPS,
    SOIL_COLORS,
    build_layered_profile_df,
    get_interface_params,
    render_shared_soil_toolbar,
)

st.set_page_config(page_title="AI Voice & Design Advisor", layout="wide")

plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "DejaVu Serif"]

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, label, button, input {
        font-family: 'Times New Roman', Times, serif !important;
    }
    .prof-header {
        color: #2e86c1; font-size: 26px; font-weight: bold;
        text-align: center; line-height: 1.15; margin-bottom: 2px;
    }
    .sub-title {
        color: #1f497d; font-size: 20px; font-weight: bold;
        text-align: center; line-height: 1.2; margin-bottom: 8px;
    }
    </style>
    <div class="prof-header">Prof. Uri Komornik</div>
    <div class="sub-title">Module 11: AI Voice &amp; Multi-Language Foundation Design Advisor</div>
    """,
    unsafe_allow_html=True,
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


def slice_layers_to_length(raw_layers_df, L_elem, max_dz=1.0):
    rows = []
    z_prev = 0.0
    for i in range(len(raw_layers_df)):
        row = raw_layers_df.iloc[i].to_dict()
        z_bot = float(row["Bottom Depth (m)"])
        if z_prev >= L_elem - 1e-6:
            break
        z_end = min(z_bot, L_elem)
        dz_layer = z_end - z_prev
        if dz_layer > 1e-6:
            n_sub = max(1, int(np.ceil(dz_layer / max_dz)))
            sub_dz = dz_layer / n_sub
            for k in range(n_sub):
                sub_row = row.copy()
                sub_row["Layer Thickness (m)"] = round(sub_dz, 3)
                sub_row["Bottom Depth (m)"] = round(z_prev + (k + 1) * sub_dz, 3)
                rows.append(sub_row)
        z_prev = z_end
        if z_bot >= L_elem - 1e-6:
            break
    if len(rows) > 0 and z_prev < L_elem - 1e-6:
        ext_dz = L_elem - z_prev
        n_sub = max(1, int(np.ceil(ext_dz / max_dz)))
        sub_dz = ext_dz / n_sub
        base_row = rows[-1].copy()
        for k in range(n_sub):
            sub_row = base_row.copy()
            sub_row["Layer Thickness (m)"] = round(sub_dz, 3)
            sub_row["Bottom Depth (m)"] = round(z_prev + (k + 1) * sub_dz, 3)
            rows.append(sub_row)
    return pd.DataFrame(rows).reset_index(drop=True)
def evaluate_candidate_foundation(
    layers_df, elem_type, load_dir, mat_name, D_or_B, L_elem,
    B_barrette=2.0, t_wall_m=0.02, q_ult=4500.0, k_base=200000.0,
):
    E = float(MATERIAL_PROPS[mat_name]["E"])
    gamma_m = float(MATERIAL_PROPS[mat_name]["gamma"])
    if elem_type == "Solid Pile":
        A_ax = np.pi * (D_or_B ** 2) / 4.0
        A_base = A_ax
        U_perim = np.pi * D_or_B
    elif elem_type == "Hollow Pile":
        D_in = max(D_or_B - 2.0 * t_wall_m, 0.0)
        A_ax = max(np.pi * ((D_or_B ** 2) - (D_in ** 2)) / 4.0, 1e-5)
        A_base = A_ax
        U_perim = np.pi * D_or_B
    else:
        A_ax = D_or_B * B_barrette
        A_base = A_ax
        U_perim = 2.0 * (D_or_B + B_barrette)

    depths = [0.0] + layers_df["Bottom Depth (m)"].tolist()
    n_s = len(layers_df)
    W_self = gamma_m * A_ax * L_elem

    def _run_from_base(w_b_m):
        w_n = np.zeros(n_s + 1)
        P_n = np.zeros(n_s + 1)
        w_n[n_s] = w_b_m
        if load_dir == "Compression":
            q_b = min(k_base * w_b_m, q_ult)
            P_n[n_s] = A_base * q_b
        else:
            P_n[n_s] = 0.0
        for i in range(n_s - 1, -1, -1):
            dz = max(depths[i + 1] - depths[i], 0.01)
            sig_h = float(layers_df.at[i, "Initial Pressuremeter σ'h (kPa)"])
            t_p = sig_h * np.tan(np.radians(float(layers_df.at[i, "Peak Friction δ_peak (°)"])))
            t_r = sig_h * np.tan(np.radians(float(layers_df.at[i, "Residual Friction δ_res (°)"])))
            w_p = float(layers_df.at[i, "Peak Disp w_peak (mm)"]) / 1000.0
            w_r = float(layers_df.at[i, "Residual Disp w_res (mm)"]) / 1000.0
            w_top_est = w_n[i + 1] + (P_n[i + 1] * dz) / (E * A_ax)
            tm, _ = calc_shear_stress(0.5 * (w_n[i + 1] + w_top_est), t_p, t_r, w_p, w_r)
            dW = (gamma_m * A_ax * dz) if load_dir == "Tension / Uplift" else 0.0
            P_n[i] = P_n[i + 1] + U_perim * dz * tm + dW
            dw_el = (0.5 * (P_n[i] + P_n[i + 1]) * dz) / (E * A_ax)
            w_n[i] = w_n[i + 1] + dw_el
        return float(P_n[0]), float(w_n[0] * 1000.0)

    p_curve, w_curve = [0.0], [0.0]
    p_ult = W_self if load_dir == "Tension / Uplift" else 0.0
    for wb in np.linspace(0.0002, 0.08, 45):
        p_v, w_v = _run_from_base(float(wb))
        p_ult = max(p_ult, p_v)
        if w_v >= w_curve[-1]:
            p_curve.append(p_v)
            w_curve.append(w_v)
    return p_ult, p_curve, w_curve, A_ax

def parse_engineering_prompt(prompt_text):
    txt = str(prompt_text).lower().strip()
    parsed = {
        "elem_type": None, "material": None, "load_dir": None,
        "req_load_kn": None, "min_d_m": None, "min_l_m": None,
        "max_w_mm": None, "gwt_m": None,
    }
    if any(k in txt for k in ("barrette", "slurry", "בארט", "סלארי", "קיר", "حائط", "باريت", "баррет", "стена", "paroi", "pantalla", "schlitzwand")):
        parsed["elem_type"] = "Barrette / Slurry Wall"
    elif any(k in txt for k in ("hollow", "pipe", "חלול", "צינור", "مجوف", "أنبوب", "полая", "труба", "creux", "hueco", "hohl")):
        parsed["elem_type"] = "Hollow Pile"
    elif any(k in txt for k in ("solid", "pile", "כלונס", "מלא", "خازوق", "ركيزة", "свая", "pieu", "pilote", "pfahl")):
        parsed["elem_type"] = "Solid Pile"

    if any(k in txt for k in ("hdpe", "plastic", "recycled", "פלסטיק", "ממוחזר", "بلاستيك", "пластик", "plastique", "plástico", "kunststoff")):
        parsed["material"] = "HDPE Plastic"
    elif any(k in txt for k in ("wood", "timber", "עץ", "خشب", "дерево", "bois", "madera", "holz")):
        parsed["material"] = "Wood"
    elif any(k in txt for k in ("smooth steel", "פלדה חלקה", "فولاذ أملس", "гладкая сталь", "acier lisse", "acero liso", "glatter stahl")):
        parsed["material"] = "Smooth Steel"
    elif any(k in txt for k in ("steel", "פלדה", "فولاذ", "حديد", "сталь", "acier", "acero", "stahl")):
        parsed["material"] = "Rough Steel"
    elif any(k in txt for k in ("concrete", "בטון", "خرسانة", "باطون", "бетон", "béton", "hormigón", "beton")):
        parsed["material"] = "Concrete"

    if any(k in txt for k in ("tension", "uplift", "pullout", "מתיחה", "שליפה", "עקירה", "شد", "سحب", "растяжение", "выдергивание", "traction", "tracción", "zug")):
        parsed["load_dir"] = "Tension / Uplift"
    elif any(k in txt for k in ("compression", "bearing", "לחיצה", "דחיסה", "ضغط", "تحمل", "сжатие", "compression", "compresión", "druck")):
        parsed["load_dir"] = "Compression"

    heb_nums = {
        "מאה": "100", "מאתיים": "200", "שלוש מאות": "300", "ארבע מאות": "400",
        "חמש מאות": "500", "שש מאות": "600", "שבע מאות": "700", "שמונה מאות": "800",
        "תשע מאות": "900", "אלף": "1000", "אלפיים": "2000", "שלושת אלפים": "3000",
        "ארבעת אלפים": "4000", "חמשת אלפים": "5000", "עשרת אלפים": "10000",
    }
    txt_norm = txt
    for word_n, dig_n in sorted(heb_nums.items(), key=lambda x: -len(x[0])):
        txt_norm = txt_norm.replace(word_n, dig_n)
    m_ton = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:ton|tons|tonne|טונות|טון|طن|тонн|т|toneladas)", txt_norm)
    m_kn = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kn|קילו\s*ניוטון|קילוניוטון|كيلونيوتن|кн)", txt_norm)
    if m_ton:
        parsed["req_load_kn"] = float(m_ton.group(1).replace(",", "")) * 10.0
    elif m_kn:
        parsed["req_load_kn"] = float(m_kn.group(1).replace(",", ""))


    m_cm = re.search(r"(?:diameter|dia|קוטר|עובי|רוחב|قطر|عرض|диаметр|ширина|diamètre|largeur|diámetro|ancho|durchmesser|breite|d)?\s*(\d+(?:[.,]\d+)?)\s*(?:cm|ס\"מ|סמ|سم|см)", txt)
    m_dm = re.search(r"(?:diameter|dia|קוטר|עובי|רוחב|قطر|عرض|диаметр|ширина|diamètre|largeur|diámetro|ancho|durchmesser|breite)\s*(?:מינימלי|של|min|minimum|أدنى|мин|mínimo)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|מטר|מ'|متر|م|м|métre|metro|meter)", txt)
    if m_cm:
        parsed["min_d_m"] = float(m_cm.group(1).replace(",", "")) / 100.0
    elif m_dm:
        parsed["min_d_m"] = float(m_dm.group(1).replace(",", ""))

    m_len = re.search(r"(?:length|depth|אורך|עומק|طول|عمق|длина|глубина|longueur|profondeur|longitud|profundidad|länge|tiefe|l)\s*(?:מינימלי|של|min|minimum|أدنى|мин|mínimo)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|מטר|מ'|متر|م|м|métre|metro|meter)", txt)
    if m_len:
        parsed["min_l_m"] = float(m_len.group(1).replace(",", ""))

    m_w = re.search(r"(?:settlement|displacement|uplift|heave|שקיעה|תזוזה|התרוממות|هبوط|إزاحة|осадка|перемещение|tassement|déplacement|asentamiento|setzumg|setzung|w)\s*(?:מקסימלית|מרבית|עד|max|maximum|أقصى|макс|máximo)?\s*(\d+(?:[.,]\d+)?)\s*(?:mm|מ\"מ|ממ|مم|мм)", txt)
    if m_w:
        parsed["max_w_mm"] = float(m_w.group(1).replace(",", ""))

    m_gwt = re.search(r"(?:water|groundwater|gwt|מי תהום|מפלס|مياه|منسوب|вода|уровень|eau|nappe|agua|wasser)\s*(?:בעומק|ב|at|على|на|à|en|bei)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|מטר|מ'|متر|م|м|métre|metro|meter)", txt)
    if m_gwt:
        parsed["gwt_m"] = float(m_gwt.group(1).replace(",", ""))
    return parsed



st.subheader("1. Speak or Type Your Design Request (Any Language)")
st.caption(
    "Click the microphone to speak (Hebrew, English, or any language) or type your requirements below: "
    "Element type, Material (Concrete / Steel / Wood / Recycled Plastic), Compression or Tension, "
    "Soil/GWT, Required Capacity, Minimum Diameter, Minimum Length, and Max Settlement."
)

col_v1, col_v2 = st.columns([1.0, 2.0])
with col_v1:
    audio_val = st.audio_input("Record Voice Request (Click Mic to Speak)")
    voice_lang = st.selectbox(
        "Voice Language:",
        (
            "he-IL (Hebrew)",
            "en-US (English)",
            "ar-SA (Arabic)",
            "ru-RU (Russian)",
            "fr-FR (French)",
            "es-ES (Spanish)",
            "de-DE (German)",
        ),
    )
    if audio_val is not None:
        audio_bytes = audio_val.getvalue()
        if st.session_state.get("last_audio_hash") != hash(audio_bytes):
            st.session_state["last_audio_hash"] = hash(audio_bytes)
            try:
                import speech_recognition as sr
                rec = sr.Recognizer()
                with sr.AudioFile(io.BytesIO(audio_bytes)) as src:
                    aud_data = rec.record(src)
                lang_code = voice_lang.split(" ")[0]
                transcribed = rec.recognize_google(aud_data, language=lang_code)
                st.session_state["ai_prompt_text"] = transcribed
                st.rerun()
            except Exception:
                st.warning("Add 'SpeechRecognition' to requirements.txt for cloud voice transcription, or use your keyboard mic.")

with col_v2:
    user_prompt = st.text_area(
        "Design Prompt (Dictate via Mic or Type in Any Language):",
        value=st.session_state.get("ai_prompt_text", ""),
        height=115,
        placeholder="Example: כלונס בטון מלא בלחיצה, קוטר מינימלי 60 ס\"מ, אורך מינימלי 10 מטר, תסבולת 1500 טון, שקיעה מקסימלית 20 מ\"מ",
    )
    st.session_state["ai_prompt_text"] = user_prompt


parsed_req = parse_engineering_prompt(user_prompt)

missing_items = []
if not parsed_req["elem_type"]:
    missing_items.append("Element Type (Solid Pile / Hollow Pile / Barrette)")
if not parsed_req["material"]:
    missing_items.append("Material (Concrete / Steel / Wood / HDPE Plastic)")
if not parsed_req["load_dir"]:
    missing_items.append("Loading Direction (Compression / Tension)")
if parsed_req["req_load_kn"] is None:
    missing_items.append("Required Capacity / Load (kN or ton)")
if parsed_req["min_d_m"] is None:
    missing_items.append("Minimum Diameter / Width D_min (m)")
if parsed_req["min_l_m"] is None:
    missing_items.append("Minimum Length / Depth L_min (m)")
if parsed_req["max_w_mm"] is None:
    missing_items.append("Maximum Allowable Settlement / Uplift w_max (mm)")

if len(missing_items) > 0:
    st.warning(
        "**Missing Operator Inputs Detected:** "
        + ", ".join(missing_items)
        + ". Would you like to enter/upload these values below, or proceed with the **Default Values**?"
    )
else:
    st.success("All 5 design parameters + element type, material, and loading mode were detected from your request!")

st.markdown("---")
st.subheader("2. Confirm or Override the 5 Design Inputs & Element Settings")

c1, c2, c3 = st.columns(3)
with c1:
    elem_opts = ("Solid Pile", "Hollow Pile", "Barrette / Slurry Wall")
    def_el = elem_opts.index(parsed_req["elem_type"]) if parsed_req["elem_type"] in elem_opts else 0
    elem_type = st.selectbox("Foundation Element Type:", elem_opts, index=def_el)
with c2:
    mat_opts = tuple(MATERIAL_PROPS.keys())
    def_mt = mat_opts.index(parsed_req["material"]) if parsed_req["material"] in mat_opts else 0
    mat_name = st.selectbox("Element Material (5 Options):", mat_opts, index=def_mt)
with c3:
    dir_opts = ("Compression", "Tension / Uplift")
    def_dr = dir_opts.index(parsed_req["load_dir"]) if parsed_req["load_dir"] in dir_opts else 0
    load_dir = st.selectbox("Loading Direction:", dir_opts, index=def_dr)

p1, p2, p3, p4 = st.columns(4)
with p1:
    raw_p = float(parsed_req["req_load_kn"]) if parsed_req["req_load_kn"] is not None else 2500.0
    def_p = min(max(raw_p, 50.0), 100000.0)
    req_load_kn = st.number_input("1. Required Capacity P_req (kN):", min_value=50.0, max_value=100000.0, value=def_p, step=100.0)
with p2:
    raw_d = float(parsed_req["min_d_m"]) if parsed_req["min_d_m"] is not None else 0.60
    def_d = min(max(raw_d, 0.20), 5.0)
    min_d_m = st.number_input("2. Minimum Diameter / Width D_min (m):", min_value=0.20, max_value=5.0, value=def_d, step=0.05)
with p3:
    raw_l = float(parsed_req["min_l_m"]) if parsed_req["min_l_m"] is not None else 10.0
    def_l = min(max(raw_l, 2.0), 80.0)
    min_l_m = st.number_input("3. Minimum Length / Depth L_min (m):", min_value=2.0, max_value=80.0, value=def_l, step=1.0)
with p4:
    raw_w = float(parsed_req["max_w_mm"]) if parsed_req["max_w_mm"] is not None else 20.0
    def_w = min(max(raw_w, 1.0), 150.0)
    max_w_mm = st.number_input("4. Max Allowable Disp w_max (mm):", min_value=1.0, max_value=150.0, value=def_w, step=1.0)
    lim1, lim2 = st.columns(2)
with lim1:
    max_d_m = st.number_input("Max Diameter / Width D_max (m) — Segregation Limit:", min_value=min_d_m, max_value=4.0, value=max(1.50, float(min_d_m)), step=0.05)
with lim2:
    max_l_m = st.number_input("Max Length / Depth L_max (m) — Drilling Rig Limit:", min_value=min_l_m, max_value=100.0, value=max(35.0, float(min_l_m)), step=1.0)

B_barrette_len = 2.0
t_hollow_mm = 20.0
if elem_type == "Barrette / Slurry Wall":
    B_barrette_len = st.number_input("Barrette Plan Length Lw (m):", min_value=0.5, max_value=15.0, value=2.5, step=0.25)
elif elem_type == "Hollow Pile":
    t_hollow_mm = st.number_input("Hollow Pile Wall Thickness t_wall (mm):", min_value=4.0, max_value=250.0, value=20.0, step=2.0)

st.markdown("#### 5. Site Soil Profile & Groundwater Table (Upload Saved Project or Use Default Profile)")
g1, g2, g3 = st.columns([1.4, 1.4, 1.0])
with g1:
    soil_preset = st.selectbox(
        "Or Select Default Soil Profile:",
        (
            "Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)",
            "Soil Over Rock Socket (Clay, Marl, Chalk, Limestone)",
            "Dense Sand", "Loose Sand", "Clay", "Marl", "Silt", "Chalk", "Soft Limestone", "Hard Limestone / Dolomite",
        ),
    )
with g2:
    pm_mode = st.radio(
        "Pressuremeter Input Mode:",
        ("Effective Stress σ'h (kPa) — GWT Already Deducted", "Total Pressure P0_total (kPa) — Deduct Groundwater u0"),
    )
with g3:
    def_gwt = parsed_req["gwt_m"] if parsed_req["gwt_m"] is not None else 5.0
    gwt_depth_m = st.number_input("Groundwater z_GWT (m):", min_value=0.0, max_value=200.0, value=float(def_gwt), step=0.5)

preset_key = f"{mat_name}_{soil_preset}"
if "ai_layers_df" not in st.session_state or st.session_state.get("ai_preset_key") != preset_key:
    st.session_state["ai_layers_df"] = build_layered_profile_df(soil_preset, mat_name)
    st.session_state["ai_preset_key"] = preset_key

render_shared_soil_toolbar("ai_layers_df", mat_name, project_prefix="ai")


edited_soil_df = st.data_editor(st.session_state["ai_layers_df"], num_rows="dynamic", use_container_width=True, hide_index=True)
st.session_state["ai_layers_df"] = edited_soil_df

eff_soil_df = edited_soil_df.copy().reset_index(drop=True)
if "Total Pressure" in pm_mode and len(eff_soil_df) > 0:
    z_bots = eff_soil_df["Bottom Depth (m)"].values.astype(float)
    z_tops = np.concatenate(([0.0], z_bots[:-1]))
    z_mids = 0.5 * (z_tops + z_bots)
    u0_kpa = np.maximum(0.0, 9.81 * (z_mids - float(gwt_depth_m)))
    p_tot = eff_soil_df["Initial Pressuremeter σ'h (kPa)"].values.astype(float)
    eff_soil_df["Initial Pressuremeter σ'h (kPa)"] = np.round(np.maximum(0.0, p_tot - u0_kpa), 1)
    st.info(f"Groundwater Active at z_GWT = {gwt_depth_m:.2f} m: u0 = 9.81·(z - z_GWT) automatically deducted.")
else:
    st.info("Pressuremeter Mode: Effective Horizontal Stress σ'h (kPa) — Groundwater pore pressure already deducted.")
st.markdown("---")
st.subheader("3. Run AI Physical Optimization & Compare Optimal Alternatives")

if st.button("Find Optimal Foundation Design (Based on 5 Inputs)", type="primary"):
    with st.spinner("Scanning geometries with pure geomechanical physics..."):
        d_cands = np.round(np.arange(min_d_m, max_d_m + 0.001, 0.10), 2)
        l_cands = np.round(np.arange(min_l_m, max_l_m + 0.001, 2.0), 1)
        dim_col_name = "Width B (m)" if elem_type == "Barrette / Slurry Wall" else "Diameter D (m)"
        valid_designs = []
        for d_val in d_cands:
            for l_val in l_cands:
                sub_df = slice_layers_to_length(eff_soil_df, float(l_val))
                if len(sub_df) == 0:
                    continue
                p_ult, p_c, w_c, a_ax = evaluate_candidate_foundation(
                    sub_df, elem_type, load_dir, mat_name, float(d_val), float(l_val),
                    B_barrette=B_barrette_len, t_wall_m=t_hollow_mm / 1000.0,
                )
                if p_ult >= req_load_kn * 1.02:
                    w_at_req = float(np.interp(req_load_kn, p_c, w_c))
                    if w_at_req <= max_w_mm:
                        vol_m3 = round(a_ax * float(l_val), 2)
                        valid_designs.append({
                            "Element": elem_type,
                            "Material": mat_name,
                            "Mode": load_dir,
                            dim_col_name: float(d_val),
                            "Length L (m)": float(l_val),
                            "Material Volume (m³)": vol_m3,
                            "Ultimate Capacity (kN)": round(p_ult, 1),
                            "Disp @ Req Load (mm)": round(w_at_req, 2),
                            "p_curve": p_c,
                            "w_curve": w_c,
                        })
        st.session_state["ai_opt_results"] = valid_designs
        st.session_state["ai_dim_col"] = dim_col_name

if "ai_opt_results" in st.session_state:
    res_list = st.session_state["ai_opt_results"]
    dim_col = st.session_state.get("ai_dim_col", "Diameter D (m)")
    dim_short = "B" if "Width" in dim_col else "D"
    if len(res_list) == 0:
        st.error("No geometry within the search range satisfied both capacity and max displacement. Try increasing D_min, L_min, or w_max.")
    else:
        res_sorted = sorted(res_list, key=lambda x: x["Material Volume (m³)"])
        best = res_sorted[0]
        st.success(
            f"**Recommended Optimal Solution:** {best['Element']} ({best['Material']}, {best['Mode']}) | "
            f"{dim_short} = **{best[dim_col]} m**, L = **{best['Length L (m)']} m** | "
            f"Capacity = **{best['Ultimate Capacity (kN)']:,.1f} kN** | "
            f"Disp = **{best['Disp @ Req Load (mm)']} mm** (≤ {max_w_mm} mm) | Volume = **{best['Material Volume (m³)']} m³**"
        )
        top_df = pd.DataFrame(res_sorted[:6]).drop(columns=["p_curve", "w_curve"])
        st.dataframe(top_df, use_container_width=True, hide_index=True)

        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        for idx_r, item in enumerate(res_sorted[:3]):
            lbl = f"Option {idx_r+1}: {dim_short}={item[dim_col]}m, L={item['Length L (m)']}m (Vol={item['Material Volume (m³)']}m³)"
            ax.plot(item["w_curve"], item["p_curve"], linewidth=2.2, label=lbl)

        ax.axhline(req_load_kn, color="red", linestyle="--", label=f"Required Load = {req_load_kn:,.0f} kN")
        ax.axvline(max_w_mm, color="green", linestyle=":", label=f"Max Allowable Disp = {max_w_mm:.1f} mm")
        ax.set_xlabel("Head Displacement w0 (mm)", fontweight="bold")
        ax.set_ylabel("Head Load (kN)", fontweight="bold")
        ax.set_title("AI Advisor: Top 3 Optimal Foundation Load-Displacement Curves", fontweight="bold")
        ax.set_xlim(0, max(max_w_mm * 1.6, 30.0))
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=8.5)
        plt.tight_layout()
        st.pyplot(fig)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="xlsxwriter") as writer:
            top_df.to_excel(writer, sheet_name="Optimal Alternatives", index=False)
            eff_soil_df.to_excel(writer, sheet_name="Site Soil Profile", index=False)
        st.download_button("Download AI Optimization Report (.xlsx)", buf.getvalue(), "AI_Foundation_Optimization.xlsx")
