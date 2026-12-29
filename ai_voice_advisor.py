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

KN_PER_KIP = 4.4482216
KN_PER_US_TON = 8.8964432
M_PER_FT = 0.3048
M_PER_IN = 0.0254
MM_PER_IN = 25.4
FT3_PER_M3 = 35.3146667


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
def normalize_multilang_numbers(txt):
    word_map = {
        "עשרת אלפים": "10000", "חמשת אלפים": "5000", "ארבעת אלפים": "4000",
        "שלושת אלפים": "3000", "אלפיים": "2000", "אלף": "1000",
        "תשע מאות": "900", "שמונה מאות": "800", "שבע מאות": "700",
        "שש מאות": "600", "חמש מאות": "500", "ארבע מאות": "400",
        "שלוש מאות": "300", "מאתיים": "200", "מאה": "100",
        "חצי": "0.5", "אחד": "1", "אחת": "1", "שני": "2", "שתי": "2", "שניים": "2",
        "שלוש": "3", "שלושה": "3", "ארבע": "4", "ארבעה": "4", "חמש": "5", "חמישה": "5",
        "שש": "6", "שישה": "6", "שבע": "7", "שבעה": "7", "שמונה": "8", "תשע": "9",
        "עשר": "10", "עשרה": "10", "חמש עשרה": "15", "עשרים": "20",
        "مترين": "2 متر", "ألفين": "2000", "الفين": "2000", "ألف": "1000", "الف": "1000",
        "خمسمائة": "500", "اربعمائة": "400", "ثلاثمائة": "300", "مائتين": "200", "مئة": "100",
        "نصف": "0.5", "واحد": "1", "اثنين": "2", "ثلاثة": "3", "أربعة": "4", "خمسة": "5",
        "ستة": "6", "سبعة": "7", "ثمانية": "8", "تسعة": "9", "عشرة": "10", "عشرين": "20",
        "half an": "0.5", "half a": "0.5", "one": "1", "two": "2", "three": "3",
        "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
        "nine": "9", "ten": "10", "fifteen": "15", "twenty": "20", "thirty": "30",
        "forty": "40", "fifty": "50", "hundred": "100", "thousand": "1000",
    }
    out = txt
    for w_str, d_str in sorted(word_map.items(), key=lambda x: -len(x[0])):
        out = re.sub(rf"(?<!\w){re.escape(w_str)}(?!\w)", d_str, out)
    return out


def parse_engineering_prompt(prompt_text, is_us_mode=False):
    txt_raw = str(prompt_text).lower().strip()
    parsed = {
        "elem_type": None, "material": None, "load_dir": None,
        "req_load_kn": None, "min_d_m": None, "max_d_m": None,
        "min_l_m": None, "max_l_m": None, "max_w_mm": None,
        "gwt_m": None, "detected_us_units": False,
    }
    if not txt_raw:
        return parsed

    txt = normalize_multilang_numbers(txt_raw)

    if re.search(r"\b(?:kip|kips|ft|feet|foot|in|inch|inches|lbs|pounds|short ton|us ton)\b", txt):
        parsed["detected_us_units"] = True
        is_us_mode = True

    if any(k in txt for k in (
        "barrette", "slurry", "בארט", "סלארי", "קיר", "حائط", "باريت",
        "баррет", "стена", "paroi", "pantalla", "schlitzwand"
    )):
        parsed["elem_type"] = "Barrette / Slurry Wall"
    elif any(k in txt for k in (
        "hollow", "pipe", "חלול", "צינור", "مجوف", "أنبوب",
        "полая", "труба", "creux", "hueco", "hohl"
    )):
        parsed["elem_type"] = "Hollow Pile"
    elif any(k in txt for k in (
        "solid", "pile", "כלונס", "מלא", "خازوق", "ركيزة", "عمود", "وتد",
        "свая", "pieu", "pilote", "pfahl"
    )):
        parsed["elem_type"] = "Solid Pile"

    if any(k in txt for k in (
        "hdpe", "plastic", "recycled", "פלסטיק", "ממוחזר", "بلاستيك",
        "пластик", "plastique", "plástico", "kunststoff"
    )):
        parsed["material"] = "HDPE Plastic"
    elif any(k in txt for k in (
        "wood", "timber", "עץ", "خشب", "дерево", "bois", "madera", "holz"
    )):
        parsed["material"] = "Wood"
    elif any(k in txt for k in (
        "smooth steel", "פלדה חלקה", "ברזל חלק", "فولاذ أملس", "حديد أملس",
        "гладкая сталь", "acier lisse", "acero liso", "glatter stahl"
    )):
        parsed["material"] = "Smooth Steel"
    elif any(k in txt for k in (
        "steel", "iron", "פלדה", "ברזל", "فولاذ", "حديد",
        "сталь", "acier", "acero", "stahl"
    )):
        parsed["material"] = "Rough Steel"
    elif any(k in txt for k in (
        "concrete", "בטון", "خرسانة", "باطون", "бетон", "béton", "hormigón", "beton"
    )):
        parsed["material"] = "Concrete"

    if any(k in txt for k in (
        "tension", "uplift", "pullout", "מתיחה", "שליפה", "עקירה",
        "شد", "سحب", "растяжение", "выдергивание", "traction", "tracción", "zug"
    )):
        parsed["load_dir"] = "Tension / Uplift"
    elif any(k in txt for k in (
        "compression", "bearing", "לחיצה", "דחיסה", "ضغط", "تحمل",
        "сжатие", "compression", "compresión", "druck"
    )):
        parsed["load_dir"] = "Compression"

    m_kip = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kips?|קילופאונד)\b", txt)
    m_ton = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:short\s*tons?|us\s*tons?|tons?|tonnes?|טונות|טון|طن|тонн|т|toneladas)\b", txt)
    m_kn = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:kn|kilonewtons?|קילו\s*ניוטון|קילוניוטון|كيلونيوتن|кн)\b", txt)
    if m_kip:
        parsed["req_load_kn"] = float(m_kip.group(1).replace(",", "")) * KN_PER_KIP
    elif m_ton:
        t_val = float(m_ton.group(1).replace(",", ""))
        parsed["req_load_kn"] = t_val * (KN_PER_US_TON if is_us_mode else 10.0)
    elif m_kn:
        parsed["req_load_kn"] = float(m_kn.group(1).replace(",", ""))

    if parsed["req_load_kn"] is not None and parsed["load_dir"] is None:
        parsed["load_dir"] = "Compression"

    dia_kw = r"(?:diameter|dia|width|קוטר|עובי|רוחב|قطر|عرض|диаметр|ширина|diamètre|largeur|diámetro|ancho|durchmesser|breite)"
    min_kw = r"(?:min|minimum|מינימלי|מינימלית|מינימום|أدنى|الحد الأدنى|мин|минимальный|mínimo|mindest)"
    max_kw = r"(?:max|maximum|מקסימלי|מקסימלית|מקסימום|מרבי|מרבית|أقصى|الحد الأقصى|макс|максимальный|máximo|maximal)"

    def _to_meters(val_str, unit_str):
        v = float(val_str.replace(",", ""))
        u = unit_str.lower()
        if any(x in u for x in ("cm", 'ס"מ', "סמ", "סנטימטר", "سم", "سنتيمتر", "см", "сантиметр", "centim")):
            return v / 100.0
        if any(x in u for x in ("in", "inch", "inches", "אינץ", "بوصة", "إنش", "дюйм", "pouce", "pulgada", "zoll")):
            return v * M_PER_IN
        if any(x in u for x in ("ft", "feet", "foot", "רגל", "قدم", "фут", "pied", "pie", "fuß")):
            return v * M_PER_FT
        return v

    len_units = r'(?:cm|ס"מ|סמ|סנטימטרים|סנטימטר|سم|سنتيمتر|см|сантиметров|centimeters?|centimètres?|centímetros?|centimeter|in|inch|inches|אינץ\'|אינץ|بوصة|إنش|дюймов|pouces?|pulgadas?|zoll|ft|feet|foot|רגל|قدم|футов|pieds?|pies?|fuß|m|מטר|מטרים|מ\'|متر|أمتار|م|м|метров|meters?|mètres?|metros?|meter)'
    long_units = r'(?:ft|feet|foot|רגל|قدم|футов|pieds?|pies?|fuß|m|מטר|מטרים|מ\'|متر|أمتار|م|м|метров|meters?|mètres?|metros?|meter)'

    m_dmin = re.search(rf"{dia_kw}[^\d\n]{{0,20}}{min_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({len_units})", txt)
    if not m_dmin:
        m_dmin = re.search(rf"{min_kw}[^\d\n]{{0,15}}{dia_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({len_units})", txt)
    if m_dmin:
        parsed["min_d_m"] = _to_meters(m_dmin.group(1), m_dmin.group(2))

    m_dmax = re.search(rf"{dia_kw}[^\d\n]{{0,20}}{max_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({len_units})", txt)
    if not m_dmax:
        m_dmax = re.search(rf"{max_kw}[^\d\n]{{0,15}}{dia_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({len_units})", txt)
    if m_dmax:
        parsed["max_d_m"] = _to_meters(m_dmax.group(1), m_dmax.group(2))

    if parsed["min_d_m"] is None:
        m_dgen = re.search(rf"{dia_kw}[^\d\n]{{0,15}}(\d+(?:[.,]\d+)?)\s*({len_units})", txt)
        if m_dgen:
            parsed["min_d_m"] = _to_meters(m_dgen.group(1), m_dgen.group(2))

    len_kw = r"(?:length|depth|אורך|עומק|طول|عمق|длина|глубина|longueur|profondeur|longitud|profundidad|länge|tiefe)"
    m_lmin = re.search(rf"{len_kw}[^\d\n]{{0,20}}{min_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
    if not m_lmin:
        m_lmin = re.search(rf"{min_kw}[^\d\n]{{0,15}}{len_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
    if m_lmin:
        parsed["min_l_m"] = _to_meters(m_lmin.group(1), m_lmin.group(2))

    m_lmax = re.search(rf"{len_kw}[^\d\n]{{0,20}}{max_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
    if not m_lmax:
        m_lmax = re.search(rf"{max_kw}[^\d\n]{{0,15}}{len_kw}[^\d\n]{{0,12}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
    if m_lmax:
        parsed["max_l_m"] = _to_meters(m_lmax.group(1), m_lmax.group(2))

    if parsed["min_l_m"] is None:
        m_lgen = re.search(rf"{len_kw}[^\d\n]{{0,15}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
        if m_lgen:
            parsed["min_l_m"] = _to_meters(m_lgen.group(1), m_lgen.group(2))

    disp_kw = r"(?:settlement|displacement|uplift|heave|שקיעה|תזוזה|התרוממות|هبوط|إزاحة|осадка|перемещение|tassement|déplacement|asentamiento|setzung)"
    disp_units = r'(?:mm|מ"מ|ממ|מילימטרים|מילימטר|مم|مليمتر|мм|миллиметров|millimeters?|millimètres?|milímetros?|millimeter|in|inch|inches|אינץ\'|אינץ|بوصة|إنش|дюймов|pouces?|pulgadas?|zoll|cm|ס"מ|סמ|סנטימטר|سم|سنتيمتر)'
    m_w = re.search(rf"{disp_kw}[^\d\n]{{0,25}}(\d+(?:[.,]\d+)?)\s*({disp_units})", txt)
    if m_w:
        w_val = float(m_w.group(1).replace(",", ""))
        w_u = m_w.group(2).lower()
        if any(x in w_u for x in ("in", "inch", "inches", "אינץ", "بوصة", "إنش", "дюйм", "pouce", "pulgada", "zoll")):
            parsed["max_w_mm"] = w_val * MM_PER_IN
        elif any(x in w_u for x in ("cm", 'ס"מ', "סמ", "סנטימטר", "سم", "سنتيمتر")):
            parsed["max_w_mm"] = w_val * 10.0
        else:
            parsed["max_w_mm"] = w_val

    gwt_kw = r"(?:water|groundwater|gwt|מי תהום|מפלס|مياه|منسوب|вода|уровень|eau|nappe|agua|wasser)"
    m_gwt = re.search(rf"{gwt_kw}[^\d\n]{{0,25}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
    if m_gwt:
        parsed["gwt_m"] = _to_meters(m_gwt.group(1), m_gwt.group(2))

    return parsed
        gwt_depth_m = st.number_input("Groundwater z_GWT (m):", min_value=0.0, max_value=200.0, step=0.5, key="w_gwt")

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
        d_step = (2.0 * M_PER_IN) if is_us else 0.10
        l_step = (5.0 * M_PER_FT) if is_us else 2.0
        d_cands = np.arange(min_d_m, max_d_m + 1e-4, d_step)
        l_cands = np.arange(min_l_m, max_l_m + 1e-4, l_step)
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
                        vol_m3 = a_ax * float(l_val)
                        valid_designs.append({
                            "Element": elem_type,
                            "Material": mat_name,
                            "Mode": load_dir,
                            "d_m": float(d_val),
                            "l_m": float(l_val),
                            "vol_m3": float(vol_m3),
                            "p_ult_kn": float(p_ult),
                            "w_req_mm": float(w_at_req),
                            "p_curve_kn": p_c,
                            "w_curve_mm": w_c,
                        })
        st.session_state["ai_opt_results"] = valid_designs

if "ai_opt_results" in st.session_state:
    res_list = st.session_state["ai_opt_results"]
    if len(res_list) == 0:
        st.error("No geometry within the search range satisfied both capacity and max displacement. Try increasing D_min, L_min, or w_max.")
    else:
        res_sorted = sorted(res_list, key=lambda x: x["vol_m3"])
        best = res_sorted[0]

        if is_us:
            dim_col = "Width B (in)" if elem_type == "Barrette / Slurry Wall" else "Diameter D (in)"
            dim_short = "B" if "Width" in dim_col else "D"
            b_d = round(best["d_m"] / M_PER_IN, 1)
            b_l = round(best["l_m"] / M_PER_FT, 1)
            b_p = round(best["p_ult_kn"] / KN_PER_KIP, 1)
            b_w = round(best["w_req_mm"] / MM_PER_IN, 2)
            b_v = round(best["vol_m3"] * FT3_PER_M3, 1)
            max_w_disp = round(max_w_mm / MM_PER_IN, 2)
            req_p_disp = round(req_load_kn / KN_PER_KIP, 1)

            st.success(
                f"**Recommended Optimal Solution:** {best['Element']} ({best['Material']}, {best['Mode']}) | "
                f"{dim_short} = **{b_d} in**, L = **{b_l} ft** | "
                f"Capacity = **{b_p:,.1f} kips** | "
                f"Disp = **{b_w} in** (≤ {max_w_disp} in) | Volume = **{b_v:,.1f} ft³**"
            )

            rows_ui = []
            for r in res_sorted[:6]:
                rows_ui.append({
                    "Element": r["Element"],
                    "Material": r["Material"],
                    "Mode": r["Mode"],
                    dim_col: round(r["d_m"] / M_PER_IN, 1),
                    "Length L (ft)": round(r["l_m"] / M_PER_FT, 1),
                    "Material Volume (ft³)": round(r["vol_m3"] * FT3_PER_M3, 1),
                    "Ultimate Capacity (kips)": round(r["p_ult_kn"] / KN_PER_KIP, 1),
                    "Disp @ Req Load (in)": round(r["w_req_mm"] / MM_PER_IN, 2),
                })
            top_df = pd.DataFrame(rows_ui)
            st.dataframe(top_df, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(9.5, 4.6))
            for idx_r, item in enumerate(res_sorted[:3]):
                d_u = round(item["d_m"] / M_PER_IN, 1)
                l_u = round(item["l_m"] / M_PER_FT, 1)
                v_u = round(item["vol_m3"] * FT3_PER_M3, 1)
                lbl = f"Option {idx_r+1}: {dim_short}={d_u} in, L={l_u} ft (Vol={v_u:,.0f} ft³)"
                ax.plot(
                    np.array(item["w_curve_mm"]) / MM_PER_IN,
                    np.array(item["p_curve_kn"]) / KN_PER_KIP,
                    linewidth=2.2,
                    label=lbl,
                )
            ax.axhline(req_p_disp, color="red", linestyle="--", label=f"Required Load = {req_p_disp:,.1f} kips")
            ax.axvline(max_w_disp, color="green", linestyle=":", label=f"Max Allowable Disp = {max_w_disp:.2f} in")
            ax.set_xlabel("Head Displacement w0 (in)", fontweight="bold")
            ax.set_ylabel("Head Load (kips)", fontweight="bold")
            ax.set_title("AI Advisor: Top 3 Optimal Foundation Load-Displacement Curves (US Customary Units)", fontweight="bold")
            ax.set_xlim(0, max(max_w_disp * 1.6, 1.2))
        else:
            dim_col = "Width B (m)" if elem_type == "Barrette / Slurry Wall" else "Diameter D (m)"
            dim_short = "B" if "Width" in dim_col else "D"
            b_d = round(best["d_m"], 2)
            b_l = round(best["l_m"], 1)
            b_p = round(best["p_ult_kn"], 1)
            b_w = round(best["w_req_mm"], 2)
            b_v = round(best["vol_m3"], 2)

            st.success(
                f"**Recommended Optimal Solution:** {best['Element']} ({best['Material']}, {best['Mode']}) | "
                f"{dim_short} = **{b_d} m**, L = **{b_l} m** | "
                f"Capacity = **{b_p:,.1f} kN** | "
                f"Disp = **{b_w} mm** (≤ {max_w_mm} mm) | Volume = **{b_v} m³**"
            )

            rows_ui = []
            for r in res_sorted[:6]:
                rows_ui.append({
                    "Element": r["Element"],
                    "Material": r["Material"],
                    "Mode": r["Mode"],
                    dim_col: round(r["d_m"], 2),
                    "Length L (m)": round(r["l_m"], 1),
                    "Material Volume (m³)": round(r["vol_m3"], 2),
                    "Ultimate Capacity (kN)": round(r["p_ult_kn"], 1),
                    "Disp @ Req Load (mm)": round(r["w_req_mm"], 2),
                })
            top_df = pd.DataFrame(rows_ui)
            st.dataframe(top_df, use_container_width=True, hide_index=True)

            fig, ax = plt.subplots(figsize=(9.5, 4.6))
            for idx_r, item in enumerate(res_sorted[:3]):
                d_u = round(item["d_m"], 2)
                l_u = round(item["l_m"], 1)
                v_u = round(item["vol_m3"], 2)
                lbl = f"Option {idx_r+1}: {dim_short}={d_u}m, L={l_u}m (Vol={v_u}m³)"
                ax.plot(item["w_curve_mm"], item["p_curve_kn"], linewidth=2.2, label=lbl)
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
        file_tag = "US_Units" if is_us else "Metric_SI"
        st.download_button(f"Download AI Optimization Report ({file_tag}.xlsx)", buf.getvalue(), f"AI_Foundation_Optimization_{file_tag}.xlsx")
