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

@st.cache_data(show_spinner=False)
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
    half_kw = r"(?:וחצי|and a half|and half|ونصف|ونص|с половиной|et demie?|y medi[oa]|und ein halb)"
    quarter_kw = r"(?:ורבע|and a quarter|وربع|с четвертью|et quart|y cuarto|und ein viertel)"
    out = re.sub(rf"(\d+)\s+{half_kw}", r"\1.5", out)
    out = re.sub(rf"(\d+)\s+{quarter_kw}", r"\1.25", out)

    return out


def parse_engineering_prompt(prompt_text, is_us_mode=False):
    txt_raw = str(prompt_text).lower().strip()
    parsed = {
        "elem_type": None, "material": None, "load_dir": None,
        "soil_preset": None, "req_load_kn": None, "min_d_m": None,
        "max_d_m": None, "min_l_m": None, "max_l_m": None,
        "max_w_mm": None, "gwt_m": None, "detected_us_units": False,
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
        "solid", "pile", "כלונס", "תלונה", "מלא", "خازوق", "ركيزة", "عمود", "وتد",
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

     
    # 8. Groundwater Depth (allows filler words like "הם בעומק של")
    gwt_kw = r"(?:water|groundwater|gwt|מי\s*תהום|מפלס|مياه|منسوب|вода|уровень|eau|nappe|agua|wasser)"
    m_gwt = re.search(rf"{gwt_kw}[^\d\n]{{0,45}}(\d+(?:[.,]\d+)?)\s*({long_units})", txt)
    if m_gwt:
        parsed["gwt_m"] = _to_meters(m_gwt.group(1), m_gwt.group(2))

    # 9. Soil Profile Detection (7 languages)
    if any(k in txt for k in ("dense sand", "חול צפוף", "כל צפוף", "رمل كثيف", "плотный песок", "sable dense", "arena densa", "dichter sand")):
        parsed["soil_preset"] = "Dense Sand"
    elif any(k in txt for k in ("loose sand", "חול רופף", "رمل مفكك", "рыхлый песок", "sable lâche", "arena suelta", "lockerer sand")):
        parsed["soil_preset"] = "Loose Sand"
    elif any(k in txt for k in ("hard limestone", "dolomite", "גיר קשה", "דולומיט", "حجر جيري صلب", "известняк")):
        parsed["soil_preset"] = "Hard Limestone / Dolomite"
    elif any(k in txt for k in ("soft limestone", "גיר רך", "حجر جيري طري")):
        parsed["soil_preset"] = "Soft Limestone"
    elif any(k in txt for k in ("chalk", "קירטון", "طباشير", "мел", "craie", "creta", "kreide")):
        parsed["soil_preset"] = "Chalk"
    elif any(k in txt for k in ("marl", "חוואר", "مارل", "мергель", "marne", "marga", "mergel")):
        parsed["soil_preset"] = "Marl"
    elif any(k in txt for k in ("silt", "טין", "סילט", "طمي", "супесь", "limon", "limo", "schluff")):
        parsed["soil_preset"] = "Silt"
    elif any(k in txt for k in ("organic", "peat", "אורגנית", "כבול", "عضوية", "торф", "tourbe", "turba", "torf")):
        parsed["soil_preset"] = "Organic Soil / Peat"
    elif any(k in txt for k in ("soft clay", "חרסית רכה", "طين لين", "мягкая глина", "argile molle", "arcilla blanda", "weicher ton")):
        parsed["soil_preset"] = "Soft Clay"
    elif any(k in txt for k in ("medium clay", "חרסית בינונית", "طين متوسط", "средняя глина")):
        parsed["soil_preset"] = "Medium Clay"
    elif any(k in txt for k in ("stiff clay", "חרסית קשה", "طين صلب", "твердая глина", "argile raide", "arcilla rígida", "steifer ton")):
        parsed["soil_preset"] = "Stiff Clay"

    elif any(k in txt for k in ("clay", "חרסית", "طين", "глина", "argile", "arcilla", "tonboden")):
        parsed["soil_preset"] = "Clay"
    elif any(k in txt for k in ("rock", "סלע", "صخر", "скала", "roche", "roca", "fels")):
        parsed["soil_preset"] = "Soil Over Rock Socket (Clay, Marl, Chalk, Limestone)"

    return parsed

st.subheader("1. Speak or Type Your Design Request (Any Language)")
st.caption(
    "Click the microphone to speak (Hebrew, English, Arabic, Russian, French, Spanish, German) or type your requirements below. "
    "Supports both Metric SI (kN, ton, m, cm, mm) and US Customary Units (kips, ft, in)."
)

col_v1, col_v2 = st.columns([1.0, 2.0])
with col_v1:
    unit_sys = st.radio(
        "Display & Input Unit System:",
        ("Metric SI (kN, m, mm) — Default", "US Customary (kips, ft, in)"),
        key="ai_unit_system",
    )
    is_us = "US Customary" in unit_sys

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
    audio_val = st.audio_input("Record Voice Request (Click Mic to Speak)")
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
        height=145,
        placeholder="Example (Hebrew): כלונס פלדה מלא, עומס 1200 טון, שקיעה מקסימלית 15 מילימטר, קוטר מינימלי 80 סנטימטר, קוטר מקסימלי 1.5 מטר, אורך מינימלי 15 מטר, אורך מקסימלי 55 מטר, מי תהום בעומק 2 מטר\nExample (US): Solid steel pile, 2700 kips, max settlement 0.6 in, min diameter 32 in, max diameter 60 in, min length 50 ft, max length 180 ft, groundwater at 6.5 ft",
    )
    st.session_state["ai_prompt_text"] = user_prompt

parsed_req = parse_engineering_prompt(user_prompt, is_us_mode=is_us)

sync_sig = f"{user_prompt}||{unit_sys}"
if st.session_state.get("last_synced_sig") != sync_sig:
    st.session_state["last_synced_sig"] = sync_sig
    if parsed_req["elem_type"]:
        st.session_state["w_elem_type"] = parsed_req["elem_type"]
    if parsed_req["material"]:
        st.session_state["w_mat_name"] = parsed_req["material"]
    if parsed_req["load_dir"]:
        st.session_state["w_load_dir"] = parsed_req["load_dir"]
    if parsed_req["soil_preset"]:
        st.session_state["w_soil_preset"] = parsed_req["soil_preset"]
    if parsed_req["gwt_m"] is not None:
        st.session_state["w_pm_mode"] = "Total Pressure P0_total (kPa) — Deduct Groundwater u0"

   
    p_kn = parsed_req["req_load_kn"] if parsed_req["req_load_kn"] is not None else 2500.0
    d_min_m = parsed_req["min_d_m"] if parsed_req["min_d_m"] is not None else 0.60
    d_max_m = parsed_req["max_d_m"] if parsed_req["max_d_m"] is not None else max(1.50, d_min_m)
    l_min_m = parsed_req["min_l_m"] if parsed_req["min_l_m"] is not None else 10.0
    l_max_m = parsed_req["max_l_m"] if parsed_req["max_l_m"] is not None else max(35.0, l_min_m)
    w_max_mm = parsed_req["max_w_mm"] if parsed_req["max_w_mm"] is not None else 20.0
    gwt_m = parsed_req["gwt_m"] if parsed_req["gwt_m"] is not None else 5.0

    if is_us:
        st.session_state["w_req_load"] = round(p_kn / KN_PER_KIP, 1)
        st.session_state["w_min_d"] = round(d_min_m / M_PER_IN, 1)
        st.session_state["w_max_d"] = round(max(d_max_m, d_min_m) / M_PER_IN, 1)
        st.session_state["w_min_l"] = round(l_min_m / M_PER_FT, 1)
        st.session_state["w_max_l"] = round(max(l_max_m, l_min_m) / M_PER_FT, 1)
        st.session_state["w_max_w"] = round(w_max_mm / MM_PER_IN, 2)
        st.session_state["w_gwt"] = round(gwt_m / M_PER_FT, 1)
    else:
        st.session_state["w_req_load"] = round(p_kn, 1)
        st.session_state["w_min_d"] = round(d_min_m, 2)
        st.session_state["w_max_d"] = round(max(d_max_m, d_min_m), 2)
        st.session_state["w_min_l"] = round(l_min_m, 1)
        st.session_state["w_max_l"] = round(max(l_max_m, l_min_m), 1)
        st.session_state["w_max_w"] = round(w_max_mm, 1)
        st.session_state["w_gwt"] = round(gwt_m, 2)

missing_items = []
if not parsed_req["elem_type"]:
    missing_items.append("Element Type")
if not parsed_req["material"]:
    missing_items.append("Material")
if parsed_req["req_load_kn"] is None:
    missing_items.append("Required Capacity")
if parsed_req["min_d_m"] is None:
    missing_items.append("Minimum Diameter / Width")
if parsed_req["min_l_m"] is None:
    missing_items.append("Minimum Length / Depth")
if parsed_req["max_w_mm"] is None:
    missing_items.append("Max Allowable Settlement")

if user_prompt.strip() == "":
    st.info("Speak or type your design requirements above, or edit the parameters directly below.")
elif len(missing_items) > 0:
    st.warning(
        "**Partial Voice/Text Match — Using Default Values for Unspecified Items:** "
        + ", ".join(missing_items)
        + ". All detected values have been automatically updated below."
    )
else:
    st.success("All design parameters, material, geometry bounds, and units were automatically detected and updated below!")
st.markdown("---")
st.subheader("2. Confirm or Override the 5 Design Inputs & Element Settings")

c1, c2, c3 = st.columns(3)
with c1:
    elem_opts = ("Solid Pile", "Hollow Pile", "Barrette / Slurry Wall")
    elem_type = st.selectbox("Foundation Element Type:", elem_opts, key="w_elem_type")
with c2:
    mat_opts = tuple(MATERIAL_PROPS.keys())
    mat_name = st.selectbox("Element Material (5 Options):", mat_opts, key="w_mat_name")
with c3:
    dir_opts = ("Compression", "Tension / Uplift")
    load_dir = st.selectbox("Loading Direction:", dir_opts, key="w_load_dir")

p1, p2, p3, p4 = st.columns(4)
if is_us:
    with p1:
        ui_req_load = st.number_input("1. Required Capacity P_req (kips):", min_value=10.0, max_value=25000.0, step=25.0, key="w_req_load")
    with p2:
        ui_min_d = st.number_input("2. Minimum Diameter D_min (in):", min_value=8.0, max_value=200.0, step=2.0, key="w_min_d")
    with p3:
        ui_min_l = st.number_input("3. Minimum Length L_min (ft):", min_value=5.0, max_value=300.0, step=5.0, key="w_min_l")
    with p4:
        ui_max_w = st.number_input("4. Max Allowable Disp w_max (in):", min_value=0.05, max_value=6.0, step=0.05, key="w_max_w")

    lim1, lim2 = st.columns(2)
    with lim1:
        ui_max_d = st.number_input("Max Diameter D_max (in) — Segregation Limit:", min_value=float(ui_min_d), max_value=200.0, step=2.0, key="w_max_d")
    with lim2:
        ui_max_l = st.number_input("Max Length L_max (ft) — Drilling Rig Limit:", min_value=float(ui_min_l), max_value=350.0, step=5.0, key="w_max_l")

    req_load_kn = float(ui_req_load) * KN_PER_KIP
    min_d_m = float(ui_min_d) * M_PER_IN
    max_d_m = float(ui_max_d) * M_PER_IN
    min_l_m = float(ui_min_l) * M_PER_FT
    max_l_m = float(ui_max_l) * M_PER_FT
    max_w_mm = float(ui_max_w) * MM_PER_IN
else:
    with p1:
        req_load_kn = st.number_input("1. Required Capacity P_req (kN):", min_value=50.0, max_value=100000.0, step=100.0, key="w_req_load")
    with p2:
        min_d_m = st.number_input("2. Minimum Diameter / Width D_min (m):", min_value=0.20, max_value=5.0, step=0.05, key="w_min_d")
    with p3:
        min_l_m = st.number_input("3. Minimum Length / Depth L_min (m):", min_value=2.0, max_value=80.0, step=1.0, key="w_min_l")
    with p4:
        max_w_mm = st.number_input("4. Max Allowable Disp w_max (mm):", min_value=1.0, max_value=150.0, step=1.0, key="w_max_w")

    lim1, lim2 = st.columns(2)
    with lim1:
        max_d_m = st.number_input("Max Diameter / Width D_max (m) — Segregation Limit:", min_value=float(min_d_m), max_value=4.0, step=0.05, key="w_max_d")
    with lim2:
        max_l_m = st.number_input("Max Length / Depth L_max (m) — Drilling Rig Limit:", min_value=float(min_l_m), max_value=100.0, step=1.0, key="w_max_l")

B_barrette_len = 2.0
t_hollow_mm = 20.0
if elem_type == "Barrette / Slurry Wall":
    if is_us:
        lw_ft = st.number_input("Barrette Plan Length Lw (ft):", min_value=2.0, max_value=50.0, value=8.0, step=0.5)
        B_barrette_len = lw_ft * M_PER_FT
    else:
        B_barrette_len = st.number_input("Barrette Plan Length Lw (m):", min_value=0.5, max_value=15.0, value=2.5, step=0.25)
elif elem_type == "Hollow Pile":
    if is_us:
        tw_in = st.number_input("Hollow Pile Wall Thickness t_wall (in):", min_value=0.15, max_value=10.0, value=0.75, step=0.05)
        t_hollow_mm = tw_in * MM_PER_IN
    else:
        t_hollow_mm = st.number_input("Hollow Pile Wall Thickness t_wall (mm):", min_value=4.0, max_value=250.0, value=20.0, step=2.0)

st.markdown("#### 5. Site Soil Profile & Groundwater Table (Upload Saved Project or Use Default Profile)")
g1, g2, g3 = st.columns([1.4, 1.4, 1.0])
with g1:
    soil_preset = st.selectbox(
        "Or Select Default Soil Profile:",
        (
            "Multi-layer (Fill, Silt, Marl, Clay, Dense Sand)",
            "Soil Over Rock Socket (Clay, Marl, Chalk, Limestone)",
            "Dense Sand", "Loose Sand", "Soft Clay", "Medium Clay", "Clay", "Stiff Clay", "Organic Soil / Peat", "Marl", "Silt", "Chalk", "Soft Limestone", "Hard Limestone / Dolomite",
        ),
        key="w_soil_preset",
    )
with g2:
    pm_mode = st.radio(
        "Pressuremeter Input Mode:",
        ("Effective Stress σ'h (kPa) — GWT Already Deducted", "Total Pressure P0_total (kPa) — Deduct Groundwater u0"),
        key="w_pm_mode",
    )

with g3:
    if is_us:
        ui_gwt = st.number_input("Groundwater z_GWT (ft):", min_value=0.0, max_value=600.0, step=1.0, key="w_gwt")
        gwt_depth_m = float(ui_gwt) * M_PER_FT
    else:
        gwt_depth_m = st.number_input("Groundwater z_GWT (m):", min_value=0.0, max_value=200.0, step=0.5, key="w_gwt")
if "ai_layers_df" not in st.session_state:
    st.session_state["ai_layers_df"] = build_layered_profile_df(soil_preset, mat_name)

render_shared_soil_toolbar("ai_layers_df", mat_name, project_prefix="ai")

def _sync_ai_soil_df(df, prev_df, material_name):
    df = df.copy().reset_index(drop=True)
    if len(df) == 0:
        return df
    th = pd.to_numeric(df["Layer Thickness (m)"], errors="coerce").fillna(1.0).clip(lower=0.05)
    df["Layer Thickness (m)"] = th.round(3)
    df["Bottom Depth (m)"] = th.cumsum().round(3)
    for i in range(len(df)):
        new_soil = str(df.at[i, "Soil Type"]).strip()
        if not new_soil or new_soil in ("None", "nan"):
            new_soil = "Dense Sand"
            df.at[i, "Soil Type"] = new_soil
        is_new_row = prev_df is None or i >= len(prev_df)
        is_changed = (not is_new_row) and (new_soil != str(prev_df.at[i, "Soil Type"]).strip())
        if is_new_row or is_changed:
            dp, wp, dr, wr = get_interface_params(material_name, new_soil)
            df.at[i, "Peak Friction δ_peak (°)"] = dp
            df.at[i, "Peak Disp w_peak (mm)"] = wp
            df.at[i, "Residual Friction δ_res (°)"] = dr
            df.at[i, "Residual Disp w_res (mm)"] = wr
    return df

st.caption("Edit soil layers freely below — the advisor pauses until you click 'Apply Soil Profile & Update Parameters'.")

ed_ver = st.session_state.get("ai_editor_ver", 0)
table_height_px = max(220, int(36 * (len(st.session_state["ai_layers_df"]) + 2)))
with st.form("ai_soil_profile_form", clear_on_submit=False):
    edited_soil_df = st.data_editor(
        st.session_state["ai_layers_df"],
        num_rows="dynamic",
        use_container_width=True,
        hide_index=True,
        height=table_height_px,
        key=f"ai_soil_editor_{ed_ver}",
        column_config={
            "Layer Thickness (m)": st.column_config.NumberColumn(
                "Layer Thickness (m)", min_value=0.1, max_value=50.0, step=0.1, format="%.2f", required=True
            ),
            "Bottom Depth (m)": st.column_config.NumberColumn(
                "Bottom Depth (m)", format="%.2f", disabled=True
            ),
            "Soil Type": st.column_config.SelectboxColumn(
                "Soil Type", options=list(SOIL_COLORS.keys()), required=True
            ),
        },
    )
    apply_ai_soil_btn = st.form_submit_button(
        "Apply Soil Profile & Update Parameters",
        type="primary",
        use_container_width=True,
    )


if apply_ai_soil_btn and len(edited_soil_df) > 0:
    cleaned_ai = edited_soil_df.copy()
    cleaned_ai["Layer Thickness (m)"] = pd.to_numeric(cleaned_ai["Layer Thickness (m)"], errors="coerce").fillna(1.0)
    cleaned_ai["Soil Type"] = cleaned_ai["Soil Type"].fillna("Dense Sand")
    cleaned_ai["Initial Pressuremeter σ'h (kPa)"] = pd.to_numeric(cleaned_ai["Initial Pressuremeter σ'h (kPa)"], errors="coerce").fillna(100.0)
    cleaned_ai["Peak Friction δ_peak (°)"] = pd.to_numeric(cleaned_ai["Peak Friction δ_peak (°)"], errors="coerce").fillna(30.0)
    cleaned_ai["Peak Disp w_peak (mm)"] = pd.to_numeric(cleaned_ai["Peak Disp w_peak (mm)"], errors="coerce").fillna(3.0)
    cleaned_ai["Residual Friction δ_res (°)"] = pd.to_numeric(cleaned_ai["Residual Friction δ_res (°)"], errors="coerce").fillna(25.0)
    cleaned_ai["Residual Disp w_res (mm)"] = pd.to_numeric(cleaned_ai["Residual Disp w_res (mm)"], errors="coerce").fillna(8.0)
    st.session_state["ai_layers_df"] = _sync_ai_soil_df(cleaned_ai, st.session_state["ai_layers_df"], mat_name)
    st.rerun()

edited_soil_df = st.session_state["ai_layers_df"].copy()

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
