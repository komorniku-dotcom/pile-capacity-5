import streamlit as st

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(135deg, #f8f9f9 0%, #ebf5fb 100%);
        border: 1px solid #d6eaf8;
        border-radius: 12px;
        padding: 32px 28px;
        text-align: center;
        margin-bottom: 24px;
    }
    .hero-name {
        font-family: 'Times New Roman', Times, serif;
        font-size: 38px;
        font-weight: bold;
        color: #1b4f72;
        margin-bottom: 6px;
    }
    .hero-title {
        font-family: 'Times New Roman', Times, serif;
        font-size: 22px;
        color: #2e86c1;
        font-weight: 600;
        margin-bottom: 14px;
    }
    .hero-desc {
        font-size: 16px;
        color: #34495e;
        max-width: 820px;
        margin: 0 auto;
        line-height: 1.6;
    }
    .module-card {
        background-color: #ffffff;
        border: 1px solid #e5e8e8;
        border-top: 4px solid #2e86c1;
        border-radius: 8px;
        padding: 18px;
        height: 165px;
        margin-bottom: 10px;
        box-shadow: 0 2px 5px rgba(0,0,0,0.04);
    }
    .module-title {
        font-family: 'Times New Roman', Times, serif;
        font-size: 18px;
        font-weight: bold;
        color: #1f497d;
        margin-bottom: 8px;
    }
    .module-text {
        font-size: 14px;
        color: #566573;
        line-height: 1.45;
    }
    </style>

    <div class="hero-box">
        <div class="hero-name">Prof. Uri Komornik</div>
        <div class="hero-title">Geomechanical Pile Analysis Suite — Pure Physics-Based Modeling</div>
        <div class="hero-desc">
            מערכת הנדסית מתקדמת לניתוח אינטראקציית קרקע-כלונס, עקומות העמסה-שקיעה (Load-Settlement),
            והתנהגות לא-לינארית של כלונסאות מלאים, חלולים ובקרקעות תופחות — מבוססת פיזיקה טהורה ופרמטרים פרסיומטריים.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Select an Analysis Module (בחר מודול חישוב)")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">1. Solid Pile — Compression</div>
            <div class="module-text">
                ניתוח כלונס מלא בלחיצה: עקומות גזירה ישירה (τ-Δx), התנגדות קצה (היפרבולית, פרבולית או טבלה), סימולציית 10 מדרגות וייצוא לאקסל.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Solid Compression →", key="btn_m1", use_container_width=True):
        st.switch_page("app.py")

with col2:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">2. Solid Pile — Tension / Uplift</div>
            <div class="module-text">
                ניתוח כלונס מלא במתיחה ושליפה: שקלול משקל עצמי לפי צפיפות החומר (γ), ביטול התנגדות קצה ובדיקת תסבולת שליפה.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Solid Tension →", key="btn_m2", use_container_width=True):
        st.switch_page("tension_solid_pile.py")

with col3:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">3. Hollow Pile — Compression</div>
            <div class="module-text">
                כלונס חלול בלחיצה: חישוב חתך טבעתי, בדיקה פיזיקלית של מצב פקוק (Plugged) מול לא-פקוק, וחיכוך פנימי בפקק הקרקע.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Hollow Compression →", key="btn_m3", use_container_width=True):
        st.switch_page("hollow_compression_pile.py")

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">4. Hollow Pile — Tension & Plug</div>
            <div class="module-text">
                כלונס חלול בשליפה: התארכות אלסטית של הדופן בלבד, שליטה על תרומת משקל פקק הקרקע ובדיקת החלקת פקק פנימית.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Hollow Tension →", key="btn_m4", use_container_width=True):
        st.switch_page("hollow_tension_pile.py")

with col5:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">5. Hollow Pile — Partial Constriction</div>
            <div class="module-text">
                כלונס חלול בלחיצה עם הצרה פנימית חלקית בעומק z_plug: בדיקת נעילת ליבת הקרקע מול החלקה דרך ההצרה.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Partial Constriction →", key="btn_m5", use_container_width=True):
        st.switch_page("hollow_constricted_compression.py")

with col6:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">6. Pile in Swelling Clays</div>
            <div class="module-text">
                ניתוח כלונסאות בחרסית תופחת: השפעת האזור הפעיל (Active Zone), כוחות הרמה (Uplift) ועיגון בשכבות עומק יציבות.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Open Swelling Clays →", key="btn_m6", use_container_width=True):
        st.switch_page("swelling_clay_pile.py")

st.markdown("---")

c_info1, c_info2 = st.columns([1.4, 1.0])
with c_info1:
    st.markdown("#### Engineering Capabilities & Workflow")
    st.markdown(
        """
        * **Pure Physics Approach:** חישוב אינטראקציה מלא ללא מקדמי הפחתה אמפיריים שרירותיים.
        * **10-Step Instrumented Load Test Simulation:** הדמיית ניסוי העמסה ב-10 מדרגות והשוואה ישירה למדידות שדה.
        * **Print-Ready Excel Reports:** הפקת דוח הנדסי מלא הכולל טבלאות נתונים וגרפים מוטמעים בלחיצת כפתור.
        """
    )

with c_info2:
    st.markdown("#### Licensing & Professional Contact")
    st.info(
        "**Komornik Soil Engineering**\n\n"
        "לשאלות מקצועיות, שיתופי פעולה או רישוי מסחרי למערכת:\n"
        "ניתן לפנות ישירות לפרופ' אורי קומורניק."
    )
