import streamlit as st

st.set_page_config(
    page_title="Prof. Uri Komornik - Geomechanical Pile Suite",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.set_page_config = lambda *args, **kwargs: None

st.sidebar.markdown(
    """
    <div style="text-align:center; padding: 6px 0 px 0; border-bottom: 1px solid #d5d8dc; margin-bottom: px;">
        <div style="font-family:'Times New Roman', serif; font-size:20px; font-weight:bold; color:#2e86c1;">
            Prof. Uri Komornik
        </div>
        <div style="font-family:'Times New Roman', serif; font-size:12px; color:#566573;">
            Geomechanical Pile &amp; Barrette Analysis Suite
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pages = {
    "Overview": [
        st.Page("home.py", title="Home & Suite Guide", default=True),
    ],
    "Solid Piles": [
        st.Page("app.py", title="1. Solid Pile - Compression"),
        st.Page("tension_solid_pile.py", title="2. Solid Pile - Tension / Uplift"),
    ],
    "Hollow & Open-Ended Piles": [
        st.Page("hollow_compression_pile.py", title="3. Hollow Pile - Compression"),
        st.Page("hollow_tension_pile.py", title="4. Hollow Pile - Tension & Plug"),
        st.Page("hollow_constricted_compression.py", title="5. Hollow Pile - Partial Constriction"),
        st.Page("hollow_mid_plug_compression.py", title="6. Hollow Pile - Mid-Depth Plug & Soft Soil Intrusion"),
    ],
    "Special Soil Conditions": [
        st.Page("swelling_clay_pile.py", title="7. Pile in Swelling Clays"),
        st.Page("Negative_Skin_Friction.py", title="12. Negative Skin Friction (Downdrag)"),

    ],
    "Slurry Walls & Barrettes": [
        st.Page("barrette_compression.py", title="8. Barrette / Slurry Wall - Compression"),
        st.Page("barrette_tension.py", title="9. Barrette / Slurry Wall - Tension / Uplift"),
    ],
       "Design Optimization & Comparison": [
        st.Page("alternatives_sensitivity.py", title="10. Alternatives & Sensitivity Sweep"),
        st.Page("ai_voice_advisor.py", title="11. AI Voice & Design Advisor"),
    ],

}

pg = st.navigation(pages, position="sidebar")
pg.run()
