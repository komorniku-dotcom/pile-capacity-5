import streamlit as st

st.set_page_config(
    page_title="Prof. Uri Komornik - Geomechanical Pile Suite",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Prevent sub-pages from throwing duplicate set_page_config errors
st.set_page_config = lambda *args, **kwargs: None

st.sidebar.markdown(
    """
    <div style="text-align:center; padding: 6px 0 10px 0; border-bottom: 1px solid #d5d8dc; margin-bottom: 10px;">
        <div style="font-family:'Times New Roman', serif; font-size:20px; font-weight:bold; color:#2e86c1;">
            Prof. Uri Komornik
        </div>
        <div style="font-size:12px; color:#566573;">
            Geomechanical Pile Analysis Suite
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

pages = {
    "Overview (ראשי)": [
        st.Page("home.py", title="Home - דף הבית", default=True),
    ],
    "Solid Piles (כלונסאות מלאים)": [
        st.Page("app.py", title="1. Solid Pile - Compression (לחיצה)"),
        st.Page("tension_solid_pile.py", title="2. Solid Pile - Tension / Uplift (מתיחה)"),
    ],
    "Hollow & Open-Ended Piles (כלונסאות חלולים)": [
        st.Page("hollow_compression_pile.py", title="3. Hollow Pile - Compression (לחיצה)"),
        st.Page("hollow_tension_pile.py", title="4. Hollow Pile - Tension & Plug (מתיחה)"),
        st.Page("hollow_constricted_compression.py", title="5. Hollow Pile - Partial Constriction (הצרה חלקית)"),
    ],
    "Special Soil Conditions (קרקעות מיוחדות)": [
        st.Page("swelling_clay_pile.py", title="6. Pile in Swelling Clays (חרסית תופחת)"),
    ],
}

pg = st.navigation(pages, position="sidebar")
pg.run()
