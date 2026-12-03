import streamlit as st

st.set_page_config(page_title="Prof. Uri Komornik - Geomechanical Pile Suite", layout="wide")

st.markdown(
    """
    <style>
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, label, button, div, span, td, th {
        font-family: 'Times New Roman', Times, serif !important;
    }
    .hero-name {
        color: #2e86c1;
        font-size: 32px;
        font-weight: bold;
        text-align: center;
        line-height: 1.15;
        margin-bottom: 4px;
    }
    .hero-title {
        color: #1f497d;
        font-size: 22px;
        font-weight: bold;
        text-align: center;
        line-height: 1.25;
        margin-bottom: 6px;
    }
    .hero-sub {
        color: #566573;
        font-size: 16px;
        text-align: center;
        margin-bottom: 14px;
    }
    .module-card {
        background-color: #f8f9f9;
        border-left: 4px solid #2e86c1;
        border-radius: 6px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .module-title {
        color: #1f497d;
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 4px;
    }
    .module-desc {
        color: #2c3e50;
        font-size: 15px;
        line-height: 1.45;
    }
    </style>
    <div class="hero-name">Prof. Uri Komornik</div>
    <div class="hero-title">Geomechanical Pile-Soil Interaction &amp; Load Test Analysis Suite</div>
    <div class="hero-sub">
        Pressuremeter-Based Load Transfer (t-z &amp; q-w) Formulation with Peak-to-Residual Interface Softening
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown("---")

st.subheader("Analytical Modules Overview")

col1, col2 = st.columns(2)

with col1:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">1. Solid Pile — Compression</div>
            <div class="module-desc">
                Axial load transfer along layered soil profiles using initial pressuremeter horizontal stress (&sigma;'<sub>h</sub>),
                peak-to-residual shaft friction (&delta;<sub>peak</sub> &rarr; &delta;<sub>res</sub>), nonlinear base resistance models,
                and 10-step simulated load testing.
            </div>
        </div>
        <div class="module-card">
            <div class="module-title">2. Solid Pile — Tension / Uplift</div>
            <div class="module-desc">
                Pure-physics uplift analysis accounting for pile self-weight, interface shear mobilization,
                elastic elongation, pullout capacity evaluation, and 10-increment uplift load test simulation.
            </div>
        </div>
        <div class="module-card">
            <div class="module-title">3. Hollow Pile — Compression</div>
            <div class="module-desc">
                Open-ended and closed-ended pipe piles evaluating internal soil plug stability,
                plugged vs. unplugged transition, annular wall stress, and 10-step load testing.
            </div>
        </div>
        <div class="module-card">
            <div class="module-title">4. Hollow Pile — Tension &amp; Soil Plug</div>
            <div class="module-desc">
                Uplift capacity of open-ended tubular piles evaluating internal plug lifting vs. slippage,
                wall self-weight, and depth stress distributions.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">5. Hollow Pile — Partial Toe Constriction</div>
            <div class="module-desc">
                Open-ended piles fitted with a partial toe closure plate or driving shoe, modeling variable aperture
                ratios, plugging thresholds, and nonlinear base bearing.
            </div>
        </div>
        <div class="module-card">
            <div class="module-title">6. Hollow Pile — Mid-Depth Plug &amp; Clay Intrusion</div>
            <div class="module-desc">
                Long pipe piles extended to depth L for lateral resistance with an internal plug diaphragm at z<sub>plug</sub> &le; L,
                accounting for soft clay intrusion above the plug (inner + outer friction) and lower skirt load transfer.
            </div>
        </div>
        <div class="module-card">
            <div class="module-title">7. Pile in Swelling Clays</div>
            <div class="module-desc">
                Soil-structure interaction in expansive clay strata, active zone heave uplift forces,
                anchorage zone resistance, and net axial force / displacement profiles along depth.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.info("Select any module from the left navigation sidebar to configure pile geometry, soil stratigraphy, and run simulations or export print-ready Excel reports.")
