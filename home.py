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

with col2:
    st.markdown(
        """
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
        <div class="module-card">
            <div class="module-title">5. Hollow Pile — Partial Toe Constriction</div>
            <div class="module-desc">
                Open-ended piles fitted with a partial toe closure plate or driving shoe, modeling variable aperture
                ratios, plugging thresholds, and nonlinear base bearing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


with col2:
    st.markdown(
        """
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
        <div class="module-card">
            <div class="module-title">5. Hollow Pile — Partial Toe Constriction</div>
            <div class="module-desc">
                Open-ended piles fitted with a partial toe closure plate or diaphragm, modeling variable aperture
                ratios, plugging thresholds, and nonlinear base bearing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")

st.markdown(
    """
    <div style="font-family: 'Times New Roman', Times, serif; color: #1b2631; line-height: 1.55; padding: 10px 4px;">
      <h2 style="font-family: 'Times New Roman', Times, serif; color: #1f497d; font-size: 22px; font-weight: bold; border-bottom: 1.5px solid #2e86c1; padding-bottom: 6px; margin-bottom: 14px;">
        Methodological Framework: Known Head-Load Top-Down Soil–Pile Interaction
      </h2>

      <h3 style="font-family: 'Times New Roman', Times, serif; color: #2e86c1; font-size: 18px; font-weight: bold; margin-top: 14px; margin-bottom: 8px;">
        1. Boundary-Value Consistency: Known Head-Load Integration vs. Toe-Displacement Guessing
      </h3>
      <p style="font-family: 'Times New Roman', Times, serif; font-size: 16px; text-align: justify; margin-bottom: 14px;">
        A fundamental departure of the <strong>Komornik Geomechanical Pile Model</strong> from classical <em>T–z</em> methods (e.g., Randolph &amp; Wroth, Fleming) lies in respecting the true physical boundary condition of a loaded foundation. Classical bottom-up algorithms begin by <strong>guessing an arbitrary toe displacement (&Delta;z<sub>N</sub>)</strong> and integrating upward to back-calculate an unknown head load—an approach that artificially forces base movement from the onset of loading and fails to represent partial shaft mobilization under working loads. In contrast, our formulation begins directly at the <strong>known physical boundary condition at the pile head—the applied axial load P<sub>0</sub></strong>—and integrates <strong>top-down</strong> along the shaft. Physics alone governs the exact active penetration depth (z<sub>active</sub> &le; L) where mobilized interface shear balances P<sub>0</sub>; as long as shaft friction suffices, the pile toe remains completely unstressed and stationary (P<sub>base</sub> = 0, w<sub>base</sub> = 0), matching instrumented field load test observations without reliance on arbitrary toe-displacement assumptions.
      </p>

      <h3 style="font-family: 'Times New Roman', Times, serif; color: #2e86c1; font-size: 18px; font-weight: bold; margin-top: 16px; margin-bottom: 8px;">
        2. Comparative Assessment: Komornik Geomechanical Model vs. Classical T–z Method
      </h3>
      <table style="width: 100%; border-collapse: collapse; font-family: 'Times New Roman', Times, serif; font-size: 15px; margin-top: 8px; margin-bottom: 16px;">
        <thead>
          <tr style="background-color: #f2f4f4; color: #1f497d; border-top: 2px solid #1f497d; border-bottom: 1.5px solid #1f497d;">
            <th style="padding: 10px; text-align: left; width: 22%;">Comparison Criterion</th>
            <th style="padding: 10px; text-align: left; width: 39%;">Classical T–z Model (Randolph &amp; Wroth / Fleming)</th>
            <th style="padding: 10px; text-align: left; width: 39%;">Komornik Geomechanical Suite</th>
          </tr>
        </thead>
        <tbody>
          <tr style="border-bottom: 1px solid #d5d8dc;">
            <td style="padding: 10px; font-weight: bold;">Physical Solution Direction</td>
            <td style="padding: 10px;"><strong>Bottom-Up Guessing:</strong> Assumes an arbitrary toe displacement and integrates upward, forcing base mobilization under low service loads.</td>
            <td style="padding: 10px;"><strong>Two-Stage Top-Down:</strong> Starts from the known applied head load (P<sub>0</sub>) and determines exact load-penetration depth while w<sub>base</sub> = 0.</td>
          </tr>
          <tr style="border-bottom: 1px solid #d5d8dc;">
            <td style="padding: 10px; font-weight: bold;">Input Soil Basis</td>
            <td style="padding: 10px;">Relies on shear modulus (G) estimated from indirect empirical correlations (SPT/CPT) sensitive to installation disturbance.</td>
            <td style="padding: 10px;">Anchored directly to <strong>in-situ pressuremeter horizontal stress (&sigma;'<sub>h</sub>)</strong> and layer-specific <strong>direct shear laws (&tau;–&Delta;x)</strong>.</td>
          </tr>
          <tr style="border-bottom: 1px solid #d5d8dc;">
            <td style="padding: 10px; font-weight: bold;">Post-Peak Behavior</td>
            <td style="padding: 10px;">Uses monotonic springs (elastic or hyperbolic) incapable of capturing interface strength degradation after peak displacement.</td>
            <td style="padding: 10px;">Explicitly models <strong>Elastic &rarr; Softening &rarr; Residual (&delta;<sub>peak</sub> &rarr; &delta;<sub>res</sub>)</strong> transitions, capturing progressive failure.</td>
          </tr>
          <tr style="border-bottom: 2px solid #1f497d;">
            <td style="padding: 10px; font-weight: bold;">Geometry &amp; Soil Mechanisms</td>
            <td style="padding: 10px;">Primarily restricted to standard solid circular piles under axial compression.</td>
            <td style="padding: 10px;">Models <strong>hollow piles, soil plugs, partial toe constriction, uplift/tension, and swelling clays</strong> with wetting fronts and sleeves.</td>
          </tr>
        </tbody>
      </table>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown("---")
st.info("Select any module from the left navigation sidebar to configure pile geometry, soil stratigraphy, and run simulations or export print-ready Excel reports.")
