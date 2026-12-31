import streamlit as st

st.set_page_config(page_title="Prof. Uri Komornik - Geomechanical Pile Suite", layout="wide")

st.markdown(
    """
       <style>
    html, body, [class*="css"], .stApp, h1, h2, h3, h4, p, label, button, div, td, th {
        font-family: 'Times New Roman', Times, serif !important;
    }
    [data-testid="stIconMaterial"], .material-symbols-rounded {
        font-family: 'Material Symbols Rounded' !important;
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

row1_c1, row1_c2, row1_c3 = st.columns(3)

with row1_c1:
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
        """,
        unsafe_allow_html=True,
    )

with row1_c2:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">2. Solid Pile — Tension / Uplift</div>
            <div class="module-desc">
                Pure-physics uplift analysis accounting for pile self-weight, interface shear mobilization,
                elastic elongation, pullout capacity evaluation, and 10-increment uplift load test simulation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with row1_c3:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">3. Hollow Pile — Compression</div>
            <div class="module-desc">
                Open-ended and closed-ended pipe piles evaluating internal soil plug stability,
                plugged vs. unplugged transition, annular wall stress, and 10-step load testing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

row2_c1, row2_c2, row2_c3 = st.columns(3)

with row2_c1:
    st.markdown(
        """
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

with row2_c2:
    st.markdown(
        """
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

with row2_c3:
    st.markdown(
        """
        <div class="module-card">
        <div class="module-title">6. Hollow Pile — Mid-Depth Plug &amp; Soft Soil Intrusion</div>
        <div class="module-desc">
            Long pipe piles extended to depth L for lateral resistance with an internal plug diaphragm at z<sub>plug</sub> &le; L,
            accounting for soft soil intrusion above the plug (inner + outer friction) and lower skirt load transfer.
        </div>

        """,
        unsafe_allow_html=True,
    )

row3_c1, row3_c2, row3_c3 = st.columns(3)

with row3_c1:
    st.markdown(
        """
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

with row3_c2:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">8. Negative Skin Friction (Downdrag)</div>
            <div class="module-desc">
                Soil-pile interaction in consolidating soft clay and fill strata, evaluating free-field soil settlement w<sub>soil</sub>(z), automatic neutral plane depth (z<sub>n</sub>), maximum axial downdrag force (P<sub>max</sub>), and time-consolidation progression.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with row3_c3:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">9. Slurry Wall / Barrette — Compression</div>
            <div class="module-desc">
                Rectangular slurry wall elements (B &times; L<sub>w</sub>) under axial compression, incorporating full
                4-face shaft perimeter friction U = 2(B + L<sub>w</sub>), nonlinear base bearing on A = B&middot;L<sub>w</sub>, and 10-step load testing.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
row4_c1, row4_c2, row4_c3 = st.columns(3)
with row4_c1:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">10. Slurry Wall / Barrette — Tension / Uplift</div>
            <div class="module-desc">
                Uplift and pullout resistance of rectangular barrettes accounting for 4-face shaft shear mobilization,
                element self-weight W = &gamma;<sub>wall</sub>&middot;B&middot;L<sub>w</sub>&middot;H, and elastic elongation.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with row4_c2:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">11. Alternatives &amp; Sensitivity Sweep</div>
            <div class="module-desc">
                Direct multi-alternative foundation comparison (solid circular piles vs. rectangular barrettes) on a unified site soil profile, evaluating concrete volume efficiency (kN/m&sup3;) and parametric length/diameter sensitivity sweeps.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with row4_c3:
    st.markdown(
        """
        <div class="module-card">
            <div class="module-title">12. AI Voice &amp; Design Advisor</div>
            <div class="module-desc">
                Multi-language voice and text foundation advisor evaluating element type, material (Concrete, Steel, Wood, HDPE Plastic), loading direction, and the 5 core design constraints to identify the most volume-efficient geometry.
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
st.subheader("Engineering Manual & Theoretical Formulation by Module")

with st.expander("General User Manual: Workflow Modes (1–3), Soil Profiles & 10-Step Simulation", expanded=False):
    st.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 15.5px; line-height: 1.55; color: #1b2631;">
          <h4 style="color: #1f497d; font-weight: bold;">1. Three Integrated Workflow Modes</h4>
          <ul>
            <li><strong>Mode 1 — Forward Prediction (Lab &amp; Pressuremeter Data):</strong> Computes pile head settlement/heave, load-transfer depth profiles, and 10-increment load-displacement curves directly from borehole pressuremeter lateral stresses (&sigma;'<sub>h</sub>) and laboratory direct shear parameters (&delta;<sub>peak</sub>, w<sub>peak</sub>, &delta;<sub>res</sub>, w<sub>res</sub>).</li>
            <li><strong>Mode 2 — Field Load Test Comparison &amp; Verification:</strong> Allows direct input of measured field load-settlement pairs (P<sub>0</sub>, w<sub>0</sub>). Measured points are plotted alongside the theoretical curve with automatic Root Mean Square Error (RMSE) verification.</li>
            <li><strong>Mode 3 — Back-Analysis &amp; Site Calibration (Test Pile &rarr; Design Pile):</strong> Anchored on known borehole stratigraphy, laboratory direct shear laws, and test pile geometry (D<sub>test</sub>, L<sub>test</sub>). Calibrates site-specific lateral stress factor (&lambda;<sub>&sigma;</sub>) and base resistance factor (&lambda;<sub>base</sub>) to minimize RMSE against field data, then applies the calibrated profile to any new design pile geometry.</li>
          </ul>
          <h4 style="color: #1f497d; font-weight: bold;">2. Soil Stratigraphy &amp; Interface Table</h4>
          <ul>
            <li>Editing <strong>Layer Thickness (m)</strong> automatically updates cumulative <strong>Bottom Depth (m)</strong>.</li>
            <li>Changing <strong>Soil Type</strong> automatically populates peak and residual interface friction parameters from the central laboratory database while preserving full manual override capability.</li>
            <li>If the borehole profile is deeper than the operator-set <strong>Pile Length L</strong>, the solver automatically slices the profile at z = L; if shorter, the bottom stratum is extended to L.</li>
          </ul>
          <h4 style="color: #1f497d; font-weight: bold;">3. 10-Increment Load Test Simulation &amp; Excel Reporting</h4>
          <ul>
            <li>Divides the specified maximum load (P<sub>max</sub> or T<sub>max</sub>) into 10 equal increments (Stages 0 to 10) to generate the complete load-displacement response and export print-ready Excel workbooks containing summary tables, segment distributions, and high-resolution figures.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with st.expander("Nomenclature & Symbol Glossary (All 9 Models)", expanded=False):
    st.markdown(
        """
        <div style="font-family: 'Times New Roman', Times, serif; font-size: 15px; line-height: 1.55; color: #1b2631;">
          <h4 style="color: #1f497d; font-weight: bold; margin-bottom: 6px;">1. Pile &amp; Barrette Geometry &amp; Material Properties</h4>
          <ul>
            <li><strong>D</strong> [m] — Outer diameter of a solid circular pile.</li>
            <li><strong>D<sub>out</sub>, D<sub>in</sub></strong> [m] — Outer and inner diameters of a hollow tubular pile (<em>D<sub>in</sub> = D<sub>out</sub> &minus; 2t<sub>wall</sub></em>).</li>
            <li><strong>t<sub>wall</sub></strong> [mm or m] — Wall thickness of a hollow pile.</li>
            <li><strong>D<sub>open</sub></strong> [m] — Clear aperture diameter of a partially constricted pile toe / driving shoe.</li>
            <li><strong>B, L<sub>w</sub></strong> [m] — Cross-sectional width and plan length of a rectangular slurry wall element (barrette), with area <em>A = B&middot;L<sub>w</sub></em> and 4-face perimeter <em>U = 2(B + L<sub>w</sub>)</em>.</li>
            <li><strong>L, H</strong> [m] — Total embedded length of a circular pile (<em>L</em>) or embedded depth of a rectangular barrette (<em>H</em>).</li>
            <li><strong>z</strong> [m] — Depth below ground surface (<em>0 &le; z &le; L</em> or <em>H</em>); <strong>&Delta;z</strong> [m] — Soil layer / segment thickness.</li>
            <li><strong>A</strong> [m<sup>2</sup>] — Gross cross-sectional area of a solid pile (<em>&pi;D<sup>2</sup>/4</em>), closed-ended hollow pile (<em>&pi;D<sub>out</sub><sup>2</sup>/4</em>), or rectangular barrette (<em>B&middot;L<sub>w</sub></em>).</li>
            <li><strong>A<sub>wall</sub>, A<sub>plug</sub></strong> [m<sup>2</sup>] — Annular wall cross-sectional area and internal soil plug cross-sectional area.</li>
            <li><strong>U, U<sub>out</sub>, U<sub>in</sub></strong> [m] — Outer shaft friction perimeter (<em>&pi;D</em>, <em>&pi;D<sub>out</sub></em>, or <em>2(B + L<sub>w</sub>)</em>) and inner bore perimeter (<em>&pi;D<sub>in</sub></em>).</li>
            <li><strong>E</strong> [kPa] — Young's elastic modulus of the foundation structural material.</li>
            <li><strong>&gamma;<sub>pile</sub>, &gamma;<sub>wall</sub>, &gamma;<sub>soil</sub></strong> [kN/m<sup>3</sup>] — Unit weight of the pile, rectangular barrette, and internal soil plug.</li>
            <li><strong>W<sub>pile</sub>, W<sub>wall</sub>, W<sub>plug</sub></strong> [kN] — Total self-weight of the pile, rectangular barrette, and internal soil plug.</li>
          </ul>

          <h4 style="color: #1f497d; font-weight: bold; margin-bottom: 6px;">2. Soil Stratigraphy, Pressuremeter &amp; Direct Shear Interface Parameters</h4>
          <ul>
            <li><strong>&sigma;'<sub>h</sub></strong> [kPa] — Initial in-situ horizontal effective stress measured by pressuremeter testing.</li>
            <li><strong>&delta;<sub>peak</sub>, &delta;<sub>res</sub></strong> [&deg;] — Peak and residual soil–structure interface friction angles from laboratory direct shear tests.</li>
            <li><strong>w<sub>peak</sub>, w<sub>res</sub></strong> [mm] — Relative interface shear displacements required to mobilize peak strength and reach residual strength.</li>
            <li><strong>&tau;(w), &tau;<sub>peak</sub>, &tau;<sub>res</sub></strong> [kPa] — Mobilized, peak (<em>&sigma;'<sub>h</sub>&middot;tan&delta;<sub>peak</sub></em>), and residual (<em>&sigma;'<sub>h</sub>&middot;tan&delta;<sub>res</sub></em>) shaft shear stresses.</li>
          </ul>

          <h4 style="color: #1f497d; font-weight: bold; margin-bottom: 6px;">3. Axial Loads, Base Bearing &amp; Displacements</h4>
          <ul>
            <li><strong>P<sub>0</sub>, P<sub>max</sub></strong> [kN] — Applied compressive axial load at the pile/barrette head and maximum curve/simulation load.</li>
            <li><strong>T<sub>0</sub>, T<sub>max</sub></strong> [kN] — Applied tensile (uplift) axial load at the head and maximum uplift simulation load.</li>
            <li><strong>P(z), T(z)</strong> [kN] — Internal axial compressive or tensile force along depth <em>z</em>.</li>
            <li><strong>&sigma;(z)</strong> [kPa] — Axial normal stress along depth <em>z</em> (<em>P(z)/A</em> or <em>T(z)/A</em>).</li>
            <li><strong>F<sub>shaft</sub>, F<sub>out</sub>, F<sub>in</sub></strong> [kN] — Mobilized shaft friction resistance (total, outer wall, and inner plug wall).</li>
            <li><strong>P<sub>base</sub>, q<sub>base</sub></strong> [kN, kPa] — Mobilized toe/base load and unit base bearing stress.</li>
            <li><strong>q<sub>ult</sub>, k<sub>init</sub></strong> [kPa, kPa/m] — Ultimate base bearing capacity and initial base stiffness in the hyperbolic base model.</li>
            <li><strong>B<sub>parab</sub></strong> [kN/m<sup>0.5</sup>] — Parabolic base resistance factor (<em>P<sub>base</sub> = B<sub>parab</sub>&middot;&radic;w<sub>base</sub></em>).</li>
            <li><strong>w(z), w<sub>0</sub>, w<sub>base</sub></strong> [mm] — Total vertical displacement at depth <em>z</em>, head (<em>z=0</em>), and toe (<em>z=L</em> or <em>H</em>).</li>
            <li><strong>w<sub>elastic</sub>, w<sub>fric</sub></strong> [mm] — Elastic axial shortening/elongation of the element and soil/base slip displacement.</li>
          </ul>

          <h4 style="color: #1f497d; font-weight: bold; margin-bottom: 6px;">4. Hollow Pile Plugging &amp; Mid-Depth Diaphragm Parameters</h4>
          <ul>
            <li><strong>H<sub>plug</sub></strong> [m] — Height of the internal soil plug inside an open-ended hollow pile.</li>
            <li><strong>z<sub>plug</sub></strong> [m] — Depth of the internal structural diaphragm plate in a mid-depth plugged hollow pile (<em>z<sub>plug</sub> &le; L</em>).</li>
            <li><strong>H<sub>soil</sub></strong> [m] — Height of soft soil intrusion above the mid-depth diaphragm plate.</li>
          </ul>

          <h4 style="color: #1f497d; font-weight: bold; margin-bottom: 6px;">5. Swelling Clays &amp; Back-Analysis Calibration Parameters</h4>
          <ul>
            <li><strong>z<sub>wet</sub></strong> [m] — Depth of the advancing top-down wetting front in expansive soil strata.</li>
            <li><strong>z<sub>sleeve</sub></strong> [m] — Length of the upper friction-isolating plastic sleeve (<em>&tau; = 0</em> for <em>0 &le; z &le; z<sub>sleeve</sub></em>).</li>
            <li><strong>S<sub>w</sub></strong> [%] — Moisture / time saturation ratio governing mobilized swell within the wetted zone.</li>
            <li><strong>&Delta;h<sub>max</sub>, &sigma;<sub>swell</sub></strong> [mm, kPa] — Laboratory maximum free vertical swell and lateral swelling pressure of an expansive layer.</li>
            <li><strong>&lambda;<sub>&sigma;</sub>, &lambda;<sub>base</sub>, &lambda;<sub>swell</sub></strong> [-] — Site-calibrated back-analysis multipliers for lateral pressuremeter stress, base resistance, and swelling parameters.</li>
            <li><strong>RMSE</strong> [mm] — Root Mean Square Error quantifying the fit between measured field displacements and model predictions.</li>
          </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

selected_manual = st.selectbox(
    "Select Module for Detailed Theory, Equations & Step-by-Step Manual:",
    (
        "Module 1: Solid Pile — Compression",
        "Module 2: Solid Pile — Tension / Uplift",
        "Module 3: Hollow Pile — Compression",
        "Module 4: Hollow Pile — Tension & Soil Plug",
        "Module 5: Hollow Pile — Partial Toe Constriction",
        "Module 6: Hollow Pile — Mid-Depth Plug & Soft Soil Intrusion",
        "Module 7: Pile in Swelling Clays",
    ),
)

if selected_manual == "Module 1: Solid Pile — Compression":
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 1: Solid Pile — Compression (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            For a solid circular pile of diameter <em>D</em>, cross-sectional area <em>A = &pi;D<sup>2</sup>/4</em>, perimeter <em>U = &pi;D</em>, and elastic modulus <em>E</em>, axial equilibrium over segment <em>&Delta;z</em> is:<br>
            <code>P(z + &Delta;z) = P(z) &minus; U &middot; &Delta;z &middot; &tau;(w)</code><br>
            Elastic compression over each segment is <code>&Delta;w<sub>el</sub> = P<sub>avg</sub> &middot; &Delta;z / (E &middot; A)</code>. Interface shear stress <em>&tau;(w)</em> follows a tri-linear peak-to-residual law:<br>
            &bull; <strong>Elastic (0 &le; w &le; w<sub>peak</sub>):</strong> <code>&tau;(w) = (&tau;<sub>peak</sub> / w<sub>peak</sub>) &middot; w</code>, where <code>&tau;<sub>peak</sub> = &sigma;'<sub>h</sub> &middot; tan(&delta;<sub>peak</sub>)</code><br>
            &bull; <strong>Post-Peak Softening (w<sub>peak</sub> &lt; w &le; w<sub>res</sub>):</strong> Linear degradation from <code>&tau;<sub>peak</sub></code> to <code>&tau;<sub>res</sub> = &sigma;'<sub>h</sub> &middot; tan(&delta;<sub>res</sub>)</code><br>
            &bull; <strong>Residual (w &gt; w<sub>res</sub>):</strong> <code>&tau;(w) = &tau;<sub>res</sub></code><br>
            For loads <em>P<sub>0</sub> &le; F<sub>shaft,max</sub>(w<sub>base</sub>=0)</em>, top-down integration finds the exact active depth <em>z<sub>active</sub> &le; L</em> with zero base displacement. For <em>P<sub>0</sub> &gt; F<sub>shaft,max</sub></em>, toe resistance <em>P<sub>base</sub> = A &middot; q<sub>base</sub>(w<sub>base</sub>)</em> is mobilized via Hyperbolic, Parabolic, or Custom base laws.</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Set pile material (<em>E</em>), diameter <em>D</em>, and length <em>L</em> in Section 1 of the sidebar.<br>
            2. Select <em>P<sub>max</sub></em> and the base resistance model (<em>q<sub>ult</sub>, k<sub>init</sub></em> or <em>B</em>) in Section 2.<br>
            3. Edit layer thicknesses, soil types, and pressuremeter <em>&sigma;'<sub>h</sub></em> in the main table.<br>
            4. Inspect the 4-panel depth profiles (Axial Force, Shaft Friction, Soil Profile, Shear Law) and run the <strong>10-Step Load Test Simulation</strong>.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif selected_manual == "Module 2: Solid Pile — Tension / Uplift":
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 2: Solid Pile — Tension / Uplift (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            Under upward head tension <em>T<sub>0</sub></em>, base bearing is zero (<em>T<sub>base</sub> = 0</em>, excluding optional tip suction <em>f<sub>tip</sub></em>). Uplift is resisted by downward shaft friction and pile self-weight <em>&Delta;W = &gamma;<sub>pile</sub> &middot; A &middot; &Delta;z</em>:<br>
            <code>T(z + &Delta;z) = T(z) &minus; U &middot; &Delta;z &middot; &tau;(w) &minus; &Delta;W</code><br>
            Elastic elongation is <code>&Delta;w<sub>el</sub> = T<sub>avg</sub> &middot; &Delta;z / (E &middot; A)</code>. Ultimate pullout capacity equals total peak/residual shaft resistance plus total submerged/buoyant pile weight <em>W<sub>pile</sub></em>.</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Enter pile geometry, elastic modulus <em>E</em>, and unit weight <em>&gamma;<sub>pile</sub></em> (kN/m<sup>3</sup>).<br>
            2. Define maximum uplift load <em>T<sub>max</sub></em> for the 10-increment pullout simulation.<br>
            3. Review mobilized upward displacement <em>w(z)</em>, axial tension decay <em>T(z)</em>, and the uplift load-displacement curve.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif selected_manual == "Module 3: Hollow Pile — Compression":
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 3: Hollow Pile — Compression (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            For a hollow tubular pile with outer diameter <em>D<sub>out</sub></em>, wall thickness <em>t<sub>wall</sub></em>, and inner diameter <em>D<sub>in</sub> = D<sub>out</sub> &minus; 2t<sub>wall</sub></em>, steel/concrete annular area is <em>A<sub>wall</sub> = (&pi;/4)(D<sub>out</sub><sup>2</sup> &minus; D<sub>in</sub><sup>2</sup>)</em> and plug area is <em>A<sub>plug</sub> = &pi;D<sub>in</sub><sup>2</sup>/4</em>.<br>
            &bull; <strong>Unplugged Mode:</strong> Soil enters the pipe; resistance is the sum of outer shaft friction (<em>U<sub>out</sub></em>), inner plug friction (<em>U<sub>in</sub></em>) up to plug height <em>H<sub>plug</sub></em>, and annular wall end-bearing (<em>A<sub>wall</sub> &middot; q<sub>base</sub></em>).<br>
            &bull; <strong>Plugged Mode:</strong> When internal plug shear capacity exceeds plug base resistance (<em>F<sub>in,plug</sub> &ge; A<sub>plug</sub> &middot; q<sub>base</sub></em>), the plug locks and the pile acts as a closed-ended section (<em>A<sub>total</sub> = &pi;D<sub>out</sub><sup>2</sup>/4</em>).<br>
            &bull; <strong>Auto-Check Mode:</strong> Automatically evaluates plug stability at every load stage and switches from unplugged to plugged behavior if plugging criteria are satisfied.</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Define <em>D<sub>out</sub></em>, <em>t<sub>wall</sub></em> (mm), end condition (<em>Auto-Check Plugging</em>, <em>Open/Unplugged</em>, or <em>Closed-Ended</em>), and initial soil column height <em>H<sub>plug</sub></em>.<br>
            2. Enter base bearing parameters (<em>q<sub>ult</sub>, k<sub>base</sub></em>) and soil layers.<br>
            3. Inspect the cross-section diagram showing plug height, outer vs. inner shear, and the 10-step load-settlement curve.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif selected_manual == "Module 4: Hollow Pile — Tension & Soil Plug":
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 4: Hollow Pile — Tension &amp; Soil Plug (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            During uplift of an open-ended hollow pile with internal soil plug height <em>H<sub>plug</sub></em> and unit weight <em>&gamma;<sub>soil</sub></em>, total plug weight is <em>W<sub>plug</sub> = &gamma;<sub>soil</sub> &middot; A<sub>plug</sub> &middot; H<sub>plug</sub></em> and internal wall friction capacity is <em>F<sub>in,plug</sub></em>:<br>
            &bull; <strong>Plug Slippage (F<sub>in,plug</sub> &le; W<sub>plug</sub>):</strong> The pile slides upward past the stationary soil plug; uplift capacity equals <em>F<sub>out</sub> + F<sub>in,plug</sub> + W<sub>pile</sub></em>.<br>
            &bull; <strong>Plug Lifting (F<sub>in,plug</sub> &gt; W<sub>plug</sub>):</strong> The soil plug is lifted together with the pile; uplift capacity equals <em>F<sub>out</sub> + W<sub>plug</sub> + W<sub>pile</sub></em>.<br>
            Axial equilibrium accounts for annular wall stiffness <em>E &middot; A<sub>wall</sub></em> and self-weight <em>&Delta;W<sub>wall</sub> = &gamma;<sub>pile</sub> &middot; A<sub>wall</sub> &middot; &Delta;z</em>.</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Set outer diameter <em>D<sub>out</sub></em>, wall thickness <em>t<sub>wall</sub></em>, pile unit weight <em>&gamma;<sub>pile</sub></em>, and plug unit weight <em>&gamma;<sub>soil</sub></em>.<br>
            2. Specify plug height <em>H<sub>plug</sub></em> (or full-depth plug) and maximum uplift load <em>T<sub>max</sub></em>.<br>
            3. Review whether the governing mechanism is <em>Plug Slippage</em> or <em>Plug Lifting</em> and examine the 10-step uplift curve.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif selected_manual == "Module 5: Hollow Pile — Partial Toe Constriction":
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 5: Hollow Pile — Partial Toe Constriction (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            An open-ended pipe pile equipped with an internal driving shoe or partial closure ring of aperture diameter <em>D<sub>open</sub> &le; D<sub>in</sub></em> divides the toe area into a solid bearing ring <em>A<sub>solid,toe</sub> = (&pi;/4)(D<sub>out</sub><sup>2</sup> &minus; D<sub>open</sub><sup>2</sup>)</em> and an open orifice <em>A<sub>open</sub> = &pi;D<sub>open</sub><sup>2</sup>/4</em>.<br>
            &bull; <strong>Arching &amp; Plugging Criterion:</strong> Soil arching across the constricted aperture amplifies internal plug resistance by the constriction ratio <em>(D<sub>in</sub> / D<sub>open</sub>)<sup>2</sup></em>. When <em>F<sub>in,constricted</sub> &ge; A<sub>open</sub> &middot; q<sub>base</sub></em>, full plugging occurs across <em>A<sub>total</sub></em>; otherwise, base resistance combines solid ring bearing <em>A<sub>solid,toe</sub> &middot; q<sub>base</sub></em> with internal plug resistance.</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Define <em>D<sub>out</sub></em>, <em>t<sub>wall</sub></em>, and the toe aperture diameter <em>D<sub>open</sub></em> (or closure ratio %).<br>
            2. Enter soil strata, plug height <em>H<sub>plug</sub></em>, and base bearing parameters (<em>q<sub>ult</sub>, k<sub>base</sub></em>).<br>
            3. Compare unplugged vs. constricted-plugged capacity and inspect the toe geometry schematic.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

elif selected_manual == "Module 6: Hollow Pile — Mid-Depth Plug & Soft Soil Intrusion":
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 6: Hollow Pile — Mid-Depth Plug &amp; Soft Soil Intrusion (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            Long hollow piles driven to depth <em>L</em> for lateral/scour stability often incorporate a structural diaphragm plate at mid-depth <em>z<sub>plug</sub> &le; L</em>:<br>
            &bull; <strong>Upper Zone (0 &le; z &le; z<sub>plug</sub>):</strong> Soft Soil intrusion fills the upper bore to height <em>H<sub>soil</sub></em>, mobilizing both outer shaft friction (<em>U<sub>out</sub></em>) and internal soil-wall adhesion (<em>U<sub>in</sub></em>).<br>
            &bull; <strong>At Diaphragm Depth (z = z<sub>plug</sub>):</strong> Full cross-sectional bearing <em>P<sub>diaphragm</sub> = A<sub>total</sub> &middot; q<sub>plug</sub>(w<sub>plug</sub>)</em> transfers axial load into the soil core.<br>
            &bull; <strong>Lower Skirt Zone (z<sub>plug</sub> &lt; z &le; L):</strong> The lower open steel skirt transfers remaining axial load through outer and inner skirt friction (<em>U<sub>out</sub> + U<sub>in</sub></em>) plus annular wall tip bearing (<em>A<sub>wall</sub> &middot; q<sub>toe</sub></em>).</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Set total pile length <em>L</em>, diaphragm plug depth <em>z<sub>plug</sub></em>, and soft soil intrusion height <em>H<sub>soil</sub></em>
            2. Configure diaphragm bearing parameters (<em>q<sub>ult,plug</sub>, k<sub>plug</sub></em>) and lower toe bearing parameters.<br>
            3. Inspect the axial force jump at <em>z = z<sub>plug</sub></em> and the shear distribution above and below the diaphragm.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

else:
    st.markdown(
        """
        <div class="module-card">
          <div class="module-title">Module 7: Pile in Swelling Clays — Wetting Front &amp; Sleeve (Theory &amp; Manual)</div>
          <div class="module-desc">
            <p><strong>1. Physical Mechanism &amp; Governing Equations:</strong><br>
            As a top-down wetting front advances to depth <em>z<sub>wet</sub></em> at saturation ratio <em>S<sub>w</sub></em>, expansive strata within the wetted zone undergo free heave <em>&Delta;h<sub>mob</sub>(z)</em> and lateral swelling stress mobilization <em>&sigma;<sub>swell,mob</sub>(z)</em>:<br>
            &bull; <strong>Active Wetted Zone (&Delta;w<sub>rel</sub> = w<sub>soil</sub> &minus; w<sub>pile</sub> &gt; 0):</strong> Upward soil heave pulls the pile upward, inducing tensile axial forces (<em>P(z) &lt; 0</em>) along the shaft.<br>
            &bull; <strong>Upper Plastic Isolation Sleeve (0 &le; z &le; z<sub>sleeve</sub>):</strong> Eliminates interface shear transfer (<em>&tau; = 0</em>) across the upper active zone to reduce uplift pull.<br>
            &bull; <strong>Lower Anchorage Zone (&Delta;w<sub>rel</sub> &lt; 0):</strong> Dry expansive strata or non-swelling anchor layers resist upward pile movement via downward anchor friction, establishing equilibrium where <em>P(z = L) = 0</em>.</p>
            <p><strong>2. Step-by-Step User Instructions:</strong><br>
            1. Define pile geometry, sustained service head load <em>P<sub>0</sub></em>, and plastic sleeve length <em>z<sub>sleeve</sub></em>.<br>
            2. Specify swelling layer flags, maximum free swell <em>&Delta;h<sub>max</sub></em> (mm), and swelling pressure <em>&sigma;<sub>swell</sub></em> (kPa) in the soil table.<br>
            3. Adjust the <strong>Wetting Front Depth z<sub>wet</sub></strong> and <strong>Moisture/Time Saturation (%)</strong> sliders, or run the <strong>10-Stage Top-Down Wetting Progression</strong> to evaluate peak head heave <em>w<sub>0</sub></em> and maximum induced tension <em>T<sub>max</sub></em>.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
st.markdown("---")
st.markdown(
    """
    <div style="font-family: 'Times New Roman', Times, serif; background-color: #fdf2e9; border: 1.5px solid #d35400; border-left: 5px solid #c0392b; border-radius: 6px; padding: 14px 18px; margin-top: 16px; margin-bottom: 12px; color: #1b2631;">
      <div style="color: #922b21; font-size: 16px; font-weight: bold; margin-bottom: 6px; text-transform: uppercase; text-align: justify;">
        Legal Disclaimer &amp; Limitation of Liability
      </div>
      <div style="font-family: 'Times New Roman', Times, serif; font-size: 14.5px; line-height: 1.55; text-align: justify; text-justify: inter-word;">
        This software suite and its analytical models are provided strictly as an engineering calculation aid and research tool. The outputs, graphs, and reports generated by this application do not constitute formal geotechnical or structural engineering advice, design certification, or professional consultation. All engineering decisions, input parameter selections, design verifications, and site applications remain the <strong>sole responsibility of the user</strong> and the licensed Engineer of Record. <strong>Prof. Uri Komornik</strong> and the developers make no warranties, express or implied, regarding the accuracy or fitness of the results for any specific project, and assume no liability whatsoever for any direct, indirect, or consequential damages resulting from the use of this software. <strong>Use of this application is entirely at the user's own risk.</strong>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)


