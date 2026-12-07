# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "numpy",
#     "plotly",
# ]
# ///
import marimo

__generated_with = "0.25.2"
app = marimo.App(
    width="full",
    app_title="COVID-19 Model Simulator — Portugal",
    css_file="custom.css",
)

with app.setup:
    # COVID-19 model simulator for Portugal 2020 (EUVABECO, CEMAT).
    # A marimo app: run it locally with `marimo run app.py`, or open the
    # GitHub Pages build, where the same Python runs in the browser (Pyodide).
    #
    # Reading order: constants -> data -> simulator -> charts -> HTML helpers
    # -> page cells (top bar, hero, modes, fit modes 1/2, scenarios, footer).
    import io
    import json
    import zipfile
    from datetime import date, datetime, timedelta, timezone
    from functools import cache
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import plotly.graph_objects as go

    # ------------------------------------------------------------------
    # Files in public/ (data and icons). Locally they are read from disk;
    # on GitHub Pages they are fetched from the site.
    # ------------------------------------------------------------------
    def read_public(rel: str) -> str:
        loc = str(mo.notebook_location() / "public" / rel)
        if loc.startswith("http"):
            from pyodide.http import open_url

            return open_url(loc).read()
        return Path(loc).read_text(encoding="utf-8")

    def public_url(rel: str) -> str:
        """Link to a file in public/, for <img> and download links. Run
        locally, the file is inlined (marimo run does not serve public/)."""
        loc = str(mo.notebook_location() / "public" / rel)
        if loc.startswith("http"):
            return loc
        import base64
        import mimetypes

        kind = mimetypes.guess_type(loc)[0] or "application/octet-stream"
        return f"data:{kind};base64," + base64.b64encode(Path(loc).read_bytes()).decode()

    @cache
    def load(name: str):
        return json.loads(read_public(f"data/{name}.json"))

    ICONS = json.loads(read_public("icons.json"))

    # ------------------------------------------------------------------
    # Series, models, dates and texts
    # ------------------------------------------------------------------
    SERIES = ["cases", "ward", "icu", "deaths"]
    SERIES_LABELS = {"cases": "Daily confirmed cases", "ward": "Ward occupancy",
                     "icu": "ICU occupancy", "deaths": "Daily deaths"}
    SERIES_SHORT = {"cases": "Daily cases", "ward": "General ward", "icu": "ICU",
                    "deaths": "Daily deaths", "Rt": "Rₜ"}
    # The page is in dark mode. Series colours: Okabe-Ito based (readable for
    # colour-blind viewers), lightened to stand out on a dark background;
    # DEEP is the model line drawn over its own bands.
    COLORS = {"cases": "#56B4E9", "ward": "#F0B23A", "icu": "#D98FBA",
              "deaths": "#F07A3A", "Rt": "#2EC497"}
    DEEP = {"cases": "#9AD3F5", "ward": "#F7CF7A", "icu": "#EBB8D5",
            "deaths": "#F7A97E", "Rt": "#7BE0BF"}
    COMPARE_PALETTE = ["#56B4E9", "#F0B23A", "#2EC497", "#D98FBA", "#F07A3A",
                       "#A5B4FC", "#C4A3E0", "#AAB0BA"]
    # chart colours (dark mode)
    CT = dict(text="#e6eaf0", muted="#8b95a6", grid="#222c39", axis="#3a4658",
              rule="#7d889a", obs="#9aa3b2", window="#f07a55", border="#34425a", tooltip="#1b2430")
    FONT = "Inter Variable, system-ui, sans-serif"
    LOCKDOWN_COLOR = "#7c8cf8"   # shading of the two lockdowns that happened
    SCN_WINDOW_COLOR = "#f07a55"  # shading of the scenario's own change (extra lockdown, later reopening, projection), as CT["window"]

    DAY0 = datetime(2020, 3, 1, tzinfo=timezone.utc)   # day 0 of the simulator
    N_DAYS = 306

    # NPI event, policy date, changepoint used, days after the policy
    NPI_EVENTS = [
        ("State of emergency (first national lockdown)", "2020-03-18", "2020-03-30", 12),
        ("Phased deconfinement begins", "2020-05-04", "2020-05-10", 6),
        ("Schools reopen", "2020-09-14", "2020-09-14", 0),
        ("Second state of emergency", "2020-11-04", "2020-11-06", 2),
    ]

    # (parameter, meaning, numbers of its references in FIXED_REFS)
    FIXED_PARAMS = [
        ("σ = 1/6 per day", "Incubation rate (latent period 6 days)", [1]),
        ("γ_C = 1/2 per day", "Confirmation rate (2 days infectious before confirmation)", [3]),
        ("γ_I = 1/5 per day", "Exit rate of the confirmed infectious stage", [1]),
        ("α = 1/7 per day", "Exit rate of the non-hospitalised compartment", [1]),
        ("γ_H = 1/9 per day", "Ward discharge rate", [2]),
        ("γ_ICU = 1/20 per day", "ICU discharge rate", [2]),
        ("φ_q = 0.002", "Fatality probability outside hospital", []),
        ("N = 10 000 000", "Population", []),
        ("I₀ = 1", "Initial infectious individuals", []),
    ]
    # Fixed parameters a user can change in the scenario simulator:
    # (key, label, literature value, min, max, step); durations in days.
    FIXED_FIELDS = [
        ("latent", "Latent period 1/σ (days)", 6.0, 1.0, 20.0, 0.5),
        ("pre_conf", "Infectious before confirmation 1/γ_C (days)", 2.0, 0.5, 10.0, 0.5),
        ("post_conf", "Infectious after confirmation 1/γ_I (days)", 5.0, 0.5, 15.0, 0.5),
        ("home", "Non-hospitalised stage 1/α (days)", 7.0, 1.0, 30.0, 0.5),
        ("ward", "Ward stay 1/γ_H (days)", 9.0, 1.0, 40.0, 0.5),
        ("icu", "ICU stay 1/γ_ICU (days)", 20.0, 1.0, 60.0, 0.5),
        ("phi_q", "Fatality probability outside hospital φ_q", 0.002, 0.0, 0.05, 0.0005),
        ("N", "Population N", 10_000_000.0, 1_000_000.0, 20_000_000.0, 100_000.0),
        ("I0", "Initial infectious individuals I₀", 1.0, 0.0, 1000.0, 1.0),
    ]
    FIXED_DEFAULTS = {f[0]: f[2] for f in FIXED_FIELDS}
    FIXED_REFS = [
        ('C. Dings et al., Model-based analysis of SARS-CoV-2 infections, hospitalization and outcome in Germany, '
         'the federal states and districts. <i>Viruses</i> 14(10):2114, 2022.', "https://doi.org/10.3390/v14102114"),
        ('C. Caetano, M. L. Morgado, P. Patrício, J. F. Pereira and B. Nunes, Mathematical modelling of the impact of '
         'non-pharmacological strategies to control the COVID-19 epidemic in Portugal. <i>Mathematics</i> 9(10):1084, 2021.',
         "https://doi.org/10.3390/math9101084"),
        ('Y.-S. Won, J.-H. Kim, C.-Y. Ahn and H. Lee, Subcritical transmission in the early stage of COVID-19 in Korea. '
         '<i>International Journal of Environmental Research and Public Health</i> 18(3):1265, 2021.',
         "https://doi.org/10.3390/ijerph18031265"),
    ]
    ESTIMATED_PARAMS = [
        ("β (β₁…β₅)", "Transmission rate, one value per period between NPI dates"),
        ("ψ", "Probability that a confirmed case is hospitalised"),
        ("θ", "Probability that a ward patient is admitted to ICU"),
        ("φ_h", "Fatality probability in the ward"),
        ("r_c", "ICU/ward mortality ratio, so the ICU fatality is φ_c = r_c · φ_h"),
        ("E₀", "Initial exposed individuals"),
    ]

    MODEL_OPTIONS = {
        "sim_m1": ("Model 1 — constant", "Model 1", "One hospitalisation probability ψ for the whole period"),
        "sim_m2": ("Model 2 — piecewise ψ", "Model 2", "One value per NPI segment"),
        "age_nocorr": ("Model 3a — age-stratified ψ", "Model 3a", "Without testing-volume coupling"),
        "age_3b": ("Model 3b — age-stratified ψ", "Model 3b", "With testing-volume coupling"),
    }
    def model_label(name: str, caption: str) -> str:
        """A model choice: its name with its caption underneath (inline styles:
        the list is drawn by marimo, out of reach of custom.css)."""
        return (f'<div style="text-align:left;white-space:normal;line-height:1.3;padding:3px 2px;width:285px">'
                f'<div style="font-size:13.5px;font-weight:500">{name}</div>'
                f'<div style="font-size:12.5px;opacity:.65">{caption}</div></div>')

    # model picker label -> model key, as used by the fit modes
    MODEL_BY_LABEL = {model_label(v[0], v[2]): k for k, v in MODEL_OPTIONS.items()}
    # how each model is fitted to the data
    METHOD_BY_LABEL = {"Nonlinear least squares": "lsq", "Bayesian inference (MCMC)": "bayes"}
    POINT_KEY = {"sim_m1": "sim_m1", "sim_m2": "sim_m2", "age_nocorr": "age_nocorr", "age_3b": "age_point"}
    BAYES_KEY = {"sim_m1": "sim_m1_bayes", "sim_m2": "sim_m2_bayes",
                 "age_nocorr": "age_nocorr_bayes", "age_3b": "age_bayes"}
    MODEL_LABELS = {
        "sim_m1": "Model 1 — constant",
        "sim_m2": "Model 2 — piecewise ψ, one value per NPI segment",
        "age_nocorr": "Model 3a — age-stratified ψ, without testing-volume coupling",
        "age_point": "Model 3b — age-stratified ψ, with testing-volume coupling",
        "sim_m1_bayes": "Model 1 — constant · Bayesian posterior",
        "sim_m2_bayes": "Model 2 — piecewise ψ · Bayesian posterior",
        "age_nocorr_bayes": "Model 3a — age-stratified ψ, without coupling · Bayesian posterior",
        "age_bayes": "Model 3b — age-stratified ψ, with coupling · Bayesian posterior",
    }
    AGE_PARAM_NOTES = {
        "age_nocorr": "This variant adds one kind of parameter beyond Models 1/2: <strong>ψ_base</strong>, the "
        "hospitalisation probability of the 0-49 age group (the 50-59, 60-69 and 70+ groups use "
        "2x, 4x and 8x ψ_base, mixed each day by that day's case age composition). There is no "
        "testing-volume coupling here, so no F_test parameter.",
        "age_3b": "This variant adds two kinds of parameter beyond Models 1/2: <strong>ψ_base</strong>, the "
        "hospitalisation probability of the 0-49 age group (the 50-59, 60-69 and 70+ groups use "
        "2x, 4x and 8x ψ_base, mixed each day by that day's case age composition); and "
        "<strong>F_test</strong>, how fast the testing-volume coupling Ch(t) pulls ψ down as testing increases.",
    }

    MODE_COLORS = {"early": "#4ea8e3", "partial": "#34c3ad", "scenarios": "#f2865f", "vaccination": "#b591d6"}
    ICON_OF_MODE = {"early": "activity", "partial": "waypoints", "scenarios": "flask-conical", "vaccination": "syringe"}
    MODES = [
        dict(value="early", n=1, title="Modeling early dynamics", caption="1 March – 31 December 2020, fixed period", icon=ICONS["activity"]),
        dict(value="partial", n=2, title="Modeling partial early dynamics", caption="Choose the time period", icon=ICONS["waypoints"]),
        dict(value="scenarios", n=3, title="Transmission scenarios", caption="Extra lockdown or later school reopening, in 2020 or in 2020 – 2021 with vaccination", icon=ICONS["flask-conical"]),
        dict(value="vaccination", n=4, title="Model with vaccination", caption="Models 4a and 4b, 1 March 2020 – 31 December 2021", icon=ICONS["syringe"]),
    ]

    # Mode 4: the age-stratified models with vaccination, fitted over 2020-2021
    VAX_COLOR = "#ef5b5b"            # start of vaccination (27/12/2020)
    VAX_STEPS = 10                   # RK4 steps per day in the scenarios with vaccination
    VAX_MODELS = {
        "age_nocorr_vac": ("Model 4a — age-stratified ψ", "Model 4a", "Without testing-volume coupling"),
        "age_point_vac": ("Model 4b — age-stratified ψ", "Model 4b", "With testing-volume coupling"),
    }
    VAX_MODEL_BY_LABEL = {model_label(v[0], v[2]): k for k, v in VAX_MODELS.items()}
    VAX_PARAM_TEXT = {
        "beta": "Transmission rate, period {k}", "theta": "ICU admission probability (from the ward)",
        "phi_h": "Ward fatality probability, up to 31/12/2020", "r_c": "ICU/ward mortality ratio, up to 31/12/2020",
        "phi_h_JanFeb": "Ward fatality probability, 01/01–28/02/2021", "r_c_JanFeb": "ICU/ward mortality ratio, 01/01–28/02/2021",
        "phi_h_after": "Ward fatality probability, from 01/03/2021", "r_c_after": "ICU/ward mortality ratio, from 01/03/2021",
        "E0": "Initial exposed individuals",
        "psi_base": "Hospitalisation probability of the 0-49 age group (other groups: x2, x4, x8)",
        "F_test": "Testing decay: how fast the hospitalisation probability falls as testing grows",
    }
    VAX_PARAM_SYMBOL = {"theta": "θ", "phi_h": "φ_h", "r_c": "r_c", "phi_h_JanFeb": "φ_h (Jan–Feb 2021)",
                        "r_c_JanFeb": "r_c (Jan–Feb 2021)", "phi_h_after": "φ_h (from Mar 2021)",
                        "r_c_after": "r_c (from Mar 2021)", "E0": "E₀", "psi_base": "ψ_base", "F_test": "F_test"}
    AGE_GROUP_COLORS = ["#56B4E9", "#F0B23A", "#2EC497", "#D98FBA"]
    ZOOM_HINT = "Drag to move along the time axis; the toolbar at the top right of a plot zooms, resets, or saves it as PNG. Double-click to reset."
    # Plotly toolbar shown when hovering a chart
    PLOT_CONFIG = {"displaylogo": False, "scrollZoom": False, "doubleClick": "reset",
                   "modeBarButtonsToRemove": ["select2d", "lasso2d", "autoScale2d"],
                   "toImageButtonOptions": {"format": "png", "scale": 2}}

    # ------------------------------------------------------------------
    # The ODE model (same as Tese/D2/d2_rhs.m and the Streamlit simulator.py)
    # ------------------------------------------------------------------
    SIG, GC, GI, ALPHA, GH, GICU, PHIQ = 1 / 6, 1 / 2, 1 / 5, 1 / 7, 1 / 9, 1 / 20, 0.002
    N_POP = 1e7
    TOTINF = 1 / GC + 1 / GI          # = 7 days, so R0 = 7 * beta
    FITTED_CP = [29, 70, 197, 250]    # day of each fitted beta switch
    CPS = [0, *FITTED_CP, N_DAYS - 1]
    STEPS_PER_DAY = 20
    AGE_NTNORM = 12632                # Ch(t) = exp(-F_test * NT(t) / AGE_NTNORM)
    AGE_MULT = np.array([1.0, 2.0, 4.0, 8.0])

    # Scenarios: the two real lockdowns stay as fitted, so an extra lockdown
    # goes before the first or between the two. Schools reopened on day 197;
    # that switch can move later, but not past the Nov 2020 tightening.
    FREE_ZONES = [("Before the spring lockdown", 0, FITTED_CP[0]),
                  ("Between the two lockdowns", FITTED_CP[1], FITTED_CP[3])]
    # Prospective scenarios start from the fitted state on 31/12/2020 (day 305)
    # and run for at most 3 months; their plots show the whole series from 01/03/2020.
    LAST_DAY = N_DAYS - 1
    MAX_PROJECTION = 90
    PROJECTION_PLOT_START = 0
    REAL_LOCKDOWNS = [(FITTED_CP[0], FITTED_CP[1]), (FITTED_CP[3], N_DAYS - 1)]   # the two that happened
    SCHOOL_CP, NEXT_CP = FITTED_CP[2], FITTED_CP[3]
    MAX_SCHOOL_DELAY = NEXT_CP - SCHOOL_CP - 1


# =========================================================================
# Small helpers: dates and number formats
# =========================================================================
@app.function
def day_to_time(d: int) -> int:
    """Day index -> milliseconds since 1970 (UTC)."""
    return int((DAY0 + timedelta(days=int(d))).timestamp() * 1000)


@app.function
def iso(t_ms: int) -> str:
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


@app.function
def fmt_date(t_ms: int) -> str:
    return datetime.fromtimestamp(t_ms / 1000, tz=timezone.utc).strftime("%d/%m/%Y")


@app.function
def iso_to_day(s: str) -> int:
    return (datetime.fromisoformat(s).replace(tzinfo=timezone.utc) - DAY0).days


@app.function
def fmt_num(v, digits: int = 1) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "—"
    return f"{v:,.{digits}f}"


@app.function
def fmt_int(v) -> str:
    return f"{round(v):,}"


@app.function
def fmt_sig(v, sig: int = 4) -> str:
    """Parameter values with 4 significant digits."""
    if v is None:
        return "—"
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return fmt_int(v)
    return f"{float(f'{v:.{sig}g}'):g}"


@app.function
def param_symbol(name: str) -> str:
    n = name.lower()
    sub = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
    if n in {f"b{k}" for k in range(1, 6)} or n in {f"beta{k}" for k in range(1, 6)}:
        return "β" + n[-1].translate(sub)
    if n == "psi0":
        return "ψ₀"
    if n.startswith("psi") and n[3:].isdigit():
        return "ψ" + n[3:].translate(sub)
    return {"psi": "ψ", "psi_base": "ψ_base", "theta": "θ", "phi_h": "φ_h", "r_c": "r_c",
            "f_test": "F_test", "e0": "E₀", "i0": "I₀"}.get(n, name)


@app.function
def param_meaning(name: str) -> str:
    n = name.lower()
    if n in {f"b{k}" for k in range(1, 6)} or n in {f"beta{k}" for k in range(1, 6)}:
        return f"Transmission rate, period {n[-1]}"
    if n == "psi0":
        return "Baseline hospitalisation probability"
    if n.startswith("psi") and n[3:].isdigit():
        return f"Hospitalisation probability, period {n[3:]}"
    return {
        "psi": "Hospitalisation probability",
        "psi_base": "Hospitalisation probability of the 0-49 age group (other groups: x2, x4, x8)",
        "theta": "ICU admission probability (from the ward)",
        "phi_h": "Ward fatality probability",
        "r_c": "ICU/ward mortality ratio (φ_c = r_c · φ_h)",
        "f_test": "Testing decay: how fast the hospitalisation probability falls as testing grows",
        "e0": "Initial exposed individuals",
        "i0": "Initial infectious individuals",
    }.get(n, "")


@app.function
def to_csv(header: list, rows: list) -> str:
    def cell(v):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return ""
        s = str(v)
        return '"' + s.replace('"', '""') + '"' if any(c in s for c in '",\n') else s

    return "\n".join(",".join(cell(v) for v in r) for r in [header, *rows]) + "\n"


# =========================================================================
# Simulator: integrate the model with classical Runge-Kutta 4 on a fixed
# step (20 per day), one constant beta per segment of the schedule.
# =========================================================================
@app.function
def fitted_schedule(betas) -> list:
    """[(start_day, end_day, beta), ...] at the fitted changepoints."""
    return [(CPS[k], CPS[k + 1], betas[k]) for k in range(5)]


@app.function
def lockdown_schedule(betas, start: int, duration: int, reduction: float) -> list:
    """Extra reduction of the transmission rate on top of the fitted one: from `start`, for
    `duration` days, beta(t) is multiplied by (1 - reduction)."""
    end = min(start + duration, N_DAYS - 1)
    bounds = sorted(set(CPS + [start, end]))
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        k = max(j for j in range(5) if CPS[j] <= a)
        out.append((a, b, betas[k] * ((1 - reduction) if start <= a < end else 1.0)))
    return out


@app.function
def school_schedule(betas, delay: int) -> list:
    """Later school reopening: the 14/09/2020 switch moves `delay` days later."""
    c = list(CPS)
    c[3] = min(c[3] + delay, c[4] - 1)
    return [(c[k], c[k + 1], betas[k]) for k in range(5)]


@app.function
def simulate(inp: dict, schedule: list, n: int = 1, fixed: dict | None = None, n_days: int = N_DAYS) -> dict:
    """Integrate days 0..305. With n > 1 every input (betas, theta, ..., psi)
    holds one value per parameter set, and all n sets run at once. `fixed`
    overrides the literature values of the fixed parameters (FIXED_FIELDS);
    n_days > N_DAYS runs past the data, with psi held at its last value.
    Returns daily cases, ward, icu, deaths and Rt, each of shape (N_DAYS, n)."""
    fx = {**FIXED_DEFAULTS, **(fixed or {})}
    SIG, GC, GI, ALPHA = 1 / fx["latent"], 1 / fx["pre_conf"], 1 / fx["post_conf"], 1 / fx["home"]
    GH, GICU, PHIQ, N_POP = 1 / fx["ward"], 1 / fx["icu"], fx["phi_q"], fx["N"]
    theta, phi_h, phi_c = (np.broadcast_to(np.asarray(inp[k], float), (n,)) for k in ("theta", "phi_h", "phi_c"))
    psi = np.asarray(inp["psi"], float).reshape(N_DAYS, -1)
    f0 = (1 / GC) / (1 / GC + 1 / GI)
    E0 = np.broadcast_to(np.asarray(inp["E0"], float), (n,))
    I0 = np.broadcast_to(np.asarray(fx["I0"], float), (n,))
    y = np.zeros((10, n))
    y[0], y[1], y[2], y[3] = N_POP - E0 - I0, E0, I0 * f0, I0 * (1 - f0)
    out = np.zeros((n_days, 10, n))
    out[0] = y
    beta_day = np.zeros((n_days, n))
    hstep = 1 / STEPS_PER_DAY

    def rhs(y, beta, p):
        S, E, Iuc, Ic, Ti, H, ICU, R, D, C = y
        lam = beta * (Iuc + Ic) / (S + E + Iuc + Ic + Ti + H + ICU + R + D)
        return np.array([
            -lam * S,
            lam * S - SIG * E,
            SIG * E - GC * Iuc,
            GC * Iuc - GI * Ic,
            (1 - p) * GI * Ic - ALPHA * Ti,
            p * GI * Ic - GH * H,
            GH * theta * H - GICU * ICU,
            (1 - PHIQ) * ALPHA * Ti + (1 - phi_h) * GH * (1 - theta) * H + (1 - phi_c) * GICU * ICU,
            PHIQ * ALPHA * Ti + phi_h * GH * (1 - theta) * H + phi_c * GICU * ICU,
            GC * Iuc,
        ])

    for a, b, beta in schedule:
        beta = np.broadcast_to(np.asarray(beta, float), (n,))
        for day in range(a, b):
            p = psi[min(max(day, 0), N_DAYS - 1)]   # psi of the day being integrated (last value after 2020)
            for _ in range(STEPS_PER_DAY):
                k1 = rhs(y, beta, p)
                k2 = rhs(y + 0.5 * hstep * k1, beta, p)
                k3 = rhs(y + 0.5 * hstep * k2, beta, p)
                k4 = rhs(y + hstep * k3, beta, p)
                y = y + hstep / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            out[day + 1] = y
        beta_day[a:b + 1] = beta
    C, D = out[:, 9], out[:, 8]
    return {
        "cases": np.maximum(np.diff(C, axis=0, prepend=0.0), 0),
        "ward": out[:, 5],
        "icu": out[:, 6],
        "deaths": np.maximum(np.diff(D, axis=0, prepend=0.0), 0),
        "Rt": beta_day * (1 / GC + 1 / GI) * out[:, 0] / N_POP,
    }


@app.function
@cache
def run_scenario(model: str, scn: tuple | None, fixed: tuple = ()) -> dict:
    """One scenario run, as plain lists. scn: None (baseline),
    ("lockdown", start, duration, reduction %), ("school", delay) or
    ("prospective", days after 31/12/2020, change of beta %); fixed:
    ((name, value), ...) changes to the fixed parameters."""
    if model in VAX_MODELS:
        return run_vax_scenario(model, scn, fixed)
    inp = load("sim_inputs")[model]
    n_days = N_DAYS
    if scn is None:
        sched = fitted_schedule(inp["betas"])
    elif scn[0] == "lockdown":
        sched = lockdown_schedule(inp["betas"], scn[1], scn[2], scn[3] / 100)
    elif scn[0] == "school":
        sched = school_schedule(inp["betas"], scn[1])
    else:
        # the fitted year, then beta of the last period (from 06/11/2020) changed by scn[2] %
        days, change = scn[1], scn[2]
        sched = fitted_schedule(inp["betas"]) + [(LAST_DAY, LAST_DAY + days, inp["betas"][4] * (1 + change / 100))]
        n_days = N_DAYS + days
    tr = simulate(inp, sched, fixed=dict(fixed), n_days=n_days)
    return {k: v[:, 0].tolist() for k, v in tr.items()}


# -------------------------------------------------------------------------
# Models 4a and 4b (Models 3a and 3b with vaccination, 1 March 2020 - 31 December 2021): the
# same equations plus the vaccinated susceptibles S_V (Tese/D2/d2_rhs_vax.m).
# Integrated one day at a time, with that day's beta, psi, v, phi_h and phi_c
# held constant within the day (RK4, VAX_STEPS steps per day).
# -------------------------------------------------------------------------
@app.function
def vax_info(model: str) -> dict:
    """Changepoint days, the three lockdowns that happened, the free zones for an
    extra lockdown and the school switch of a model with vaccination."""
    d = load("vaccination")
    cp1, cp2, cp3, cp4, xmas, jan, mar, jul, sep = d["models"][model]["cp_days"]
    last = d["n"] - 1
    return dict(
        n_days=d["n"], last=last, school=cp3, next=cp4,
        lockdowns=[(cp1, cp2), (cp4, xmas), (jan, mar)],
        zones=[("Before the spring 2020 lockdown", 0, cp1),
               ("Between the spring and the November 2020 lockdowns", cp2, cp4),
               ("Between Christmas 2020 and the January 2021 lockdown", xmas, jan),
               ("After the January 2021 lockdown", mar, last)],
        cp_dates=[c["changepoint"] for c in d["changepoints"]],
        jan_betas=(d["models"][model]["beta"][jan - 2], d["models"][model]["beta"][jan]),
    )


@app.function
def simulate_vax(model: str, beta_day: list, fixed: dict | None = None) -> dict:
    d = load("vaccination")
    md = d["models"][model]
    fx = {**FIXED_DEFAULTS, **(fixed or {})}
    SIG, GC, GI, ALPHA = 1 / fx["latent"], 1 / fx["pre_conf"], 1 / fx["post_conf"], 1 / fx["home"]
    GH, GICU, PHIQ, N = 1 / fx["ward"], 1 / fx["icu"], fx["phi_q"], fx["N"]
    p_day, th = d["p_inf"], md["theta"]          # protection against infection of S_V on each day
    psi, ph, pc, v = md["psi"], md["phi_h_day"], md["phi_c_day"], d["vaccinated_per_day"]
    n = len(beta_day)
    f0 = (1 / GC) / (1 / GC + 1 / GI)
    E0, I0 = md["E0"], fx["I0"]
    y = np.zeros(11)
    y[0], y[1], y[2], y[3] = N - E0 - I0, E0, I0 * f0, I0 * (1 - f0)
    out = np.zeros((n, 11))
    out[0] = y
    h = 1 / VAX_STEPS

    def rhs(y, b, p, vr, phh, phc, p_inf):
        S, E, Iuc, Ic, Ti, H, U, R, D, C, SV = y
        lam = b * (Iuc + Ic) / (S + E + Iuc + Ic + Ti + H + U + R + D + SV)
        vac = vr * S / (S + E + R)
        return np.array([
            -lam * S - vac,
            lam * S + (1 - p_inf) * lam * SV - SIG * E,
            SIG * E - GC * Iuc,
            GC * Iuc - GI * Ic,
            (1 - p) * GI * Ic - ALPHA * Ti,
            p * GI * Ic - GH * H,
            GH * th * H - GICU * U,
            (1 - PHIQ) * ALPHA * Ti + (1 - phh) * GH * (1 - th) * H + (1 - phc) * GICU * U,
            PHIQ * ALPHA * Ti + phh * GH * (1 - th) * H + phc * GICU * U,
            GC * Iuc,
            -(1 - p_inf) * lam * SV + vac,
        ])

    for day in range(n - 1):
        a = (beta_day[day], psi[day], v[day], ph[day], pc[day], p_day[day])
        for _ in range(VAX_STEPS):
            k1 = rhs(y, *a)
            k2 = rhs(y + 0.5 * h * k1, *a)
            k3 = rhs(y + 0.5 * h * k2, *a)
            k4 = rhs(y + h * k3, *a)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out[day + 1] = y
    return {
        "cases": np.maximum(np.diff(out[:, 9], prepend=0.0), 0).tolist(),
        "ward": out[:, 5].tolist(),
        "icu": out[:, 6].tolist(),
        "deaths": np.maximum(np.diff(out[:, 8], prepend=0.0), 0).tolist(),
        "Rt": (np.asarray(beta_day) * (1 / GC + 1 / GI) * (out[:, 0] + (1 - np.asarray(p_day[:n])) * out[:, 10]) / N).tolist(),
    }


@app.function
@cache
def run_vax_scenario(model: str, scn: tuple | None, fixed: tuple = ()) -> dict:
    """Scenario of a model with vaccination: None (baseline), ("lockdown", start,
    duration, reduction %) or ("school", delay), on the fitted beta of each day."""
    md = load("vaccination")["models"][model]
    info = vax_info(model)
    beta = list(md["beta"])
    if scn and scn[0] == "lockdown":
        start, end = scn[1], min(scn[1] + scn[2], info["last"])
        for day in range(start, end):
            beta[day] *= 1 - scn[3] / 100
    elif scn and scn[0] == "school":
        b3 = beta[info["school"] - 1]                 # the summer 2020 rate, before the reopening
        for day in range(info["school"], min(info["school"] + scn[1], info["next"] - 1)):
            beta[day] = b3
    return simulate_vax(model, beta, dict(fixed))


# =========================================================================
# Charts (Plotly). Every time chart looks the same: light grid, the fixed
# NPI changepoints as dashed lines, a tooltip with the values of the day.
# =========================================================================
@app.function
def rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


@app.function
def base_layout(title: str | None = None, top: int | None = None) -> dict:
    return dict(
        font=dict(family=FONT, size=11, color=CT["muted"]),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=14, t=top if top is not None else (38 if title else 16), b=6),
        title=dict(text=title, x=0, xref="paper", xanchor="left", y=0.995, yref="container", yanchor="top",
                   font=dict(size=13, color=CT["text"], weight=600)) if title else None,
        showlegend=False,
        hovermode="x unified",
        hoverlabel=dict(bgcolor=CT["tooltip"], bordercolor=CT["border"], font=dict(family=FONT, size=12, color=CT["text"])),
        dragmode="pan",
        modebar=dict(bgcolor="rgba(19,26,35,0.85)", color=CT["muted"], activecolor=CT["text"]),
    )


@app.function
def time_axis(start: int, end: int) -> dict:
    # more than ~14 months (Mode 4, 2020-2021): one tick every 3 months, with the year
    long = end - start > 420 * 86_400_000
    return dict(type="date", range=[iso(start), iso(end)], showgrid=False, zeroline=False,
                linecolor=CT["axis"], ticks="", tickformat="%b %Y" if long else "%b", dtick="M3" if long else "M1",
                hoverformat="%d/%m/%Y", tickfont=dict(size=11, color=CT["muted"]), automargin=True)


@app.function
def value_axis(digits: int | None = None, title: str | None = None) -> dict:
    return dict(showgrid=True, gridcolor=CT["grid"], zeroline=False, showline=False, ticks="",
                tickformat=f".{digits}f" if digits is not None else "~s", nticks=5, rangemode="tozero",
                tickfont=dict(size=11, color=CT["muted"]), automargin=True, fixedrange=True,
                title=dict(text=title, font=dict(size=11, color=CT["muted"])) if title else None)


@app.function
def marks(start: int, end: int, window: tuple | None = None, rt_line: bool = False, changepoints: bool = True,
          lockdowns: bool = False, cp_dates: list | None = None, vax: str | None = None) -> list:
    """Dashed changepoint lines, the Rt = 1 line, the scenario window and
    (lockdowns=True) the two lockdowns that actually happened. cp_dates
    (ISO dates) replaces the 2020 changepoints; vax adds the start of
    vaccination as a solid line."""
    shapes = []
    if vax and start <= day_to_time(iso_to_day(vax)) <= end:
        shapes.append(dict(type="line", xref="x", yref="paper", x0=vax, x1=vax, y0=0, y1=1,
                           line=dict(color=VAX_COLOR, width=1.6)))
    if lockdowns:
        # True: the two 2020 lockdowns; a list of (first day, end day): those lockdowns
        for a, b in (lockdowns if isinstance(lockdowns, (list, tuple)) else REAL_LOCKDOWNS):
            a, b = max(day_to_time(a), start), min(day_to_time(b), end)
            if a < b:
                shapes.append(dict(type="rect", xref="x", yref="paper", x0=iso(a), x1=iso(b), y0=0, y1=1,
                                   fillcolor=LOCKDOWN_COLOR, opacity=0.13, line=dict(width=0), layer="below"))
    if changepoints:
        for cp in (cp_dates if cp_dates is not None else [ev[2] for ev in NPI_EVENTS]):
            t = day_to_time(iso_to_day(cp))
            if start <= t <= end:
                shapes.append(dict(type="line", xref="x", yref="paper", x0=cp, x1=cp, y0=0, y1=1,
                                   line=dict(color=CT["rule"], width=1.1, dash="5px,4px")))
    if rt_line:
        shapes.append(dict(type="line", xref="paper", yref="y", x0=0, x1=1, y0=1, y1=1,
                           line=dict(color=CT["rule"], width=1, dash="2px,3px")))
    if window:
        a, b = max(window[0], start), min(window[1], end)
        if a < b:
            shapes.append(dict(type="rect", xref="x", yref="paper", x0=iso(a), x1=iso(b), y0=0, y1=1,
                               fillcolor=SCN_WINDOW_COLOR, opacity=0.24, line=dict(width=0), layer="below"))
    return shapes


@app.function
def time_panel(times: list, layers: list, start: int, end: int, title: str | None = None,
               window=None, rt_line=False, y_digits=None, y_title=None, lockdowns=False,
               cp_dates=None, vax=None) -> go.Figure:
    """Layers: ("dots", name, values, color), ("line", name, values, color, width),
    ("band", name, lo, hi, color, opacity)."""
    idx = [i for i, t in enumerate(times) if start <= t <= end]
    x = [iso(times[i]) for i in idx]
    pick = lambda v: [v[i] for i in idx]
    hover_digits = y_digits if y_digits is not None else 0
    fig = go.Figure()
    for L in layers:
        kind, name = L[0], L[1]
        if kind == "dots":
            fig.add_scatter(x=x, y=pick(L[2]), mode="markers", name=name,
                            marker=dict(size=4.5, color=L[3], opacity=0.75),
                            hovertemplate=f"%{{y:,.{hover_digits}f}}")
        elif kind == "line":
            fig.add_scatter(x=x, y=pick(L[2]), mode="lines", name=name,
                            line=dict(color=L[3], width=L[4] if len(L) > 4 else 2.2),
                            hovertemplate=f"%{{y:,.{1 if y_digits is None else 3}f}}")
        else:  # band: the low edge, then the high edge filled down to it
            lo = [max(v, 0) for v in pick(L[2])]
            hi = [max(v, 0) for v in pick(L[3])]
            fig.add_scatter(x=x, y=lo, mode="lines", name=f"{name}, low", line=dict(width=0),
                            hovertemplate="%{y:,.1f}")
            fig.add_scatter(x=x, y=hi, mode="lines", name=f"{name}, high", line=dict(width=0),
                            fill="tonexty", fillcolor=rgba(L[4], L[5]), hovertemplate="%{y:,.1f}")
    fig.update_layout(**base_layout(title), xaxis=time_axis(start, end),
                      yaxis=value_axis(y_digits, y_title),
                      shapes=marks(start, end, window, rt_line, lockdowns=lockdowns, cp_dates=cp_dates, vax=vax))
    return fig


@app.function
def overlay_chart(start: int, end: int, left: dict, right: dict, window=None, lockdowns=False,
                  cp_dates=None, vax=None) -> dict:
    """Two series on one time axis, each with its own y-axis."""
    fig = go.Figure()
    for side, yaxis in ((left, "y"), (right, "y2")):
        idx = [i for i, t in enumerate(side["times"]) if start <= t <= end]
        fig.add_scatter(x=[iso(side["times"][i]) for i in idx], y=[side["values"][i] for i in idx],
                        mode="lines", name=side["name"], yaxis=yaxis,
                        line=dict(color=side["color"], width=2.3),
                        hovertemplate=f"%{{y:,.{3 if side['is_rt'] else 1}f}}")

    def axis(s, pos):
        ax = value_axis(1 if s["is_rt"] else None)
        ax.update(tickfont=dict(size=11, color=s["color"]), side=pos, showgrid=pos == "left")
        if pos == "right":
            ax.update(overlaying="y")
        return ax

    shapes = marks(start, end, window, lockdowns=lockdowns, cp_dates=cp_dates, vax=vax)
    for s, yref in ((left, "y"), (right, "y2")):
        if s["is_rt"]:
            shapes.append(dict(type="line", xref="paper", yref=yref, x0=0, x1=1, y0=1, y1=1,
                               line=dict(color=s["color"], width=1, dash="2px,3px")))
    fig.update_layout(**base_layout(top=62), xaxis=time_axis(start, end),
                      yaxis=axis(left, "left"), yaxis2=axis(right, "right"), shapes=shapes,
                      annotations=[
                          dict(text=f"<b>{left['name']}</b>", xref="paper", yref="paper", x=0, y=1.03,
                               xanchor="left", yanchor="bottom", showarrow=False, font=dict(size=12, color=left["color"])),
                          dict(text=f"<b>{right['name']}</b>", xref="paper", yref="paper", x=1, y=1.03,
                               xanchor="right", yanchor="bottom", showarrow=False, font=dict(size=12, color=right["color"])),
                      ])
    return fig


@app.function
def residual_chart(weeks: list, stacks: list, start: int, end: int, cp_dates=None, vax=None) -> dict:
    """Stacked weekly squared log-residuals, one bar per week."""
    fig = go.Figure()
    week_ms = 7 * 86_400_000
    for s in stacks:
        fig.add_bar(x=[iso(w + week_ms // 2) for w in weeks], y=s["values"], name=s["name"],
                    marker=dict(color=s["color"], line=dict(width=0)), width=week_ms * 0.86,
                    hovertemplate="%{y:.2f}")
    layout = base_layout(top=36)
    layout.update(showlegend=True, barmode="stack",
                  legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                              font=dict(size=12, color=CT["text"])))
    fig.update_layout(**layout, xaxis=time_axis(start, end), yaxis=value_axis(0),
                      shapes=marks(start, end, cp_dates=cp_dates, vax=vax))
    fig.update_xaxes(hoverformat="Week of %d/%m/%Y")
    return fig


@app.function
def histogram_chart(title: str, edges: list, counts: list, mean: float, ls: float, lo: float, hi: float) -> dict:
    """Posterior histogram with its 95% CI, posterior mean and least-squares estimate."""
    centers = [(a + b) / 2 for a, b in zip(edges[:-1], edges[1:])]
    width = (edges[-1] - edges[0]) / max(len(counts), 1)
    fig = go.Figure()
    fig.add_bar(x=centers, y=counts, width=width * 0.97, marker=dict(color=CT["obs"], opacity=0.8, line=dict(width=0)),
                customdata=[[a, b] for a, b in zip(edges[:-1], edges[1:])],
                hovertemplate="%{customdata[0]:.4g} – %{customdata[1]:.4g}<br><b>%{y}</b> draws<extra></extra>")
    xmin, xmax = min(edges[0], ls, lo), max(edges[-1], ls, hi)
    layout = base_layout(title, top=32)
    layout.update(hovermode="closest", margin=dict(l=6, r=10, t=32, b=4))
    fig.update_layout(
        **layout,
        xaxis=dict(range=[xmin, xmax], showgrid=False, zeroline=False, linecolor=CT["axis"], ticks="",
                   tickformat="~s" if abs(xmax) >= 1000 else "~r", nticks=4, tickfont=dict(size=10, color=CT["muted"]), automargin=True),
        yaxis=dict(visible=False, fixedrange=True),
        shapes=[
            dict(type="rect", xref="x", yref="paper", x0=lo, x1=hi, y0=0, y1=1, fillcolor=CT["window"], opacity=0.1,
                 line=dict(width=0), layer="below"),
            dict(type="line", xref="x", yref="paper", x0=mean, x1=mean, y0=0, y1=1, line=dict(color=CT["window"], width=2)),
            dict(type="line", xref="x", yref="paper", x0=ls, x1=ls, y0=0, y1=1,
                 line=dict(color=CT["text"], width=1.4, dash="4px,3px"), opacity=0.7),
        ],
    )
    return fig


@app.function
def compare_chart(items: list, y_title: str, is_rt: bool, lockdowns: bool = True) -> dict:
    """One line per saved simulation."""
    start = min(s["times"][0] for s in items)
    end = max(s["times"][-1] for s in items)
    fig = go.Figure()
    for k, s in enumerate(items):
        color = COMPARE_PALETTE[k % len(COMPARE_PALETTE)]
        fig.add_scatter(x=[iso(t) for t in s["times"]], y=s["values"], mode="lines", name=s["name"],
                        line=dict(color=color, width=2.2), hovertemplate=f"%{{y:,.{3 if is_rt else 1}f}}")
    layout = base_layout(top=24)
    layout.update(showlegend=True, margin=dict(l=8, r=14, t=24, b=14 + 20 * len(items)),
                  legend=dict(orientation="v", x=0, y=-0.08, xanchor="left", yanchor="top",
                              font=dict(size=12, color=CT["text"])))
    fig.update_layout(**layout, xaxis=time_axis(start, end), yaxis=value_axis(1 if is_rt else None, y_title),
                      shapes=marks(start, end, rt_line=is_rt, lockdowns=lockdowns))
    return fig


@app.function
def chart(fig, height: int = 260) -> str:
    """HTML of an interactive Plotly chart, to place inside the page HTML."""
    fig = go.Figure(fig).update_layout(height=height)
    return mo.ui.plotly(fig, config=PLOT_CONFIG).text


# =========================================================================
# HTML helpers: the cards, tables and legends of the page
# =========================================================================
@app.function
def icon(name: str, size: int = 16, cls: str = "icon") -> str:
    return (f'<svg class="{cls}" xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
            f'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


@app.function
def card(body: str, title: str = "", subtitle: str = "", ic: str | None = None, accent: bool = False, pad: bool = True) -> str:
    head = ""
    if title:
        badge = f'<span class="ic">{icon(ic)}</span>' if ic else ""
        sub = f"<p>{subtitle}</p>" if subtitle else ""
        head = f'<header class="card-head {"accent" if accent else ""}">{badge}<div><h3>{title}</h3>{sub}</div></header>'
    bar = '<div class="accent-bar"></div>' if accent else ""
    return f'<section class="card">{bar}{head}<div class="{"card-body" if pad else ""}">{body}</div></section>'


@app.function
def field(content: str, label: str = "", hint: str = "") -> str:
    lab = f'<div class="field-label">{label}</div>' if label else ""
    hin = f'<div class="field-hint">{hint}</div>' if hint else ""
    return f"<div>{lab}{content}{hin}</div>"


@app.function
def table(columns: list, rows: list, dense: bool = False, highlight=None) -> str:
    """columns: (key, label, css class); rows: dicts of already formatted HTML."""
    head = "".join(f'<th class="{c[2] if len(c) > 2 else ""}">{c[1]}</th>' for c in columns)
    body = ""
    for r in rows:
        hl = ' class="hl"' if highlight and highlight(r) else ""
        body += f"<tr{hl}>" + "".join(f'<td class="{c[2] if len(c) > 2 else ""}">{r.get(c[0], "—")}</td>' for c in columns) + "</tr>"
    return f'<div class="table-wrap"><table class="data {"dense" if dense else ""}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


@app.function
def legend(items: list) -> str:
    sw = {
        "dot": lambda c: f'<span class="sw-dot" style="background:{c}"></span>',
        "line": lambda c: f'<span class="sw-line" style="border-color:{c}"></span>',
        "dash": lambda c: f'<span class="sw-dash" style="border-color:{c}"></span>',
        "band": lambda c: f'<span class="sw-band" style="background:{c};opacity:.45"></span>',
        "band-light": lambda c: f'<span class="sw-band" style="background:{c};opacity:.2"></span>',
        "window": lambda c: f'<span class="sw-band" style="background:{c};opacity:.2"></span>',
        "rule": lambda c: f'<span class="sw-rule" style="border-color:{c}"></span>',
    }
    return '<div class="legend">' + "".join(f'<span class="it">{sw[k](c)}{label}</span>' for k, c, label in items) + "</div>"


@app.function
def empty_state(ic: str, title: str, text: str) -> str:
    return f'<div class="empty"><div class="ic">{icon(ic, 24)}</div><h3>{title}</h3><div class="t">{text}</div></div>'


@app.function
def callout(ic: str, html: str) -> str:
    return f'<div class="callout"><span class="ic">{icon(ic)}</span><div>{html}</div></div>'


@app.function
def chart_card(chart_el, color: str | None = None) -> str:
    return f'<div class="chart-card"><div class="top" style="background:{color or "var(--eu-primary)"}"></div>{chart_el}</div>'


@app.function
def panel_grid(cards: list, cols: int = 2) -> str:
    return (f'<div class="stack" style="--g:0"><div class="{"grid4" if cols == 4 else "grid2"}">{"".join(cards)}</div>'
            f'<p class="small" style="margin-top:8px">{ZOOM_HINT}</p></div>')


@app.function
def metric(label: str, value: str, color: str = "var(--eu-primary)", ic: str | None = None, sub: str = "") -> str:
    badge = (f'<span class="ic" style="background:color-mix(in oklab, {color} 18%, transparent);color:{color}">{icon(ic, 14)}</span>'
             if ic else "")
    s = f'<div class="sub">{sub}</div>' if sub else ""
    return (f'<div class="metric" style="background-image:linear-gradient(135deg, color-mix(in oklab, {color} 12%, transparent), transparent 60%)">'
            f'<div class="side" style="background:{color}"></div><div class="lab">{badge}{label}</div>'
            f'<div class="val">{value}</div>{s}</div>')


@app.function
def page(mode: str, html: str, place: str = "main") -> mo.Html:
    """Wrap a cell's output: `place` puts it in the left column ("side"), the
    right column ("main") or across the page ("wide"); `mode` sets the accent."""
    return mo.Html(f'<div class="{place}-anchor"></div><div data-mode="{mode}">{html}</div>')


# =========================================================================
# Epidemic metrics and the overlay picker, shared by the fit and scenario modes
# =========================================================================
@app.function
def compute_metrics(times: list, values: dict, rt_times: list, rt: list, start: int, end: int) -> dict:
    idx = [i for i, t in enumerate(times) if start <= t <= end]
    peaks = {}
    for s in SERIES:
        best = max(idx, key=lambda i: values[s][i])
        peaks[s] = (values[s][best], times[best])
    rt_idx = [i for i, t in enumerate(rt_times) if start <= t <= end]
    k = max(rt_idx, key=lambda i: rt[i])
    return dict(days=len(idx), cases=sum(values["cases"][i] for i in idx),
                deaths=sum(values["deaths"][i] for i in idx), rt_max=rt[k], rt_day=rt_times[k], peaks=peaks)


@app.function
def metrics_csv_rows(m: dict) -> list:
    return [["Days simulated", m["days"]], ["Total confirmed cases", round(m["cases"])],
            ["Total deaths", round(m["deaths"])], [f"Highest Rt ({fmt_date(m['rt_day'])})", round(m["rt_max"], 3)],
            *[[f"Peak {SERIES_LABELS[s]} ({fmt_date(m['peaks'][s][1])})", round(m["peaks"][s][0])] for s in SERIES]]


@app.function
def metrics_view(m: dict, intro: str = "") -> str:
    cards = "".join([
        metric("Days simulated", str(m["days"]), ic="calendar-days"),
        metric("Total confirmed cases", fmt_int(m["cases"]), COLORS["cases"], "users"),
        metric("Total deaths", fmt_int(m["deaths"]), COLORS["deaths"], "heart-pulse"),
        metric("Highest Rₜ", fmt_num(m["rt_max"], 2), COLORS["Rt"], "trending-up", f"on {fmt_date(m['rt_day'])}"),
    ])
    rows = [dict(series=f'<span style="display:inline-flex;align-items:center;gap:8px;font-weight:500">'
                        f'<span class="sw-dot" style="background:{COLORS[s]}"></span>{SERIES_LABELS[s]}</span>',
                 day=fmt_date(m["peaks"][s][1]), value=fmt_int(m["peaks"][s][0])) for s in SERIES]
    intro_html = f'<p class="lede" style="font-size:14px">{intro}</p>' if intro else ""
    return (f'<div class="stack">{intro_html}<div class="grid-metrics">{cards}</div>'
            f'<div><h4 class="sec">Peak of each series</h4>'
            f'{table([("series", "Series"), ("day", "Peak day", "r"), ("value", "Peak value", "r")], rows)}</div></div>')



# =========================================================================
# Overlay picker and downloads, shared by the fit and scenario modes
# =========================================================================
@app.function
def overlay_widgets():
    """The overlay picker: a preset, or any two series ("Custom")."""
    presets = ["Rₜ vs Daily cases", "Daily cases vs General ward", "Daily cases vs Daily deaths", "Custom"]
    names = ["Rₜ", "Daily cases", "General ward", "ICU", "Daily deaths"]
    preset = mo.ui.radio(presets, value=presets[0], inline=True)
    left = mo.ui.dropdown(names, value="Daily cases", label="Left y-axis")
    right = mo.ui.dropdown(names, value="Daily deaths", label="Right y-axis")
    return preset, left, right


@app.function
def overlay_pair(preset, left, right) -> tuple:
    if preset.value == "Custom":
        return left.value, right.value
    a, b = preset.value.split(" vs ")
    return a, b


@app.function
def overlay_picker_html(preset, left, right) -> str:
    custom = ""
    if preset.value == "Custom":
        custom = f'<div class="grid2" style="max-width:36rem;margin-top:12px"><div>{left}</div><div>{right}</div></div>'
    return f"<div>{preset}{custom}</div>"


@app.function
def figures_html(title: str, figures: list) -> str:
    """A stand-alone HTML page with interactive charts, for the downloads."""
    parts = [go.Figure(f).update_layout(height=360).to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
             for i, f in enumerate(figures)]
    return (f'<!doctype html><html><head><meta charset="utf-8"><title>{title}</title></head>'
            f'<body style="font-family:system-ui,sans-serif;max-width:1100px;margin:24px auto;background:#0c1118;color:#e6eaf0"><h2>{title}</h2>'
            + "".join(parts) + "</body></html>")


@app.function
def zip_bytes(files: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


# =========================================================================
# Page: top bar, hero, mode selector
# =========================================================================
@app.cell(hide_code=True)
def _():
    # Top bar. "About" and "Model scheme" are <details> elements: a click
    # opens the dialog, a click outside it closes it (HTML and CSS only).
    _about = (
        "<p>We provide a tool in which it is possible to explore how COVID-19 spreads in a particular setting, and how "
        "different factors influence the course of an outbreak, through our interactive online simulator. We have "
        "adjusted the model to epidemiological data from Portugal (<a href='https://github.com/dssg-pt/covid19pt-data'>DSSG Portugal</a>; "
        "<a href='https://github.com/owid/covid-19-data'>Our World in Data</a>), especially the early phase of the "
        "SARS-CoV-2 pandemic. We allow several model versions, based on "
        "<a href='https://doi.org/10.3390/v14102114'>Dings et al. (2022)</a>, of increasing complexity to be employed, "
        "where several parameters such as transmission rates, hospitalisation probabilities and others are estimated "
        "to adjust model predictions to the observed time series.</p>"
        "<p>In addition to model calibration based on early dynamics, it is possible to investigate hypothetical "
        "counterfactual scenarios and observe the impact of different parameters on infection patterns over time. "
        "We also implement models with vaccination for later stages of the pandemic. Although we only model "
        "aggregated nation-level data for Portugal, the platform can be flexibly extended to model specific regional "
        "data of the same type and resolution.</p>"
    )
    _pdf = public_url("data/model_reference.pdf")
    _scheme = "".join(
        f'<img src="{public_url(f"data/model_reference-{i}.png")}" alt="Model reference, page {i}" loading="lazy">'
        for i in (1, 2, 3)
    ) + (f'<a href="{_pdf}" download="model_reference.pdf" style="display:inline-flex;align-items:center;gap:8px;'
         f'font-size:13.5px;font-weight:500">{icon("file-down")}Download the equations (PDF)</a>')

    def _dialog(button, title, body, wide=False):
        return (f'<details class="dlg"><summary class="top-btn">{button}</summary>'
                f'<div class="modal-back"><div class="modal {"wide" if wide else ""}" role="dialog" aria-label="{title}">'
                f'<div class="modal-head"><h2>{title}</h2><span class="close-hint">Click outside to close</span></div>'
                f'<div class="modal-body">{body}</div></div></div></details>')

    mo.Html(f"""<div class="topbar-anchor"></div>
    <header class="topbar"><div class="hero-line"></div><div class="topbar-in">
      <img src="{public_url('favicon.svg')}" alt="" class="logo">
      <div class="brand"><div class="name">COVID-19 Model Simulator</div><div class="sub">EUVABECO · CEMAT · Portugal 2020</div></div>
      <nav>
        {_dialog(f'{icon("info")}<span>About</span>', "Welcome to the Online COVID-19 Simulator", _about)}
        {_dialog(f'{icon("sigma")}<span>Model scheme</span>', "Model scheme and equations", _scheme, wide=True)}
        <a class="top-btn pdf" href="{_pdf}" download="model_reference.pdf">{icon("file-down")}<span>Equations (PDF)</span></a>
      </nav></div></header>""")
    return


@app.cell(hide_code=True)
def _():
    # Hero, with decorative epidemic curves in the series colours.
    _curves = """
    <svg class="curves" aria-hidden="true" viewBox="0 0 800 260" preserveAspectRatio="none">
      <path d="M0 230 C 120 230 150 150 200 150 S 260 225 330 225 S 470 225 540 160 S 640 40 690 60 S 760 140 800 150" fill="none" stroke="#56B4E9" stroke-width="3" stroke-linecap="round" opacity=".9"/>
      <path d="M0 240 C 140 240 170 185 220 185 S 290 235 360 235 S 500 232 570 190 S 660 95 710 100 S 770 160 800 165" fill="none" stroke="#F0B23A" stroke-width="2.5" stroke-linecap="round" opacity=".8"/>
      <path d="M0 248 C 150 248 185 205 235 205 S 300 244 380 244 S 520 240 590 215 S 680 140 730 140 S 780 185 800 190" fill="none" stroke="#D98FBA" stroke-width="2.2" stroke-linecap="round" opacity=".75"/>
      <path d="M0 254 C 160 254 200 228 250 228 S 320 252 400 252 S 540 250 610 236 S 700 190 745 186 S 785 210 800 214" fill="none" stroke="#5be3c4" stroke-width="2" stroke-linecap="round" opacity=".7"/>
      """ + "".join(f'<line x1="{x}" x2="{x}" y1="20" y2="260" stroke="white" stroke-opacity=".18" stroke-dasharray="5 6"/>'
                    for x in (200, 330, 540, 690)) + "</svg>"
    mo.Html(f"""
    <section class="hero">{_curves}
      <div class="in">
        <div class="pill"><i></i>Online COVID-19 simulator</div>
        <h1>COVID-19 Model Simulator — Portugal</h1>
        <p class="lead">Explore how a compartmental model fitted to Portugal's 2020 epidemic reproduces confirmed cases,
        ward and ICU occupancy and deaths, compare model versions of increasing complexity, test
        counterfactual extra lockdowns and later school reopenings, and follow the age-stratified models with
        vaccination through 2021.</p>
        <p class="by"><b>Henrique Pacheco</b>, CEMAT · <b>Erida Gjini</b>, CEMAT</p>
      </div>
    </section>""")
    return


@app.cell(hide_code=True)
def _():
    # Mode selector, overlapping the bottom of the hero.
    # Each tab label is a small card: the mode's icon on its own colour.
    # (Inline styles: the tab bar is drawn by marimo, out of reach of custom.css.)
    def _mode_label(m):
        color = MODE_COLORS[m["value"]]
        soon = " · soon" if m.get("soon") else ""
        return (f'<div title="{m["caption"]}" style="display:flex;align-items:center;gap:10px;text-align:left;padding:2px 6px;'
                f'width:calc((min(100vw, 1440px) - 150px) / 4 / 1.15)">'
                f'<span style="display:grid;place-items:center;width:30px;height:30px;flex-shrink:0;border-radius:8px;'
                f'background:{color};color:#06121d">{icon(ICON_OF_MODE[m["value"]], 17)}</span>'
                f'<span style="line-height:1.15"><span style="display:block;font-size:11px;font-weight:600;color:{color}">'
                f'Mode {m["n"]}{soon}</span><span style="display:block;font-size:13.5px;font-weight:600">{m["title"]}</span></span></div>')

    MODE_TABS = {_mode_label(m): m["value"] for m in MODES}
    mode_picker = mo.ui.tabs({k: "" for k in MODE_TABS})
    return MODE_TABS, mode_picker


@app.cell(hide_code=True)
def _(mode_picker):
    mo.Html(f'<div class="modes-wrap">{mode_picker}</div>')
    return


@app.cell(hide_code=True)
def _(MODE_TABS, mode_picker):
    mode = MODE_TABS.get(mode_picker.value, "early")
    return (mode,)


# =========================================================================
# Modes 1 and 2: fitted models
# =========================================================================
@app.cell(hide_code=True)
def _(mode):
    # Controls of the fit modes. They are made again when the mode changes,
    # so switching between mode 1 and mode 2 starts from a clean state.
    _ = mode
    observed = load("observed")
    obs_times = [day_to_time(iso_to_day(observed["start"]) + i) for i in range(observed["n"])]
    get_fit_ran, set_fit_ran = mo.state(None)                       # (model, method) of the last run
    get_fit_tab, set_fit_tab = mo.state("Data and fixed dates")     # open tab
    get_fit_bands, set_fit_bands = mo.state((True, True))           # Bayesian: (credible band shown, predictive band shown)

    fit_model = mo.ui.tabs({k: "" for k in MODEL_BY_LABEL}, orientation="vertical")
    fit_method = mo.ui.dropdown(list(METHOD_BY_LABEL), value="Nonlinear least squares", full_width=True)
    _first, _last = (datetime.fromtimestamp(t / 1000, tz=timezone.utc).date() for t in (obs_times[0], obs_times[-1]))
    fit_period = mo.ui.date_range(start=_first, stop=_last, value=(_first, _last), full_width=True)

    def _run(clicks):
        # Show the chosen model fitted with the chosen method, both bands on.
        if fit_model.value and fit_method.value:
            set_fit_ran((MODEL_BY_LABEL[fit_model.value], METHOD_BY_LABEL[fit_method.value]))
            set_fit_bands((True, True))
            set_fit_tab("Fitted model")
        return clicks + 1

    fit_run = mo.ui.button(label="▶  Run model fitting", value=0, on_click=_run, kind="success", full_width=True)
    fit_ov_preset, fit_ov_left, fit_ov_right = overlay_widgets()
    return (fit_method, fit_model, fit_ov_left, fit_ov_preset, fit_ov_right, fit_period, fit_run, get_fit_bands,
            get_fit_ran, get_fit_tab, obs_times, observed, set_fit_bands, set_fit_tab)


@app.cell(hide_code=True)
def _(get_fit_bands, get_fit_tab, set_fit_bands, set_fit_tab):
    # Tab bar and band switches follow the state, so a run can reset them.
    fit_tabs = mo.ui.tabs({"Data and fixed dates": "", "Parameters": "", "Fitted model": ""},
                          value=get_fit_tab(), on_change=set_fit_tab)
    # Bayesian results: one switch per band, to show or hide it. (Each switch
    # needs a name of its own: marimo only reacts to widgets kept in global
    # variables.)
    _cred, _pred = get_fit_bands()
    fit_cred_switch = mo.ui.switch(value=_cred, label="**95% credible interval**",
                                   on_change=lambda v: set_fit_bands((v, get_fit_bands()[1])))
    fit_pred_switch = mo.ui.switch(value=_pred, label="**95% posterior predictive**",
                                   on_change=lambda v: set_fit_bands((get_fit_bands()[0], v)))
    fit_bands = mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:8px 32px">{fit_cred_switch}{fit_pred_switch}</div>')
    return fit_bands, fit_cred_switch, fit_pred_switch, fit_tabs


@app.cell(hide_code=True)
def _(get_fit_ran):
    # Views of a result; a Bayesian run adds the posterior distributions.
    _views = ["Fit", "Fit quality", "Parameters", "Rₜ", "Epidemic metrics", "Overlay"]
    if get_fit_ran() and get_fit_ran()[1] == "bayes":
        _views.insert(3, "Posterior distributions")
    fit_view = mo.ui.radio(_views, value="Fit", inline=True)
    return (fit_view,)


@app.cell(hide_code=True)
def _(fit_method, fit_model, fit_period, fit_run, mode):
    # Left column of the fit modes
    _out = None
    if mode in ("early", "partial"):
        _period = ""
        if mode == "partial":
            _period = field(f"{fit_period}", "Period to display",
                            "All models were fitted on 1 March – 31 December 2020. This selects the window shown in every plot.")
        _hint = "The models differ in how the hospitalisation probability ψ is constructed."
        _body = (f'<div class="stack">{_period}{field(f"{fit_model}", "Model", _hint)}'
                 f'{field(f"{fit_method}", "Fitting method")}<div class="run-wrap">{fit_run}</div></div>')
        _sub = ("Choose the period, a model and a fitting method." if mode == "partial"
                else "1 March – 31 December 2020. Choose a model and a fitting method.")
        _out = page(mode, card(_body, "Set up the fit", _sub, "sliders-horizontal", accent=True), "side")
    _out
    return


@app.cell(hide_code=True)
def _(fit_tabs, mode):
    page(mode, f"{fit_tabs}") if mode in ("early", "partial") else None
    return


@app.cell(hide_code=True)
def _(
    fit_bands,
    fit_method,
    fit_model,
    fit_ov_left,
    fit_ov_preset,
    fit_ov_right,
    fit_period,
    fit_view,
    get_fit_bands,
    get_fit_ran,
    get_fit_tab,
    mode,
    obs_times,
    observed,
):
    # Right column of the fit modes: the open tab
    def data_tab(start, end):
        panels = []
        for s in SERIES:
            fig = time_panel(obs_times, [("dots", "Observed", observed[s], COLORS[s])], start, end, SERIES_LABELS[s])
            panels.append(chart_card(chart(fig, 250), COLORS[s]))
        npi_rows = [dict(event=e[0], policy=fmt_date(day_to_time(iso_to_day(e[1]))),
                         cp=fmt_date(day_to_time(iso_to_day(e[2]))), days=str(e[3])) for e in NPI_EVENTS]
        return f"""<div class="stack">
          <p class="lede">Four observed daily series for Portugal in 2020. The dashed vertical lines are the <strong>fixed
          NPI dates</strong> (non-pharmaceutical interventions): the transmission rate β is constant between them, and can
          change at each one. For the age-stratified model and the testing-volume coupling, new data is introduced: the
          daily age composition of confirmed cases, and the daily testing volume.</p>
          {legend([*[("dot", COLORS[s], SERIES_LABELS[s].replace("Daily confirmed cases", "Cases")) for s in SERIES],
                   ("rule", CT["rule"], "Fixed NPI date")])}
          {panel_grid(panels)}
          {card(table([("event", "NPI event"), ("policy", "Policy date", "r"), ("cp", "Changepoint used", "r"),
                       ("days", "Days after policy", "r")], npi_rows),
                "Interventions and the changepoints used",
                "Each changepoint was estimated from the case data inside the 21 days that follow its policy date, "
                "giving 5 periods with their own β.")}
          <p class="small" style="font-size:13px"><strong>Data sources:</strong> daily confirmed cases, deaths, ward/ICU
          occupancy and the age breakdown of confirmed cases come from DSSG Portugal's
          <a href="https://github.com/dssg-pt/covid19pt-data">covid19pt-data</a> project. Daily testing volume comes from
          <a href="https://github.com/owid/covid-19-data">Our World in Data</a>'s testing dataset.</p></div>"""

    def params_tab(model):
        cols = [("p", "Parameter", "nw b"), ("m", "Meaning")]
        fixed = table(cols, [dict(p=p, m=m + "".join(f"<sup>{r}</sup>" for r in refs)) for p, m, refs in FIXED_PARAMS],
                      dense=True)
        fixed += ('<ol class="refs">' + "".join(f'<li>{text} <a href="{url}" target="_blank" rel="noreferrer">{url[16:]}</a></li>'
                                                for text, url in FIXED_REFS) + "</ol>"
                  '<p class="small" style="margin-top:10px">To try other values for these parameters, use '
                  '<strong>Transmission scenarios → Fixed parameters</strong>.</p>')
        est = table(cols, [dict(p=p, m=m) for p, m in ESTIMATED_PARAMS], dense=True)
        note = callout("info", AGE_PARAM_NOTES[model]) if model in AGE_PARAM_NOTES else ""
        return f"""<div class="stack">
          <p class="lede">The model has fixed parameters taken from the literature, and parameters estimated from the data.
          Each model variant estimates a different set; the exact list for the model you run is in its
          <strong>Parameters</strong> view.</p>
          <div class="cols2">{card(fixed, f'{icon("lock")}Fixed')}{card(est, f'{icon("search-check")}Estimated from the data')}</div>
          {note}</div>"""

    def age_note(model, is_open):
        tb = ("<li><strong>Model 3b only:</strong> it also uses the daily testing volume (Our World in Data), whose 7-day "
              "rolling sum drives the coupling Ch(t) that scales ψ(t) down as testing grows.</li>") if model == "age_3b" else ""
        return f"""<details class="exp" {"open" if is_open else ""}>
          <summary><span class="ic">{icon("users")}</span>Age structure: new data and model structure<span class="chev">{icon("chevron-down")}</span></summary>
          <div class="in prose cols2">
            <div><h4>New data</h4><ul><li>Confirmed cases by age band and sex (DSSG Portugal), summed into four groups:
              0-49, 50-59, 60-69 and 70+.</li>{tb}</ul></div>
            <div><h4>New model structure</h4><ul>
              <li>Each age group has its own hospitalisation probability, doubling from one group to the next (ψ_base,
              2ψ_base, 4ψ_base, 8ψ_base), roughly matching the age-specific hospitalisation ratios in Caetano et al.</li>
              <li>Each day, ψ(t) is the average of the four group values weighted by that day's age composition, so ψ rises
              when older people make up more of the cases.</li></ul></div>
            <p style="grid-column:1/-1">{AGE_PARAM_NOTES[model]}</p></div></details>"""

    def models_at_a_glance():
        comp = load("comparison")["models"]
        max_j = max(m["J"]["total"] for m in comp.values())
        rows = []
        for name, m in comp.items():
            bar = (f'<div class="jbar"><div class="tr"><i style="width:{100 * m["J"]["total"] / max_j:.1f}%"></i></div>'
                   f'<b>{fmt_num(m["J"]["total"])}</b></div>')
            rows.append(dict(name=name, n=str(m["nEst"]), total=bar, **{k: fmt_num(m["J"][k]) for k in SERIES}))
        cols = [("name", "Model", "b"), ("n", "Estimated parameters", "r"),
                *[(k, f"Error J — {'ICU' if k == 'icu' else k}", "r") for k in SERIES], ("total", "Error J — total")]
        return card(table(cols, rows), "Models at a glance",
                    "Error J: sum of squared log-residuals between data and model. The Bayesian column uses the posterior-mean parameters.")

    def bands_explainer():
        return f"""<details class="exp"><summary><span class="ic">{icon("info")}</span>How the posterior was sampled and the two bands obtained<span class="chev">{icon("chevron-down")}</span></summary>
          <div class="in prose">
          <p>The likelihood treats the log-residuals of the four series, J above, as Gaussian with one noise variance σ²,
          with uniform priors on the least-squares bounds of the parameters. A pilot chain of 20 000 iterations tunes the
          DRAM sampler (mcmcstat); three chains of 100 000 iterations are then run, one started at the least-squares estimate
          and two well away from it. The first half of each chain is discarded and the rest pooled (150 000 draws).</p>
          <p>500 parameter sets were taken from the chain, spread evenly over the pooled chains, and are used to build both bands.</p>
          <div class="cols2">
            <div><h4>95% credible interval: uncertainty in the model curve</h4><ul>
              <li>Each of the 500 parameter sets is run through the ODE model, giving 500 model trajectories per series.</li>
              <li>On each day, the band goes from the 2.5% to the 97.5% quantile of those 500 values, so it holds the middle
              95% of the trajectories.</li></ul></div>
            <div><h4>95% posterior predictive interval</h4><ul>
              <li>It uses the same 500 parameter sets, taken evenly spaced from the pooled chains, as the credible interval.</li>
              <li>Every MCMC iteration saves, next to the parameter set, the noise variance σ² drawn at that same iteration;
              for parameter set <i>i</i>, its own σ<sub>i</sub>² is used.</li>
              <li>Each trajectory Y<sub>v</sub><sup>(i)</sup>(t) (series <i>v</i>, parameter set <i>i</i>) is run through the
              ODE model, as for the credible interval, and then multiplied on each day by exp(ε<sub>i</sub>(t)), with
              ε<sub>i</sub>(t) ~ N(0, σ<sub>i</sub>²) drawn independently each day: the same log-scale noise the model is fit with.</li>
              <li>On each day, the band goes from the 2.5% to the 97.5% quantile of those 500 noisy values.</li>
              <li>It is the actual posterior predictive interval: the range a new observation on that day could plausibly fall in.</li>
            </ul></div></div></div></details>"""

    def weekly_residuals(obs, sim, start, end):
        weeks, vals = [], {s: [] for s in SERIES}
        for i, t in enumerate(obs_times):
            if not start <= t <= end:
                continue
            dt = datetime.fromtimestamp(t / 1000, tz=timezone.utc)
            w = t - dt.weekday() * 86_400_000      # Monday of that week
            if not weeks or weeks[-1] != w:
                weeks.append(w)
                for s in SERIES:
                    vals[s].append(0.0)
            for s in SERIES:
                r = np.log(max(sim[s][i], 0) + 1) - np.log(obs[s][i] + 1)
                vals[s][-1] += float(r * r)
        return weeks, vals

    def result(model, key, bayes, start, end):
        fit = load(key)
        sim = fit["bands"]["point_est"] if bayes else fit["sim"]
        rt = fit["rt"]
        rt_times = [day_to_time(i) for i in range(len(rt))]
        label = MODEL_LABELS[key]
        short = MODEL_OPTIONS[model][1]

        # ---- charts
        fit_figs = []
        for s in SERIES:
            if bayes:
                b = fit["bands"]
                show_cred, show_pred = get_fit_bands()
                layers = []
                if show_pred:
                    layers.append(("band", "95% predictive", b["obs_lo"][s], b["obs_hi"][s], COLORS[s], 0.16))
                if show_cred:
                    layers.append(("band", "95% credible", b["pred_lo"][s], b["pred_hi"][s], COLORS[s], 0.38))
                layers += [("dots", "Observed", observed[s], CT["obs"]),
                          ("line", "Model (posterior mean)", sim[s], DEEP[s], 2)]
            else:
                layers = [("dots", "Observed", observed[s], CT["obs"]), ("line", "Fitted model", sim[s], COLORS[s])]
            fit_figs.append(time_panel(obs_times, layers, start, end, SERIES_LABELS[s]))
        rt_fig = time_panel(rt_times, [("line", "Rₜ", rt, COLORS["Rt"], 2.4)], start, end, rt_line=True, y_digits=1, y_title="Rₜ")
        weeks, wvals = weekly_residuals(observed, sim, start, end)
        resid_fig = residual_chart(weeks, [dict(name=SERIES_LABELS[s], color=COLORS[s], values=wvals[s]) for s in SERIES], start, end)
        pair = overlay_pair(fit_ov_preset, fit_ov_left, fit_ov_right)
        names = {"Rₜ": "Rt", "Daily cases": "cases", "General ward": "ward", "ICU": "icu", "Daily deaths": "deaths"}

        def side(n):
            k = names[n]
            if k == "Rt":
                return dict(name=n, times=rt_times, values=rt, color=COLORS["Rt"], is_rt=True)
            return dict(name=n, times=obs_times, values=sim[k], color=COLORS[k], is_rt=False)

        ov_fig = overlay_chart(start, end, side(pair[0]), side(pair[1]))
        hist_figs = []
        if bayes:
            for bp in fit["params"]:
                hst = fit["hist"].get(bp["name"])
                if hst:
                    hist_figs.append(histogram_chart(param_symbol(bp["name"]), hst["edges"], hst["counts"],
                                                     bp["post_mean"], bp["point_est"], bp["ci_low"], bp["ci_high"]))
        m = compute_metrics(obs_times, sim, rt_times, rt, start, end)

        # ---- tables
        lbl = {"cases": "Cases", "ward": "Ward", "icu": "ICU", "deaths": "Deaths", "total": "Total"}
        if bayes:
            f = fit["fit"]
            j_rows = [dict(Series=lbl[k], a=f["J_post_mean_params"][k], b=f["J_draws_mean"][k],
                           lo=f["J_draws_lo"][k], hi=f["J_draws_hi"][k]) for k in lbl]
            comp = load("comparison")["models"]
            others = [("Model 1 — constant", "Model 1"), ("Model 2 — piecewise ψ", "Model 2"),
                      ("Model 3a — age-stratified, without coupling", "Model 3a"),
                      ("Model 3b — age-stratified, with coupling (least squares)", "Model 3b (least squares)")]
            comp_rows = [dict(Model=a, J=comp[b]["J"]["total"], own=False) for a, b in others] + [
                dict(Model=f"{short} — Bayesian, at posterior-mean parameters", J=f["J_post_mean_params"]["total"], own=True),
                dict(Model=f"{short} — Bayesian, posterior mean of Error J", J=f["J_draws_mean"]["total"], own=True)]
            param_rows = [dict(name=param_symbol(p["name"]), ls=fmt_sig(p["point_est"]), mean=fmt_sig(p["post_mean"]),
                               ci=f"[{fmt_sig(p['ci_low'])}, {fmt_sig(p['ci_high'])}]", meaning=param_meaning(p["name"]))
                          for p in fit["params"]]
        else:
            j_rows = [dict(Series=lbl[k], a=fit["J"][k]) for k in lbl]
            comp_rows = []
            param_rows = [dict(name=param_symbol(p["name"]), value=fmt_sig(p["value"]), meaning=param_meaning(p["name"]))
                          for p in fit["params"]]

        # ---- ZIP download: tables as CSV, charts as interactive HTML pages
        def build_zip():
            comparison = load("comparison")
            models = list(comparison["models"])
            comp_csv = [[param_symbol(p), *[comparison["models"][mm]["params"][p] for mm in models]] for p in comparison["order"]]
            comp_csv.append(["Number of estimated parameters", *[comparison["models"][mm]["nEst"] for mm in models]])
            for k, l in [("cases", "J — cases"), ("ward", "J — ward"), ("icu", "J — ICU"), ("deaths", "J — deaths"), ("total", "Error J — total")]:
                comp_csv.append([l, *[comparison["models"][mm]["J"][k] for mm in models]])
            files = {
                "all_models_comparison.csv": to_csv(["Parameter / error", *models], comp_csv),
                "metrics.csv": to_csv(["Metric", "Simulated"], metrics_csv_rows(m)),
                "objective_function_J.csv": (
                    to_csv(["Series", "Error J at posterior-mean parameters", "Posterior mean of Error J", "95% interval of Error J"],
                           [[r["Series"], round(r["a"], 1), round(r["b"], 1), f"[{fmt_num(r['lo'])}, {fmt_num(r['hi'])}]"] for r in j_rows])
                    if bayes else to_csv(["Series", "Error J"], [[r["Series"], round(r["a"], 1)] for r in j_rows])),
                "weekly_residual_breakdown.csv": to_csv(["week", *SERIES], [[fmt_date(w), *[round(wvals[s][i], 4) for s in SERIES]]
                                                                           for i, w in enumerate(weeks)]),
                "estimated_parameters.csv": (
                    to_csv(["Parameter", "Least-squares estimate (start of the centred chain)", "Posterior mean", "95% CI", "Meaning"],
                           [[r["name"], r["ls"], r["mean"], r["ci"], r["meaning"]] for r in param_rows])
                    if bayes else to_csv(["Parameter", "Estimate", "Meaning"], [[r["name"], r["value"], r["meaning"]] for r in param_rows])),
                "fitted_model.html": figures_html(label, fit_figs),
                "weekly_residual_breakdown.html": figures_html("Weekly squared log-residuals", [resid_fig]),
                "effective_reproduction_number.html": figures_html("Effective reproduction number Rₜ", [rt_fig]),
                "overlay.html": figures_html(f"{pair[0]} (left) vs {pair[1]} (right) — simulated", [ov_fig]),
            }
            if bayes:
                files["model_comparison_J.csv"] = to_csv(["Model", "Error J (total)"], [[r["Model"], round(r["J"], 1)] for r in comp_rows])
                files["posterior_histograms.html"] = figures_html("Posterior distributions of the parameters", hist_figs)
            return zip_bytes(files)

        download = mo.download(data=build_zip, filename=f"{key}_results.zip", label="Download results (ZIP)")

        # ---- the open view
        view = fit_view.value
        if view == "Fit":
            show_cred, show_pred = get_fit_bands()
            leg = (legend([("dot", CT["obs"], "Observed"), ("line", CT["muted"], "Model at posterior-mean parameters"),
                           *([("band", CT["muted"], "95% credible interval")] if show_cred else []),
                           *([("band-light", CT["muted"], "95% posterior predictive")] if show_pred else []),
                           ("rule", CT["rule"], "NPI date")]) if bayes else
                   legend([("dot", CT["obs"], "Observed"), ("line", CT["muted"], "Fitted model"), ("rule", CT["rule"], "NPI date")]))
            body = (leg + panel_grid([chart_card(chart(f, 260), COLORS[s]) for f, s in zip(fit_figs, SERIES)])
                    + '<p class="small">Hover a panel to read the values of each day.</p>'
                    + (bands_explainer() if bayes else ""))
        elif view == "Fit quality":
            intro = ("The residuals are the same log-residuals as in the other models, now taken between the data and the "
                     "<strong>solid line</strong> (the model run with the posterior mean of each parameter):" if bayes else
                     "Parameters are estimated by minimising the sum of squared log-residuals between each observed series "
                     "and its simulated counterpart, summed over the four series:")
            formula = mo.md(r"$$J = \sum_{s \,\in\, \{\text{cases, ward, ICU, deaths}\}} \sum_{t} \Big(\log(y_s(t)+1) - \log(\hat{y}_s(t)+1)\Big)^2$$")
            more = ("<p>Since every parameter set in the posterior gives its own curve, Error J is also computed for each of the 500 "
                    "parameter sets used for the bands, giving a posterior mean and a 95% interval for Error J.</p>" if bayes else "")
            if bayes:
                jt = table([("Series", "Series", "b"), ("a", "Error J at posterior-mean parameters", "r"), ("b", "Posterior mean of Error J", "r"),
                            ("ci", "95% interval of Error J", "r")],
                           [dict(Series=r["Series"], a=fmt_num(r["a"]), b=fmt_num(r["b"]), ci=f"[{fmt_num(r['lo'])}, {fmt_num(r['hi'])}]",
                                 tot=r["Series"] == "Total") for r in j_rows], dense=True, highlight=lambda r: r["tot"])
                ct_ = table([("Model", "Model"), ("J", "Error J (total)", "r")],
                            [dict(Model=r["Model"], J=fmt_num(r["J"]), own=r["own"]) for r in comp_rows],
                            dense=True, highlight=lambda r: r["own"])
                tables = (f'<div class="stack" style="margin-top:16px"><div><h4 class="sec">Error J per series</h4>{jt}</div>'
                          f'<div><h4 class="sec">Comparison with the other models <span class="muted" style="font-weight:400">'
                          f'(simultaneous fitting)</span></h4>{ct_}</div></div>'
                          '<p class="small" style="margin-top:16px">The least-squares fit is, by construction, the parameter set '
                          'with the lowest Error J, so the posterior-mean curve has a slightly higher Error J, and the posterior mean of Error J, '
                          'which averages over all plausible parameter sets, is higher still.</p>')
            else:
                tables = ('<div style="margin-top:16px;max-width:28rem">' + table(
                    [("Series", "Series", "b"), ("a", "Error J", "r")],
                    [dict(Series=r["Series"], a=fmt_num(r["a"]), tot=r["Series"] == "Total") for r in j_rows],
                    dense=True, highlight=lambda r: r["tot"]) + "</div>")
            body = (card(f'<div class="lede" style="font-size:14px"><p style="margin:0 0 12px">{intro}</p>'
                         f'<div class="formula">{formula.text}</div>{more}</div>{tables}',
                         "Fit quality of the posterior" if bayes else "Objective function")
                    + card(chart(resid_fig, 320), "Weekly residual breakdown",
                           "Weekly sum of squared log-residuals, stacked by series"
                           + (", between the data and the solid line (model at the posterior-mean parameters)." if bayes else ".")))
        elif view == "Parameters":
            if bayes:
                pt = table([("name", "Parameter", "b nw"), ("ls", "Least-squares estimate (start of the centred chain)", "r"),
                            ("mean", "Posterior mean", "r"), ("ci", "95% CI", "r nw"), ("meaning", "Meaning", "soft")], param_rows)
                hists = panel_grid([chart_card(chart(f, 170)) for f in hist_figs], cols=4)
                body = (pt + f'<p class="small">Least-squares estimate: the {short} least-squares fit, used as the starting point '
                        'of the centred chain (not estimated by the MCMC). Posterior mean and 95% CI: from the pooled MCMC draws.</p>'
                        '<h3 class="sec">Posterior distributions of the parameters</h3>'
                        + legend([("band-light", CT["obs"], f"Histogram of {fit['nDraws']} posterior draws, evenly spaced over the pooled chains"),
                                  ("line", CT["window"], "Posterior mean"), ("dash", CT["text"], "Least-squares estimate"),
                                  ("window", CT["window"], "95% CI")]) + hists)
            else:
                body = table([("name", "Parameter", "b nw"), ("value", "Estimate", "r"), ("meaning", "Meaning", "soft")], param_rows)
        elif view == "Posterior distributions":
            body = (legend([("band-light", CT["obs"], f"Histogram of {fit['nDraws']} posterior draws, evenly spaced over the pooled chains"),
                            ("line", CT["window"], "Posterior mean"), ("dash", CT["text"], "Least-squares estimate"),
                            ("window", CT["window"], "95% CI")])
                    + panel_grid([chart_card(chart(f, 200)) for f in hist_figs], cols=4))
        elif view == "Rₜ":
            body = card(chart(rt_fig, 300), "Effective reproduction number",
                        "Rₜ = β(t)(1/γ_C + 1/γ_I) · S(t)/N.  Rₜ > 1: the epidemic grows. Rₜ < 1: the epidemic shrinks.")
        elif view == "Epidemic metrics":
            body = metrics_view(m, f"Summary of the simulated trajectories over the period shown "
                                   f"(<strong>{fmt_date(start)} – {fmt_date(end)}</strong>)"
                                + (", using the model at the posterior-mean parameters (solid line)." if bayes else "."))
        else:
            note = ('<p class="small">Simulated series: the model at the posterior-mean parameters (solid line in the Fit view).</p>'
                    if bayes else "")
            body = card(f'<div class="stack-sm">{overlay_picker_html(fit_ov_preset, fit_ov_left, fit_ov_right)}'
                        f"{chart(ov_fig, 360)}{note}</div>", "Overlay",
                        "Compare two simulated series on the same time axis, each with its own y-axis, so that their different "
                        "scales do not matter.")
        bands_panel = (f'<div class="soft-panel">{fit_bands}<span class="hint-under">Show or hide each 95% band in the '
                       'plots.</span></div>' if bayes else "")
        return f"""<div class="stack">
          <div class="result-head"><div><h2>{label}</h2><p>{fmt_date(start)} – {fmt_date(end)}</p></div><div class="dl-wrap">{download}</div></div>
          {bands_panel}
          <div>{fit_view}</div>
          <div class="stack">{body}</div></div>"""

    def fitted_tab(model, method, ran, start, end):
        out = age_note(model, ran != (model, method)) if model in ("age_nocorr", "age_3b") else ""
        if model is None:
            out += empty_state("arrow-left", "Pick a model",
                               "Choose one of the four models, then press <strong>Run model fitting</strong>. The table below "
                               "compares the Error J of every model.") + models_at_a_glance()
        elif ran != (model, method):
            out += empty_state("play", "Ready to run", "Press <strong>Run model fitting</strong> to see the fitted result. "
                               "The table below compares the Error J of every model.") + models_at_a_glance()
        else:
            bayes = method == "bayes"
            out += result(model, BAYES_KEY[model] if bayes else POINT_KEY[model], bayes, start, end)
        return f'<div class="stack">{out}</div>'

    _out = None
    if mode in ("early", "partial"):
        _ = fit_bands
        if mode == "partial":
            _a, _b = fit_period.value
            _start = day_to_time((_a - DAY0.date()).days)
            _end = day_to_time((_b - DAY0.date()).days)
        else:
            _start, _end = obs_times[0], obs_times[-1]
        _tab = get_fit_tab()
        if _tab == "Data and fixed dates":
            _html = data_tab(_start, _end)
        elif _tab == "Parameters":
            _html = params_tab(MODEL_BY_LABEL.get(fit_model.value))
        else:
            _html = fitted_tab(MODEL_BY_LABEL.get(fit_model.value), METHOD_BY_LABEL.get(fit_method.value),
                               get_fit_ran(), _start, _end)
        _out = page(mode, f'<div style="margin-top:20px">{_html}</div>')
    _out
    return


# =========================================================================
# Mode 3: transmission scenarios
# =========================================================================
@app.function
def scenario_title(model: str, scn: tuple | None, fixed: tuple = ()) -> str:
    short = {"sim_m1": "Model 1", "sim_m2": "Model 2", "age_nocorr": "Model 3a", "age_point": "Model 3b",
             "age_nocorr_vac": "Model 4a", "age_point_vac": "Model 4b"}[model]
    if scn is None:
        title = f"{short} · Baseline"
    elif scn[0] == "lockdown":
        title = f"{short} · Extra lockdown from {fmt_date(day_to_time(scn[1]))}, {scn[2]} days, β −{scn[3]}%"
    elif scn[0] == "prospective":
        change = "β as fitted" if scn[2] == 0 else f"β {'+' if scn[2] > 0 else '−'}{abs(scn[2])}%"
        title = f"{short} · Projection to {fmt_date(day_to_time(LAST_DAY + scn[1]))}, {change} from 01/01/2021"
    else:
        title = (f"{short} · School reopening delayed to {fmt_date(day_to_time(SCHOOL_CP + scn[1]))} "
                 f"({scn[1]} days later)")
    return title + (" · other fixed parameters" if fixed else "")


@app.function
def scenario_window(scn: tuple | None):
    """(start ms, end ms, label) of the days where the scenario differs."""
    if scn is None:
        return None
    if scn[0] == "lockdown":
        return (day_to_time(scn[1]), day_to_time(scn[1] + scn[2]), "Extra β reduction")
    if scn[0] == "prospective":
        return (day_to_time(LAST_DAY), day_to_time(LAST_DAY + scn[1]), "Projection beyond the data")
    return (day_to_time(SCHOOL_CP), day_to_time(SCHOOL_CP + scn[1]), "School reopening delayed")


@app.function
def day_date(d: int) -> date:
    return (DAY0 + timedelta(days=int(d))).date()


@app.cell(hide_code=True)
def _():
    # Controls of the scenario mode (kept when switching modes).
    get_scn_config, set_scn_config = mo.state(None)   # the last run: (model, scenario, (first day, last day))
    get_saved, set_saved = mo.state([])                # saved simulations, for Compare
    get_scn_tab, set_scn_tab = mo.state("Results")
    SCN_MODELS = {model_label(MODEL_OPTIONS[c][0], MODEL_OPTIONS[c][2]): v for v, c in
                  [("sim_m1", "sim_m1"), ("sim_m2", "sim_m2"), ("age_nocorr", "age_nocorr"), ("age_point", "age_3b")]}
    # the age-stratified models with vaccination, 1 March 2020 - 31 December 2021
    _vax_models = {model_label(VAX_MODELS[k][0], f"{VAX_MODELS[k][2]}, with vaccination"): k for k in VAX_MODELS}
    SCN_MODELS_BY_HORIZON = {"2020": dict(SCN_MODELS), "2021": _vax_models}
    SCN_MODELS.update(_vax_models)
    # first choice of the mode: scenarios for 2020, or for 2020-2021 (models with vaccination)
    scn_horizon = mo.ui.radio({"2020": "2020", "2020 – 2021": "2021"}, value="2020", inline=True)
    scn_kind = mo.ui.radio({"Retrospective": "retro", "Prospective": "pro"}, value="Retrospective", inline=True)
    scn_until = mo.ui.date(start=day_date(LAST_DAY + 1), stop=day_date(LAST_DAY + MAX_PROJECTION),
                           value=day_date(LAST_DAY + MAX_PROJECTION), full_width=True)
    scn_beta = mo.ui.slider(-90, 100, step=5, value=0, show_value=True, full_width=True)
    scn_type = mo.ui.radio({"Baseline": "baseline", "Extra lockdown": "lockdown", "Later school reopening": "school"},
                           value="Extra lockdown", inline=True)
    scn_red = mo.ui.slider(5, 90, step=5, value=40, show_value=True, full_width=True)
    scn_delay = mo.ui.slider(1, MAX_SCHOOL_DELAY, value=21, show_value=True, full_width=True)
    scn_view = mo.ui.radio(["Plots", "Epidemic metrics", "Overlay"], value="Plots", inline=True)
    scn_fixed = mo.ui.dictionary({f[0]: mo.ui.number(start=f[3], stop=f[4], step=f[5], value=f[2], label=f[1], full_width=True)
                                  for f in FIXED_FIELDS})
    scn_ov_preset, scn_ov_left, scn_ov_right = overlay_widgets()
    return (SCN_MODELS, SCN_MODELS_BY_HORIZON, scn_beta, scn_fixed, scn_horizon, scn_kind, scn_until, get_saved,
            get_scn_config, get_scn_tab, scn_delay, scn_ov_left, scn_ov_preset,
            scn_ov_right, scn_red, scn_type, scn_view, set_saved, set_scn_config,
            set_scn_tab)


@app.cell(hide_code=True)
def _(SCN_MODELS_BY_HORIZON, scn_horizon):
    # The models of the chosen period: Models 1, 2, 3a, 3b for 2020; 4a and 4b (with vaccination) for 2020-2021
    scn_model = mo.ui.tabs({k: "" for k in SCN_MODELS_BY_HORIZON[scn_horizon.value]}, orientation="vertical")
    return (scn_model,)


@app.cell(hide_code=True)
def _(SCN_MODELS, scn_model):
    # What depends on the model: the models with vaccination run to 31/12/2021, with three
    # lockdowns that happened (spring 2020, November 2020, January 2021) and four free zones.
    scn_key = SCN_MODELS.get(scn_model.value, "sim_m1")
    scn_vinfo = vax_info(scn_key) if scn_key in VAX_MODELS else None
    _zones = scn_vinfo["zones"] if scn_vinfo else FREE_ZONES
    _last = scn_vinfo["last"] if scn_vinfo else N_DAYS - 1
    scn_zone = mo.ui.radio({z[0]: z for z in _zones}, value=_zones[1][0])
    scn_period = mo.ui.date_range(start=day_date(0), stop=day_date(_last), value=(day_date(0), day_date(_last)), full_width=True)
    return scn_key, scn_period, scn_vinfo, scn_zone


@app.cell(hide_code=True)
def _(scn_zone):
    # Start date of the extra lockdown, limited to the chosen zone.
    zone = scn_zone.value
    scn_start = mo.ui.date(start=day_date(zone[1]), stop=day_date(zone[2] - 1), value=day_date(zone[1]), full_width=True)
    return scn_start, zone


@app.cell(hide_code=True)
def _(scn_start, zone):
    # The duration is capped so the window ends before the next real lockdown.
    start_day = min(max((scn_start.value - DAY0.date()).days, zone[1]), zone[2] - 1)
    max_dur = zone[2] - start_day
    scn_dur = mo.ui.slider(1, max_dur, value=min(14, max_dur), show_value=True, full_width=True) if max_dur > 1 else None
    return max_dur, scn_dur, start_day


@app.cell(hide_code=True)
def _(
    SCN_MODELS,
    scn_beta,
    scn_delay,
    scn_fixed,
    scn_kind,
    scn_until,
    scn_dur,
    scn_model,
    scn_period,
    scn_red,
    scn_type,
    scn_vinfo,
    set_scn_config,
    set_scn_tab,
    start_day,
):
    # "Run scenario simulation": freeze the current set-up as the run to show.
    def _run(clicks):
        kind = scn_type.value
        if scn_kind.value == "pro" and scn_vinfo is None:   # no projection for the models with vaccination
            days = (scn_until.value - day_date(LAST_DAY)).days
            scn = ("prospective", days, scn_beta.value)
        elif kind == "baseline":
            scn = None
        elif kind == "lockdown":
            scn = ("lockdown", start_day, scn_dur.value if scn_dur is not None else 1, scn_red.value)
        else:
            scn = ("school", scn_delay.value)
        a, b = scn_period.value
        if scn and scn[0] == "prospective":
            a, b = day_date(PROJECTION_PLOT_START), scn_until.value
        fixed = tuple(sorted((k, float(v)) for k, v in scn_fixed.value.items()
                             if v is not None and float(v) != FIXED_DEFAULTS[k]))
        set_scn_config((SCN_MODELS[scn_model.value], scn, ((a - DAY0.date()).days, (b - DAY0.date()).days), fixed))
        set_scn_tab("Results")
        return clicks + 1

    scn_run = mo.ui.button(label="▶  Run scenario simulation", value=0, on_click=_run, kind="success", full_width=True)
    return (scn_run,)


@app.cell(hide_code=True)
def _(
    max_dur,
    mode,
    scn_beta,
    scn_delay,
    scn_dur,
    scn_fixed,
    scn_horizon,
    scn_kind,
    scn_until,
    scn_model,
    scn_period,
    scn_red,
    scn_run,
    scn_start,
    scn_type,
    scn_vinfo,
    scn_zone,
    start_day,
    zone,
):
    # Left column of the scenario mode
    _out = None
    if mode == "scenarios":
        _type = scn_type.value
        _vi = scn_vinfo
        _last = _vi["last"] if _vi else N_DAYS - 1
        _next = _vi["next"] if _vi else NEXT_CP
        if _type == "lockdown":
            _dur = scn_dur.value if scn_dur is not None else 1
            _dur_field = (field(f"{scn_dur}", "Duration of the β reduction (days)",
                                "Capped so the window ends before the next real lockdown. Afterwards β is back to its fitted value.")
                          if scn_dur is not None else
                          "<p>Only 1 day of room left before the next real lockdown. Pick an earlier start date for a longer window.</p>")
            if _vi:
                (_a1, _b1), (_a2, _b2), (_a3, _b3) = _vi["lockdowns"]
                _real = (f"The three real lockdowns stay as fitted: spring 2020 (<strong>{fmt_date(day_to_time(_a1))} – "
                         f"{fmt_date(day_to_time(_b1))}</strong>), the November 2020 tightening (<strong>{fmt_date(day_to_time(_a2))} – "
                         f"{fmt_date(day_to_time(_b2))}</strong>, until the Christmas relaxation) and the January 2021 lockdown "
                         f"(<strong>{fmt_date(day_to_time(_a3))} – {fmt_date(day_to_time(_b3))}</strong>, until deconfinement).")
            else:
                _real = (f"The two real lockdowns stay as fitted: spring 2020 (<strong>{fmt_date(day_to_time(FITTED_CP[0]))} – "
                         f"{fmt_date(day_to_time(FITTED_CP[1]))}</strong>) and the Nov 2020 tightening (from "
                         f"<strong>{fmt_date(day_to_time(FITTED_CP[3]))}</strong>).")
            _extra = f"""<div class="box">
              <p>{_real} Place the extra lockdown anywhere else, for any duration.</p>
              {field(f"{scn_zone}", "When")}
              {field(f"{scn_start}", "Extra lockdown start date",
                     f"Any date between {fmt_date(day_to_time(zone[1]))} and {fmt_date(day_to_time(zone[2] - 1))}.")}
              {_dur_field}
              {field(f"{scn_red}", "β reduction (%)", "Reduction of the fitted transmission rate β, inside the window.")}
              <p class="ink">β reduced from <strong>{fmt_date(day_to_time(start_day))}</strong> to
              <strong>{fmt_date(day_to_time(min(start_day + _dur, _last)))}</strong>.</p></div>"""
        elif _type == "school":
            _extra = f"""<div class="box">
              <p>Schools actually reopened on <strong>{fmt_date(day_to_time(SCHOOL_CP))}</strong>, when β steps up from the
              lower summer level to the higher post-reopening level. Push that switch later, as long as it doesn't reach the
              next real changepoint, the Nov 2020 tightening on <strong>{fmt_date(day_to_time(_next))}</strong>.</p>
              {field(f"{scn_delay}", "Delay school reopening by (days)")}
              <p class="ink">Reopening moved from <strong>{fmt_date(day_to_time(SCHOOL_CP))}</strong> to
              <strong>{fmt_date(day_to_time(SCHOOL_CP + scn_delay.value))}</strong>.</p></div>"""
        else:
            _extra = '<p class="small">The fitted model as it is, with no counterfactual change.</p>'
        _hor = field(f"{scn_horizon}", "Scenarios for",
                     "2020: Models 1, 2, 3a and 3b, fitted to 1 March – 31 December 2020. "
                     "2020 – 2021: Models 4a and 4b (Models 3a and 3b with vaccination), fitted to 1 March 2020 – 31 December 2021.")
        _kind = _hor + field(f"{scn_kind}", "Type of scenario",
                             "Retrospective: what if 2020 had gone differently. Prospective: what comes after the data.")
        if _vi:
            _kind = _hor
        if scn_kind.value == "pro" and not _vi:
            _days = (scn_until.value - day_date(LAST_DAY)).days
            _pro = f"""<div class="box">
              <p>The model continues from its fitted state on <strong>31/12/2020</strong>. From 01/01/2021 the transmission
              rate β is the one fitted for the last period (from 06/11/2020), changed by the percentage below.</p>
              {field(f"{scn_until}", "Simulate until", "At most 3 months, up to 31/03/2021.")}
              {field(f"{scn_beta}", "Change of β from 01/01/2021 (%)", "Negative: less transmission; positive: more.")}
              <p class="ink">Projection of <strong>{_days} days</strong>, from 01/01/2021 to
              <strong>{fmt_date(day_to_time(LAST_DAY + _days))}</strong>.</p></div>"""
            _body = (f'<div class="stack">{_kind}{field(f"{scn_model}", "Model")}{_pro}'
                     f'<div class="run-wrap">{scn_run}</div></div>')
        else:
            _body = (f'<div class="stack">{_kind}{field(f"{scn_model}", "Model")}{field(f"{scn_type}", "Scenario")}{_extra}'
                     f'{field(f"{scn_period}", "Period to show")}<div class="run-wrap">{scn_run}</div></div>')
        _out = page(mode, card(_body, "Set up a scenario", "Simulated values only, on top of each model's fitted transmission.",
                               "flask-conical", accent=True), "side")
    _out
    return


@app.cell(hide_code=True)
def _(get_saved, get_scn_tab, mode, set_scn_tab):
    # Tab bar of the scenario mode
    scn_tabs = mo.ui.tabs({"Results": "", "Compare": ""}, value=get_scn_tab(), on_change=set_scn_tab)
    _n = len(get_saved())
    _badge = f'<span class="tab-note">{_n} saved simulation{"s" if _n != 1 else ""}</span>' if _n else ""
    page(mode, f"{scn_tabs}{_badge}") if mode == "scenarios" else None
    return


@app.cell(hide_code=True)
def _(get_saved, get_scn_config, scn_fixed, set_saved, set_scn_config):
    # Controls shown with a result: its name, Save, and re-running with other fixed parameters.
    _config = get_scn_config()
    scn_name = mo.ui.text(value=scenario_title(_config[0], _config[1], _config[3]) if _config else "", full_width=True)

    def _save(clicks):
        model, scn, period, fixed = get_scn_config()
        tr = run_scenario(model, scn, fixed)
        base = scn_name.value.strip() or scenario_title(model, scn, fixed)
        names = {s["name"] for s in get_saved()}
        final, k = base, 2
        while final in names:
            final, k = f"{base} ({k})", k + 1
        i0, i1 = period[0], period[1] + 1
        item = dict(name=final, times=[day_to_time(d) for d in range(i0, i1)], data={k_: v[i0:i1] for k_, v in tr.items()},
                    vax=model in VAX_MODELS)
        set_saved(lambda saved: saved + [item])
        mo.status.toast(f"Saved as “{final}”", "Open Compare to compare it with other saved simulations.")
        return clicks + 1

    scn_save = mo.ui.button(label="Save simulation", value=0, on_click=_save, kind="success")

    def _rerun(clicks):
        # the last scenario again, with the fixed parameters proposed in the results
        model, scn, period, _ = get_scn_config()
        fixed = tuple(sorted((k, float(v)) for k, v in scn_fixed.value.items()
                             if v is not None and float(v) != FIXED_DEFAULTS[k]))
        set_scn_config((model, scn, period, fixed))
        return clicks + 1

    scn_rerun = mo.ui.button(label="Re-run with these values", value=0, on_click=_rerun, kind="success")
    return scn_name, scn_rerun, scn_save


@app.cell(hide_code=True)
def _(
    get_scn_config,
    get_scn_tab,
    mode,
    scn_fixed,
    scn_name,
    scn_ov_left,
    scn_ov_preset,
    scn_ov_right,
    scn_rerun,
    scn_save,
    scn_view,
):
    # Results of the last scenario run
    def results(config):
        model, scn, period, fixed = config
        tr = run_scenario(model, scn, fixed)
        times = [day_to_time(d) for d in range(len(tr["cases"]))]
        start, end = times[period[0]], times[period[1]]
        window = scenario_window(scn)
        title = scenario_title(model, scn, fixed)
        vi = vax_info(model) if model in VAX_MODELS else None
        projection_note = ""
        if vi:
            j0, j1 = vi["jan_betas"]
            (a1, b1), (a2, b2), (a3, b3) = vi["lockdowns"]
            ref_note = (f"For reference, the January 2021 lockdown already reduces β by {100 * (1 - j1 / j0):.0f}% in this model "
                        f"(β₆ = {j0:.4f} → β₇ = {j1:.4f}). Vaccination, the age mix of cases and the testing volume follow the data.")
            lock_list, cp_dates, vax_line = vi["lockdowns"], vi["cp_dates"], load("vaccination")["vaccination_start"]
            lock_text = (f"Lockdowns that happened ({fmt_date(day_to_time(a1))} – {fmt_date(day_to_time(b1))}, "
                         f"{fmt_date(day_to_time(a2))} – {fmt_date(day_to_time(b2))}, {fmt_date(day_to_time(a3))} – {fmt_date(day_to_time(b3))})")
        else:
            inp = load("sim_inputs")[model]
            b4, b5 = inp["betas"][3], inp["betas"][4]
            if scn and scn[0] == "prospective":
                projection_note = (f" From 01/01/2021, β = {b5 * (1 + scn[2] / 100):.4f}. The hospitalisation probability ψ is "
                                   "kept at its last fitted value: the 2021 age mix of cases and testing volume are not used.")
            ref_note = (f"For reference, the fitted switch on 06/11/2020 already reduces β by {100 * (1 - b5 / b4):.0f}% in this model "
                        f"(β₄ = {b4:.4f} → β₅ = {b5:.4f}).")
            lock_list, cp_dates, vax_line = True, None, None
            lock_text = "Lockdowns that happened (30/03 – 10/05/2020, from 06/11/2020)"
        metrics = compute_metrics(times, tr, times, tr["Rt"], start, end)

        def panel(s):
            layers = [("line", "Scenario" if scn else "Simulated", tr[s], COLORS[s])]
            return time_panel(times, layers, start, end, None if s == "Rt" else SERIES_SHORT[s], window=window,
                              rt_line=s == "Rt", y_digits=1 if s == "Rt" else None, y_title="Rₜ" if s == "Rt" else None,
                              lockdowns=lock_list, cp_dates=cp_dates, vax=vax_line)

        view = scn_view.value
        if view == "Plots":
            leg = [("line", CT["muted"], "Scenario" if scn else "Simulated (fitted baseline)")]
            if window:
                leg.append(("window", SCN_WINDOW_COLOR, f"Window where it differs ({window[2]})"))
            leg.append(("window", LOCKDOWN_COLOR, lock_text))
            leg.append(("rule", CT["rule"], "Fitted changepoint"))
            if vi:
                leg.append(("line", VAX_COLOR, "Start of vaccination"))
            body = (legend(leg) + panel_grid([chart_card(chart(panel(s), 250), COLORS[s]) for s in SERIES])
                    + card(chart(panel("Rt"), 260), "Effective reproduction number Rₜ"))
        elif view == "Epidemic metrics":
            body = metrics_view(metrics)
        else:
            names = {"Rₜ": "Rt", "Daily cases": "cases", "General ward": "ward", "ICU": "icu", "Daily deaths": "deaths"}
            a, b = overlay_pair(scn_ov_preset, scn_ov_left, scn_ov_right)
            side = lambda n: dict(name=n, times=times, values=tr[names[n]], color=COLORS[names[n]], is_rt=names[n] == "Rt")
            body = card(f'<div class="stack-sm">{overlay_picker_html(scn_ov_preset, scn_ov_left, scn_ov_right)}'
                        f'{chart(overlay_chart(start, end, side(a), side(b), window, lockdowns=lock_list, cp_dates=cp_dates, vax=vax_line), 360)}</div>', "Overlay",
                        "Compare two simulated series on the same time axis, each with its own y-axis, so that their "
                        "different scales do not matter.")
        fixed_note = ""
        if fixed:
            names = {f[0]: f[1] for f in FIXED_FIELDS}
            changed = "; ".join(f"{names[k]} = {v:g} (literature: {FIXED_DEFAULTS[k]:g})" for k, v in fixed)
            fixed_note = f'<p class="small" style="font-size:13px;margin-top:4px"><strong>Fixed parameters changed:</strong> {changed}.</p>'
        return f"""<div class="stack">
          <div><div class="result-head"><h2>{title}</h2></div>
          <p class="small" style="font-size:13px;margin-top:4px">Period: {fmt_date(start)} – {fmt_date(end)}. Only simulated values
          are shown. {ref_note}{projection_note}</p>{fixed_note}</div>
          <div class="soft-panel" style="display:flex;flex-wrap:wrap;align-items:flex-end;gap:8px">
            <div style="flex:1;min-width:220px">{field(f"{scn_name}", "Name for this simulation")}</div><div class="save-wrap">{scn_save}</div></div>
          <details class="exp" {"open" if fixed else ""}><summary><span class="ic">{icon("lock")}</span>Fixed parameters
            <span class="chev">{icon("chevron-down")}</span></summary><div class="in stack-sm">
            <p class="small">Propose other values for the parameters taken from the literature and re-run this scenario.
            The estimated parameters stay as fitted.</p>
            <div class="grid-fixed">{"".join(f"<div>{scn_fixed[f[0]]}</div>" for f in FIXED_FIELDS)}</div>
            <div>{scn_rerun}</div></div></details>
          <div>{scn_view}</div>
          <div class="stack">{body}</div></div>"""

    _out = None
    if mode == "scenarios" and get_scn_tab() == "Results":
        _config = get_scn_config()
        if _config is None:
            _html = empty_state("arrow-left", "Set up a scenario",
                                "Choose a model and a scenario: an extra lockdown (start date, duration, β reduction) or a later "
                                "school reopening (delay). Then press <strong>Run scenario simulation</strong>. Save the results and "
                                "open <strong>Compare</strong> to set them against the baseline.")
        else:
            _html = results(_config)
        _out = page(mode, f'<div style="margin-top:20px">{_html}</div>')
    _out
    return


@app.cell(hide_code=True)
def _(get_saved, set_saved):
    # Compare: which saved simulations, which series, and removing them.
    _names = [s["name"] for s in get_saved()]
    cmp_chosen = mo.ui.multiselect(_names, value=_names, full_width=True)
    cmp_series = mo.ui.radio({SERIES_SHORT[s]: s for s in (*SERIES, "Rt")}, value="Daily cases", inline=True)
    cmp_drop = mo.ui.multiselect(_names, full_width=True)

    def _remove(clicks):
        drop = set(cmp_drop.value)
        if drop:
            set_saved(lambda saved: [s for s in saved if s["name"] not in drop])
        return clicks + 1

    cmp_remove = mo.ui.button(label="Remove selected", value=0, on_click=_remove, kind="danger")
    return cmp_chosen, cmp_drop, cmp_remove, cmp_series


@app.cell(hide_code=True)
def _(cmp_chosen, cmp_drop, cmp_remove, cmp_series, get_saved, get_scn_tab, mode):
    def compare(saved):
        if not saved:
            return empty_state("bookmark", "No saved simulations yet",
                               "Run a scenario in <strong>Results</strong>, press <strong>Save simulation</strong>, and repeat "
                               "for the scenarios you want to compare. Saved simulations stay while this page is open.")
        chosen = cmp_chosen.value
        items = [s for s in saved if s["name"] in chosen]
        series = cmp_series.value
        is_rt = series == "Rt"
        label = SERIES_SHORT[series]
        out = card(f'<div class="stack-sm">{cmp_chosen}{cmp_series}</div>', "Saved simulations",
                   "Differences in the table are relative to the first one selected.")
        if items:
            # with a model with vaccination among them: its three lockdowns (2020-2021)
            if any(s.get("vax") for s in items):
                lock_list = vax_info("age_point_vac")["lockdowns"]
                lock_text = "Lockdowns that happened (" + ", ".join(
                    f"{fmt_date(day_to_time(a))} – {fmt_date(day_to_time(b))}" for a, b in lock_list) + ")"
            else:
                lock_list, lock_text = True, "Lockdowns that happened (30/03 – 10/05/2020, from 06/11/2020)"
            fig = compare_chart([dict(name=s["name"], times=s["times"], values=s["data"][series]) for s in items], label, is_rt,
                                lockdowns=lock_list)
            ms = [compute_metrics(s["times"], s["data"], s["times"], s["data"]["Rt"], s["times"][0], s["times"][-1]) for s in items]
            ref = ms[0]

            def with_change(v, r, first):
                """The total, with its % change relative to the first simulation underneath."""
                if first or r == 0:
                    return fmt_int(v)
                d = 100 * (v / r - 1)
                cls = "muted" if abs(d) < 0.05 else ("pos" if d < 0 else "neg")
                return f'{fmt_int(v)}<span class="cell-note {cls}">{"+" if d > 0 else ""}{d:.1f}% vs first</span>'

            rows = []
            for i, (s, m) in enumerate(zip(items, ms)):
                peak = (m["rt_max"], m["rt_day"]) if is_rt else m["peaks"][series]
                rows.append(dict(name=s["name"], period=f"{fmt_date(s['times'][0])} – {fmt_date(s['times'][-1])}",
                                 cases=with_change(m["cases"], ref["cases"], i == 0),
                                 deaths=with_change(m["deaths"], ref["deaths"], i == 0),
                                 peak=fmt_num(peak[0], 2) if is_rt else fmt_int(peak[0]), day=fmt_date(peak[1])))
            csv_rows = [[iso(t), *[round(s["data"][k][i], 4) for k in SERIES], round(s["data"]["Rt"][i], 5), s["name"]]
                        for s in items for i, t in enumerate(s["times"])]
            dl_csv = mo.download(data=to_csv(["date", *SERIES, "Rt", "simulation"], csv_rows).encode(),
                                 filename="saved_scenarios.csv", label="Trajectories (CSV)")
            dl_plot = mo.download(data=lambda: figures_html(f"{label} — saved simulations", [fig]).encode(),
                                  filename=f"compare_{series}.html", label="Comparison plot (HTML)")
            out += f"""{legend([("window", LOCKDOWN_COLOR, lock_text)])}
              {chart_card(chart(fig, 380 + 20 * len(items)))}
              <div><h4 class="sec">Summary <span class="muted" style="font-weight:400">(differences relative to
              <strong>{items[0]["name"]}</strong>)</span></h4>
              {table([("name", "Simulation", "b"), ("period", "Period", "nw soft"), ("cases", "Total cases", "r"),
                      ("deaths", "Total deaths", "r"),
                      ("peak", "Highest Rₜ" if is_rt else f"Peak {label}", "r"), ("day", "Peak day", "r")], rows)}</div>
              <div class="soft-panel"><div class="field-label">Download the selected simulations</div>
              <div class="dl-wrap" style="display:flex;flex-wrap:wrap;gap:8px">{dl_csv}{dl_plot}</div></div>"""
        out += f"""<details class="exp"><summary><span class="ic">{icon("trash-2")}</span>Manage saved simulations
          <span class="chev">{icon("chevron-down")}</span></summary><div class="in stack-sm">{cmp_drop}{cmp_remove}</div></details>"""
        return f'<div class="stack">{out}</div>'

    _out = None
    if mode == "scenarios" and get_scn_tab() == "Compare":
        _out = page(mode, f'<div style="margin-top:20px">{compare(get_saved())}</div>')
    _out
    return


# =========================================================================
# Mode 4: the age-stratified models with vaccination, 1 March 2020 - 31 December 2021
# (fits from Tese/D2/d2_2021_full_fit3.m, exported by d2_2021_export_web.m)
# =========================================================================
@app.function
def vax_param_symbol(name: str) -> str:
    if name.startswith("beta"):
        return "β" + name[4:].translate(str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉"))
    return VAX_PARAM_SYMBOL.get(name, name)


@app.function
def vax_param_meaning(name: str) -> str:
    if name.startswith("beta"):
        return VAX_PARAM_TEXT["beta"].format(k=name[4:])
    return VAX_PARAM_TEXT.get(name, "")


@app.cell(hide_code=True)
def _(mode):
    # Controls of Mode 4 (made again when the mode changes, like the fit modes).
    _ = mode
    vax_data = load("vaccination")
    vax_times = [day_to_time(iso_to_day(vax_data["start"]) + i) for i in range(vax_data["n"])]
    vax_cps = [c["changepoint"] for c in vax_data["changepoints"]]
    get_vax_ran, set_vax_ran = mo.state(None)                          # (model, method) of the last run
    get_vax_tab, set_vax_tab = mo.state("Data and changepoints")       # open tab
    get_vax_bands, set_vax_bands = mo.state((True, True))              # Bayesian: (credible band shown, predictive band shown)
    vax_model = mo.ui.tabs({k: "" for k in VAX_MODEL_BY_LABEL}, orientation="vertical")
    vax_method = mo.ui.dropdown(list(METHOD_BY_LABEL), value="Nonlinear least squares", full_width=True)

    def _run(clicks):
        if vax_model.value and vax_method.value:
            set_vax_ran((VAX_MODEL_BY_LABEL[vax_model.value], METHOD_BY_LABEL[vax_method.value]))
            set_vax_bands((True, True))
            set_vax_tab("Fitted model")
        return clicks + 1

    vax_run = mo.ui.button(label="▶  Run model fitting", value=0, on_click=_run, kind="success", full_width=True)
    vax_ov_preset, vax_ov_left, vax_ov_right = overlay_widgets()
    return (get_vax_bands, get_vax_ran, get_vax_tab, set_vax_bands, set_vax_tab, vax_cps, vax_data, vax_method,
            vax_model, vax_ov_left, vax_ov_preset, vax_ov_right, vax_run, vax_times)


@app.cell(hide_code=True)
def _(get_vax_bands, get_vax_tab, set_vax_bands, set_vax_tab):
    vax_tabs = mo.ui.tabs({"Data and changepoints": "", "Parameters": "", "Fitted model": ""},
                          value=get_vax_tab(), on_change=set_vax_tab)
    # Bayesian results: one switch per band (each needs a global name of its own)
    _cred, _pred = get_vax_bands()
    vax_cred_switch = mo.ui.switch(value=_cred, label="**95% credible interval**",
                                   on_change=lambda v: set_vax_bands((v, get_vax_bands()[1])))
    vax_pred_switch = mo.ui.switch(value=_pred, label="**95% posterior predictive**",
                                   on_change=lambda v: set_vax_bands((get_vax_bands()[0], v)))
    vax_bands = mo.Html(f'<div style="display:flex;flex-wrap:wrap;gap:8px 32px">{vax_cred_switch}{vax_pred_switch}</div>')
    return vax_bands, vax_cred_switch, vax_pred_switch, vax_tabs


@app.cell(hide_code=True)
def _(get_vax_ran):
    # Views of a result (made again for each run, so a new run opens on "Fit");
    # a Bayesian run adds the posterior distributions.
    _views = ["Fit", "Fit quality", "Parameters", "Rₜ", "Hospitalisation probability", "Epidemic metrics", "Overlay"]
    if get_vax_ran() and get_vax_ran()[1] == "bayes":
        _views.insert(3, "Posterior distributions")
    vax_view = mo.ui.radio(_views, value="Fit", inline=True)
    return (vax_view,)


@app.cell(hide_code=True)
def _(mode, vax_method, vax_model, vax_run):
    # Left column of Mode 4
    _out = None
    if mode == "vaccination":
        _hint = ("Vaccination acts on each age group separately, so only the age-stratified models are extended. "
                 "The two differ in how the hospitalisation probability ψ is constructed.")
        _mhint = "Bayesian inference (MCMC) is available for Model 4b."
        _body = (f'<div class="stack">{field(f"{vax_model}", "Model", _hint)}{field(f"{vax_method}", "Fitting method", _mhint)}'
                 f'<div class="run-wrap">{vax_run}</div></div>')
        _out = page(mode, card(_body, "Set up the fit", "1 March 2020 – 31 December 2021. Choose a model.",
                               "sliders-horizontal", accent=True), "side")
    _out
    return


@app.cell(hide_code=True)
def _(mode, vax_tabs):
    page(mode, f"{vax_tabs}") if mode == "vaccination" else None
    return


@app.cell(hide_code=True)
def _(
    get_vax_bands,
    get_vax_ran,
    get_vax_tab,
    mode,
    vax_bands,
    vax_cps,
    vax_data,
    vax_model,
    vax_ov_left,
    vax_ov_preset,
    vax_ov_right,
    vax_method,
    vax_times,
    vax_view,
):
    # Right column of Mode 4: the open tab
    _start, _end = vax_times[0], vax_times[-1]
    _vax = vax_data["vaccination_start"]
    _obs = vax_data["observed"]
    _vc = vax_data["vaccine"]

    def _panel(layers, title=None, **kw):
        return time_panel(vax_times, layers, _start, _end, title, cp_dates=vax_cps, vax=_vax, **kw)

    def _vax_explainer(is_open):
        f1 = mo.md(r"$$\frac{dS_V}{dt} = -(1-p(t))\,\beta\,\frac{S_V\,(I_{uc}+I_c)}{N} + v(t)\,\frac{S}{S+E+R}$$").text
        f2 = mo.md(r"$$f_a(t) = 1 - q_a(t)\,\frac{V_a(t)\,(1-p_a(t))}{1-p_a(t)\,V_a(t)}, \qquad "
                   r"\psi(t) = Ch(t)\sum_a P_a(t)\,\psi_a\,f_a(t)$$").text
        return f"""<details class="exp" {"open" if is_open else ""}>
          <summary><span class="ic">{icon("syringe")}</span>Vaccination: new data and model structure<span class="chev">{icon("chevron-down")}</span></summary>
          <div class="in prose">
          <div class="cols2">
            <div><h4>New data</h4><ul>
              <li>The daily number of people completing vaccination, v(t), from 27/12/2020 (DSSG Portugal).</li>
              <li>The data give only a national total; it is split into the four age groups with the national vaccination
              plan (priority groups and their age profile, as made available by Viana et al., 2021).</li></ul></div>
            <div><h4>New model structure</h4><ul>
              <li>A compartment S<sub>V</sub> of vaccinated susceptibles. People completing vaccination are taken from S, E and R
              in proportion to their size; only those leaving S change state.</li>
              <li>Vaccinated people are protected against infection (p) and against hospitalisation (h). Both protections
              decrease with the time since vaccination, so p(t) and, in each age group, p<sub>a</sub>(t) and q<sub>a</sub>(t),
              the protection against hospitalisation once infected, are averages over the people already vaccinated.</li>
              <li>In each age group, ψ is multiplied by f<sub>a</sub>(t), from the share of that group's cases that are vaccinated.</li></ul></div></div>
          <div class="formula">{f1}</div><div class="formula">{f2}</div>
          <p class="small">V<sub>a</sub>(t): coverage of age group a; P<sub>a</sub>(t): its share of the day's cases;
          Ch(t) = 1 in Model 4a. β changes at the nine changepoints below, and the ward and ICU fatality probabilities
          take separate values up to 31/12/2020, in January–February 2021 and from 01/03/2021.</p></div></details>"""

    def _data_tab():
        panels = []
        for s in SERIES:
            fig = _panel([("dots", "Observed", _obs[s], COLORS[s])], SERIES_LABELS[s])
            panels.append(chart_card(chart(fig, 250), COLORS[s]))
        tests = _panel([("line", "Daily tests per million", vax_data["tests_per_million"], "#A5B4FC", 1.8)],
                       "Daily tests per million")
        cov = vax_data["coverage"]
        cov_fig = _panel([("line", g, [100 * row[k] for row in cov["values"]], AGE_GROUP_COLORS[k], 2.2)
                          for k, g in enumerate(cov["groups"])], "Full vaccination coverage by age group (%)", y_digits=0)
        cp_rows = []
        for c in vax_data["changepoints"]:
            d = iso_to_day(c["changepoint"])
            cp_rows.append(dict(event=c["event"], policy=fmt_date(day_to_time(iso_to_day(c["policy"]))) if c["policy"] else "—",
                                cp=fmt_date(day_to_time(d)),
                                days=str(d - iso_to_day(c["policy"])) if c["policy"] else "—"))
        return f"""<div class="stack">
          <p class="lede">The four observed daily series for Portugal, 1 March 2020 – 31 December 2021, with the daily testing
          volume and the vaccination coverage. The dashed vertical lines are the <strong>changepoints</strong> of the
          transmission rate β, estimated over the whole period; the red line is the start of vaccination (27/12/2020).</p>
          {legend([*[("dot", COLORS[s], SERIES_LABELS[s].replace("Daily confirmed cases", "Cases")) for s in SERIES],
                   ("rule", CT["rule"], "Changepoint"), ("line", VAX_COLOR, "Start of vaccination")])}
          {panel_grid(panels)}
          <div class="grid2">{chart_card(chart(tests, 250), "#A5B4FC")}{chart_card(chart(cov_fig, 250), AGE_GROUP_COLORS[0])}</div>
          {card(table([("event", "Event"), ("policy", "Policy date", "r"), ("cp", "Changepoint used", "r"),
                       ("days", "Days after policy", "r")], cp_rows),
                "Interventions and the changepoints used",
                "Each changepoint tied to a policy was estimated from the case data inside the 21 days that follow its policy "
                "date. The summer and autumn 2021 changepoints have no policy date and were estimated inside search windows. "
                "This gives 10 periods with their own β.")}
          {_vax_explainer(True)}
          <p class="small" style="font-size:13px"><strong>Data sources:</strong> daily confirmed cases, deaths, ward/ICU occupancy,
          the age breakdown of confirmed cases and people fully vaccinated come from DSSG Portugal's
          <a href="https://github.com/dssg-pt/covid19pt-data">covid19pt-data</a> project. Testing volume comes from
          <a href="https://github.com/owid/covid-19-data">Our World in Data</a>.
          Vaccination plan: <a href="https://doi.org/10.1038/s41467-021-23938-8">Viana et al. (2021)</a>.</p></div>"""

    def _params_tab(model):
        cols = [("p", "Parameter", "nw b"), ("m", "Meaning")]
        fixed = table(cols, [dict(p=p, m=m + "".join(f"<sup>{r}</sup>" for r in refs)) for p, m, refs in FIXED_PARAMS],
                      dense=True)
        fixed += ('<ol class="refs">' + "".join(f'<li>{text} <a href="{url}" target="_blank" rel="noreferrer">{url[16:]}</a></li>'
                                                for text, url in FIXED_REFS) + "</ol>")
        vac = table(cols, [
            dict(p=f"p = {_vc['p']} → {_vc['p_late']}", m=f"Protection against infection: {_vc['p']} in the first "
                 f"{_vc['d1']} days after vaccination "
                 '(<a href="https://doi.org/10.1080/23744235.2021.1982144" target="_blank" rel="noreferrer">Björk et al., 2021</a>), '
                 f"falling linearly to {_vc['p_late']} at {_vc['d2']} days, then constant "
                 '(<a href="https://doi.org/10.1016/S0140-6736(22)00152-0" target="_blank" rel="noreferrer">Feikin et al., 2022</a>)'),
            dict(p=f"h = {_vc['h']} → {_vc['h_late']}", m=f"Total protection against hospitalisation: {_vc['h']} in the first "
                 f"{_vc['d1']} days "
                 '(<a href="https://doi.org/10.2807/1560-7917.ES.2021.26.38.2100833" target="_blank" rel="noreferrer">Nunes et al., 2021</a>), '
                 f"falling linearly to {_vc['h_late']} at {_vc['d2']} days, then constant "
                 '(<a href="https://doi.org/10.1016/S0140-6736(22)00152-0" target="_blank" rel="noreferrer">Feikin et al., 2022</a>)'),
            dict(p=f"q = {_vc['q']:.3f} → {_vc['q_late']:.3f}", m="Protection against hospitalisation once infected: (1 − h) = (1 − p)(1 − q)"),
            dict(p="p(t), p_a(t), q_a(t)", m="Averages over the people already vaccinated, each weighted by the number completing "
                 "vaccination on each day: over all ages for the infection of S_V, by age group for f_a(t)"),
        ], dense=True)
        est_list = [("β₁ … β₁₀", "Transmission rate, one value per period between changepoints"),
                    ("θ", "Probability that a ward patient is admitted to ICU"),
                    ("φ_h, r_c", "Ward fatality probability and ICU/ward mortality ratio, three values each: up to "
                                 "31/12/2020, 01/01–28/02/2021, from 01/03/2021"),
                    ("E₀", "Initial exposed individuals"),
                    ("ψ_base", "Hospitalisation probability of the 0-49 age group (other groups: x2, x4, x8)"),
                    ("F_test", "Model 4b only: testing decay of the hospitalisation probability")]
        est = table(cols, [dict(p=p, m=m) for p, m in est_list], dense=True)
        return f"""<div class="stack">
          <p class="lede">The fixed parameters are those of the 2020 models; vaccination adds fixed protections from the
          literature. The exact list of estimated values for the model you run is in its <strong>Parameters</strong> view.</p>
          <div class="cols2">{card(fixed, f'{icon("lock")}Fixed')}{card(est, f'{icon("search-check")}Estimated from the data')}</div>
          {card(vac, f'{icon("syringe")}Vaccine (fixed)')}</div>"""

    def _glance():
        ms = vax_data["models"]
        max_j = max(m["J"]["total"]["total"] for m in ms.values())
        rows = []
        for m in ms.values():
            bar = (f'<div class="jbar"><div class="tr"><i style="width:{100 * m["J"]["total"]["total"] / max_j:.1f}%"></i></div>'
                   f'<b>{fmt_num(m["J"]["total"]["total"])}</b></div>')
            rows.append(dict(name=m["label"], n=str(m["nEst"]), y20=fmt_num(m["J"]["total"]["y2020"]),
                             y21=fmt_num(m["J"]["total"]["y2021"]), total=bar,
                             **{k: fmt_num(m["J"][k]["total"]) for k in SERIES}))
        cols = [("name", "Model", "b"), ("n", "Estimated parameters", "r"),
                *[(k, f"Error J — {'ICU' if k == 'icu' else k}", "r") for k in SERIES],
                ("y20", "Error J — 2020", "r"), ("y21", "Error J — 2021", "r"), ("total", "Error J — total")]
        return card(table(cols, rows), "Models at a glance",
                    "Error J: sum of squared log-residuals between data and model, over 1 March 2020 – 31 December 2021.")

    def _weekly(sim):
        weeks, vals = [], {s: [] for s in SERIES}
        for i, t in enumerate(vax_times):
            dt = datetime.fromtimestamp(t / 1000, tz=timezone.utc)
            w = t - dt.weekday() * 86_400_000
            if not weeks or weeks[-1] != w:
                weeks.append(w)
                for s in SERIES:
                    vals[s].append(0.0)
            for s in SERIES:
                r = np.log(max(sim[s][i], 0) + 1) - np.log(_obs[s][i] + 1)
                vals[s][-1] += float(r * r)
        return weeks, vals

    def _bands_explainer(post):
        ch = post["chains"]
        return f"""<details class="exp"><summary><span class="ic">{icon("info")}</span>How the posterior was sampled and the two bands obtained<span class="chev">{icon("chevron-down")}</span></summary>
          <div class="in prose">
          <p>The likelihood treats the log-residuals of the four series, J above, as Gaussian with one noise variance σ²,
          with uniform priors on the least-squares bounds of the parameters. A pilot chain of 20 000 iterations tunes the
          DRAM sampler (mcmcstat); {ch["n_chains"]} chains of {ch["iterations"]:,} iterations are then run, one started at the
          least-squares estimate and two well away from it. The first half of each chain is discarded and the rest pooled
          ({ch["pooled"]:,} draws).</p>
          <p>500 parameter sets were taken from the pooled chains, evenly spaced, and are used to build both bands.</p>
          <div class="cols2">
            <div><h4>95% credible interval: uncertainty in the model curve</h4><ul>
              <li>Each of the 500 parameter sets is run through the model with vaccination, giving 500 trajectories per series.</li>
              <li>On each day, the band goes from the 2.5% to the 97.5% quantile of those 500 values.</li></ul></div>
            <div><h4>95% posterior predictive interval</h4><ul>
              <li>Each of the 500 trajectories is multiplied on each day by exp(ε), with ε ~ N(0, σ²) and σ² saved at the
              same MCMC iteration as the parameter set: the same log-scale noise the model is fit with.</li>
              <li>On each day, the band goes from the 2.5% to the 97.5% quantile of those 500 noisy values: the range a new
              observation on that day could plausibly fall in.</li></ul></div></div></div></details>"""

    def _result(key, bayes):
        fit = vax_data["models"][key]
        post = load("vax_bayes") if bayes else None
        src = post if bayes else fit
        sim = post["bands"]["point_est"] if bayes else fit["sim"]
        rt = src["rt"]
        label = (f"{VAX_MODELS[key][0]}, {VAX_MODELS[key][2].lower()} · with vaccination"
                 + (" · Bayesian posterior" if bayes else ""))

        fit_figs = []
        for s in SERIES:
            if bayes:
                b = post["bands"]
                show_cred, show_pred = get_vax_bands()
                layers = []
                if show_pred:
                    layers.append(("band", "95% predictive", b["obs_lo"][s], b["obs_hi"][s], COLORS[s], 0.16))
                if show_cred:
                    layers.append(("band", "95% credible", b["pred_lo"][s], b["pred_hi"][s], COLORS[s], 0.38))
                layers += [("dots", "Observed", _obs[s], CT["obs"]), ("line", "Model (posterior mean)", sim[s], DEEP[s], 2)]
            else:
                layers = [("dots", "Observed", _obs[s], CT["obs"]), ("line", "Fitted model", sim[s], COLORS[s])]
            fit_figs.append(_panel(layers, SERIES_LABELS[s]))
        rt_fig = _panel([("line", "Rₜ", rt, COLORS["Rt"], 2.4)], rt_line=True, y_digits=1, y_title="Rₜ")
        share_fig = _panel([("line", "Share still susceptible", [100 * v for v in src["susceptible_share"]], "#A5B4FC", 2.2)],
                           y_digits=0, y_title="% of the population")
        psi_fig = _panel([("line", "Without vaccination (f_a = 1)", [100 * v for v in src["psi_novac"]], CT["obs"], 2),
                          ("line", "With vaccination", [100 * v for v in src["psi"]], COLORS["ward"], 2.4)],
                         y_digits=1, y_title="ψ(t) (%)")
        hist_figs = []
        if bayes:
            for bp in post["params"]:
                hst = post["hist"].get(bp["name"])
                if hst:
                    hist_figs.append(histogram_chart(vax_param_symbol(bp["name"]), hst["edges"], hst["counts"],
                                                     bp["post_mean"], bp["point_est"], bp["ci_low"], bp["ci_high"]))
        weeks, wvals = _weekly(sim)
        resid_fig = residual_chart(weeks, [dict(name=SERIES_LABELS[s], color=COLORS[s], values=wvals[s]) for s in SERIES],
                                   _start, _end, cp_dates=vax_cps, vax=_vax)
        pair = overlay_pair(vax_ov_preset, vax_ov_left, vax_ov_right)
        names = {"Rₜ": "Rt", "Daily cases": "cases", "General ward": "ward", "ICU": "icu", "Daily deaths": "deaths"}

        def side(n):
            k = names[n]
            if k == "Rt":
                return dict(name=n, times=vax_times, values=rt, color=COLORS["Rt"], is_rt=True)
            return dict(name=n, times=vax_times, values=sim[k], color=COLORS[k], is_rt=False)

        ov_fig = overlay_chart(_start, _end, side(pair[0]), side(pair[1]), cp_dates=vax_cps, vax=_vax)
        m = compute_metrics(vax_times, sim, vax_times, rt, _start, _end)

        lbl = {"cases": "Cases", "ward": "Ward", "icu": "ICU", "deaths": "Deaths", "total": "Total"}
        if bayes:
            f = post["fit"]
            j_rows = [dict(Series=lbl[k], a=f["J_post_mean_params"][k], b=f["J_draws_mean"][k],
                           lo=f["J_draws_lo"][k], hi=f["J_draws_hi"][k]) for k in lbl]
            param_rows = [dict(name=vax_param_symbol(p["name"]), ls=fmt_sig(p["point_est"]), mean=fmt_sig(p["post_mean"]),
                               ci=f"[{fmt_sig(p['ci_low'])}, {fmt_sig(p['ci_high'])}]",
                               meaning=vax_param_meaning(p["name"])) for p in post["params"]]
        else:
            j_rows = [dict(Series=lbl[k], a=fit["J"][k]["total"], y20=fit["J"][k]["y2020"], y21=fit["J"][k]["y2021"]) for k in lbl]
            param_rows = [dict(name=vax_param_symbol(p["name"]), value=fmt_sig(p["value"]), meaning=vax_param_meaning(p["name"]))
                          for p in fit["params"]]
        psi_days = ["2021-03-31", "2021-06-30", "2021-08-31", "2021-11-15", "2021-12-31"]
        psi_rows = []
        for dstr in psi_days:
            i = iso_to_day(dstr) - iso_to_day(vax_data["start"])
            a, b = src["psi"][i], src["psi_novac"][i]
            psi_rows.append(dict(day=fmt_date(day_to_time(iso_to_day(dstr))), novac=f"{100 * b:.2f}%", vac=f"{100 * a:.2f}%",
                                 red=f"{100 * (1 - a / b):.0f}%"))

        def build_zip():
            series_rows = [[iso(t), *[_obs[s][i] for s in SERIES], *[round(sim[s][i], 3) for s in SERIES],
                            round(src["psi"][i], 6), round(src["psi_novac"][i], 6), round(rt[i], 4),
                            round(src["susceptible_share"][i], 6)] for i, t in enumerate(vax_times)]
            files = {
                "series.csv": to_csv(["date", *[f"observed_{s}" for s in SERIES], *[f"model_{s}" for s in SERIES],
                                      "psi", "psi_without_vaccination", "Rt", "susceptible_share"], series_rows),
                "estimated_parameters.csv": (
                    to_csv(["Parameter", "Least-squares estimate", "Posterior mean", "95% CI", "Meaning"],
                           [[r["name"], r["ls"], r["mean"], r["ci"], r["meaning"]] for r in param_rows])
                    if bayes else to_csv(["Parameter", "Estimate", "Meaning"], [[r["name"], r["value"], r["meaning"]] for r in param_rows])),
                "objective_function_J.csv": (
                    to_csv(["Series", "Error J at posterior-mean parameters", "Posterior mean of Error J", "95% interval of Error J"],
                           [[r["Series"], round(r["a"], 2), round(r["b"], 2), f"[{fmt_num(r['lo'])}, {fmt_num(r['hi'])}]"] for r in j_rows])
                    if bayes else
                    to_csv(["Series", "Error J", "Error J 2020", "Error J 2021"],
                           [[r["Series"], round(r["a"], 2), round(r["y20"], 2), round(r["y21"], 2)] for r in j_rows])),
                "weekly_residual_breakdown.csv": to_csv(["week", *SERIES], [[fmt_date(w), *[round(wvals[s][i], 4) for s in SERIES]]
                                                                           for i, w in enumerate(weeks)]),
                "metrics.csv": to_csv(["Metric", "Simulated"], metrics_csv_rows(m)),
                "fitted_model.html": figures_html(label, fit_figs),
                "weekly_residual_breakdown.html": figures_html("Weekly squared log-residuals", [resid_fig]),
                "effective_reproduction_number.html": figures_html("Effective reproduction number Rₜ", [rt_fig, share_fig]),
                "hospitalisation_probability.html": figures_html("Hospitalisation probability ψ(t), with and without vaccination", [psi_fig]),
                "overlay.html": figures_html(f"{pair[0]} (left) vs {pair[1]} (right) — simulated", [ov_fig]),
            }
            if bayes:
                b = post["bands"]
                files["bands.csv"] = to_csv(
                    ["date", *[f"{s}_{c}" for s in SERIES for c in
                               ("observed", "posterior_mean_model", "credible_lo", "credible_hi", "predictive_lo", "predictive_hi")]],
                    [[iso(t), *[v for s in SERIES for v in (_obs[s][i], round(b["point_est"][s][i], 3), round(b["pred_lo"][s][i], 3),
                                                           round(b["pred_hi"][s][i], 3), round(b["obs_lo"][s][i], 3),
                                                           round(b["obs_hi"][s][i], 3))]]
                     for i, t in enumerate(vax_times)])
                files["posterior_histograms.html"] = figures_html("Posterior distributions of the parameters", hist_figs)
            return zip_bytes(files)

        download = mo.download(data=build_zip, filename=f"{key}{'_bayes' if bayes else ''}_results.zip",
                               label="Download results (ZIP)")
        hist_legend = (legend([("band-light", CT["obs"], f"Histogram of {post['nDraws']} posterior draws, evenly spaced over the pooled chains"),
                               ("line", CT["window"], "Posterior mean"), ("dash", CT["text"], "Least-squares estimate"),
                               ("window", CT["window"], "95% CI")]) if bayes else "")
        view = vax_view.value
        if view == "Fit":
            if bayes:
                show_cred, show_pred = get_vax_bands()
                leg = legend([("dot", CT["obs"], "Observed"), ("line", CT["muted"], "Model at posterior-mean parameters"),
                              *([("band", CT["muted"], "95% credible interval")] if show_cred else []),
                              *([("band-light", CT["muted"], "95% posterior predictive")] if show_pred else []),
                              ("rule", CT["rule"], "Changepoint"), ("line", VAX_COLOR, "Start of vaccination")])
            else:
                leg = legend([("dot", CT["obs"], "Observed"), ("line", CT["muted"], "Fitted model"),
                              ("rule", CT["rule"], "Changepoint"), ("line", VAX_COLOR, "Start of vaccination")])
            body = (leg + panel_grid([chart_card(chart(f, 260), COLORS[s]) for f, s in zip(fit_figs, SERIES)])
                    + '<p class="small">Hover a panel to read the values of each day.</p>'
                    + (_bands_explainer(post) if bayes else ""))
        elif view == "Fit quality":
            formula = mo.md(r"$$J = \sum_{s \,\in\, \{\text{cases, ward, ICU, deaths}\}} \sum_{t} \Big(\log(y_s(t)+1) - \log(\hat{y}_s(t)+1)\Big)^2$$")
            if bayes:
                jt = table([("Series", "Series", "b"), ("a", "Error J at posterior-mean parameters", "r"),
                            ("b", "Posterior mean of Error J", "r"), ("ci", "95% interval of Error J", "r")],
                           [dict(Series=r["Series"], a=fmt_num(r["a"]), b=fmt_num(r["b"]),
                                 ci=f"[{fmt_num(r['lo'])}, {fmt_num(r['hi'])}]", tot=r["Series"] == "Total") for r in j_rows],
                           dense=True, highlight=lambda r: r["tot"])
                s2 = post["sigma2"]
                intro = ("The residuals are the same log-residuals as in the least-squares fit, now taken between the data and the "
                         "<strong>solid line</strong> (the model run with the posterior mean of each parameter):")
                more = ("<p>Since every parameter set in the posterior gives its own curve, Error J is also computed for each of "
                        "the 500 parameter sets used for the bands, giving a posterior mean and a 95% interval for Error J. "
                        f"The noise variance of the log-residuals is σ² = {s2['post_mean']:.3f} "
                        f"(95% CI [{s2['ci_low']:.3f}, {s2['ci_high']:.3f}]).</p>")
                after = ('<p class="small" style="margin-top:12px">The least-squares fit is, by construction, the parameter set with '
                         f'the lowest Error J ({fmt_num(fit["J"]["total"]["total"])}), so the posterior-mean curve has a slightly '
                         'higher Error J, and the posterior mean of Error J, which averages over all plausible parameter sets, is '
                         'higher still.</p>')
            else:
                jt = table([("Series", "Series", "b"), ("a", "Error J", "r"), ("y20", "2020", "r"), ("y21", "2021", "r")],
                           [dict(Series=r["Series"], a=fmt_num(r["a"]), y20=fmt_num(r["y20"]), y21=fmt_num(r["y21"]),
                                 tot=r["Series"] == "Total") for r in j_rows], dense=True, highlight=lambda r: r["tot"])
                intro = ("All parameters are estimated together by minimising the sum of squared log-residuals between each "
                         "observed series and its simulated counterpart, summed over the four series and the whole period:")
                more, after = "", ""
            body = (card(f'<div class="lede" style="font-size:14px"><p style="margin:0 0 12px">{intro}</p>'
                         f'<div class="formula">{formula.text}</div>{more}</div>'
                         f'<div style="margin-top:16px;max-width:40rem">{jt}</div>{after}',
                         "Fit quality of the posterior" if bayes else "Objective function")
                    + card(chart(resid_fig, 320), "Weekly residual breakdown", "Weekly sum of squared log-residuals, stacked by series"
                           + (", between the data and the model at the posterior-mean parameters." if bayes else "."))
                    + _glance())
        elif view == "Parameters":
            if bayes:
                ch = post["chains"]
                pt = table([("name", "Parameter", "b nw"), ("ls", "Least-squares estimate", "r"), ("mean", "Posterior mean", "r"),
                            ("ci", "95% CI", "r nw"), ("meaning", "Meaning", "soft")],
                           param_rows)
                body = (pt + f'<p class="small">Least-squares estimate: the least-squares fit, used as the starting point of the '
                        f'centred chain. Posterior mean and 95% CI: from the {ch["pooled"]:,} pooled draws (second half of '
                        f'{ch["n_chains"]} chains of {ch["iterations"]:,} iterations).</p>'
                        '<h3 class="sec">Posterior distributions of the parameters</h3>' + hist_legend
                        + panel_grid([chart_card(chart(f, 170)) for f in hist_figs], cols=4))
            else:
                body = table([("name", "Parameter", "b nw"), ("value", "Estimate", "r"), ("meaning", "Meaning", "soft")], param_rows)
        elif view == "Posterior distributions":
            body = hist_legend + panel_grid([chart_card(chart(f, 200)) for f in hist_figs], cols=4)
        elif view == "Rₜ":
            body = (card(chart(rt_fig, 300), "Effective reproduction number",
                         "Rₜ = β(t)(1/γ_C + 1/γ_I) · (S(t) + (1 − p(t)) S_V(t))/N. Vaccinated susceptibles count with weight "
                         "(1 − p(t)). Rₜ > 1: the epidemic grows. Rₜ < 1: the epidemic shrinks.")
                    + card(chart(share_fig, 260), "Share of the population still susceptible",
                           "(S(t) + (1 − p(t)) S_V(t))/N. Within a period of constant β, Rₜ falls with it, as infection and "
                           "vaccination remove people from S."))
        elif view == "Hospitalisation probability":
            pt = table([("day", "Day"), ("novac", "Without vaccination", "r"), ("vac", "With vaccination", "r"),
                        ("red", "Reduction", "r")], psi_rows, dense=True)
            body = (card(chart(psi_fig, 320), "Hospitalisation probability ψ(t), with and without vaccination",
                         "Both curves use the parameters of this fit; the curve without vaccination sets f_a(t) = 1 in every age group.")
                    + legend([("line", COLORS["ward"], "With vaccination"), ("line", CT["obs"], "Without vaccination (f_a = 1)"),
                              ("rule", CT["rule"], "Changepoint"), ("line", VAX_COLOR, "Start of vaccination")])
                    + f'<div style="max-width:34rem">{pt}</div>'
                    + '<p class="small">The two curves are almost the same until April 2021, while coverage is low; they separate '
                      'from May, as the groups aged 50+ are vaccinated. Both fall at the end of 2021, when cases rise much faster '
                      'than hospital occupancy and testing increases sharply.</p>')
        elif view == "Epidemic metrics":
            body = metrics_view(m, f"Summary of the simulated trajectories over <strong>{fmt_date(_start)} – {fmt_date(_end)}</strong>.")
        else:
            body = card(f'<div class="stack-sm">{overlay_picker_html(vax_ov_preset, vax_ov_left, vax_ov_right)}'
                        f"{chart(ov_fig, 360)}</div>", "Overlay",
                        "Compare two simulated series on the same time axis, each with its own y-axis, so that their different "
                        "scales do not matter.")
        bands_panel = (f'<div class="soft-panel">{vax_bands}<span class="hint-under">Show or hide each 95% band in the '
                       'plots.</span></div>' if bayes else "")
        return f"""<div class="stack">
          <div class="result-head"><div><h2>{label}</h2><p>{fmt_date(_start)} – {fmt_date(_end)}</p></div><div class="dl-wrap">{download}</div></div>
          {bands_panel}
          <div>{vax_view}</div>
          <div class="stack">{body}</div></div>"""

    def _fitted_tab(model, method, ran):
        out = _vax_explainer(False)
        if model is None:
            out += empty_state("arrow-left", "Pick a model",
                               "Choose Model 4a or Model 4b, then press <strong>Run model fitting</strong>. The table below "
                               "compares the Error J of the two models.") + _glance()
        elif method == "bayes" and model != "age_point_vac":     # the MCMC was run for Model 4b only
            out += empty_state("info", "Bayesian inference is available for Model 4b",
                               "Choose Model 4b for the Bayesian posterior, or <strong>Nonlinear least squares</strong> for "
                               "Model 4a.") + _glance()
        elif ran != (model, method):
            out += empty_state("play", "Ready to run", "Press <strong>Run model fitting</strong> to see the fitted result. "
                               "The table below compares the Error J of the two models.") + _glance()
        else:
            out += _result(model, method == "bayes")
        return f'<div class="stack">{out}</div>'

    _out = None
    if mode == "vaccination":
        _tab = get_vax_tab()
        if _tab == "Data and changepoints":
            _html = _data_tab()
        elif _tab == "Parameters":
            _html = _params_tab(VAX_MODEL_BY_LABEL.get(vax_model.value))
        else:
            _html = _fitted_tab(VAX_MODEL_BY_LABEL.get(vax_model.value), METHOD_BY_LABEL.get(vax_method.value), get_vax_ran())
        _out = page(mode, f'<div style="margin-top:20px">{_html}</div>')
    _out
    return


# =========================================================================
# Footer
# =========================================================================


@app.cell(hide_code=True)
def _():
    mo.Html("""<div class="footer-anchor"></div><div class="page-end"></div><footer class="footer"><div class="line"></div><div class="in">
      <span>Data: <a href="https://github.com/dssg-pt/covid19pt-data">DSSG Portugal</a>,
      <a href="https://github.com/owid/covid-19-data">Our World in Data</a> ·
      Model based on <a href="https://doi.org/10.3390/v14102114">Dings et al. (2022)</a></span>
      <span>Part of the EUVABECO project</span></div></footer>""")
    return


if __name__ == "__main__":
    app.run()
