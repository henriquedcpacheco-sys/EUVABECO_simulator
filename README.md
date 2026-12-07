# COVID-19 Model Simulator — Portugal

Interactive simulator of the SEIQHICURD model fitted to Portugal's 2020 epidemic
(EUVABECO project, CEMAT). Henrique Pacheco and Erida Gjini.

**Live:** https://henriquedcpacheco-sys.github.io/EUVABECO_simulator/

The app is a [marimo](https://marimo.io) notebook written in Python (`app.py`).
GitHub Pages hosts it as a static site: marimo exports it to WebAssembly, so the
same Python code runs in the visitor's browser (Pyodide), with no server. Every
push to `main` rebuilds and redeploys it (`.github/workflows/deploy.yml`).

## Run it locally

```bash
pip install -r requirements.txt
marimo run app.py          # the app, as on the website
marimo edit app.py         # the notebook, to change the code
```

## Modes

1. **Modeling early dynamics**: the fitted models (1, 2, 3a, 3b) from 1 March to
   31 December 2020, fitted either by nonlinear least squares or by Bayesian
   inference (MCMC: posterior distributions, 95% credible and predictive bands).
2. **Modeling partial early dynamics**: the same, for a chosen period.
3. **Transmission scenarios**: an extra lockdown (reduction of the transmission
   rate β on top of its fitted value, outside the two real lockdowns) or a later school
   reopening, simulated with the ODE model, optionally with other values of the
   fixed parameters; save runs and compare them. These are the retrospective
   scenarios; prospective ones continue the fitted model after 31/12/2020 for up
   to 3 months, with a chosen change of β from 01/01/2021. Models 4a and 4b (3a and 3b
   with vaccination) run the same retrospective scenarios over 2020–2021, with three
   lockdowns that happened (spring 2020, November 2020, January 2021); their
   simulator (`simulate_vax()`) adds the vaccinated susceptibles S_V and steps one
   day at a time with that day's β, ψ, v, φ_h and φ_c.
4. **Model with vaccination**: Models 4a and 4b: the age-stratified Models 3a and
   3b with a vaccinated-susceptible compartment, fitted from 1 March 2020 to 31 December
   2021, with nine changepoints of β, by nonlinear least squares (both models)
   or by Bayesian inference (Model 4b: three DRAM chains of 200 000
   iterations). Views as in mode 1 (fit with the 95% credible
   and posterior predictive bands, fit quality, parameters, posterior
   distributions, Rₜ, epidemic metrics, overlay, ZIP download), plus the
   hospitalisation probability ψ(t) with and without vaccination (same
   parameters, f_a = 1).

## How it works

- Nothing is fitted in the app. The fits come from the MATLAB pipeline (least
  squares) and the mcmcstat DRAM runs (Bayesian bands), exported to
  `public/data/*.json` by `scripts/build_data.py`.
- The scenarios integrate the ODE model in `simulate()` (classical Runge-Kutta 4,
  20 steps per day), the same equations as `d2_rhs.m`.
- Charts are Plotly figures built in Python; the controls are marimo's own
  widgets (`mo.ui.radio`, `mo.ui.slider`, `mo.ui.tabs`, ...).

## Files

| Path | What it holds |
|---|---|
| `app.py` | The whole app: constants, data loading, the ODE simulator, the Plotly charts, and one cell per part of the page |
| `custom.css` | Page styles (colours, layout, cards, tables) |
| `public/data/` | Precomputed results (JSON), model reference PNG/PDF |
| `scripts/build_data.py` | Rebuilds `public/data/` from the exports of the fitting code |

After new MATLAB/MCMC exports, refresh the data:

```bash
python scripts/age_bayes_from_draws.py path/to/exports   # Model 3b summaries from its own draws
python scripts/build_data.py path/to/exports
```

The Bayesian files of modes 1 and 2 (`*_bayes.json`) are written directly by
`d2_app_bayes_export_uncorrected.m` (thesis code, `Tese/D2`), from three DRAM
chains of 100 000 iterations per model; then
`python scripts/update_bayes_uncorrected.py path/to/age_bayes_draws.csv`
refreshes `age_draws.json` and `comparison.json`.

Mode 4 reads `public/data/vaccination.json` and `public/data/vax_bayes.json`,
written directly by the MATLAB scripts `d2_2021_export_web.m` and
`d2_2021_vac_bayes_export.m` (thesis code, `Tese/D2`).

Data: [DSSG Portugal](https://github.com/dssg-pt/covid19pt-data),
[Our World in Data](https://github.com/owid/covid-19-data). Model based on
[Dings et al. (2022)](https://doi.org/10.3390/v14102114).
