# Invoice volume forecasting with incomplete recent months

**DACC: Delay-Aware Conformal Combination** for short monthly document-volume series
(for example, the number of supplier invoices an accounts-payable team processes each month).

Two things make these forecasts hard:

1. **The series are short.** Two or three years of monthly totals, with growth that often slows down.
   Letting a back-test pick "the best model" is unreliable with so little data.
2. **The latest months are incomplete.** Documents keep being uploaded for weeks after a month ends,
   so on the day you pull the data the current month may be half complete and the previous one 90%.
   Dropping those months throws away the newest information; using them as they are makes the
   series look like it collapsed.

DACC handles both:

| Step | What it does |
|---|---|
| 1. Nowcast | Estimates each incomplete month's final count from the upload log (chain-ladder), with an honest error estimate from leave-one-month-out checks. |
| 2. Fuse | Blends that estimate with the model's own forecast, weighted by how reliable each one is: nearly complete months follow the nowcast, barely started months lean on the model. |
| 3. Combine | Averages three damped or mean-reverting models (damped-trend ETS, Theta, damped log-linear regression with business days). No fitted weights. |
| 4. Conformal intervals | 80% and 95% ranges from the method's own back-test errors, widening with the horizon. |
| 5. SimPrior (DACC+) | A fourth member pre-trained on 4,000 simulated invoice-volume-like series (growth that speeds up or slows down, seasonality, business days, persistent noise). One ridge regression per horizon; it is never refitted on your short history, so it cannot over-fit it. Trains in ~15 s and is cached. |

The paper is in [`paper/main.pdf`](paper/main.pdf) (LaTeX source in `paper/`).

## Main results

Monte Carlo study, 400 synthetic series, 34 training months, scored on the next 6 months
(full table: `results/simulation_summary.csv`):

| Method | MASE ↓ | sMAPE % | 95% coverage |
|---|---|---|---|
| **DACC+** (DACC + SimPrior, fused nowcasts) | **0.583** | **4.73** | 95.3% |
| SimPrior alone (fused nowcasts) | 0.580 | 4.67 | 88.3% |
| **DACC** (combination, fused nowcasts) | 0.593 | 4.82 | 95.2% |
| Combination, drop incomplete months | 0.602 | 4.93 | 95.9% |
| Combination, plug in point nowcasts | 0.681 | 5.59 | 93.4% |
| Combination, use incomplete counts as they are | 0.759 | 6.21 | 96.3% |
| Select-best by back-test (common practice) | 0.699 | 5.65 | – |
| Best single model (damped ETS) | 0.673 | 5.42 | – |
| *Oracle: final counts known* | *0.562* | *4.57* | – |

* Combining instead of selecting lowers the error by **15%** (wins on 68% of series, Holm-adjusted Wilcoxon p < 1e-4);
  adding SimPrior as a fourth member lowers it by another 1.7% (DACC+ beats DACC on 61% of series, p < 1e-6).
* SimPrior alone is the best single model, but its intervals under-cover; it works best as a member of the average.
  Its training prior contains the simulation scenario, so these numbers favour it; see the real-data results below.
* Plugging point nowcasts into the series **hurts** (+15%); the fusion step is what makes them useful.
  Fusion beats dropping the months only slightly (1.5%, not significant), recovering about a quarter of
  the oracle's advantage.
* Conformal intervals reach nominal coverage at every horizon; a constant-width band from one-step
  errors under-covers (91.9% at 95%).

On a real 35-month accounts-payable series (private, not released) the same ordering held in a
pseudo-real-time replay (MAPE 3.9% for DACC+, 4.4% for DACC, 6.1% for select-best), and swapping the
weakest member of an operational four-model average for SimPrior lowered its back-test error from
3.6% to 3.2%. With so few forecast origins none of the real-data differences is statistically
significant. See the paper's Limitations section.

A robustness run on a shifted scenario (persistent noise, richer seasonality, faster uploads, stronger
slowdowns) is in `results/shifted/`.

![Forecast on the synthetic surrogate series](paper/figures/fig_case_forecast.png)

## Quick start

```bash
pip install -r requirements.txt
python forecast.py --counts data/synthetic_monthly_counts.csv \
                   --batches data/synthetic_upload_batches.csv \
                   --as-of 2023-11-24 --until 2024-12
```

Input files (CSV):

* **counts**: `month,count` – one row per month (`YYYY-MM`), as visible on the data date.
* **batches** (optional): `month,invoices,upload_start,upload_end` – "this many documents of this
  month were uploaded between these dates". Without it the tool drops months younger than 60 days.

In Python:

```python
from invoicecast import DelayAwareForecaster, load_monthly_counts, load_upload_batches, business_days
import pandas as pd

obs = load_monthly_counts("counts.csv")
batches = load_upload_batches("batches.csv")
as_of = pd.Timestamp("2023-11-24")
bd = business_days(pd.period_range("2020-01", "2026-12", freq="M"), country="CA")

model = DelayAwareForecaster().fit(obs, as_of, batches, bd)
print(model.nowcast_table_)   # incomplete months: visible, nowcast, model prior, weight, fused
print(model.predict(13))      # forecast with lo80/hi80/lo95/hi95
```

## Desktop app (no installation)

`app/` contains a small portable app for people who do not use Python. It opens an English page in the
default browser (served only on `127.0.0.1`; dark frosted-glass design, works offline), takes monthly counts pasted from a spreadsheet,
and returns the forecast, a plain-language summary and a technical report written for
non-technical readers (HTML, plus a CSV of the numbers). It uses a weighted four-model
average (ETS, SARIMA, Theta, SimPrior) from the notebook engine. The weights are chosen on a 1/8 grid to
minimise back-test error and shrunk toward equal weights by n/(n+24), where n is the number of back-test
origins, so short histories stay close to an equal average. In the back-test each origin's weights are
learned only from months already observed at that origin. With five or more years of history the
back-test reaches 12 months ahead (otherwise 6), and a month counts as complete 90 days after it ends.
On a 17-year real series (178 origins) this lowered the 1-12 month MAPE by about 11% relative to the
equal average and was better at 135 of 178 origins.

Ready-made builds for Windows (x64) and macOS (Apple Silicon and Intel) are attached to the
`app-v1.4` release; they are built by `.github/workflows/build-app.yml`, which also runs a
self-test on each platform. See `app/README_APP.txt` for opening instructions. The builds are
not code-signed, so Windows SmartScreen and macOS Gatekeeper ask for confirmation on first
launch. To run from source: `pip install -r app/requirements-app.txt && python app/invoice_forecast_app.py`.

## Reproduce the experiments

```bash
python experiments/make_synthetic_data.py          # writes data/ (already included)
python experiments/run_simulation.py --n 400       # ~13 min on 4 cores -> results/simulation_*.csv
python experiments/run_simulation.py --n 200 --scenario shifted --out results/shifted
python experiments/run_case_study.py               # synthetic surrogate -> results/case_study/
python experiments/make_figures.py                 # -> paper/figures/
python experiments/run_nowcast_hub.py PATH_TO_HUB  # public nowcasting comparison (clone KITmetricslab/hospitalization-nowcast-hub first)
cd paper && latexmk -pdf main.tex                  # -> paper/main.pdf
pytest -q                                          # unit tests
```

To run the case study on your own data, keep the files **outside** this folder and point the script at them:

```bash
python experiments/run_case_study.py --counts ~/private/counts.csv \
    --batches ~/private/batches.csv --as-of 2026-11-24 --out ~/private/results
```

## Repository layout

```
invoicecast/          the library
  data.py             loading, business days, synthetic generator with an upload process
  nowcast.py          chain-ladder and parametric nowcasting of incomplete months
  models.py           seasonal naive, damped ETS, Theta, SARIMA, log-linear, gradient boosting
  forecaster.py       DACC/DACC+ and the select-best baseline, conformal intervals
  simprior.py         SimPrior: global model pre-trained on simulated series
  evaluation.py       rolling origin, MASE/sMAPE/interval score, Diebold-Mariano test
experiments/          scripts for every table and figure
data/                 synthetic surrogate data (see data/README.md)
results/              outputs of the experiments on synthetic data
paper/                LaTeX source, figures and the compiled PDF
tests/                unit tests
forecast.py           command-line tool
```

## Data and privacy

Every data file in this repository is **synthetic**. The surrogate series was drawn from the
generator in `invoicecast/data.py` with parameters chosen to resemble the general shape of an
invoice-volume series; no value was copied, scaled or shifted from real data. The real series used
in the paper's case study is not included, and the paper reports only scale-free accuracy measures
from it. `.gitignore` blocks `private/` folders and spreadsheet files as a safety net.

## Validation on public data

Two building blocks were also tested on public data (scripts in `experiments/`):

- **Point combination on M4** (`run_m4.py`, all 48,000 monthly series, horizon 18). DACC+ reaches
  OWA 0.880 (sMAPE 12.61, MASE 0.942) against 0.907 for the Theta benchmark and 0.915 for Comb;
  Wilcoxon p < 1e-10. A single damped ETS has a slightly lower MASE (0.931), Comb is better on the
  Finance and Industry subsets, and SimPrior alone is worse than Naive2 (OWA 1.021) but still helps
  inside the combination (DACC 0.893 -> DACC+ 0.880). Data: `Dataset/` of
  github.com/Mcompetitions/M4-methods.
- **Nowcasting on a real reporting triangle** (`run_delay_public.py`, German COVID-19
  hospitalisations, 23 series, 15,525 weekly nowcasts). The chain-ladder nowcast cuts the error of the
  latest week from 35% (raw partial count) to 6.6%; fusing it with a model forecast makes it worse
  (7.6%), because a forecast of an epidemic curve 5+ weeks ahead is poor. Fusion helps only when the
  model forecast is competitive with the nowcast. Data:
  `data-truth/COVID-19/COVID-19_hospitalizations_preprocessed.csv` of
  github.com/KITmetricslab/hospitalization-nowcast-hub.

## Honest notes

* The simulation was designed by the author and may favour the proposed method.
* On the single synthetic surrogate series, select-best happens to beat both DACC and DACC+ in the
  replay (`results/case_study/B_summary.csv`); one series says little either way, which is why the
  400-series studies are the main evidence.
* The method forecasts from history only; it cannot know about clients gained or lost.

## Citation

```bibtex
@misc{jin2026dacc,
  title  = {{DACC}: Forecasting Business Volumes from Incomplete Recent Months},
  author = {Jin, Zeyong},
  year   = {2026},
  note   = {Preprint}
}
```

## License

MIT, see [LICENSE](LICENSE).
