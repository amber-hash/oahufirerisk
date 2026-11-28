# Oʻahu Wildfire Ignition Risk — a calibration-first model

Pick a square kilometre of Oʻahu, pick a day. This model estimates the
probability that a wildfire ignites there that day, and treats **calibration**
— whether the number means what it says — as the primary objective rather than
an afterthought.

![reliability](outputs/reliability.png)

---

## Why this problem is worth doing properly

A utility can de-energize a power line when wildfire risk is high. That
decision has real costs on both sides: people on medical equipment, closed
businesses, and no air conditioning if you cut power; catastrophic fire if you
don't. Choosing well requires knowing whether today's risk is 1-in-100 or
1-in-10,000.

Both of those are "low risk." Only one justifies cutting power to thousands of
homes.

So the model's job is not to rank days. It is to produce a **number that is
correct on its own scale**, because that number gets multiplied by costs and
compared against a threshold. A model that ranks perfectly and whose
probabilities are wrong by 16× is not a slightly worse model — it is unusable
for the only decision it exists to support.

That distinction is the whole project.

## The failure this repo is built around

Fire records are **presence-only**. The federal database lists ignitions; no
one records "Tuesday, nothing burned." So the negatives have to be constructed:
every cell, every day. For Oʻahu at 1 km over 18 years that is **12.5 million
cell-days** with roughly 8,500 ignitions — a base rate near 1-in-1,500.

Training on all 12.5M rows is impractical, so negatives get downsampled 100:1.
**That inflates every predicted probability by roughly the sampling ratio.**

In the reference run, the uncorrected model:

- predicted **16× more ignitions than occurred**
- scored a **Brier skill score of −1.44**, meaning *worse than predicting the
  long-run average every single day and ignoring the weather entirely*
- and still **ranked days correctly**, passing AUC and every other
  ranking-based metric as healthy

That last point is why this matters. The standard evaluation toolkit does not
catch this failure. Only comparing predicted probabilities against observed
frequencies does.

### What it looks like at the decision layer

Nobody decides anything about one square kilometre. A utility decides about a
**circuit** spanning dozens of cells, where per-cell probabilities compound
multiplicatively:

| probabilities | median day | p95 day | p99.9 day | days/yr over 20% |
|---|---|---|---|---|
| uncorrected | 1.5% | 80.5% | 98.1% | **66.7** |
| calibrated | 0.08% | 8.6% | 20.7% | **0.6** |

The uncorrected model recommends cutting power **67 days a year**, including
in the rain. The calibrated one flags **less than one day a year**. Same model,
same features, same ranking — a 16× per-cell error becomes a **107× difference
in operational burden**.

![threshold](outputs/threshold.png)

Sweeping the threshold turns this into a policy question rather than a
technical one. A threshold *t* is rational when a fire costs at least
(1−*t*)/*t* times what a shutoff costs, so reporting the **implied cost ratio**
lets a regulator argue about the cost assumption instead of the arithmetic.

---

## What the repo does about it

1. **Prior correction.** Negatives retained with probability *p* shift the
   log-odds by −ln(*p*); adding ln(*p*) back recovers population-scale
   probabilities. Algebraically identical to King & Zeng (2001), and the
   equivalence is asserted in `test_calibration.py`.
2. **Evaluate un-downsampled.** Training uses the sampled set; evaluation uses
   the *complete* panel for held-out years, so every reported score is computed
   at the true base rate with no evaluation-side adjustment.
3. **Isotonic recalibration** fit on un-downsampled calibration years only.
4. **Forward-chaining temporal splits.** Never a random split — fire occurrence
   is spatially and temporally autocorrelated, and a random split leaks future
   weather into training.
5. **Brier, Brier Skill Score, and ECE.** ROC-AUC is omitted deliberately: at
   this base rate it is close to meaningless and flatters every model.
6. **A synthetic path with known ground truth**, which makes it possible to
   score an *oracle* and report what fraction of achievable skill was captured
   — because a Brier skill score of 0.008 is meaningless until you know the
   ceiling is 0.012.

---

## "The data ends in 2020. Is this still useful?"

Yes, and the reason is worth being precise about.

### The 2020 cutoff is itself a finding

Hawaii's reporting to the federal wildfire database **collapses after 2020** —
924 records in 2020, 17 in 2021 — while national reporting stays stable. On top
of that, **cause is missing on 99.9% of Oʻahu records**, driven entirely by the
agency that files 98% of them.

So: *powerline-associated ignitions cannot be distinguished from any other kind
in the authoritative federal source for Hawaii.*

Discovering that the canonical public dataset is unusable for the exact
question a utility most needs answered is not a limitation of this project. It
is the result. Full write-up in [FINDINGS.md](FINDINGS.md).

### The method is the deliverable, not the numbers

Nothing in the calibration pipeline is specific to 2003–2020, to Oʻahu, or to
wildfire. Presence-only sampling, prior correction, temporal validation and
decision-threshold translation are the same operations whether the input is
last decade's fire records or tonight's. The study period is an input; the
machinery is the output.

### What changes with real operational resources

The pipeline is already structured so that going operational is a matter of
swapping inputs, not rewriting logic:

| component | this repo | operational version |
|---|---|---|
| ignitions | FPA-FOD, ends 2020 | utility incident + outage records, current |
| cause attribution | 99.9% missing | internal equipment-failure records |
| weather | 9 km ERA5-Land reanalysis | 1 km Daymet, or the utility's own AWS network |
| circuits | k-means stand-in | actual GIS circuit geometry |
| land mask | hand-drawn polygon | Hawaii Statewide GIS coastline |
| fuels | absent | invasive-grass cover maps |

Every one of those is a data access problem, not a modelling problem. The
loader interface is one function (`load_real()`); everything downstream is
unchanged.

### Forward deployment is normal practice

A model trained on 2003–2020 weather-to-ignition relationships does not expire
in 2021. Fire regimes shift over decades, not years, and operational risk
models are routinely trained on historical records and deployed forward. What
the gap genuinely prevents is **validation against recent events** — and the
repo says so plainly rather than quietly scoring on empty years.

### And as a demonstration

For someone evaluating this as portfolio work: the interesting content is not
the model. It is finding a silent 100× scaling bug that every standard metric
passes, correcting it, proving the correction against data with a known answer,
validating in a way that respects temporal autocorrelation, and translating the
output into a threshold a regulator could argue with.

Those skills transfer directly to insurance pricing, credit default, clinical
risk, and grid reliability. The dataset is incidental.

---

## Running it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python test_calibration.py         # validates the correction math. No data needed.
python -m src.synthetic            # schema-matched synthetic data
python run.py --source synthetic
```

Tested on Python 3.11–3.13, pandas 2.x and 4.x, Linux and Windows.

For the real data see [REAL_DATA.md](REAL_DATA.md): download FPA-FOD, then
`python fetch_weather.py`, then `python run.py --source real`.

## Layout

```
src/calibration.py   prior correction, Brier/BSS/ECE, reliability curves
src/panel.py         grid, point binning, labelling, negative sampling, features
src/model.py         logistic + GBM, the correct/recalibrate/score sequence
src/circuit.py       circuit aggregation, threshold sweep, implied cost ratio
src/islands.py       real FPA-FOD loader, Julian dates, offline land mask
src/synthetic.py     schema-matched fake data with known ground truth
run.py               orchestration
fetch_weather.py     Open-Meteo daily weather (no API key)
test_calibration.py  proves the correction math against a known answer
FINDINGS.md          data-quality findings and recommendations
```

### Why there is a synthetic path at all

A sampling correction is the kind of bug that produces plausible-looking output
while being badly wrong. Testing against data whose true probabilities are known
is the only way to be certain it works — and it is what makes the oracle
benchmark possible.

It also earned its keep during development, catching a grid-spacing mismatch
that silently misassigned 97% of ignitions with no error raised, and a crash on
constant-valued forecasts.

---

## Limitations

- **Weather is 9 km reanalysis.** On an island whose leeward and windward sides
  differ enormously over a few kilometres, this cannot resolve the gradient that
  most controls fire risk.
- **No fuels layer.** Invasive grass cover drives much of Hawaii's fire risk.
- **No infrastructure covariates.** Distance to powerline, road, or structure is
  absent; human and infrastructure ignition dominate the record.
- **Land mask is approximate.** A hand-drawn coastline gives ~1,895 km² against
  Oʻahu's true ~1,545 km², because it cuts across Pearl Harbor and Kāneʻohe Bay.
  97.8% of fires fall inside it.
- **Circuit independence is assumed.** Cells on one circuit share weather, so
  ignitions are positively correlated and P(≥1) is overstated. These are upper
  bounds with the right shape for threshold reasoning, not calibrated
  circuit-level forecasts.
- **Cannot be validated after 2020**, for the reporting reasons above.

## Data

| what | source |
|---|---|
| ignitions | [FPA-FOD 7th ed., 1992–2024](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7) |
| weather | [Open-Meteo archive](https://open-meteo.com/) (ERA5-Land) |

Note for anyone reusing this: **gridMET and most US fire-weather products are
CONUS-only and silently exclude Hawaii.** Daymet publishes Hawaii as a separate
regional file and carries no wind variable at all.
