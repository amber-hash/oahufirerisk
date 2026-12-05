# Oʻahu Wildfire Ignition Risk — a calibration-first model

Pick a square kilometre of Oʻahu, pick a day. This model estimates the
probability that a wildfire ignites there that day, and treats **calibration**
— whether the number means what it says — as the primary objective rather than
an afterthought.

![reliability](outputs/reliability.png)

---
> **Real data.** FPA-FOD ignitions + Open-Meteo weather, Oʻahu, 2003–2020:
> **12.5M cell-days, 7,751 ignitions**, base rate 6.2e-04. A synthetic path
> with known ground truth is retained for testing (`--source synthetic`).

## Why this problem is worth doing properly

A utility can de-energize a power line when wildfire risk is high. That
decision has real costs on both sides: people on medical equipment, closed
businesses, no air conditioning if you cut power; catastrophic fire if you
don't. Choosing well requires knowing whether today's risk is 1-in-100 or
1-in-10,000.

Both are "low risk." Only one justifies cutting power to thousands of homes.

So the model's job is not to rank days. It is to produce a **number correct on
its own scale**, because that number gets multiplied by costs and compared
against a threshold.

## The result, in one row-pair

| model | BSS | ECE | **AUC** | lift @ top 1% | mean predicted | actual |
|---|---|---|---|---|---|---|
| climatology | −0.00001 | 7.9e-05 | 0.500 | 0.6× | 6.7e-04 | 6.2e-04 |
| logistic + prior | −0.0197 | 1.2e-04 | 0.876 | 14.5× | 5.6e-04 | 6.2e-04 |
| **gbm raw** | **−0.813** | 5.6e-03 | **0.903** | **15.1×** | **6.2e-03** | 6.2e-04 |
| **gbm + prior** | **+0.0018** | 1.3e-04 | **0.903** | **15.1×** | **4.5e-04** | 6.2e-04 |
| gbm + prior + isotonic | +0.0026 | 2.7e-04 | 0.900 | 14.8× | 3.2e-04 | 6.2e-04 |

Look at the two bold rows. **Identical AUC. Identical lift. Identical
ranking** — prior correction is monotonic, so it cannot reorder anything.

One of them predicts **11× more ignitions than occur** and scores *negative*
Brier skill. The other is usable.

No discrimination metric can tell them apart. That is the argument of this
repository: AUC is not uninformative, it is **blind to the axis that decides
whether a model can be deployed**.

## Why presence-only sampling causes it

Fire records list ignitions; nobody records "Tuesday, nothing burned." So the
negatives must be constructed — every cell, every day. Oʻahu at 1 km over 18
years is **12.5M cell-days** with 7,751 ignitions.

Training on all of it is impractical, so negatives are downsampled 100:1.
**That inflates every predicted probability by roughly the sampling ratio**,
while leaving the ranking untouched.

## What it costs at the decision layer

Nobody decides anything about one square kilometre. A utility decides about a
**circuit** spanning ~159 cells, where per-cell probabilities compound:

| probabilities | median day | p95 day | p99.9 day | **shutoff-days/yr over 20%** |
|---|---|---|---|---|
| uncorrected | 36.0% | 98.2% | 100% | **259.5** |
| calibrated | 3.0% | 25.0% | 61.6% | **27.1** |

The uncorrected model — *the one with the same AUC of 0.903* — would order a
circuit de-energized **260 days a year**. The calibrated one, 27.

![threshold](outputs/threshold.png)

Sweeping the threshold makes this a policy question rather than a technical
one. A threshold *t* is rational when a fire costs at least (1−*t*)/*t* times
what a shutoff costs, so reporting the **implied cost ratio** lets a regulator
argue about the cost assumption instead of the arithmetic:

| threshold | shutoff-days /circuit/yr | % ignitions covered | implied cost ratio |
|---|---|---|---|
| 2% | 224.0 | 93.3% | 49× |
| 5% | 132.8 | 72.2% | 19× |
| 10% | 72.0 | 50.5% | 9× |
| 20% | 27.1 | 23.7% | 4× |
| 33% | 8.9 | 10.2% | 2× |

## On the small Brier skill score

BSS of 0.0018 looks like failure until you notice the base rate is 6.2e-04.
When 99.94% of cell-days are zeros, the Brier score is dominated by
irreducible variance and almost nothing moves it far. Meanwhile the same model
reaches **AUC 0.903** and concentrates **15× the base rate** of ignitions into
its top 1% of cell-days.

Both facts are true: the model discriminates well *and* its probabilities are
correctly scaled. BSS is simply a blunt instrument at this prevalence. On the
synthetic path, where an oracle is computable, this pipeline captures **64% of
achievable skill** — which is what calibrated the intuition that a BSS near
0.002 here is a real result rather than a null one.

Raising capacity made it worse (0.0018 → 0.0005 → 0.0004 at 150 → 400 → 800
trees), so this is a ceiling imposed by the features, not underfitting.

## Ignition on Oʻahu is spatial before it is meteorological

An early real-data run scored **BSS ≈ 0** with weather features alone. The
diagnosis:

- **64% of cells never record an ignition**; the top 5% carry **57%** of them;
  one cell holds 221
- seasonality is comparatively weak — 4.5× peak-to-trough by month

Weather at 9 km cannot express that. Every one of the ~76 cells inside one
reanalysis box shares an identical series, so the model was structurally
unable to tell a roadside hotspot from the ridge beside it.

Adding a **spatial climatology** feature — per-cell historical ignition rate,
empirical-Bayes smoothed, computed from **training years only** — supplied the
missing axis and moved BSS from −0.0002 to +0.0018. It is not leakage: it is
the map an operator already has on day one, not information from the future.

That finding is itself the headline recommendation. Hawaii's ignitions are
overwhelmingly human-caused, so *where people are* outweighs *what the weather
is doing* — and the federal record cannot say which ignitions involved utility
equipment at all (see [FINDINGS.md](FINDINGS.md)).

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
5. **Discrimination and calibration reported side by side.** AUC, PR-AUC and
   top-1% lift measure whether the model orders days correctly; BSS and ECE
   measure whether the numbers are on the right scale. Reporting only the
   first set hides the failure this repo is about; reporting only the second
   makes a working model look like a null result. Both appear in
   `outputs/results.csv`.
6. **Spatial climatology from training years only** — per-cell historical
   ignition rate, empirical-Bayes smoothed, plus a neighbourhood average so
   quiet cells inherit risk from busy neighbours.
7. **A synthetic path with known ground truth**, which makes it possible to
   score an *oracle* and report what fraction of achievable skill was captured
   — the only way to know whether a small BSS is a weak model or a hard
   problem.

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
- **Spatial climatology encodes historical reporting, not just risk.** The
  per-cell rate feature learns where fires were *recorded*, which partly
  reflects where agencies patrol and report. It is computed on training years
  only, so it is not leakage, but it would carry any systematic reporting bias
  forward.
- **Brier skill is small in absolute terms** (0.0018) because the base rate is
  6.2e-04. Discrimination metrics are reported alongside it for that reason.

## Data

| what | source |
|---|---|
| ignitions | [FPA-FOD 7th ed., 1992–2024](https://www.fs.usda.gov/rds/archive/catalog/RDS-2013-0009.7) |
| weather | [Open-Meteo archive](https://open-meteo.com/) (ERA5-Land) |

Note for anyone reusing this: **gridMET and most US fire-weather products are
CONUS-only and silently exclude Hawaii.** Daymet publishes Hawaii as a separate
regional file and carries no wind variable at all.
