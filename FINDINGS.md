# Data quality findings — FPA-FOD, Hawaii

Profiling the federal wildfire database before modelling. Raw output in
`outputs/fpa_fod_profile.txt`; this is the summary and the recommendations
that follow from it.

Source: FPA-FOD 7th edition (`RDS-2013-0009.7`), 2,661,383 national records,
1992–2024, 39 columns. Hawaii: 15,553 records.

---

## 1. Hawaii's reporting collapses after 2020

| year | national | Hawaii | Hawaii share |
|---|---|---|---|
| 2018 | 81,733 | 634 | 0.78% |
| 2019 | 64,712 | 874 | 1.35% |
| 2020 | 74,530 | 924 | 1.24% |
| **2021** | 77,142 | **17** | **0.02%** |
| 2022 | 97,437 | 23 | 0.02% |
| 2023 | 87,084 | 11 | 0.01% |
| 2024 | 87,708 | 11 | 0.01% |

National reporting is stable across the transition; Hawaii's contribution
falls by 98%. The State/County & Local agency filed 13,998 Hawaii records for
2003–2020 and 28 for 2021–2024.

This is a reporting gap, not a quiet fire period. It is also worse than simple
absence: the handful of post-2020 records that survive are the *large* fires,
so what remains is a biased sample. Training on it would teach a model that
every ignition is catastrophic.

**Consequence:** the study period ends at 2020. Splits are train 2003–2014,
calibrate 2015–2016, test 2017–2020.

**Recommendation:** any risk model built on this source cannot be validated
against events after 2020, including the August 2023 fires. Restoring
state-to-federal reporting, or substituting the state's own incident records,
is the highest-value data improvement available.

---

## 2. Cause is missing on 97–99.9% of Hawaii records

| island | records 2003–2020 | cause missing |
|---|---|---|
| Oʻahu | 8,541 | **99.9%** |
| Maui | 1,505 | 99.3% |
| Hawaiʻi | 2,307 | 97.5% |
| Kauaʻi | 1,673 | 99.5% |

It is agency-driven, not random. On Oʻahu:

| reporting agency | records | cause missing |
|---|---|---|
| ST/C&L | 8,512 | 100% |
| IA | 19 | 100% |
| DOD | 5 | 100% |
| NPS | 2 | 0% |
| FWS | 3 | 0% |

State/County & Local files 98% of Oʻahu's records and records a cause on
essentially none of them. Federal agencies record cause on all of theirs but
file almost nothing.

**Consequence:** cause is unusable as a model feature.

**Recommendation, and the one that matters most to a utility:**
powerline-associated ignitions cannot be distinguished from any other kind in
the federal record for Hawaii. The question a utility most needs answered —
*which ignitions involved our equipment* — cannot be answered from this source
at all. Internal outage and equipment-failure records are the only route to it.

---

## 3. DISCOVERY_DATE is a Julian day number

Stored as `2448655.5`, not `1992-02-03`. Parsing it as a date string fails
silently and misplaces every label. Converted with `origin="julian"` and
asserted against the file's own `FIRE_YEAR` and `DISCOVERY_DOY`: 100% match on
all 15,553 Hawaii rows. The loader raises rather than proceeding if that check
ever fails.

---

## 4. Coordinate precision is tolerable at 1 km, not below

Oʻahu, 2003–2020: 8,541 records across 5,430 unique coordinates. **49.8% share
a coordinate with another record**, but the worst single coordinate holds only
35 fires and the top ten hold 3.2% of all records.

That pattern indicates widespread low-precision rounding rather than a few
centroid sinks. At a 1 km grid the effect is absorbed; at 100 m it would not
be, and the repeated points would create phantom hotspots.

---

## 5. Island selection

| island | records 2003–2020 | median/yr |
|---|---|---|
| **Oʻahu** | **8,541** | 372 |
| Hawaiʻi | 2,307 | 122 |
| Kauaʻi | 1,673 | 93 |
| Maui | 1,505 | 41 |

Oʻahu carries 5.7× Maui's records and is Hawaiian Electric's own service
territory. Modelling Oʻahu.

---

## 6. Limitations introduced by this analysis

- **Land mask is approximate.** A hand-drawn coastline polygon yields
  ~1,895 km² against Oʻahu's true ~1,545 km², because it cuts across Pearl
  Harbor and Kāneʻohe Bay rather than tracing them. It is therefore ~23%
  generous and deflates the base rate accordingly. 97.8% of fires fall inside
  it. Replace with a Hawaii Statewide GIS coastline for production.
- **Weather is 9 km reanalysis**, not 1 km. On an island whose leeward and
  windward sides differ enormously over a few kilometres, this cannot resolve
  the gradient that most controls fire risk. Quantifying its cost is the next
  experiment.

---

## 7. Ignition on Oʻahu is spatial before it is meteorological

The first real-data run, using weather features alone, scored **BSS ≈ 0** — no
better than predicting the island-wide average every day. The cause was not a
bug:

| | |
|---|---|
| cells that never record an ignition | **64%** (1,204 of 1,895) |
| share of ignitions in the top 1% of cells | 22% |
| share in the top 5% | **57%** |
| share in the top 10% | 76% |
| most ignitions in a single 1 km cell | 221 |
| seasonal peak-to-trough (monthly) | 4.5× |

The spatial signal dwarfs the temporal one, and the model had almost no
spatial features. Because the weather is 9 km reanalysis, all ~76 cells inside
one box share an identical daily series — the model was structurally unable to
distinguish a roadside hotspot from the ridge beside it.

Adding a per-cell historical ignition rate (empirical-Bayes smoothed, computed
from **training years only**, with a nearest-neighbour average so quiet cells
inherit from busy ones) moved BSS from −0.0002 to +0.0018 and lifted AUC to
0.903.

**Why this is the headline recommendation.** Hawaii's ignitions are
overwhelmingly human-caused, so *where people are* outweighs *what the weather
is doing*. Combined with finding #2 — that cause is missing on 99.9% of
records — the implication for a utility is direct:

> The variable that would most improve this model is not better weather data.
> It is knowing **which ignitions involved utility equipment, and where**, and
> that information exists only in internal outage and equipment-failure
> records.

## 8. What the model achieves, and what the metrics mean

Final test-period results (2017–2020, 2.77M cell-days, 1,623 ignitions):

| metric | value | reading |
|---|---|---|
| AUC | 0.903 | orders days well |
| lift, top 1% of cell-days | 15.1× | real concentration of risk |
| PR-AUC vs base rate | 10.1× | real precision above chance |
| ECE | 1.3e-04 | probabilities on the right scale (base rate 6.2e-04) |
| BSS | +0.0018 | small in absolute terms, see below |

**The uncorrected model has the identical AUC of 0.903** — prior correction is
monotonic and cannot reorder anything — yet scores BSS −0.813 and would
de-energize a circuit 260 days a year instead of 27.

A small BSS at a 6.2e-04 base rate is expected: the Brier score is dominated by
irreducible variance when 99.94% of outcomes are zero. Model capacity was ruled
out as the cause — raising it made things worse (0.0018 → 0.0005 → 0.0004 at
150 → 400 → 800 trees).
