# TransitVet

**Website:** https://girinath11.github.io/transitvet/ · **Live dashboard:** https://transitvet.streamlit.app/ (nothing to install)

TransitVet looks at a star's brightness over time (its **light curve**), finds small dips that repeat, and scores how likely each dip is a **planet candidate**. A candidate still needs follow-up by astronomers: TransitVet never confirms a planet.

## Install and run

**Windows:** double-click `install_windows.bat` once. It creates a private Python environment, installs everything and runs the tests. After that, double-click `run_dashboard.bat`. You need Python 3.11 to 3.13 from python.org, with "Add python.exe to PATH" ticked.

**Linux / macOS:** `bash install.sh`, then `. .venv/bin/activate && streamlit run app.py`.

**Docker:** `docker build -t transitvet .` then `docker run -p 8501:8501 transitvet`. The build runs the tests.

The dashboard opens at http://localhost:8501. The models are in `transitvet/models/`. Any model file too big for normal GitHub storage is published as a release download; the first run fetches it automatically and checks its SHA-256 checksum (`python -m transitvet.fetch_models` does it by hand).

The four example stars on the dashboard open from saved runs of the full analysis (`transitvet/examples/`, made with `python -m transitvet.examples`), so they show in about 15 seconds; "Run it live" repeats the whole analysis. Each signal also has a **Share this result** button that saves a one-page image of its verdict and report card.

## Command line (many stars)

```bash
python -m transitvet run "TIC 1333933" "KIC 11442793"
python -m transitvet run --file stars.txt --out results --workers 4
python -m transitvet test            # automated tests (add --network for the MAST download tests)
```

What a batch run does:

- **Parallel:** one star per worker. Each worker loads the models once.
- **Resumable:** stars that already have a result in `results/stars/` are skipped, so you can re-run the same command after a crash or a stop.
- **Time limit:** each star gets `--timeout` seconds (default 1800). A star that runs over is recorded as an error, and the run carries on.
- **Retries:** downloads are retried with back-off.
- **Logged:** `results/run.log`, with failures in `results/errors.csv`.
- **Outputs:** `results/summary.csv` has one row per signal, ranked by score. `results/run_manifest.json` records the settings, model versions and timing.
- **Pixel check:** on by default. Use `--no-pixel` to skip it. The camera images are deleted after use unless you give `--keep-downloads`.

From Python:

```python
from transitvet import pipeline as P
scorer = P.Scorer()
segs, meta = P.load_star('KIC 11442793')          # or 'TIC 261136679', or a plain number + mission
meta['_pixel'] = True                             # optional pixel-level check
result = P.run(segs, meta, scorer)
print(P.summary_table(result))
```

## Tests

There are 32 automated tests in `tests/`, and they cover every step:

- cleaning and loading
- the dip search, including two planets, pure noise and an eclipsing binary
- the folded views and check numbers
- model loading and determinism
- the verdict and trust-check rules
- the transit fit, the planner and the light-position check
- the pixel check
- a full offline run on a real TESS star (TIC 1333933, stored in `tests/data/`)
- the live pipeline view: it receives every stage in order and does not change the results

The tests already caught one real bug, which is now fixed: when an eclipsing binary's second dip was found at half the period, the eclipsing-binary warning was missed.

## What it does (one star)

| Step | What happens | Signal-processing idea |
|---|---|---|
| 1. Load | Light curve from NASA's MAST archive (Kepler long cadence; TESS 2-minute, averaged to 30 min), or an uploaded FITS / CSV file | sampling, resampling |
| 2. Clean | Keep good-quality points; each segment normalised; upward spikes removed | outlier rejection |
| 3. Detrend | Biweight filter (for the search) and a spline fit, the standard Kepler method (for the model inputs) | high-pass filtering |
| 4. Search | Box Least Squares (BLS) finds the strongest repeating dip, removes it, searches again (up to 5 signals, orbits up to 500 days, SNR ≥ 7.1, at least 3 dips) | matched filtering |
| 5. Fold | Whole-orbit view (2001 bins) and zoomed dip view (201 bins), plus check numbers (odd/even dips, dip at half phase, shape) | coherent averaging |
| 6. Score | Gradient boosting (with light-position, size and crowding checks), Mamba-2, Transformer, and a combined score | detection / classification, data fusion |
| 7. Verdict | candidate / false alarm / uncertain | thresholding |

**New checks (3 Nov 2026):**
- *Light-position check*: each file records where the star's light falls on the camera. If that spot moves during the dip, the dip may come from a nearby star.
- *Planet size*: dip depth plus the star's radius from the TESS Input Catalog gives the object's size; more than 2 Jupiters is almost surely a star.
- *Crowding*: how much light in the aperture comes from neighbouring stars (TESS Input Catalog).
- *Transit fit* (batman): sharper period, planet size with an error bar, V-shape check, and the star density implied by the dip.
- *Official lists*: each signal is matched against the Kepler KOI and TESS TOI tables (display only, never used in the score).
- *Next dips*: predicted times with a rough ± error.
- *NASA second opinion*: for TESS signals in the published ExoMiner++ catalogue (NASA Ames, sectors 1-67), its score is shown next to ours. On 542 shared test signals: ExoMiner++ PR-AUC 0.973, TransitVet 0.968 (no clear difference), average of both 0.982. See `validation/EXOMINER_COMPARISON.md`.

**Added 7 Dec 2026, later (closing the holes):**
- *Hot-star 95% check*: validation stars held only 5 hot-star planets, so the shared check kept 84.1% of hot-star planets on test. The TESS stack was refitted 5 times on train+validation stars (`validation/holes_dec7/xfit.py`), giving out-of-fold scores for 1,502 signals (47 hot-star planets). The planet side of the check is now star-aware on these scores; the false-alarm side stays cross-conformal. Test: planets kept 98.3% (hot stars 93.2%), false alarms 95.9%, 262 of 1,000 to a person, 9 planets wrongly dropped (17 before).
- *Search*: few-dip signals whose single dips do not look alike no longer use up the 5 signal slots or stop the search. Kepler-910 b (2.36 d, 0.82 Earth radii) is now found (BLS SNR 22.9); four ~370-day artefacts had ended the search before.
- *Tested and not adopted*: BLS + TLS together (44 vs 41 of 160 injected planets at a 10% false-alarm rate, within chance); stronger star-blind training (host-bias index 0.80 to 0.60 costs test PR-AUC 0.957 to 0.900, `paper/figures/fig_tradeoff.png`); a temperature-dependent threshold fitted on validation stars alone (too few hot-star planets).

**Added 7 Dec 2026 (models v5, TESS):**
- *Gaia DR3*: the TESS gradient-boosting model now reads Gaia DR3 instead of DR2 (adds RUWE, image-shape scores, the non-single-star flag, an RV-scatter test and the variability flag). Chosen by 5-fold cross-validation on non-test stars (0.950 vs 0.945); on test stars the gradient-boosting PR-AUC is 0.957 vs 0.948 (paired bootstrap difference +0.009, 95% interval 0.002 to 0.016), combined score 0.961. Honest caveat: the host-bias index on twin tests rose (0.74 to 0.80), so the star-blind second opinion matters more.
- *Steadier 95% check (TESS)*: class-conditional cross-conformal prediction (Vovk 2015) over 5 folds of validation stars replaces the half split. On test stars it keeps 96.9% of planets and 95.9% of false alarms and sends 225 of 1,000 signals to a person; across 20 random fold draws that number stays at 216-245, against 67-542 for 20 random half splits. The theoretical guarantee of cross-conformal is a little weaker than split conformal; the measured coverage is above 95%.

**Added 17 Nov 2026:**
- *Gaia numbers (TESS)*: the TESS gradient-boosting model also reads Gaia DR2 data about the star (wobble, radial-velocity scatter) and its neighbours within 42 arcsec. On 1,000 test signals at the 0.5 rule it catches 382 of 458 false alarms (363 before) and keeps 493 of 542 planets (492 before). The PR-AUC gain of +0.004 is within the uncertainty. "Needs a human" drops from 508 to 318. See `validation/GAIA.md`.
- *Open TESS signals, ranked*: all 4,408 TOIs still open on ExoFOP were scored. The list is on the website and in `validation/unlabelled_tess_scores.csv` (see `validation/UNLABELLED_TESS.md`).
- *Dip timing (TTVs)*: each dip is timed with a trapezoid fit. When the times wander from a fixed clock (at least 4 dips, scatter at least 3 times the errors, at least 5 sigma), the report card says so. Odd/even differences are then not counted against the signal. This is display only and does not change the score.
- *Up to 5 signals per star*, and orbits up to 500 days (a third of the data span).
- *Single dips look alike*: for signals with 6 dips or fewer, at least 3 single dips must look like the typical one, or a candidate becomes uncertain. Tested on 271 held-out few-dip signals; see `validation/DIPS_ALIKE.md`.
- *Forward check*: every Monday, `scripts/forward_check.py` (GitHub Actions) compares our frozen calls on the open TOIs with NASA's latest TOI table and writes `docs/forward.json`, which the website shows.
- *Links into the dashboard*: `https://transitvet.streamlit.app/?star=TIC+219508169` opens that star at once. The website's candidate list uses it.
- *9 example stars* with saved runs, covering a timing-variation system, eclipsing binaries, a blend and open TOIs.
- *Paper*: full draft in `paper/PAPER.md`, figures (pipeline diagram included) in `paper/figures/`.
- *Easier results*: an "In short" summary in plain words, a top-down view of the system (orbit sizes to scale with each other), and each dip played as sound.
- *Open TESS candidates tab* in the dashboard: filter, search, click a TIC to analyse it, and see the forward check.
- *Faster repeat runs*: the dashboard keeps the last 40 live runs on the server. A star someone already analysed with the same code and models opens at once.

**Added 4 Nov 2026:**
- *Trust check (95% guarantee)*: each signal gets one of three calls: **keep** (a false alarm is ruled out), **drop** (a planet is ruled out) or **needs a human**. The thresholds come from split conformal prediction, fitted on half of the validation stars, so that at least 95% of real planets are never dropped and at least 95% of real false alarms are never kept. If this call and the score point different ways (for example keep, but a score below 0.5), the signal goes to "needs a human". On test stars: Kepler 96.3% / 97.3%, TESS 98.0% / 96.3%. On TESS 318 of 1,000 test signals go to "needs a human" (508 before the Gaia numbers were added). Change the level with the environment variable `TV_CONFORMAL_ALPHA` (0.05, 0.10 or 0.20). See `validation/GUARANTEE_AND_PLANNER.md`.
- *Follow-up planner*: set your site and telescope in the sidebar. For each signal the app lists the next dips that happen at night with the star above 30°, and the expected signal-to-noise for your telescope (photon noise, scintillation, a 500 ppm ground floor): clear (SNR ≥ 7), marginal (4-7) or too faint. The Batch tab builds one observing plan for all candidates. These are planning estimates; weather, the moon and comparison stars also matter.

- *Pixel check (difference images)*: downloads the camera images (Target Pixel Files) and checks which pixels get darker during the dip. If the dip comes from more than 10 arcsec away at more than 5 sigma, the tool warns, names the closest catalogue star to the dip's source and turns a "candidate" into "uncertain". On 1,000 TESS test signals it flagged 25% of false alarms and 3.5% of planets, and cut the false alarms wrongly called candidates from 82 to 65. This is TESS only; it is not validated on Kepler yet. See `validation/PIXEL_CHECK.md`.

**Main score:** the *combined score*, a logistic regression on the log-odds of gradient boosting (now with the new checks), a Mamba-2 state-space model and the Transformer, fitted on validation stars. The AstroNet CNN is kept in the study as the reproduced baseline (see `validation/NEW_MODELS.md`).
Held-out test (PR-AUC): Kepler 0.963 (Mamba-2 alone 0.934; the earlier set with the AstroNet CNN reached 0.968), TESS 0.950 (0.946 before the Gaia numbers; best single model before 0.883). Details in `validation/IMPROVEMENTS.md` and `validation/GAIA.md`. 5-fold cross-validation by star over every labelled star gives 0.966 on Kepler and 0.957 on TESS (`validation/cross_validation/`).
**Verdict rule:** candidate if the combined score is at least 0.5, false alarm if below; *uncertain* if it is between 0.35 and 0.65, if all three single models disagree with it, if fewer than 3 dips were seen, or if a second separate dip shows up at the same period. Warnings (odd/even difference, dip at half phase, light moving, too big, V-shape, density mismatch) are shown in a report card but do not change the verdict.

## Outputs
- Table per signal: verdict, the three scores, period, duration, depth, BLS SNR, check numbers, warnings. Download as CSV.
- Plots: detrended light curve with the dips marked, BLS periodogram, folded views.
- Run manifest (JSON): time, settings, model versions and library versions, so a run can be repeated.

## Batch
Paste many star IDs, or upload several FITS/CSV files or a ZIP. You get one combined table ranked by score.

**Try the upload:** `examples/upload/` has 10 ready CSV files (9 real Kepler/TESS stars and 1 with a fake planet) and an answer key. Put a KIC or TIC number in a file's name and the upload gets the same star checks as a star-ID run.

**Upload formats.** FITS light-curve files from MAST (also `.fits.gz`; MAST file names such as `kplr003847138-…_llc.fits` give the star), and text tables (`.csv`, `.txt`, `.dat`, `.tsv`): comma, semicolon, tab or space separated (aligned columns too), with or without a header line (also `# time flux`), decimal commas, text cells such as `--`. Time may be BKJD/BTJD, full BJD/JD or MJD; flux may be in any unit, normalised, in magnitudes, or a change around 0 (ppm, ppt or fraction). The mission is worked out from the file (cadence and dates) unless you choose it, and short-cadence data are averaged to 30 min as in training. No star number in the name? Type it in the *Star number* box: without it the star's size, crowding and neighbours are missing, and TESS scores get much less reliable.

## Known limits
- A nearby eclipsing star closer than about half a pixel (10 arcsec on TESS) cannot be separated by the pixel check, and a third of dips are too faint to measure in the pixels.
- TESS has far fewer labelled examples; TESS scores are less reliable (E4/E5).
- The BLS search can lock onto half or double the true period, or onto instrument artefacts; check the plots.
- Periods shorter than 0.6 days are not searched. If the same period comes back in a later search, the search stops for that star: a dip in the same place is a leftover and is dropped; a separate dip elsewhere in the orbit is reported as an eclipsing-binary warning.
- Speed: a Kepler star (4 years of data) takes a few minutes, mostly the BLS search; a TESS star with a few sectors takes under a minute, one with many sectors a few minutes.
- Names like "Kepler-90" need the MAST name resolver; KIC / TIC numbers always work.

## Where the models come from
`build_models.py` builds them from the experiment code: Kepler models trained on 70% of Kepler DR24 stars (split by star), TESS models fine-tuned on 50% of labelled TESS stars; calibrators fitted on the validation stars only. See `transitvet-data/results/` for the experiments.

## Test on 50 held-out stars
See `validation/VALIDATION.md`. In short: Kepler planet candidates were found 16 of 18 times and 13 of those 16 were called candidate; TESS confirmed or known planets 11 of 11 called candidate. Weak spot: TESS false positives, where only 3 of 10 were called false alarm (5 candidate, 2 uncertain).


## Website source

`docs/index.html` is the published website (GitHub Pages). It is built from `website-src/` with `python build_space.py` (background images: `python make_space.py`; they are computer-generated, not telescope photos).

## Licence

MIT, see `LICENSE`.
