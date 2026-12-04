TITLE|Detection and Classification of Exoplanet Transit Signals in Kepler and TESS Light Curves Using Signal Processing and Machine Learning
AUTHOR|Girinath A|Register No: URK23EC4018|Dept. of Electronics and Communication Engg.|Karunya Institute of Technology and Sciences|Coimbatore, Tamil Nadu, India|girinatha@karunya.edu.in
AUTHOR|Akilan S|Register No: URK23EC1001|Dept. of Electronics and Communication Engg.|Karunya Institute of Technology and Sciences|Coimbatore, Tamil Nadu, India|akilans@karunya.edu.in
AUTHOR|Misham Samuel Daystar|Register No: URK23EC4004|Dept. of Electronics and Communication Engg.|Karunya Institute of Technology and Sciences|Coimbatore, Tamil Nadu, India|mishamsamueldaystar@karunya.edu.in
AUTHOR|Sachin Sarlin K R S|Register No: URK23EC4009|Dept. of Electronics and Communication Engg.|Karunya Institute of Technology and Sciences|Coimbatore, Tamil Nadu, India|sachinsarlin@karunya.edu.in
AUTHOR|Mrs. R. A. Rakhi|Assistant Professor / Faculty Project Guide|Dept. of Electronics and Communication Engg.|Karunya Institute of Technology and Sciences|Coimbatore, Tamil Nadu, India|rakhira@karunya.edu.in
ABSTRACT|Space telescopes such as Kepler and TESS find far more periodic dips in star brightness than people can check by hand, and most of these dips are not planets. In this project we built TransitVet, an open pipeline that takes the light curve of a star, searches it for repeating dips, and gives each signal a calibrated score and a three-way call: keep, drop, or needs a person. We first reproduced the AstroNet convolutional network on Kepler DR24 (accuracy 0.955, ROC-AUC 0.989) and showed that splitting the data by star gives lower, more realistic numbers. Under one strict protocol (split by star, every choice made on validation stars, test stars used once) we compared a threshold rule, gradient boosting, AstroNet, a pretrained Transformer and a Mamba-2 state-space model. The released tool combines gradient boosting, Mamba-2 and the Transformer. On held-out stars it reaches a precision-recall AUC of 0.963 on Kepler (2,373 signals) and 0.950 on TESS (1,000 signals), within the uncertainty of the published ExoMiner++ scores on shared signals. A class-conditional conformal check keeps at least 95% coverage for both classes. An injection-recovery test with 90 synthetic planets shows that the search finds half of them at a signal-to-noise ratio of about 10. We release the code, a web dashboard and scores for 4,408 open TESS signals.
KEYWORDS|Exoplanets, Transit photometry, Kepler, TESS, Deep learning, Gradient boosting, Mamba-2, Transformer, Conformal prediction, Signal processing.

# Introduction

A planet that passes in front of its star blocks a small part of the starlight. The star's brightness, recorded over time as a light curve, then shows a small dip that repeats once every orbit. The Kepler [1] and TESS [2] space telescopes have measured light curves for hundreds of thousands of stars and found tens of thousands of such periodic signals. Only a minority are planets. The rest are eclipsing binary stars, light from a nearby eclipsing star that falls on the same pixels, star spots and pulsation, or instrument noise. Deciding which signals deserve telescope time is called vetting. Done by hand it is slow, and experts do not always agree.

From a signal-processing point of view, vetting is a detection and classification problem on a noisy, gappy time series. The signal of interest is a short, shallow, periodic dip; the noise includes slow trends, correlated noise and other periodic signals. Machine learning has become a standard aid. AstroNet [3] showed that a one-dimensional convolutional network on phase-folded light curves separates Kepler planet candidates from false positives well. Two practical questions still get less attention in the papers we read. First, how much do the reported numbers depend on how the data are split? Second, how should a tool show its uncertainty, when a confident wrong answer wastes telescope time?

To answer these questions, this project makes the following contributions:

- We reproduce AstroNet on Kepler DR24 with its original split by signal and with a stricter split by star.
- We compare five models (a rule, gradient boosting, AstroNet, a pretrained Transformer and Mamba-2) on Kepler and TESS under one protocol.
- We add a class-conditional conformal check that sends signals the models cannot place to a person instead of guessing.
- We test the whole pipeline with synthetic planets, measuring both what the search finds and what the classifier then calls it.
- We release an open web dashboard and scores for 4,408 TESS signals that are still open.

All positive outputs are planet candidates; we make no claim of planet discoveries.

# Related Work

Shallue and Vanderburg [3] introduced the global view (whole orbit) and local view (around the dip) and trained a convolutional network on the Kepler DR24 training set, reaching an accuracy of 0.960. The idea was moved to TESS by Yu et al. [4], and Tey et al. [5] improved it for TESS full-frame images, reporting a precision-recall AUC of 0.965. These models see only the light curve. ExoMiner [6] added the diagnostics a human vetter uses (odd and even transits, secondary eclipses, centroid motion) and was used to validate 301 Kepler planets. ExoMiner++ [7] extends this to TESS 2-minute data and publishes scores for all TESS signals; it is our main external comparison.

Transformers have also been applied to vetting [8]. Mamba-2 [9] is a newer state-space model whose cost grows only linearly with sequence length. In the vetting papers we read, we did not find it applied to folded light curves. Conformal prediction [10], [11] gives prediction sets with a coverage guarantee that does not depend on the model. ExoVeil [12] used it to rank transit detections; we use its class-conditional form to give a separate guarantee for planets and for false signals. Most vetting papers report classifier metrics on catalogue signals only. We also run injections through the full pipeline, because a planet that is found but then called a false alarm is still lost to the user.

# System Methodology and Workflow

Fig. 1 shows the complete pipeline. A user gives a Kepler (KIC) or TESS (TIC) star number. The pipeline downloads the light curve, cleans and detrends it, searches it for periodic dips, and builds two folded views and a set of vetting statistics for each signal. Three models score each signal, a logistic combiner merges their scores, and a verdict and a 95% check are given. The same code runs in the web dashboard and in a batch mode for many stars.

FIG|fig_pipeline.png|full|Complete TransitVet pipeline. The three models feed a logistic combiner. The combined score sets the verdict, and a separate conformal combiner sets the 95% check. The transit fit, dip-timing check and detection chance are display only.

## Cleaning and Detrending

We keep only points with quality flag 0. TESS data are binned to 30 minutes so that Kepler and TESS views have similar sampling. For the search, slow brightness trends are removed with a time-windowed biweight filter (wōtan [13]) with a 1-day window, which acts as a robust low-pass filter. Upward outliers above 5 robust standard deviations are removed; dips are kept.

## Transit Search

Repeating dips are found with the box least squares (BLS) method [14], which fits a box-shaped dip at every trial period from 0.6 days to a third of the data span. A signal must reach a BLS signal-to-noise ratio of at least 7.1. Up to five signals are kept per star, and each is masked before the next search.

## Folded Views and Vetting Statistics

Each signal is folded at its period. As in AstroNet [3], a global view of 2,001 bins covers the whole orbit and a local view of 201 bins covers ±4 transit durations (Fig. 2). From the detrended curve we also compute ten statistics that a human vetter would check: depth and signal-to-noise, odd/even depth difference, a dip at half an orbit (secondary eclipse), a U-versus-V shape ratio, number of dips, period, duration and coverage.

FIG|fig_views.png|col|Global and local views of two Kepler test signals: a planet candidate (top) and a false alarm on a variable star (bottom).

## Star and Pixel Context

For context we add the star radius and the contamination ratio from the TESS Input Catalog, an estimated planet size, and the shift of the light centre during the dip. For TESS stars we also query Gaia DR2 [15] and add 13 numbers about the star and its neighbours, such as how many sources lie within one and two TESS pixels and how deep a dip the brightest neighbour would need to fake the signal. A difference-image check fits the out-of-dip minus in-dip image to find where the dip comes from; it is used as a rule, not as a score input.

# Dataset Description

Table I lists the data. For Kepler we use the Q1–Q17 DR24 signals and labels [16]: planet candidate = 1; astrophysical false positive and non-transiting phenomenon = 0. For TESS we use the TESS Objects of Interest table [17] from the NASA Exoplanet Archive (downloaded 1 November 2026) with 2-minute light curves: confirmed and known planets = 1; false positives and false alarms = 0. Signals still marked as candidates have no final label; we use them only for pretraining and score them separately.

All splits are by star: every signal of a star goes to the same part. Signals on one star share noise and often the same cause (for example, both eclipses of a binary), so a split by signal lets a model learn the star instead of the signal. All 6,910 TESS objects with 2-minute data were processed with no failures.

TABLE|Data Sets and Split by Star
| Set | Signals | Stars | Split (train / val / test) |
|---|---|---|---|
| Kepler DR24 | 15,737 | 9,865 | 11,053 / 2,311 / 2,373 |
| TESS labelled | 2,502 | 2,357 | 1,243 / 259 / 1,000 |
| TESS open (unlabelled) | 4,408 | 4,294 | scored only |

The Kepler test set holds 519 planet candidates and 1,854 false signals on 1,480 stars. The TESS test set holds 542 planets and 458 false signals on 943 stars. TESS uses a 40% test share so that its results have usable error bars.

# Model Architectures

## Compared Models

Table II summarises the models. All settings were chosen on validation stars only.

TABLE|Models Compared
| Model | Input | Main settings |
|---|---|---|
| Threshold rule | depth, SNR, odd/even | 3 limits by grid search |
| Gradient boosting (GB) | statistics + context (+ Gaia on TESS) | histogram GB, up to 500 iterations, 5 seeds |
| AstroNet CNN | both views | as in [3], 9.9 M parameters |
| Patch Transformer | 89 patches of the views | 4 layers, width 128, 0.55 M parameters, masked pretraining |
| Mamba-2 | same 89 patches | 4 bidirectional blocks, width 64, state 32 |

The Transformer cuts the two views into 63 global and 26 local patches. It is first pretrained without labels by hiding 40% of the patches and learning to rebuild them, using 15,456 views from Kepler training signals and open TESS signals. Mamba-2 was written in plain PyTorch in its matrix form; on the released weights it agrees with the step-by-step recurrence to within 2×10⁻¹⁵ in double precision. It has 0.16 M parameters, against 9.9 M for the CNN and 0.55 M for the Transformer. Because a folded light curve has no arrow of time, each block runs in both directions. For TESS, the neural models are trained on Kepler and then fine-tuned on TESS training stars.

## Combined Score and Verdict

Each model's output is calibrated with isotonic regression on validation stars, so that a score of 0.8 means about 8 in 10 such signals are planets. A logistic regression on the three calibrated log-odds (GB, Mamba-2, Transformer) gives the combined score. The verdict is candidate if the score is at least 0.5 and false alarm otherwise. It becomes uncertain if the score is between 0.35 and 0.65, all three models disagree with it, fewer than 3 dips are seen, a second dip appears at the same period, the difference image points to a neighbour, or the single dips do not look alike.

## The 95% Check

We split the validation stars into two halves. Half A fits a second combiner and half B (1,157 Kepler and 129 TESS signals) calibrates it. With class-conditional split conformal prediction at α = 0.05 we set one cut-off per class. For a new signal, "planet" stays in the prediction set if its score passes the planet cut-off, and likewise for "false alarm". If only planet remains the call is keep; if only false alarm remains it is drop; otherwise the signal goes to a person. If new signals behave like the calibration signals, at least 95% of real planets keep "planet" in their set and at least 95% of false signals keep "false alarm". The tool also sends a signal to a person when this call and the combined score disagree.

## Evaluation Metric

The main metric is the area under the precision-recall curve (PR-AUC), which is more informative than ROC-AUC when classes are unbalanced. Uncertainties come from 2,000 bootstrap resamples of test stars. Test stars were scored once, at the end.

# Experimental Results and Performance Evaluation

## Reproducing AstroNet

Under AstroNet's own split by signal (test 1,574 signals), the average of our 10 PyTorch models reaches accuracy 0.955 and ROC-AUC 0.989, against 0.960 and 0.988 in the original paper [3]. Under a split by star with the same proportions, the same setup gives accuracy 0.951, ROC-AUC 0.982 and PR-AUC 0.943 (0.948 under the split by signal). The two test sets differ, so this is not a paired comparison, but the drop is in the direction expected if a split by signal leaks information through shared stars.

## Kepler Results

Table III gives the Kepler test results. Light-curve-only gradient boosting reaches 0.885. Adding star and pixel context lifts it to 0.947. The AstroNet CNN is the best single neural model (0.941). The combined score reaches 0.963 (95% interval 0.945–0.980). At the 0.5 rule it rejects 1,804 of 1,854 false signals and keeps 482 of 519 planet candidates. Fig. 3 shows the precision-recall curves.

TABLE|Kepler Test PR-AUC (2,373 Signals, Split by Star)
| Model | PR-AUC (mean ± s.d.) | 5-model average |
|---|---|---|
| Threshold rule | 0.463 | – |
| GB, light-curve statistics only | 0.885 ± 0.005 | – |
| Transformer, no pretraining | 0.923 ± 0.002 | 0.930 |
| Mamba-2 | 0.926 ± 0.004 | 0.934 |
| Transformer, pretrained | 0.931 ± 0.002 | 0.932 |
| AstroNet CNN | 0.941 ± 0.003 | 0.947 |
| GB with star and pixel context | – | 0.947 |
| **Combined (GB + Mamba-2 + Transformer)** | – | **0.963** |

FIG|fig_pr_curves.png|col|Precision-recall curves on test stars for the three models in the tool and their combination (PR-AUC in brackets). Left: Kepler. Right: TESS.

Replacing Mamba-2 with the CNN in the combiner gives 0.968; the difference is within the bootstrap uncertainty, so we keep the smaller Mamba-2 model. Masked pretraining helps the Transformer most when labels are scarce: with 10% of the labels it gains 0.026 PR-AUC. At every label fraction the CNN stays ahead, so at this data size neither attention nor a state-space model beats the convolutional baseline on Kepler views.

## TESS Results and Transfer from Kepler

Table IV shows that for the neural models, training on Kepler and fine-tuning on TESS beats training on TESS alone, as expected with only 1,243 TESS training signals. Models used unchanged from Kepler are poorly calibrated on TESS (calibration error 0.146 for the CNN); isotonic calibration on TESS validation stars brings this to 0.058.

TABLE|TESS Test PR-AUC (1,000 Signals; Random = 0.542)
| Model | Kepler, unchanged | Fine-tuned | TESS only |
|---|---|---|---|
| GB, light-curve statistics | 0.800 | – | 0.876 |
| AstroNet CNN | 0.835 | 0.858 | 0.822 |
| Transformer, pretrained | 0.819 | 0.842 | 0.795 |
| Mamba-2 | 0.840 | 0.852 | 0.808 |

On TESS, star context does most of the work: planet size and contamination alone lift GB from 0.883 to 0.940, and the 13 Gaia numbers lift it to 0.947. The combined score reaches 0.950 (95% interval 0.933–0.964). With Gaia, false signals rejected at the 0.5 rule rise from 363 to 382 of 458, while planets kept go from 492 to 493 of 542. The difference-image check flags 113 of 458 false signals but only 19 of 542 planets; used as a rule, it moves 19 of the 76 false signals called candidates to uncertain, at the cost of 16 of 493 planet candidates.

## The 95% Check

Table V shows the check on test stars. Coverage meets the 95% target for both classes on both missions. On Kepler the classes are well separated, so almost every signal gets a firm call: 90.6% of keep calls are planet candidates and 98.9% of drop calls are false. On TESS about a third of the signals go to a person, because the classes overlap more and the cut-offs rest on only 129 calibration signals; 95.6% of TESS keep calls are planets. This is the intended behaviour: the tool says when it cannot separate a signal rather than giving a confident answer it cannot back up (Fig. 4).

TABLE|95% Check on Test Stars (α = 0.05)
| Mission | Planet cov. | False cov. | Keep | Drop | Person |
|---|---|---|---|---|---|
| Kepler | 95.8% | 95.3% | 532 | 1,786 | 55 |
| TESS | 98.0% | 96.3% | 387 | 295 | 318 |

FIG|fig_conformal.png|full|Left and centre: conformal-combiner scores of test planets and false signals with the two cut-offs (dashed). Right: share of test signals called keep, needs a person, or drop.

## Comparison with ExoMiner++

ExoMiner++ [7] publishes scores for TESS 2-minute signals. We matched 542 of our 1,000 TESS test signals (347 planets, 195 false signals) by star and period. On these, TransitVet reaches a PR-AUC of 0.968 and ExoMiner++ 0.973; the difference of −0.005 has a bootstrap interval of −0.019 to +0.010, so the two are within the uncertainty. The comparison is not like for like: ExoMiner++ uses the mission's own pixel-level products, while TransitVet starts from light-curve files and catalogues and also scores its own detections.

## Cross-Validation over All Labelled Stars

The test sets above hold 15% of the Kepler stars and 40% of the labelled TESS stars. To use every labelled star once as a test star, we also ran 5-fold cross-validation by star. Stars were shuffled with a fixed seed and cut into five folds. Each fold in turn was the test set; 15% of the remaining stars were validation stars and the rest were training stars. Everything was refitted for each fold on these stars only. On Kepler this meant gradient boosting (5 seeds), masked pretraining and fine-tuning of the Transformer, and Mamba-2, with one seed for each neural model to keep the run to about 7 hours on 4 CPU cores. On TESS it meant gradient boosting with the Gaia numbers (5 seeds) and fine-tuning of both neural models (5 seeds each) from the Kepler-trained weights, which never saw a TESS star. The combiner and the 95% check were refitted on each fold's validation stars. The scores of the five test folds were then pooled. Table VI gives the result.

TABLE|Five-Fold Cross-Validation by Star over All Labelled Signals (PR-AUC Pooled over Test Folds; Coverage of the 95% Check)
| Mission | Signals (stars) | Combined PR-AUC (95% interval) | Per fold | GB | Mamba-2 | Transformer | Planet cov. | False cov. |
|---|---|---|---|---|---|---|---|---|
| Kepler | 15,737 (9,865) | 0.966 (0.960–0.971) | 0.966 ± 0.004 | 0.950 | 0.926 | 0.921 | 95.0% | 94.5% |
| TESS | 2,502 (2,357) | 0.957 (0.949–0.964) | 0.957 ± 0.004 | 0.951 | 0.860 | 0.846 | 96.0% | 95.2% |

Pooled over all labelled stars, the combined score reaches a PR-AUC of 0.966 on Kepler and 0.957 on TESS. This is close to the held-out results (0.963 and 0.950), and the folds vary little (standard deviation 0.004 and 0.004), so the main results do not rest on one lucky split. As on the test sets, the combined score is above every single model, and gradient boosting is the strongest single model. Coverage is 94.5% for Kepler false signals, a little under the 95% target. Split conformal prediction promises 95% on average over calibration sets, and with about 1,105 Kepler calibration signals per fold, a shortfall of under one point is about the spread expected by chance. Under the tool's rule, 3,783 Kepler signals are kept, 11,560 dropped and 394 sent to a person; on TESS the counts are 1,089, 773 and 640. The Kepler Mamba-2 and Transformer columns come from one seed per fold, so they sit slightly below the 5-model averages of Table III.

## Injection-Recovery Test

To measure what the whole pipeline can find, we added synthetic planets to the raw light curves of held-out test stars, using a batman transit model [18], and ran everything unchanged. After leaving out planets with fewer than 3 dips in the data and planets on one giant star, 90 synthetic planets on 18 stars remained. Table VII and Fig. 5 show the result: the search finds half of the planets at an expected signal-to-noise ratio of about 10 and 90% at about 16, and above 15 it found 36 of 37.

TABLE|Injection-Recovery Result
| Expected SNR | Planets | Recovered | Called candidate |
|---|---|---|---|
| below 7.1 | 37 | 2 | 0 |
| 7.1–15 | 16 | 9 | 2 |
| 15–50 | 23 | 22 | 10 |
| 50 and above | 14 | 14 | 4 |

FIG|fig_sensitivity.png|full|Left: share of synthetic planets recovered by the search (blue, logistic fit) and recovered and called candidate (green) against expected signal-to-noise ratio. Right: each synthetic planet by period and size.

The call on a recovered planet depends strongly on the host star. On 7 stars whose own signal is a known planet, 13 of 20 recovered planets were called candidates. On 10 stars whose own signal is a false positive, only 3 of 27 were. All three models scored these low, so the Gaia inputs alone are not the cause; the cause is not yet known [CHECK]. The dashboard therefore warns users to read a false-alarm call on such a star with care, and shows each star's chance of catching planets of 1, 2 and 4 Earth radii.

## Open TESS Signals and the Web Tool

We scored all 4,408 TESS signals that were still open on 1 November 2026 (Fig. 6). The verdicts are 2,013 candidates, 792 uncertain and 1,603 false alarms. 1,304 are strong candidates (score at least 0.5, at least 3 dips, check says keep), and 398 of these have an estimated size under 4 Earth radii. On the 2,502 signals that ExoMiner++ also scores, the two place 72% on the same side of 0.5. We froze these calls on 17 November 2026, and a weekly script compares them with new NASA dispositions as a forward test.

FIG|fig_open_signals.png|col|Combined score against estimated planet size for the open TESS signals, coloured by verdict (636 signals without a size estimate not shown).

The Streamlit dashboard takes a star number and runs the full pipeline with a step-by-step view. It gives a plain-language summary and a report card for each signal, plays each dip as sound for accessibility, and shows the detection chance, upcoming dips and the ExoMiner++ score where one exists. Per signal, inference takes 7 µs for GB and 0.68 ms for the Transformer on a CPU; a whole star takes a few minutes, mostly for download, detrending and search (medians 2.2 min for TESS and 4.9 min for Kepler on one core).

To check the released tool as a user runs it, we analysed 48 held-out test stars from scratch (12 Kepler and 36 TESS, drawn at random and not used in any earlier tool test). All 48 finished without error. Table VIII matches each labelled signal to our signals by period. Of the 43 labelled signals found, the tool made 35 firm calls, 32 of them right, and sent 8 to a person; the combined score reaches a PR-AUC of 0.935 on these 43. The sample is small, so this is a check that the tool behaves as the test-set results predict, not a new measurement.

TABLE|End-to-End Run of the Released Tool on 48 Unseen Test Stars
| Label | Signals | Found | Candidate | Uncertain | False alarm |
|---|---|---|---|---|---|
| Kepler planet cand. | 4 | 3 | 2 | 0 | 1 |
| Kepler false pos. | 15 | 8 | 0 | 1 | 7 |
| TESS planets | 20 | 17 | 13 | 3 | 1 |
| TESS false pos. | 16 | 15 | 1 | 4 | 10 |

# Discussion

The results show that a light, open pipeline can reach PR-AUC values close to a large published system when star context is added, and that a split by star gives more realistic numbers than a split by signal. On TESS, gradient boosting with star context does most of the work; the TESS combiner gives Mamba-2 a weight of only 0.01. Newer architectures (Transformer, Mamba-2) did not beat the CNN at this data size; we ship Mamba-2 for its small size and equal combined performance, not because it is better on its own.

The work has limits. The official labels were made partly with the same evidence our context inputs use (centroid shifts, difference images, planet size), so part of the gain measures agreement with official vetting rather than independent proof. TESS has only 2,502 labelled signals, so its intervals are wide. The search needs three dips and does not cover periods below 0.6 days. The pixel checks cannot resolve neighbours closer than about one pixel (21 arcsec on TESS). Finally, the host-star effect found in the injection test means that planets around some stars may be missed by the score even when the search finds them.

# Conclusion and Future Scope

Under one strict protocol (split by star, choices on validation stars, test stars used once), TransitVet reaches a PR-AUC of 0.963 on Kepler and 0.950 on TESS, within the uncertainty of ExoMiner++ on shared TESS signals. A class-conditional conformal check holds 95% coverage for both classes and tells users which signals it cannot place. An injection-recovery test measures what the search can find and exposes a host-star effect in what the classifier then calls it. In future work we plan to move to Gaia DR3, find the cause of the host-star effect, extend the search to single-dip signals, and grow the forward test as NASA resolves the open signals. The code, dashboard and scores are public at github.com/Girinath11/transitvet and transitvet.streamlit.app.

ACK|We thank our guide and the Department of Electronics and Communication Engineering, Karunya Institute of Technology and Sciences, for their support, and the ExoMiner++ team for publishing their scores. This paper uses data from the Kepler and TESS missions obtained from the MAST archive at the Space Telescope Science Institute; funding for Kepler and TESS is provided by the NASA Science Mission Directorate. It also uses the NASA Exoplanet Archive and ExoFOP, operated by the California Institute of Technology under contract with NASA, and data from the ESA mission Gaia, processed by the Gaia Data Processing and Analysis Consortium. An AI assistant (Claude, Anthropic) was used to help write code and edit the text; the authors checked all code, numbers and text and take full responsibility for the content.

REF|W. J. Borucki et al., "Kepler planet-detection mission: introduction and first results," *Science*, vol. 327, no. 5968, pp. 977–980, 2010.
REF|G. R. Ricker et al., "Transiting Exoplanet Survey Satellite," *J. Astron. Telesc. Instrum. Syst.*, vol. 1, no. 1, p. 014003, 2015.
REF|C. J. Shallue and A. Vanderburg, "Identifying exoplanets with deep learning: A five-planet resonant chain around Kepler-80 and an eighth planet around Kepler-90," *Astron. J.*, vol. 155, no. 2, p. 94, 2018.
REF|L. Yu et al., "Identifying exoplanets with deep learning. III. Automated triage and vetting of TESS candidates," *Astron. J.*, vol. 158, no. 1, p. 25, 2019.
REF|E. Tey et al., "Identifying exoplanets with deep learning. V. Improved light-curve classification for TESS full-frame image observations," *Astron. J.*, vol. 165, no. 3, p. 95, 2023.
REF|H. Valizadegan et al., "ExoMiner: A highly accurate and explainable deep learning classifier that validates 301 new exoplanets," *Astrophys. J.*, vol. 926, no. 2, p. 120, 2022.
REF|H. Valizadegan et al., "ExoMiner++: Enhanced transit classification and a new vetting catalog for 2-minute TESS data," *Astron. J.*, vol. 170, p. 287, 2025.
REF|H. Salinas, K. Pichara, R. Brahm et al., "Distinguishing a planetary transit from false positives: a Transformer-based classification for planetary transit signals," *Mon. Not. R. Astron. Soc.*, vol. 522, no. 3, pp. 3201, 2023.
REF|T. Dao and A. Gu, "Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality," in *Proc. 41st Int. Conf. Machine Learning (ICML)*, PMLR, vol. 235, 2024.
REF|V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005.
REF|J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094–1111, 2018.
REF|P. Priyanshu, "One transit is all you need: Detecting exoplanets through learned stellar behaviour with ExoVeil," arXiv:2606.02778, 2026.
REF|M. Hippke, T. J. David, G. D. Mulders, and R. Heller, "Wōtan: Comprehensive time-series detrending in Python," *Astron. J.*, vol. 158, no. 4, p. 143, 2019.
REF|G. Kovács, S. Zucker, and T. Mazeh, "A box-fitting algorithm in the search for periodic transits," *Astron. Astrophys.*, vol. 391, pp. 369–377, 2002.
REF|Gaia Collaboration, A. G. A. Brown et al., "Gaia Data Release 2: Summary of the contents and survey properties," *Astron. Astrophys.*, vol. 616, p. A1, 2018.
REF|J. L. Coughlin et al., "Planetary candidates observed by Kepler. VII. The first fully uniform catalog based on the entire 48-month data set (Q1–Q17 DR24)," *Astrophys. J. Suppl. Ser.*, vol. 224, no. 1, p. 12, 2016.
REF|N. M. Guerrero et al., "The TESS objects of interest catalog from the TESS prime mission," *Astrophys. J. Suppl. Ser.*, vol. 254, no. 2, p. 39, 2021.
REF|L. Kreidberg, "batman: BAsic Transit Model cAlculatioN in Python," *Publ. Astron. Soc. Pac.*, vol. 127, no. 957, pp. 1161–1165, 2015.
