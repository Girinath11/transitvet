# Rewrite pass 1: new title, abstract, introduction, related work; reworded Section 3.1-3.7.
# Goal: the journal must not repeat the conference paper's wording.
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'manuscript_journal.md')
s = open(P, encoding='utf-8').read()

def rep(old, new):
    global s
    assert s.count(old) == 1, ('not unique/missing', s.count(old), old[:80])
    s = s.replace(old, new)

# ---- top block: front matter .. Related work
top_end = s.index('# 3 Data and pipeline')
s = '''---
title: "When Can a Transit Vetter Be Trusted? Conformal Uncertainty, Star-Blind Training and Whitened Matched Filtering for Kepler and TESS"
short: "When Can a Transit Vetter Be Trusted?"
author:
  - "Girinath A, Sachin Sarlin K R S, Akilan S, Misham Samuel Daystar, and R. A. Rakhi"
  - "Department of Electronics and Communication Engineering, Karunya Institute of Technology and Sciences, Coimbatore, India [CHECK affiliation wording and emails]"
date: "Manuscript draft, 8 December 2026"
---

# Abstract

A high score from an automatic exoplanet vetter is only useful if one knows when to believe it. We study this question on Kepler DR24 and on labelled TESS objects of interest with an open detection-and-vetting system built around three learned scorers (gradient-boosted trees on diagnostic features, a masked-pretrained patch Transformer and a bidirectional Mamba-2 network) and a logistic fusion stage. All design choices are made on validation stars, and each test star is scored once. The fused score attains a precision-recall AUC of 0.963 on Kepler and 0.961 on TESS. We then examine three sources of misplaced trust. First, uncertainty: a class-conditional conformal layer, made stable by cross-conformal calibration and temperature-aware by cross-fitting the whole stack, keeps 98.3 per cent of TESS test planets, 93.2 per cent on hot stars against 84.1 per cent for a pooled rule, and passes the rest to a human. Second, host-star shortcuts: synthetic planets injected end to end are judged by the star they sit on; training on counterfactual twin pairs, one star carrying either a planet-shaped or a binary-shaped dip, lowers a host-bias index from 0.72 to 0.60, at a measured cost in accuracy. Third, the detector: an autoregressive whitened matched filter with CFAR normalisation equals box least squares at a fixed false-alarm rate while making its threshold far more meaningful. Code, models and frozen scores for 4,408 unresolved TESS signals are released.

**Keywords:** exoplanet vetting; uncertainty quantification; conformal prediction; matched filtering; shortcut learning; Kepler; TESS

# 1 Introduction

The Kepler [Borucki et al. 2010] and TESS (Ricker et al. 2015) surveys turn starlight into time series in which a transiting planet appears as a shallow, periodic, box-like dip. The detection stage is a classic signal-processing problem, and it is tuned to miss little, so it passes on many more periodic dips than there are planets. Grazing and blended eclipsing binaries, spotted or pulsating stars and spacecraft systematics all imitate a transit. Sorting these impostors from planets, known as vetting, is now commonly assisted by learned classifiers.

Since AstroNet (Shallue & Vanderburg 2018), such classifiers have been extended to TESS (Yu et al. 2019; Tey et al. 2023), given richer diagnostics (ExoMiner, Valizadegan et al. 2022; ExoMiner++, Valizadegan et al. 2025) and given attention layers (Salinas et al. 2023). Their headline figure is an area under a curve on held-out catalogue signals. That number says little about an individual call. A follow-up observer needs to know three further things: whether the score's uncertainty is reported honestly, whether the score reacts to the dip or to the star around it, and whether the detector's threshold means the same thing on every star. This paper asks those three questions of one complete, open system.

The work makes the following contributions.

1. **A leakage-free benchmark of five scorers.** A rule, gradient boosting, a reproduced AstroNet, a pretrained patch Transformer and Mamba-2 are compared on both missions with stars, not signals, as the unit of splitting (Sections 4 and 5).
2. **A trustworthy reject option.** Conformal prediction with two refinements, cross-conformal calibration for stability and cross-fitted, temperature-grouped scores for hot stars, decides when the system should abstain (Sections 3.6, 5.5, 5.9 and 5.12).
3. **End-to-end injection and a host-bias measure.** Synthetic transits pass through search and vetting together; a rank statistic, the host-bias index, quantifies how much a call depends on the host (Sections 6 and 3.10).
4. **Counterfactual twin training** that targets that dependence directly, with its accuracy trade-off mapped (Sections 3.10 and 5.11).
5. **A detection-theoretic search** (autoregressive whitening, matched filter, CFAR) compared with BLS at equal false-alarm rate (Sections 3.9 and 5.10).
6. **Released software and a forward test** on 4,408 unresolved TESS objects of interest (TOIs) (Sections 7 and 8).

Throughout, a positive output is a planet candidate and not a discovery. Because conformal methods have already been used for transit detection (ExoVeil; Priyanshu 2026), we do not claim priority for that idea.

# 2 Related work

**Learned vetters.** Folded global and local views fed to a convolutional network began with Shallue & Vanderburg (2018) and were then applied to K2 (Dattilo et al. 2019) and to TESS (Yu et al. 2019; Tey et al. 2023). ExoMiner (Valizadegan et al. 2022) gives a network the same diagnostic tests a human expert reads; its successor ExoMiner++ (Valizadegan et al. 2025) covers TESS 2-minute data and serves as our external reference. Attention-based vetting has been tried (Salinas et al. 2023), whereas we found no published use of Mamba-2 (Dao & Gu 2024) on folded transit views.

**Reliability.** Conformal prediction (Vovk et al. 2005; Lei et al. 2018) produces label sets whose coverage holds for any underlying model; ExoVeil (Priyanshu 2026) ranks transit detections with it. Training on injected planets and eclipsing binaries is established (Chaushev et al. 2019; Olmschenk et al. 2021), but evaluations usually stop at catalogue metrics. Measuring the classifier after the search, on planets injected into raw data, shows losses that catalogue tests cannot see.

''' + s[top_end:]

# ---- 3.1
rep('The Kepler test set holds 519 planet candidates and 1,854 false signals on 1,480 stars. The TESS test set holds 542 planets and 458 false signals on 943 stars, so a random score would reach a PR-AUC of 0.54 there.',
    'Held-out Kepler stars (1,480) contribute 519 candidates and 1,854 non-planets; held-out TESS stars (943) contribute 542 planets and 458 non-planets, which puts the chance-level PR-AUC on TESS at 0.54.')
# ---- 3.2
rep('Figure 1 shows the pipeline.', 'The processing chain is drawn in Figure 1.')
rep('![The TransitVet pipeline. The three models feed a logistic combiner. The combined score sets the verdict, and a separate conformal combiner sets the 95 per cent check. The transit fit, the dip-timing check and the detection chance are shown to the user but do not change the score.]',
    '![Processing chain. Three scorers are fused by logistic regression; the fused score drives the verdict, while a second, conformally calibrated fusion drives the reject option. Transit fit, timing check and detection chance are reported but never alter the score.]')
rep('1. **Cleaning.** We keep points with quality flag 0. TESS sectors are binned to 30 minutes before detrending, so Kepler and TESS views have similar sampling.',
    '1. **Cleaning.** Only cadences with a zero quality flag are used, and TESS data are averaged into 30-minute bins so that both missions share one sampling rate.')
rep('2. **Detrending.** For the search we use a time-windowed biweight filter (wōtan; Hippke et al. 2019) with a 1-day window. Upward outliers above 5 robust standard deviations are removed; dips are kept. For the folded views we use the piecewise spline of AstroNet, so that our views match its inputs.',
    '2. **Detrending.** Before searching, stellar and instrumental trends are divided out by a robust biweight smoother with a 1-day window (wōtan; Hippke et al. 2019); only positive excursions beyond 5 robust standard deviations are clipped, so transits survive. The folded views instead use AstroNet\'s piecewise spline, which keeps them identical to that model\'s inputs.')
rep('3. **Search.** Box least squares (BLS; Kovács et al. 2002) from 0.6 d to a third of the data span (at most 500 d). A signal needs a BLS signal-to-noise ratio of at least 7.1. Up to five signals are kept per star, and each is masked before the next search. If every second dip is empty, the period is doubled.',
    '3. **Search.** A box least squares periodogram (BLS; Kovács et al. 2002) scans periods between 0.6 d and one third of the baseline, capped at 500 d, and accepts peaks with signal-to-noise ratio 7.1 or more. The search is iterated, masking each accepted signal, until five are found; a period whose alternate dips are empty is doubled.')
rep('4. **Folded views.** As in AstroNet, each signal gives a global view of 2,001 bins over the whole orbit and a local view of 201 bins spanning ±4 transit durations (Figure 2).',
    '4. **Folded views.** Following AstroNet, every signal is folded into a 2,001-bin view of the full orbit and a 201-bin close-up covering four durations either side of mid-transit (Figure 2).')
rep('![Global and local views of two Kepler test signals: a planet candidate (top) and a false alarm on a strongly variable star (bottom). These two views are the input to the CNN, the Transformer and Mamba-2.]',
    '![Full-orbit and close-up views for two held-out Kepler signals: a planet candidate (top) and a non-planet on a strongly variable star (bottom). The sequence models read exactly these two inputs.]')
# ---- 3.3
rep('From the detrended light curve we compute ten statistics that a human vetter would look at:',
    'Ten diagnostics that an expert would inspect are measured on the detrended series:')
rep('- depth and significance of a dip at half an orbit (secondary eclipse)',
    '- strength of any occultation-like dip at phase 0.5')
rep('Heavy-tailed statistics are passed through a signed logarithm. A further check measures whether each single dip looks like the median dip (Section 3.7).',
    'A signed logarithm tames the heavy-tailed ones. Section 3.7 adds a test of whether individual dips resemble the median dip.')
# ---- 3.5
rep('**Table 2.** The models. All neural models read the same two views. Settings were chosen on validation stars only.',
    '**Table 2.** Scorers compared. The three sequence models share the two folded views, and every hyperparameter was fixed using validation stars.')
rep('**TESS training.** The neural models are trained on Kepler and fine-tuned on TESS training stars. GB is trained on TESS training stars directly.',
    '**Transfer to TESS.** Sequence models start from their Kepler weights and are fine-tuned on TESS training stars; the tree model is fitted on TESS from scratch.')
rep('**Mamba-2 implementation.** We wrote Mamba-2 in plain PyTorch using its matrix ("state-space duality") form. On the released weights it agrees with the step-by-step recurrence to within 2×10⁻¹⁵ in double precision. It has 0.16 M parameters, against 9.9 M for the AstroNet CNN and 0.55 M for the Transformer. Because a folded light curve has no arrow of time, each block runs in both directions.',
    '**Mamba-2 implementation.** Our plain-PyTorch implementation uses the matrix (state-space duality) form; checked against the sequential recurrence on the shipped weights, the two differ by at most 2×10⁻¹⁵ in float64. With 0.16 M weights it is 60 times smaller than the CNN (9.9 M) and about a third of the Transformer (0.55 M). A phase-folded curve has no preferred direction, so each block scans forwards and backwards.')
# ---- 3.6
rep('Each model\'s output is calibrated with isotonic regression on validation stars. The combined score is a logistic regression on the three models\' log-odds (GB, Mamba-2 and Transformer), also fitted on validation stars. The fitted weights are',
    'Isotonic regression on validation stars maps each scorer to a probability for display. Fusion is a logistic regression whose inputs are the log-odds of GB, Mamba-2 and the Transformer, again fitted on validation stars; its coefficients are')
rep('On TESS the combined score therefore rests almost entirely on gradient boosting.',
    'With so few TESS labels, the fused TESS score is in effect the tree model.')
rep('For the coverage check we split the validation stars in two halves by star. Half A fits a second combiner; half B (1,157 Kepler and 129 TESS signals) calibrates it.',
    'The reject option needs its own data. Validation stars are divided by star into a fitting part, used for a separate fusion model, and a calibration part of 1,157 Kepler and 129 TESS signals.')
rep('If both or neither remain, the signal goes to a person.', 'A set holding both labels, or none, means abstention and a human look.')
# ---- 3.7
rep('The verdict is **candidate** if the combined score is at least 0.5 and **false alarm** otherwise. It becomes **uncertain** in any of these cases:',
    'A fused score of 0.5 or more gives the verdict **candidate**; anything lower gives **false alarm**. The verdict is overridden to **uncertain** when any of the following holds:')
rep('- the score is between 0.35 and 0.65', '- the fused score falls in [0.35, 0.65]')
rep('- fewer than 3 dips are seen', '- the data contain under three transits')
rep('- a second, separate dip appears at the same period', '- an extra, distinct dip shows up at the same period')
rep('- the difference image points to a neighbour', '- the difference-image centroid lies on a neighbouring star')
open(P, 'w', encoding='utf-8').write(s)
print('ok', len(s.split()))
