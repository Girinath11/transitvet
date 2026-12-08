"""Make the 12-page journal version (manuscript_12p.md) from the full manuscript (../journal/manuscript.md).
Long sections are replaced by condensed text; the appendix moves to the supplementary file. Re-run after editing the full text."""
import os, re
HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.path.join(HERE, '..', 'journal', 'manuscript.md'), encoding='utf-8').read()

def section(start, end, new):
    global s
    a = s.index(start); b = s.index(end, a + len(start))
    s = s[:a] + new.rstrip() + '\n\n' + s[b:]

def cut(text, new=''):
    global s
    assert text in s, text[:60]
    s = s.replace(text, new, 1)

section('# Abstract', '**Keywords:**', '''# Abstract

Transit surveys find far more periodic dips than people can check, and most are not planets. We present TransitVet, an open pipeline that searches a Kepler or TESS light curve for repeating dips and gives each signal a calibrated score and a call: keep, drop, or needs a person. Under one strict protocol (split by star, every choice on validation stars, test stars used once) we compare a threshold rule, gradient boosting on vetting statistics, the AstroNet CNN, a pretrained patch Transformer and a Mamba-2 state-space model. The released combination of gradient boosting, Mamba-2 and the Transformer reaches a precision-recall AUC of 0.963 on Kepler and 0.961 on TESS, within the uncertainty of ExoMiner++ on shared TESS signals. Class-conditional conformal prediction holds 95 per cent coverage on test stars. An injection-recovery test of the whole pipeline shows that the call on a recovered planet depends on the host star, and that one shared coverage rule kept only 84 per cent of planets on hot stars. Cross-fitting the whole model stack gives enough calibration data to make the check star-aware, raising this to 93 per cent. Training with counterfactual twins, the same star with a planet-shaped or a binary-shaped dip, lowers a host-bias index from 0.72 to 0.60 in the full tool. A whitened matched-filter detector matches box least squares at an equal false-alarm rate with a better-calibrated statistic. Code, dashboard and scores for 4,408 open TESS signals are public.

''')

cut('''1. **A reproduction of AstroNet** on Kepler DR24, with its original split by signal and with a stricter split by star (Section 5.1).
2. **One evaluation protocol** under which a rule, gradient boosting, AstroNet, a pretrained Transformer and a Mamba-2 model are compared on Kepler and TESS. The protocol splits by star, makes every choice on validation stars and uses test stars once (Sections 4 and 5).
3. **A combined score with a coverage check.** Class-conditional split conformal prediction sends signals the models cannot place to a person instead of guessing (Sections 3.6 and 5.5).
4. **Context inputs for TESS** from Gaia (DR2 in the main tables, DR3 in the released model set) and the TESS Input Catalog, and a difference-image check (Sections 3.4, 5.4 and 5.12).
5. **An injection-recovery test of the whole pipeline**, which measures both what the search finds and what the classifier then calls it (Section 6).
6. **The full chain as equations**, from the light-curve model and the box search (a matched filter) to the bidirectional Mamba-2 recurrence, the combiner and the conformal guarantee, matching the released code (Section 3.8).
7. **Star-blind training with counterfactual twins.** Each training star is given the same dip twice, once planet-shaped and once binary-shaped, with a pairwise loss, and a host-bias index measures how much a vetter judges the star instead of the dip (Sections 3.10 and 5.11).
8. **A star-aware coverage check**, pre-registered on validation stars, that tests and repairs the 95 per cent promise for each kind of host star (Section 5.9).
9. **Our own detector**, a whitened matched filter with an autoregressive noise model, compared with BLS at an equal false-alarm rate (Sections 3.9 and 5.10).
10. **An open tool**: a web dashboard, a command-line batch mode, and scores for 4,408 TESS objects of interest (TOIs) that are still open, with a frozen forward test against future dispositions (Section 7).''',
'''1. **A fair comparison.** A reproduction of AstroNet, and one protocol (split by star, choices on validation stars, test stars used once) under which a rule, gradient boosting, AstroNet, a pretrained Transformer and Mamba-2 are compared on Kepler and TESS (Sections 4 and 5).
2. **A combined score with a coverage check** that sends signals the models cannot place to a person, made steady by cross-conformal calibration and star-aware by cross-fitting (Sections 3.6, 5.5, 5.9 and 5.12).
3. **An injection-recovery test of the whole pipeline**, which measures what the search finds and what the classifier then calls it, and exposes a host-star effect (Section 6).
4. **Star-blind training with counterfactual twins** and a host-bias index that measures how much a vetter judges the star instead of the dip (Sections 3.10 and 5.11).
5. **A whitened matched-filter detector** compared with BLS at an equal false-alarm rate (Sections 3.9 and 5.10).
6. **An open tool** with a dashboard, Gaia DR3 context inputs and scores for 4,408 open TESS objects of interest (TOIs), frozen as a forward test (Sections 7 and 8).''')

# ---- maths: keep the core chain, drop derivations a reader can find in the cited papers or the code
cut(s[s.index('**Detrending.** The trend is estimated'):s.index('**Box search.**')],
    '**Detrending.** The trend is estimated by a time-windowed biweight location (window 1 d), a robust low-pass filter; dips much shorter than the window pass into the residual $g_i = f_i/\\hat{s}(t_i)$, which the search uses.\n\n')
cut(s[s.index('**Folded views.** Each signal is folded'):s.index('**Vetting statistics.**')],
    '**Folded views.** Each signal is folded at its period into a global view (2,001 bins over the orbit) and a local view (201 bins over $|\\phi P| \\le 4D$), each shifted and scaled so that its median is 0 and its deepest bin is $-1$.\n\n')
cut(s[s.index('**Vetting statistics.** A depth is measured'):s.index('The depth signal-to-noise ratio is')],
    '**Vetting statistics.** A depth $\\delta_A$ is measured from in-dip points $A$ against reference points 1.5 to 3 durations from the dip centre, with error $\\sigma_A$ from their robust scatter. ')
cut(s[s.index('**Gradient boosting.** GB builds'):s.index('**Patch tokens.**')],
    '**Gradient boosting** adds up to 500 regression trees, each fitted to the gradient of the log-loss ($\\eta = 0.05$, early stopping), on the statistics and context numbers.\n\n')
cut(s[s.index('**Transformer.** Each of the 4 pre-norm layers'):s.index('**Mamba-2.**')],
    '**Transformer.** Four pre-norm layers of multi-head self-attention (4 heads of 32) with a class token; it is first pretrained to rebuild 40 per cent of masked patches.\n\n')
cut(s[s.index('This is a linear time-varying filter whose pole'):s.index('**Calibration and combination.**')],
    'This is a linear time-varying filter whose pole $e^{\\Delta_t a}$ lies inside the unit circle, so it is always stable. It is computed in its matrix (state-space duality) form, and each block scans the tokens forwards and backwards, because a folded light curve has no arrow of time. After 4 blocks, the score is a linear layer on the mean token.\n\n')
cut(s[s.index('**Calibration and combination.** Each model'):s.index('The combined score is a logistic regression')],
    '**Calibration and combination.** Each model\'s raw score $s_m$ is calibrated for display by isotonic regression on validation stars. ')
cut(s[s.index('**Metrics.** PR-AUC is computed'):s.index('**Expected signal-to-noise ratio.**')],
    '**Metrics.** PR-AUC is computed as average precision. The 95 per cent intervals come from 2,000 bootstrap samples in which test stars, not signals, are drawn with replacement.\n\n')
cut(s[s.index('**Expected signal-to-noise ratio.** For the injection'):s.index('## 3.9 ')],
    '**Expected signal-to-noise ratio.** For the injection test and the detection chance shown in the tool, a planet of radius ratio $k$ and duration $T$ has\n\nEQ|jexp|\\mathrm{SNR}_{\\mathrm{exp}} = \\frac{k^2}{\\sigma}\\sqrt{N\\,T/P}\n\nwhere $N$ is the number of points and $\\sigma$ the robust scatter of the detrended light curve.\n\n')
cut(s[s.index('**Fair test.** Both detectors read the same detrended'):s.index('## 3.10 ')],
    '**Fair test.** Both detectors read the same detrended light curves with each star\'s catalogued dips removed. The inverted curve (dips turned into bumps) measures each detector\'s false-alarm level; planets are then injected one at a time, and recovery is compared at thresholds giving the same false-alarm rate.\n\n')

# ---- results
cut(s[s.index('Coverage meets the 95 per cent target for both classes on both missions (Figure 4).'):s.index('## 5.6 ')],
    'Coverage meets the 95 per cent target for both classes on both missions. On Kepler almost every signal gets a firm call: 90.6 per cent of keep calls are planet candidates and 98.9 per cent of drop calls are false. On TESS about a third of signals go to a person, because the classes overlap more and only 129 signals calibrate the cut-offs (Sections 5.9 and 5.12 return to this). The tool says when it cannot separate a signal rather than giving a confident score it cannot back up.\n\n')
section('## 5.7 Errors, attention and speed', '## 5.8 ', '''## 5.7 Errors and speed

On the Kepler test set, the CNN's 75 false positives are mostly clean, planet-like dips, probably rejected for information it does not see, such as centroid motion; this is the gap the context inputs close. Inference takes microseconds per signal for gradient boosting and about a millisecond for the networks; a whole-star run is dominated by download, detrending and the search (about 2 minutes per TESS star on one core).
''')
section('## 5.8 Cross-validation over all labelled stars', '## 5.9 ', '''## 5.8 Cross-validation over all labelled stars

To use every labelled star once as a test star, we also ran 5-fold cross-validation by star, refitting every model, the combiner and the 95 per cent check in each fold on that fold's training and validation stars only.

**Table 7.** Five-fold cross-validation by star over all labelled signals (pooled test-fold scores; interval from 2,000 bootstrap resamples of stars; coverage of the 95 per cent check at α = 0.05).

| Mission | Signals (stars) | Combined PR-AUC (95% interval) | Per fold | Planet cov. | False cov. |
|---|---|---|---|---|---|
| Kepler | 15,737 (9,865) | 0.966 (0.960–0.971) | 0.966 ± 0.004 | 95.0% | 94.5% |
| TESS | 2,502 (2,357) | 0.957 (0.949–0.964) | 0.957 ± 0.004 | 96.0% | 95.2% |

The results are close to the held-out ones and vary little between folds, so the main results do not rest on one lucky split. Kepler false-signal coverage of 94.5 per cent is within the spread expected by chance for about 1,105 calibration signals per fold.
''')
section('## 5.9 A star-aware 95 per cent check', '## 5.10 ', '''## 5.9 A star-aware 95 per cent check

The check of Section 5.5 holds on average over stars, not for each kind of star. Before looking at test stars we fixed three groups by TIC temperature (cool below 5,500 K, mid, hot from 6,500 K) and computed the cut-offs of Eq. {{jq}} separately in each group (the Mondrian form of conformal prediction; Vovk et al. 2005). On TESS test stars, the global check kept only 88.6 per cent of planets on hot stars (5 of 44 dropped). The star-aware check brought every group to at least 94 per cent, but only 2 calibration planets orbit hot stars on each mission, so a planet can never be ruled out there and every hot-star signal went to a person (TESS: 611 instead of 318). In a fresh injection test (48 planets found on 18 TESS stars), the global check dropped 13, 12 of them on stars that host a false signal; the star-aware check dropped 8, none on hot stars. Fixing hot stars honestly needs more calibration data, which Section 5.12 provides by cross-fitting.
''')
cut(s[s.index('Table 9 and Figure 5 compare the whitened matched filter'):s.index('**Table 9.**')],
    'Table 9 and Figure 5 compare the whitened matched filter with BLS on 19 TESS test stars (20 inverted light curves, 84 injected planets).\n\n')
cut(s[s.index('At the usual cut of 7.1, the BLS SNR passed'):s.index('![Left: share of injected planets recovered against expected signal-to-noise ratio, for BLS')],
    'At the usual cut of 7.1, the BLS SNR passed on 80 per cent of the inverted curves, where no real dip exists, and MES on 40 per cent: whitening brings the statistic much closer to a calibrated one. At the same false-alarm rate both found 31 of 84 planets (difference interval −4 to +5), and the CFAR statistic did worse (23). The filter\'s gain is a statistic whose threshold means more, not a more sensitive search, so the tool keeps BLS.\n\n')
cut(s[s.index('The twin test is the easier one:'):s.index('## 5.12 ')],
    'The twin test is the easier one, since its binary shapes come from the training generator; in the full tool the gain is smaller but in the same direction, and H does not reach 0.5. Because of the small cost on real data, the tool keeps the released score for its verdict and shows the star-blind score next to it. Training with injected planets and false positives is not new (Chaushev et al. 2019; Olmschenk et al. 2021); what we add is pairing them on the same star with the same period, epoch and depth, a pairwise loss on the pair, and the index H that measures the host effect directly.\n\n')
section('## 5.12 Model set v5: Gaia DR3, a steadier check and TLS', '# 6 Injection-recovery test', '''## 5.12 Model set v5: Gaia DR3, steadier and star-aware checks, and TLS

The main tables use the Gaia DR2 model set so that every comparison stays like for like; the released tool uses model set v5, tested in the same way.

**Gaia DR3.** DR3 (Gaia Collaboration 2023) adds RUWE, two image-shape scores, the non-single-star flag, a radial-velocity scatter test and variability flags. Chosen by five-fold cross-validation on non-test stars (0.950 against 0.945), it raises the test PR-AUC of gradient boosting from 0.948 to 0.957 (paired difference +0.009, interval 0.002 to 0.016) and of the combined score to 0.961. It also raises the host-bias index of gradient boosting on test twins from 0.742 to 0.796.

**A steadier check.** Refitting the split check on 20 random half splits of the validation stars sent anywhere from 67 to 542 test signals to a person. We therefore use class-conditional cross-conformal prediction (Vovk 2015): the validation stars are cut into $K = 5$ folds, fold $k$ is scored by a combiner fitted on the others, and a new signal with fold scores $p_k(x)$ gets for each class $c$ the p-value

EQ|jcross|\\pi_c(x) = \\frac{1 + \\sum_{k=1}^{K} \\left|\\{ i \\in F_k : y_i = c,\\ s_i \\ge s_{c,k}(x) \\}\\right|}{1 + n_c}

with $s = 1 - p$ for planets and $s = p$ for false signals; class $c$ stays in the set if $\\pi_c(x) > \\alpha$. Over 20 fold draws, 216 to 245 test signals go to a person. Its guarantee is weaker in theory than for split conformal prediction, so we report measured coverage.

**A star-aware check with enough hot stars.** The validation stars hold only 5 hot-star planets. A temperature-dependent threshold fitted on them by quantile regression did not help (82–84 per cent of hot-star planets kept). We therefore cross-fitted the whole TESS stack: training and validation stars were cut into five folds by star, and every model and the combiner were refitted on four folds to score the fifth, so all 1,502 signals got a score from models that never saw their star (out-of-fold PR-AUC 0.950), including 47 hot-star planets. The planet side of the check now uses these scores within each star group; the false-signal side keeps Eq. {{jcross}}. On test stars this keeps 98.3 per cent of planets (hot stars 93.2 per cent, 41 of 44, against 84.1) and 95.9 per cent of false signals, wrongly drops 9 planets instead of 17, and sends 262 signals to a person instead of 225. The released models saw slightly more stars than each fold's models, so we report measured coverage rather than claim the formal guarantee.

**Accuracy against star-blindness.** More twin weight lowers H but costs accuracy (Figure 7): from $\\lambda = 0$ to 8, H falls from 0.796 to 0.597 and test PR-AUC from 0.957 to 0.900. This is why the tool shows both scores.

![Test PR-AUC on real TESS signals against the host-bias index H on test twins, for gradient boosting trained with twin weight λ (Gaia DR3 inputs).](../figures/fig_tradeoff.png){width=60%}

**Search.** Transit Least Squares (TLS; Hippke & Heller 2019) gave no clear gain over BLS on 160 planets injected into 34 test stars: at an equal 10 per cent false-alarm rate BLS found 41 and TLS 37 (interval −12 to +4), and taking the better of the two per curve found 44. On Kepler-910, four long-period artefacts used up the search before its 2.36-day planet; few-dip signals whose single dips do not look alike no longer use up a signal slot, and Kepler-910 b is now found (BLS signal-to-noise 22.9).
''')
cut(s[s.index('We added 125 synthetic planets to the raw light curves'):s.index('**Table 11.**')],
    'We added synthetic planets (batman, quadratic limb darkening, circular orbits, periods 0.7 d to a third of the data span) to the raw light curves of held-out test stars and ran the whole pipeline unchanged. After leaving out planets with fewer than 3 dips and those on one giant star, 90 planets on 18 stars remained.\n\n')
cut(s[s.index('We re-ran four of these cases with and without the Gaia inputs.'):s.index('# 7 Open TESS signals')],
    'All three models scored these planets low, and removing the Gaia inputs made the score lower, not higher; the cause is not established. A planet around such a star may be missed by the score even when the search finds it, which motivates Sections 3.10 and 5.9. The dashboard turns the recovery curve into each star\'s chance of catching planets of 1, 2 and 4 Earth radii, with this caveat.\n\n')
section('# 7 Open TESS signals and a forward test', '# 8 The tool', '''# 7 Open TESS signals and a forward test

We scored all 4,408 TOIs still open on 1 November 2026: 1,304 are strong candidates (score at least 0.5, at least 3 dips, check says keep). ExoMiner++ also scores 2,502 of them; the two place 72 per cent on the same side of 0.5. We froze these calls on 17 November 2026, and a weekly script compares them with NASA's latest TOI table. So far 10 have been resolved: of the 6 we scored at 0.5 or above, 5 became planets; all 4 scored below 0.5 became false positives. The sample is far too small to judge, but it grows each month.
''')
section('# 8 The tool', '# 9 Discussion and limits', '''# 8 The tool

TransitVet is released under the MIT licence. A Streamlit dashboard takes a KIC or TIC number or an uploaded light curve, runs the pipeline with a step-by-step view and returns a plain-language report card for each signal, with the coverage call, the star-blind second opinion, the detection chance, an observing planner and the ExoMiner++ score where one exists. A batch mode serves many stars. Run from scratch on 48 unseen test stars, the tool finished every star; of 43 labelled signals found it made 35 firm calls, 32 of them right, and sent 8 to a person.
''')
section('# 9 Discussion and limits', '# 10 Conclusions', '''# 9 Discussion and limits

- **Labels share our checks.** Official dispositions used some of the same evidence as our context inputs (centroids, difference images, planet size), so part of their gain measures agreement with official vetting rather than independent proof.
- **TESS is small.** With 2,502 labelled signals, TESS results carry wide intervals, and on TESS gradient boosting does most of the work; newer architectures did not beat the CNN at this data size.
- **Host-star effect.** Star-blind training and the star-aware check reduce it, but H stays near 0.6, and lowering it further costs accuracy (Figure 7). Kepler still has too few hot-star calibration planets for a star-aware check.
- **Search limits.** The search needs three dips and periods above 0.6 d, and planets below an expected signal-to-noise ratio of about 10 are mostly missed by BLS, TLS and our matched filter alike. The pixel checks cannot resolve neighbours closer than about one pixel (21 arcsec on TESS).
- **Small tests.** The detector and TLS tests use 19 and 34 stars, so small differences in sensitivity could go unseen.
''')
# appendix -> supplementary material
s = s[:s.index('# Appendix A')]
s = re.sub(r' ?\((?:see )?(?:Appendix A|Table A[12]|Figure A[123])(?:[^)]*)\)', ' (supplementary material)', s)
s = s.replace('Appendix A', 'the supplementary material')
for a in re.findall(r'\b(?:Table|Figure) A\d', s):
    print('leftover', a)
# figure numbers after dropping Figures 4 (conformal) and 9 (open signals)
for fig in ('fig_conformal.png', 'fig_open_signals.png'):
    s = re.sub(r'\n!\[[^\]]*\]\(\.\./figures/' + re.escape(fig) + r'\)\{[^}]*\}\n', '\n', s)
ren = {'5': '4', '6': '5', '7': '6', '8': '7'}
s = re.sub(r'\bFigures? (\d)\b', lambda m: m.group(0)[:-1] + ren.get(m.group(1), m.group(1)) if m.group(1) in ren else m.group(0), s)
open(os.path.join(HERE, 'manuscript_12p.md'), 'w', encoding='utf-8').write(s)
print('words', len(s.split()))
# ---- second pass (still 13 pages): shorter related work and acknowledgements
s = open(os.path.join(HERE, 'manuscript_12p.md'), encoding='utf-8').read()
section('# 2 Related work', '# 3 Data and pipeline', '''# 2 Related work

**Vetting networks.** Shallue & Vanderburg (2018) introduced global and local folded views and a convolutional network for Kepler; the idea was carried to K2 (Dattilo et al. 2019) and TESS (Yu et al. 2019; Tey et al. 2023). ExoMiner (Valizadegan et al. 2022) adds the diagnostics a human vetter uses, and ExoMiner++ (Valizadegan et al. 2025) extends it to TESS and is our main external comparison. Transformers have been applied to vetting (Salinas et al. 2023); in the vetting papers we read, we did not find Mamba-2 (Dao & Gu 2024) applied to folded light curves.

**Uncertainty and completeness.** Conformal prediction (Vovk et al. 2005; Lei et al. 2018) gives prediction sets with a coverage guarantee that does not depend on the model; ExoVeil (Priyanshu 2026) used it to rank transit detections. Most vetting papers report classifier metrics on catalogue signals only; we also inject planets through the full pipeline, because a planet that is found but then called a false alarm is still lost to the user.
''')
section('# Acknowledgements', '# Software', '''# Acknowledgements

We thank the ExoMiner++ team for publishing their scores. This paper uses Kepler and TESS data from MAST at STScI (funded by the NASA Science Mission Directorate; STScI is operated by AURA under NASA contract NAS 5-26555), the NASA Exoplanet Archive and ExoFOP (operated by Caltech under contract with NASA), and data from the ESA mission Gaia, processed by the Gaia DPAC. The authors used an AI assistant (Claude, Anthropic) to help write code and edit the text; they checked all code, numbers and text and take full responsibility for the content.
''')
cut('Kepler and TESS light curves are available from MAST, the label tables from the NASA Exoplanet Archive, and Gaia DR2 from the Gaia archive and MAST.',
    'Light curves are at MAST, labels at the NASA Exoplanet Archive, and Gaia data at the Gaia archive and MAST. Further tables and figures are in the supplementary material.')
cut(s[s.index('7,815 of the 7,826 TOI hosts matched. Thirteen numbers enter the TESS model:'):s.index('- **Difference images (TESS).**')],
    '7,815 of the 7,826 TOI hosts matched. Thirteen numbers enter the TESS model: the star\'s astrometric excess noise and its significance, fit quality, radial-velocity error, colour excess and parallax signal-to-noise; the number and light of Gaia sources within one and two TESS pixels; the brightest neighbour\'s magnitude difference and distance; and the dip depth that neighbour would need to fake the signal. The released model set uses Gaia DR3 instead (Section 5.12).\n')
cut(s[s.index('**Table 11.** Recovery against expected signal-to-noise ratio.'):s.index('A logistic fit in log signal-to-noise gives')], '')
cut(s[s.index('With white Gaussian noise, MES is a standard normal'):s.index('**CFAR normalisation.**')],
    'With white Gaussian noise, MES is a standard normal variable at a wrong $(P, t_0)$, so it is the generalised likelihood-ratio statistic for a dip of known shape and unknown depth. At least 3 dips must contribute.\n\n')
open(os.path.join(HERE, 'manuscript_12p.md'), 'w', encoding='utf-8').write(s)
print('words after pass 2', len(s.split()))

# ---- third pass (13 -> 12 pages): merge AR equations, trim twin method
s = open(os.path.join(HERE, 'manuscript_12p.md'), encoding='utf-8').read()
cut(s[s.index('**Noise model and whitening.**'):s.index('**Matched filter.**')],
    '**Noise model and whitening.** On a uniform time grid with gaps given zero weight, the detrended light curve $x[n]$ is modelled as an autoregressive process of order $p \\le 24$ (chosen by AIC), with coefficients from the Yule-Walker equations; the prediction-error filter\n\nEQ|jwhite|e[n] = x[n] - \\sum_{k=1}^{p} a_k\\, x[n-k]\n\nwhitens the noise and restarts after each gap. Its robust scatter is $\\sigma_e$.\n\n')
cut(s[s.index('Section 6 shows that a recovered synthetic planet is called'):s.index('For a training star with light curve')],
    'Section 6 shows that a recovered synthetic planet is called a candidate far more often on a planet host than on a false-alarm host: a model can lower its loss by learning which stars give false alarms, not only what the dip looks like, and the usual test cannot see this because test stars share it. We therefore train with counterfactual twins: two copies of the same star\'s light curve that differ only in the shape of one added dip.\n\n')
cut(' We set $\\lambda = \\mu = 1$ and $m = 2$ for the networks (3 epochs, AdamW, learning rate $10^{-4}$). For gradient boosting, $\\lambda$ was the largest of $\\{0.25, 0.5, 1\\}$ whose validation PR-AUC stayed within 0.01 of $\\lambda = 0$, which gave $\\lambda = 0.5$. The combiner is refitted on the validation stars. As a control, the same fine-tuning is run on the real signals only ($\\lambda = \\mu = 0$), so that any gain can be traced to the twins and not to extra training.',
    ' We set $\\lambda = \\mu = 1$, $m = 2$ for the networks (3 epochs) and $\\lambda = 0.5$ for gradient boosting (chosen on validation stars). A control fine-tunes on real signals only.')
open(os.path.join(HERE, 'manuscript_12p.md'), 'w', encoding='utf-8').write(s)
print('words after pass 3', len(s.split()))

# ---- fourth pass: smaller trade-off figure, shorter tool and software lines
s = open(os.path.join(HERE, 'manuscript_12p.md'), encoding='utf-8').read()
cut('(../figures/fig_tradeoff.png){width=60%}', '(../figures/fig_tradeoff.png){width=48%}')
cut(s[s.index('TransitVet is released under the MIT licence. A Streamlit dashboard'):s.index('# 9 Discussion and limits')],
    'TransitVet is released under the MIT licence. A Streamlit dashboard takes a KIC or TIC number or an uploaded light curve and returns a plain-language report card for each signal (coverage call, star-blind second opinion, detection chance, ExoMiner++ score where one exists). Run from scratch on 48 unseen test stars, it made 35 firm calls on 43 labelled signals found, 32 of them right, and sent 8 to a person.\n\n')
cut(s[s.index('NumPy 2.5, SciPy 1.18'):s.index('# Data availability')],
    'NumPy, SciPy, pandas, scikit-learn, PyTorch, Astropy, astroquery, lightkurve, wōtan (Hippke et al. 2019), batman (Kreidberg 2015), Matplotlib and Streamlit; versions are listed in the repository.\n\n')
open(os.path.join(HERE, 'manuscript_12p.md'), 'w', encoding='utf-8').write(s)
print('words after pass 4', len(s.split()))

# ---- fifth pass: shorter conclusions
s = open(os.path.join(HERE, 'manuscript_12p.md'), encoding='utf-8').read()
section('# 10 Conclusions', '# Acknowledgements', """# 10 Conclusions

Under one strict protocol (split by star, choices on validation stars, test stars used once), a light, open pipeline reaches a PR-AUC of 0.963 on Kepler and 0.950 on TESS (0.961 with Gaia DR3 inputs), within the uncertainty of ExoMiner++ on shared TESS signals. A cross-fitted, star-aware conformal check keeps 98.3 per cent of test planets (93.2 per cent on hot stars) and tells users which signals it cannot place. An injection-recovery test of the whole pipeline exposes a host-star effect; star-blind training with counterfactual twins narrows it at a small cost on real data. Our whitened matched filter and Transit Least Squares both match but do not beat BLS at an equal false-alarm rate. The tool, the scores for 4,408 open TESS signals and the frozen forward test are public.

""")
open(os.path.join(HERE, 'manuscript_12p.md'), 'w', encoding='utf-8').write(s)
print('words after pass 5', len(s.split()))

# ---- sixth pass: shorter limits list
s = open(os.path.join(HERE, 'manuscript_12p.md'), encoding='utf-8').read()
section('# 9 Discussion and limits', '# 10 Conclusions', """# 9 Discussion and limits

- **Labels share our checks.** Official dispositions used some of the same evidence as our context inputs, so part of their gain measures agreement with official vetting.
- **TESS is small.** With 2,502 labelled signals, TESS intervals are wide, and newer architectures did not beat the CNN at this size.
- **Host-star effect.** H stays near 0.6; lowering it further costs accuracy (Figure 6). Kepler has too few hot-star calibration planets for a star-aware check.
- **Search limits.** Three dips and periods above 0.6 d are needed; planets below an expected signal-to-noise ratio of about 10 are mostly missed by all three detectors. The detector and TLS tests use only 19 and 34 stars.

""")
open(os.path.join(HERE, 'manuscript_12p.md'), 'w', encoding='utf-8').write(s)
print('words after pass 6', len(s.split()))
