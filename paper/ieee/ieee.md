TITLE|Detection and Classification of Exoplanet Transit Signals in Kepler and TESS Light Curves Using Signal Processing and Machine Learning
AUTHOR|Girinath A|Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|girinatha@karunya.edu.in
AUTHOR|Sachin Sarlin K R S|Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|sachinsarlin@karunya.edu.in
AUTHOR|Akilan S|Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|akilans@karunya.edu.in
AUTHOR|Misham Samuel Daystar|Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|mishamsamueldaystar@karunya.edu.in
AUTHOR|R. A. Rakhi|Assistant Professor, Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|rakhira@karunya.edu.in
ABSTRACT|Space telescopes such as Kepler and TESS find far more periodic dips in star brightness than people can check by hand, and most of these dips are not planets. We built TransitVet, an open pipeline that searches a star's light curve for repeating dips and gives each signal a calibrated score and a three-way call: keep, drop, or needs a person. We reproduced the AstroNet convolutional network on Kepler DR24 (accuracy 0.955, ROC-AUC 0.989) and, under one strict protocol (split by star, every choice made on validation stars, test stars used once), compared a threshold rule, gradient boosting, AstroNet, a pretrained Transformer and a Mamba-2 state-space model. The released tool combines gradient boosting, Mamba-2 and the Transformer. On held-out stars it reaches a precision-recall AUC of 0.963 on Kepler (2,373 signals) and 0.950 on TESS (1,000 signals), within the uncertainty of the published ExoMiner++ scores on shared signals. A class-conditional conformal check keeps at least 95% coverage for both classes. An injection-recovery test with 90 synthetic planets shows that the search finds half of them at a signal-to-noise ratio of about 10. We release the code, a web dashboard and scores for 4,408 open TESS signals.
KEYWORDS|Exoplanets, Transit photometry, Kepler, TESS, Deep learning, Gradient boosting, Mamba-2, Transformer, Conformal prediction, Signal processing.

# Introduction

A planet passing in front of its star causes a small dip in the star's light curve that repeats every orbit. Kepler [1] and TESS [2] have found tens of thousands of such periodic signals, but most are eclipsing binaries, light from a nearby eclipsing star, stellar variability or instrument noise. Deciding which signals deserve telescope time is called vetting, and by hand it is slow.

From a signal-processing point of view, vetting is detection and classification of a short, shallow, periodic dip in a noisy, gappy time series with slow trends and other periodic signals. AstroNet [3] showed that a one-dimensional convolutional network on phase-folded light curves separates Kepler planet candidates from false positives well. Two practical questions still get less attention in the papers we read. First, how much do the reported numbers depend on how the data are split? Second, how should a tool show its uncertainty, when a confident wrong answer wastes telescope time?

The building blocks used here (box least squares, gradient boosting, a patch Transformer and Mamba-2) are established methods; our contribution lies in how they are joined and tested:

- We reproduce AstroNet on Kepler DR24 with its original split by signal and with a stricter split by star.
- We compare five models (a rule, gradient boosting, AstroNet, a pretrained Transformer and Mamba-2) on Kepler and TESS under one protocol.
- We add a class-conditional conformal check that sends signals the models cannot place to a person instead of guessing.
- We write the full chain as equations, from the light-curve model and the box search to the Mamba-2 recurrence and the conformal guarantee (Section VI).
- We test the whole pipeline with synthetic planets, measuring both what the search finds and what the classifier then calls it.
- We train star-blind models with counterfactual twins (the same star with a planet-shaped or binary-shaped dip) and measure host-star bias directly.
- We build a star-aware 95% check and our own whitened matched-filter detector.
- We release an open web dashboard and scores for 4,408 open TESS signals, and run a blind search of planet-host stars that gives nine new candidates.

All positive outputs are planet candidates, not confirmed planets.

# Related Work

Shallue and Vanderburg [3] fed global (whole orbit) and local (around the dip) views to a convolutional network on Kepler DR24 (accuracy 0.960); Yu et al. [4] and Tey et al. [5] moved it to TESS (PR-AUC 0.965 on full-frame images). ExoMiner [6] added the diagnostics a human vetter uses and validated 301 Kepler planets. ExoMiner++ [7] extends this to TESS 2-minute data and publishes scores for all TESS signals; it is our main external comparison.

Transformers have also been applied to vetting [8]. Mamba-2 [9] is a newer state-space model whose cost grows only linearly with sequence length. In the vetting papers we read, we did not find it applied to folded light curves. Conformal prediction [10], [11] gives prediction sets with a coverage guarantee that does not depend on the model. ExoVeil [12] used it to rank transit detections; we use its class-conditional form to give a separate guarantee for planets and for false signals. We also inject planets through the full pipeline, since a found planet later called a false alarm is still lost.

# System Methodology and Workflow

Fig. 1 shows the complete pipeline. A user gives a Kepler (KIC) or TESS (TIC) star number. The pipeline downloads the light curve, cleans and detrends it, searches it for periodic dips, and builds two folded views and a set of vetting statistics for each signal. Three models score each signal, a logistic combiner merges their scores, and a verdict and a 95% check are given. The same code runs in the web dashboard and in a batch mode for many stars.

FIG|fig_pipeline.png|full|Complete TransitVet pipeline. The three models feed a logistic combiner. The combined score sets the verdict, and a separate conformal combiner sets the 95% check. The transit fit, dip-timing check and detection chance are display only.

## Cleaning and Detrending

We keep only points with quality flag 0. TESS data are binned to 30 minutes so that Kepler and TESS views have similar sampling. For the search, slow brightness trends are removed with a time-windowed biweight filter (wōtan [13]) with a 1-day window, which acts as a robust low-pass filter. Upward outliers above 5 robust standard deviations are removed; dips are kept.

## Transit Search

Repeating dips are found with the box least squares (BLS) method [14] at trial periods from 0.6 days to a third of the data span, with a signal-to-noise threshold of 7.1 (Section VI). Up to five signals are kept per star, and each is masked before the next search.

## Folded Views and Vetting Statistics

Each signal is folded at its period. As in AstroNet [3], a global view of 2,001 bins covers the whole orbit and a local view of 201 bins covers ±4 transit durations (Fig. 2). From the detrended curve we also compute ten statistics that a human vetter would check: depth and signal-to-noise, odd/even depth difference, a dip at half an orbit (secondary eclipse), a U-versus-V shape ratio, number of dips, period, duration and coverage.

FIG|fig_views.png|col|Global and local views of two Kepler test signals: a planet candidate (top) and a false alarm on a variable star (bottom).

## Star and Pixel Context

We add the star radius and contamination ratio from the TESS Input Catalog, an estimated planet size, and the shift of the light centre during the dip. For TESS stars we add 13 Gaia DR2 [15] numbers about the star and its neighbours, such as how deep a dip the brightest neighbour would need to fake the signal. A difference-image check, used as a rule, finds where the dip comes from.

# Dataset Description

Table I lists the data. For Kepler we use the Q1–Q17 DR24 signals and labels [16]: planet candidate = 1; astrophysical false positive and non-transiting phenomenon = 0. For TESS we use the TESS Objects of Interest table [17] from the NASA Exoplanet Archive (downloaded 1 November 2026) with 2-minute light curves: confirmed and known planets = 1; false positives and false alarms = 0. Open candidates are used only for pretraining and scored separately.

All splits are by star: every signal of a star goes to the same part. Signals on one star share noise and often the same cause (for example, both eclipses of a binary), so a split by signal lets a model learn the star instead of the signal.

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

The Transformer is first pretrained without labels on 15,456 views from Kepler training signals and open TESS signals. Mamba-2 was written in plain PyTorch in its matrix form (Section VI); on the released weights it agrees with the step-by-step recurrence to within 2×10⁻¹⁵ in double precision. It has 0.16 M parameters, against 9.9 M for the CNN. Because a folded light curve has no arrow of time, each block runs in both directions. For TESS, the neural models are trained on Kepler and then fine-tuned on TESS training stars.

## Combined Score and Verdict

Each model's output is calibrated with isotonic regression on validation stars, so that a score of 0.8 means about 8 in 10 such signals are planets. A logistic regression on the three models' log-odds (GB, Mamba-2, Transformer), fitted on validation stars, gives the combined score. The verdict is candidate if the score is at least 0.5 and false alarm otherwise. It becomes uncertain if the score is between 0.35 and 0.65, all three models disagree with it, fewer than 3 dips are seen, a second dip appears at the same period, the difference image points to a neighbour, or the single dips do not look alike.

## The 95% Check

We split the validation stars into two halves. Half A fits a second combiner and half B (1,157 Kepler and 129 TESS signals) calibrates it with class-conditional split conformal prediction at α = 0.05 (Section VI). If only "planet" remains in a signal's prediction set the call is keep; if only "false alarm" remains it is drop; otherwise the signal goes to a person. At least 95% of real planets then keep "planet" in their set, and at least 95% of false signals keep "false alarm". The tool also sends a signal to a person when this call and the combined score disagree.

# Mathematical Formulation

This section writes each step of the pipeline as equations, in the order in which the code runs them. The models are known ones; what the equations fix is exactly how they are joined: the box search as a matched filter, the views the networks read, how the three scores are combined, and the guarantee behind the 95% check.

## Signal Model and Detrending

A light curve is a set of samples $f_i$ at times $t_i$. We model it as

EQ|model|f_i = s(t_i)\left[1 - \delta\, b(t_i)\right] + n_i

where $s(t)$ is the slow trend of the star, $\delta$ the fractional depth, $n_i$ the noise and $b(t) = \mathbf{1}\{|\phi(t)|\,P < D/2\}$ a periodic box of period $P$, mid-time $t_0$ and duration $D$, with phase $\phi(t) = \left((t - t_0)/P + 1/2 \bmod 1\right) - 1/2$. The trend $\hat{s}(t)$ is the biweight location of the points within $W/2 = 0.5$ d of each time: a weighted mean with weights $w(u) = (1-u^2)^2$ for $|u| < 1$ and 0 otherwise, where $u = (f_j - \hat{s})/(5\,\mathrm{MAD})$, solved by iteration. Points far from the local level get no weight, so a dip does not pull the trend down; this is a robust low-pass filter. The search uses $g_i = f_i/\hat{s}(t_i)$.

## Box Search and Vetting Statistics

For a trial $(P, t_0, D)$ let $I$ be the $N_I$ points inside the box and $O$ the $N_O$ points outside. BLS estimates the depth and its signal-to-noise ratio as

EQ|bls|\hat{\delta} = \bar{g}_O - \bar{g}_I,\qquad \mathrm{SNR} = \frac{\hat{\delta}}{\sigma\sqrt{1/N_I + 1/N_O}}

where $\sigma = 1.4826\,\mathrm{MAD}(g)$ is a robust noise level. For white noise this is a matched filter with a box template, scanned over $P$, $t_0$ and $D$; a signal is kept if the largest SNR is at least 7.1. The vetting statistics compare depths measured on subsets of the dips. With depths $\delta_k$ and errors $\sigma_k$ measured against points 1.5 to 3 durations from the dip centre,

EQ|oddeven|z_{\mathrm{oe}} = \frac{|\delta_{\mathrm{odd}} - \delta_{\mathrm{even}}|}{\sqrt{\sigma_{\mathrm{odd}}^2 + \sigma_{\mathrm{even}}^2}},\qquad r_{\mathrm{shape}} = \frac{\delta_{\mathrm{full}}}{\delta_{\mathrm{core}}}

where the core is the middle half of the dip. A V-shaped eclipse gives a small $r_{\mathrm{shape}}$; a flat-bottomed transit gives a value near 1.

## Patch Transformer and Mamba-2

The global view (2,001 bins, padded to 2,016) is cut into 63 patches $\mathbf{x}_k$ of 32 bins and the local view (201 bins, padded to 208) into 26 patches of 8 bins. Each patch becomes a token $\mathbf{e}_k = \mathbf{W}_{v}\mathbf{x}_k + \mathbf{c}_{v} + \mathbf{p}_k$, with a weight matrix and an embedding for each view $v$ and a position embedding $\mathbf{p}_k$. The Transformer mixes the tokens by attention, $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^{\top}/\sqrt{d_h})\mathbf{V}$ with $d_h = 32$, and reads its score from an extra class token. In pretraining a random 40% set $M$ of tokens is replaced by a learned mask token and the loss is $\frac{1}{|M|}\sum_{k \in M} \|\hat{\mathbf{x}}_k - \mathbf{x}_k\|^2 / L_k$, with $L_k$ the patch length. Mamba-2 replaces attention by a selective state-space recurrence. For each head, with input $\mathbf{x}_t$ and input-dependent $\Delta_t$, $\mathbf{B}_t$ and $\mathbf{C}_t$,

EQ|ssm|\mathbf{h}_t = e^{\Delta_t a}\,\mathbf{h}_{t-1} + \Delta_t\,\mathbf{B}_t\mathbf{x}_t^{\top},\qquad \mathbf{y}_t = \mathbf{h}_t^{\top}\mathbf{C}_t + D\,\mathbf{x}_t

where $\Delta_t = \mathrm{softplus}(\cdot) > 0$ and $a = -e^{a_{\log}} < 0$, so the state decays at a rate that the input sets. Unrolling the recurrence gives the matrix (state-space duality) form we compute,

EQ|ssd|\mathbf{y}_t = \sum_{s \le t} \exp\!\Big(\sum_{j=s+1}^{t} \Delta_j a\Big)\left(\mathbf{C}_t^{\top}\mathbf{B}_s\right)\Delta_s\,\mathbf{x}_s + D\,\mathbf{x}_t

Each block runs {{ssd}} forwards and on the reversed sequence, merges the two outputs with a linear layer and adds the result to its input. The Mamba-2 score is a linear layer on the mean of the final tokens.

## Calibration, Combination and the 95% Check

Each model's raw score $s_m$ is also calibrated by isotonic regression on validation stars, over the set $\mathcal{G}_{\uparrow}$ of non-decreasing functions,

EQ|iso|\hat{g}_m = \operatorname*{arg\,min}_{g \in \mathcal{G}_{\uparrow}} \sum_i \left(y_i - g(s_{m,i})\right)^2

The combined score is a logistic regression on the models' log-odds,

EQ|comb|p = \sigma\!\Big(\beta_0 + \sum_{m=1}^{3} \beta_m \ln\frac{s_m}{1 - s_m}\Big)

with $\sigma(z) = 1/(1+e^{-z})$ and $m$ running over GB, Mamba-2 and the Transformer. For the 95% check a second combiner gives a score $\tilde{p}$, with nonconformity $r(x, 1) = 1 - \tilde{p}(x)$ for "planet" and $r(x, 0) = \tilde{p}(x)$ for "false alarm". For class $c$ with $n_c$ calibration signals, the cut-off $\hat{q}_c$ is the $\lceil (n_c+1)(1-\alpha) \rceil$-th smallest $r$ among them, and the prediction set and its guarantee [10], [11] are

EQ|conf|\Gamma(x) = \{c : r(x, c) \le \hat{q}_c\}

EQ|guar|\Pr\left(Y \in \Gamma(X) \mid Y = c\right) \ge 1 - \alpha,\quad c \in \{0, 1\}

for signals exchangeable with the calibration signals. The call is keep if $\Gamma = \{1\}$, drop if $\Gamma = \{0\}$, and a person otherwise. The main metric, PR-AUC, is the average precision $\sum_n (R_n - R_{n-1}) P_n$ over score thresholds, with precision $P_n$ and recall $R_n$; it is more informative than ROC-AUC when classes are unbalanced. Intervals come from 2,000 bootstrap resamples of test stars, which were scored once, at the end.

# Experimental Results and Performance Evaluation

## Reproducing AstroNet

Under AstroNet's own split by signal (test 1,574 signals), the average of our 10 PyTorch models reaches accuracy 0.955 and ROC-AUC 0.989, against 0.960 and 0.988 in the original paper [3]. Under a split by star with the same proportions, the same setup gives accuracy 0.951, ROC-AUC 0.982 and PR-AUC 0.943 (0.948 under the split by signal). The test sets differ, but the drop is in the direction expected if a split by signal leaks information through shared stars.

## Kepler Results

Table III gives the Kepler test results. Light-curve-only gradient boosting reaches 0.885. Adding star and pixel context lifts it to 0.947. The AstroNet CNN is the best single neural model (0.941). The combined score reaches 0.963 (95% interval 0.945–0.980). At the 0.5 rule it rejects 1,804 of 1,854 false signals and keeps 482 of 519 planet candidates. Fig. 3 shows the precision-recall curves.

TABLE|Kepler Test PR-AUC (2,373 Signals, Split by Star)
| Model | Mean ± s.d. | 5-model avg. |
|---|---|---|
| Threshold rule | 0.463 | – |
| GB, light-curve statistics | 0.885 ± 0.005 | – |
| Transformer, no pretraining | 0.923 ± 0.002 | 0.930 |
| Mamba-2 | 0.926 ± 0.004 | 0.934 |
| Transformer, pretrained | 0.931 ± 0.002 | 0.932 |
| AstroNet CNN | 0.941 ± 0.003 | 0.947 |
| GB with star context | – | 0.947 |
| **Combined (GB, Mamba-2, Transf.)** | – | **0.963** |

FIG|fig_pr_curves.png|col|Precision-recall curves on test stars for the three models in the tool and their combination (PR-AUC in brackets). Left: Kepler. Right: TESS.

Replacing Mamba-2 with the CNN in the combiner gives 0.968, within the bootstrap uncertainty, so we keep the smaller Mamba-2 model. Masked pretraining helps the Transformer most when labels are scarce (+0.026 PR-AUC with 10% of the labels), but at every label fraction the CNN stays ahead.

## TESS Results and Transfer from Kepler

Table IV shows that for the neural models, training on Kepler and fine-tuning on TESS beats training on TESS alone, as expected with only 1,243 TESS training signals.

TABLE|TESS Test PR-AUC (1,000 Signals; Random = 0.542)
| Model | Kepler, unchanged | Fine-tuned | TESS only |
|---|---|---|---|
| GB, light-curve statistics | 0.800 | – | 0.876 |
| AstroNet CNN | 0.835 | 0.858 | 0.822 |
| Transformer, pretrained | 0.819 | 0.842 | 0.795 |
| Mamba-2 | 0.840 | 0.852 | 0.808 |

Star context does most of the work on TESS: planet size and contamination lift GB from 0.883 to 0.940 and 13 Gaia numbers to 0.947 (combined 0.950, 95% interval 0.933–0.964). With Gaia, false signals rejected at the 0.5 rule rise from 363 to 382 of 458, with 493 of 542 planets kept. Used as a rule, the difference-image check moves 19 of the 76 false signals called candidates to uncertain, at the cost of 16 of 493 planet candidates.

## The 95% Check

Table V shows the check on test stars: coverage meets the 95% target for both classes on both missions. On Kepler almost every signal gets a firm call; on TESS a third go to a person, because the classes overlap more and only 129 signals calibrate it.

TABLE|95% Check on Test Stars (α = 0.05)
| Mission | Planet cov. | False cov. | Keep | Drop | Person |
|---|---|---|---|---|---|
| Kepler | 95.8% | 95.3% | 532 | 1,786 | 55 |
| TESS | 98.0% | 96.3% | 387 | 295 | 318 |


## Comparison with ExoMiner++

ExoMiner++ [7] publishes scores for TESS 2-minute signals. We matched 542 of our 1,000 TESS test signals (347 planets, 195 false signals) by star and period. On these, TransitVet reaches a PR-AUC of 0.968 and ExoMiner++ 0.973; the difference of −0.005 has a bootstrap interval of −0.019 to +0.010, so the two are within the uncertainty. ExoMiner++ also uses pixel-level products.

## Cross-Validation over All Labelled Stars

To use every labelled star once as a test star, we also ran 5-fold cross-validation by star, refitting every model, the combiner and the 95% check inside each fold. Pooled over the test folds, the combined score reaches PR-AUC 0.966 (95% interval 0.960–0.971) on all 15,737 Kepler signals and 0.957 (0.949–0.964) on all 2,502 TESS signals, with 95% check coverage of 95.0% / 94.5% (Kepler planets / false signals) and 96.0% / 95.2% (TESS). The folds vary little (s.d. 0.004), so the held-out results do not rest on one lucky split.

## Injection-Recovery Test

We added synthetic batman [18] planets to the raw light curves of held-out test stars and ran everything unchanged; 90 planets on 18 stars had 3 or more dips. Fig. 4 shows the result: the search finds half of the planets at an expected signal-to-noise ratio of about 10 and 90% at about 16, and above 15 it found 36 of 37.

FIG|fig_sensitivity.png|full|Left: share of synthetic planets recovered by the search (blue, logistic fit) and recovered and called candidate (green) against expected signal-to-noise ratio. Right: each synthetic planet by period and size.

The call on a recovered planet depends strongly on the host star. On 7 stars whose own signal is a known planet, 13 of 20 recovered planets were called candidates. On 10 stars whose own signal is a false positive, only 3 of 27 were. All three models scored these low, so Gaia inputs alone are not the cause; star-blind training (below) targets it.

## A Star-Aware 95% Check

One pair of cut-offs promises 95% only on average over stars, so before seeing test stars we fixed three host groups by TIC temperature (cool below 5,500 K, mid, hot from 6,500 K) and computed the cut-offs of ({{conf}}) separately in each group. On test stars the global check kept only 88.6% of planets on hot TESS stars (5 of 44 dropped); the star-aware check raises every group to at least 94%. The cost is human review: with only 2 calibration planets on hot stars, a planet can never be ruled out there, so every hot-star signal goes to a person (TESS: 611 instead of 318 sent to a person). In a fresh injection test the global check dropped 13 planets and the star-aware check 8.

## Star-Blind Training with Counterfactual Twins

The host effect above means the models partly judge the star, not the dip. We give each of 297 TESS training stars the same dip twice: once planet-shaped ($x^{+}$, label 1) and once binary-shaped ($x^{-}$, label 0: V-shaped, second eclipse or alternating depths), with the same period, epoch and depth, so all star inputs are identical within a pair (1,800 pairs). Gradient boosting trains on these twins too; the networks are fine-tuned with

EQ|twin|\mathcal{L} = \mathcal{L}_{\mathrm{real}} + \lambda\,\mathcal{L}_{\mathrm{twin}} + \mu \max\!\left(0,\, m - (z^{+} - z^{-})\right)

where $z^{\pm}$ are the twins' logits. We measure the host bias as $H$, the AUC with which an injected planet's score separates planet hosts from false-alarm hosts ($H = 0.5$: star-blind). Through the full tool on 74 test stars, planets kept on false-alarm hosts rose from 38% to 57% (planet hosts 63% to 60%) and $H$ fell from 0.72 to 0.60; a control without twins did not change. The cost is a TESS PR-AUC of 0.938 instead of 0.950, so the tool shows this star-blind score as a second opinion. Injection training is not new [20], [21]; same-star pairs, the pair loss and $H$ are our additions.

## Our Detector: A Whitened Matched Filter

As an ECE alternative to BLS with no training, we fit an autoregressive noise model to each light curve (Yule-Walker, order by AIC), whiten it with the prediction-error filter, and correlate it with a limb-darkened transit template, as Kepler's own search does with wavelets [19]. Folding the single-event outputs $N$ and $E$ gives

EQ|mes|\mathrm{MES}(P, t_0) = \frac{\sum_k N[t_0 + kP]}{\sigma_e\sqrt{\sum_k E[t_0 + kP]}}

which is standard normal at a wrong period in white noise. On inverted light curves of 19 test stars, 80% of BLS peaks passed the 7.1 cut against 40% for MES. At an equal 10% false-alarm rate, both found 31 of 84 injected planets, so whitening gives a statistic whose threshold means more, not a more sensitive search.

## Model Set v5: Gaia DR3, Cross-Conformal Check and TLS

The released TESS model uses Gaia DR3 inputs [22] (RUWE, image shape, binary flag): gradient boosting PR-AUC 0.957 against 0.948 (difference +0.009, interval 0.002 to 0.016), 0.961 combined, though its host-bias index rises from 0.74 to 0.80. Over 20 random half splits the split check sent 67 to 542 test signals to a person; cross-conformal prediction [23] over 5 folds is steady (216 to 245). With only 5 hot-star validation planets, we cross-fitted the whole stack to score all 1,502 training and validation signals out of fold (47 hot-star planets) and calibrated the planet side per star group: test planets kept 98.3% (hot stars 93.2%, was 84.1%), false signals 95.9%, 262 sent to a person. TLS [24] gave no gain over BLS (37 against 41 of 160 injected planets at 10% false alarms).

## Open Signals and a Blind Search for New Candidates

Scores for all 4,408 TESS signals open on 1 November 2026 (1,304 strong candidates) were frozen on 17 November 2026 as a forward test. We also searched bright TESS stars (T below 11.5) that already host a planet; in the first 467 stars, 1,056 signals match no known planet or TOI. Kept signals had to be called candidates (or look clean by eye) and appear at a similar depth in SPOC and QLP [25] data (TESS-SPOC [26] as a third check). Nine survive (Table VI). The best is an 18.908-day dip on the M dwarf TOI-4342 (planets at 5.54 and 10.69 days [27]) in all nine transits. A 9.529-day signal on TOI-669 is as clear in all ten transits, and a shallow 6.583-day one on TOI-257 [29] shows in 15 of 17. On WASP-166 two single dips were noted before [28]; four dips now give a period of 40.53 or 81.05 days. To our knowledge the rest are unreported.

TABLE|New Candidates from the Blind Search (Depth from SPOC Data)
| Star | Period (d) | Depth (ppm) | SNR | Size (R⊕) | Grade |
|---|---|---|---|---|---|
| TOI-4342 | 18.908 | 1300 ± 90 | 14.4 | 2.3 | strong |
| TOI-669 | 9.529 | 433 ± 44 | 9.8 | 2.3 | strong |
| TOI-257 | 6.583 | 104 ± 8 | 13.3 | 2.1 | strong |
| HIP 8152 | 5.839 | 190 ± 20 | 9.7 | 1.5 | moderate |
| HIP 8152 | 40.753 | 540 ± 40 | 13.6 | 2.7 | moderate |
| TOI-5997 | 14.216 | 342 ± 27 | 12.8 | 1.4 | moderate |
| TOI-5493 | 1.953 | 184 ± 27 | 6.8 | 1.7 | weak |
| KELT-11 | 51.05 or 357.4 | 218 ± 18 | 12.0 | 4.9 | weak |
| WASP-166 | 40.53 or 81.05 | 460 ± 29 | 16.0 | 3.4 | strong |


# Discussion

Official labels share some evidence with our context inputs, so part of the gain measures agreement with official vetting. The search needs three dips and periods over 0.6 d; pixel checks cannot split neighbours within 21 arcsec.

# Conclusion and Future Scope

Split by star, TransitVet reaches a PR-AUC of 0.963 on Kepler and 0.950 on TESS, within the uncertainty of ExoMiner++ on shared TESS signals. A conformal check holds 95% coverage per class and abstains when unsure. Twin training cuts a host-star effect, a star-aware check repairs hot-star coverage, and our matched filter equals BLS at equal false-alarm rate. A blind search of 467 planet hosts gave nine new candidates, led by TOI-4342 at 18.9 days; they need follow-up. Code, dashboard and scores: github.com/Girinath11/transitvet, transitvet.streamlit.app.

ACK|We thank our guide, the Department of ECE, Karunya Institute of Technology and Sciences, and the ExoMiner++ team for publishing their scores. We use Kepler and TESS data from MAST (funded by NASA), the NASA Exoplanet Archive, ExoFOP, and ESA Gaia data processed by the Gaia DPAC. An AI assistant (Claude, Anthropic) helped write code and edit text; the authors checked all of it and take full responsibility.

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
REF|J. M. Jenkins, "The impact of solar-like variability on the detectability of transiting terrestrial planets," *Astrophys. J.*, vol. 575, no. 1, pp. 493–505, 2002.
REF|G. Olmschenk et al., "Identifying planetary transit candidates in TESS full-frame image light curves via convolutional neural networks," *Astron. J.*, vol. 161, no. 6, p. 273, 2021.
REF|A. Chaushev et al., "Classifying exoplanet candidates with convolutional neural networks: Application to the Next Generation Transit Survey," *Mon. Not. R. Astron. Soc.*, vol. 488, no. 4, pp. 5232–5250, 2019.
REF|Gaia Collaboration, A. Vallenari et al., "Gaia Data Release 3: Summary of the content and survey properties," *Astron. Astrophys.*, vol. 674, p. A1, 2023.
REF|V. Vovk, "Cross-conformal predictors," *Ann. Math. Artif. Intell.*, vol. 74, no. 1–2, pp. 9–28, 2015.
REF|M. Hippke and R. Heller, "Optimized transit detection algorithm to search for periodic transits of small planets," *Astron. Astrophys.*, vol. 623, p. A39, 2019.
REF|C. X. Huang et al., "Photometry of 10 million stars from the first two years of TESS full frame images: Part I," *Res. Notes AAS*, vol. 4, no. 11, p. 204, 2020.
REF|D. A. Caldwell et al., "TESS Science Processing Operations Center FFI target list products," *Res. Notes AAS*, vol. 4, no. 11, p. 201, 2020.
REF|E. Tey et al., "TESS discovery of twin planets near 2:1 resonance around early M dwarf TOI 4342," *Astron. J.*, vol. 165, no. 3, p. 93, 2023.
REF|V. B. Kostov et al., "The TESS Ten Thousand Catalog: 10,001 uniformly-vetted and -validated eclipsing binary stars detected in full-frame image data by machine learning and analyzed by citizen scientists," arXiv:2506.05631, 2025.
REF|B. C. Addison et al., "TOI-257b (HD 19916b): A warm sub-Saturn orbiting an evolved F-type star," *Mon. Not. R. Astron. Soc.*, vol. 502, p. 3704, 2021.
