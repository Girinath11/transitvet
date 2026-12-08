TITLE|Detection and Classification of Exoplanet Transit Signals in Kepler and TESS Light Curves Using Signal Processing and Machine Learning
SHORT|Detection and Classification of Exoplanet Transit Signals
AUTHOR|Girinath A|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|girinatha@karunya.edu.in
AUTHOR|Sachin Sarlin K R S|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|sachinsarlin@karunya.edu.in
AUTHOR|Akilan S|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|akilans@karunya.edu.in
AUTHOR|Misham Samuel Daystar|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|mishamsamueldaystar@karunya.edu.in
AUTHOR|R. A. Rakhi|Assistant Professor, Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|rakhira@karunya.edu.in
ABSTRACT|Transit surveys find far more periodic dips than people can check, and most are not planets. We present TransitVet, an open pipeline that searches a Kepler or TESS light curve for repeating dips and gives each signal a calibrated score and a call: keep, drop, or needs a person. Under one strict protocol (split by star, every choice on validation stars, test stars used once) we compare a threshold rule, gradient boosting on vetting statistics, the AstroNet CNN, a pretrained patch Transformer and a Mamba-2 state-space model. The released combination of gradient boosting, Mamba-2 and the Transformer reaches a precision-recall AUC of 0.963 on Kepler and 0.961 on TESS, within the uncertainty of ExoMiner++ on shared TESS signals. Class-conditional conformal prediction holds 95% coverage on test stars. An injection-recovery test of the whole pipeline shows that the call on a recovered planet depends on the host star, and that one shared coverage rule kept only 84% of planets on hot stars. Cross-fitting the whole model stack gives enough calibration data to make the check star-aware, raising this to 93%. Training with counterfactual twins, the same star with a planet-shaped or a binary-shaped dip, lowers a host-bias index from 0.72 to 0.60 in the full tool. A whitened matched-filter detector matches box least squares at an equal false-alarm rate with a better-calibrated statistic. Code, dashboard and scores for 4,408 open TESS signals are public.
KEYWORDS|Exoplanets, Transit photometry, Kepler, TESS, Deep learning, Gradient boosting, Mamba-2, Transformer, Conformal prediction, Signal processing.

# Introduction

Space photometry missions measure the brightness of hundreds of thousands of stars and search the light curves for small periodic dips. Kepler [1] and TESS [2] have produced tens of thousands of such threshold-crossing events, but only a minority are planets. The rest are eclipsing binaries, light from a nearby eclipsing star that falls in the same pixels, stellar variability, or instrumental noise. Deciding which signals deserve follow-up is called vetting. By hand it is slow, and the catalogues show that people do not always agree.

Machine learning has become a standard aid for vetting. AstroNet [3] showed that a one-dimensional convolutional network on phase-folded light curves ranks Kepler planet candidates above false positives with high accuracy. Later work moved this to TESS [4] [5], added more diagnostic inputs (ExoMiner [7]; ExoMiner++ [8]), and tried attention-based models [6]. Two practical questions remain less explored in the papers we read. First, how much do reported numbers depend on how the data are split? Second, how should a tool show its uncertainty, when a confident wrong answer costs telescope time?

This paper describes TransitVet, a light pipeline that runs from a downloaded light curve to a scored list of signals, and the evaluation behind it. Our contributions are:

- **A fair comparison.** A reproduction of AstroNet, and one protocol (split by star, choices on validation stars, test stars used once) under which a rule, gradient boosting, AstroNet, a pretrained Transformer and Mamba-2 are compared on Kepler and TESS (Sections IV and V).
- **A combined score with a coverage check** that sends signals the models cannot place to a person, made steady by cross-conformal calibration and star-aware by cross-fitting (Section III-F, 5.5, 5.9 and 5.12).
- **An injection-recovery test of the whole pipeline**, which measures what the search finds and what the classifier then calls it, and exposes a host-star effect (Section VI).
- **Star-blind training with counterfactual twins** and a host-bias index that measures how much a vetter judges the star instead of the dip (Sections III-J and V-K).
- **A whitened matched-filter detector** compared with BLS at an equal false-alarm rate (Sections III-I and V-J).
- **An open tool** with a dashboard, Gaia DR3 context inputs and scores for 4,408 open TESS objects of interest (TOIs), frozen as a forward test (Sections VII and VIII).

We make no claim of planet discoveries. Every positive output is a planet candidate. Conformal prediction has been applied to transit detection before (ExoVeil) [9], so we make no priority claim for it.

# Related Work

**Vetting networks.** Shallue and Vanderburg [3] introduced global and local folded views and a convolutional network for Kepler; the idea was carried to K2 [10] and TESS [4] [5]. ExoMiner [7] adds the diagnostics a human vetter uses, and ExoMiner++ [8] extends it to TESS and is our main external comparison. Transformers have been applied to vetting [6]; in the vetting papers we read, we did not find Mamba-2 [11] applied to folded light curves.

**Uncertainty and completeness.** Conformal prediction [12] [13] gives prediction sets with a coverage guarantee that does not depend on the model; ExoVeil [9] used it to rank transit detections. Most vetting papers report classifier metrics on catalogue signals only; we also inject planets through the full pipeline, because a planet that is found but then called a false alarm is still lost to the user.

# Data and Pipeline

## Data and Labels

Table I lists the data. For Kepler we use the Q1–Q17 DR24 threshold-crossing events and the autovetter training labels used by AstroNet: planet candidate (PC) = 1; astrophysical false positive (AFP) and non-transiting phenomenon (NTP) = 0 [14]. Light curves are the Kepler long-cadence files from MAST. For TESS we use the TOI table [15], downloaded from the NASA Exoplanet Archive on 1 November 2026, and the SPOC 2-minute light curves. Confirmed (CP) and known (KP) planets are labelled 1; false positives (FP) and false alarms (FA) are labelled 0. Planet candidates (PC) and ambiguous planet candidates (APC) have no final label. We use them for pretraining (without labels) and score them in Section VII.

TABLE|Data sets. Splits are by star: all signals of a star go to the same part
| Set | Signals | Stars | Labels | Split (train / validation / test signals) |
|---|---|---|---|---|
| Kepler DR24 | 15,737 | 9,865 | PC = 1; AFP, NTP = 0 | 70/15/15 by star: 11,053 / 2,311 / 2,373 |
| TESS labelled TOIs | 2,502 | 2,357 | CP, KP = 1 (1,388); FP, FA = 0 (1,114) | 50/10/40 by star: 1,243 / 259 / 1,000 |
| TESS open TOIs | 4,408 | 4,294 | none (3,964 PC, 439 APC, 5 blank) | scored only |

All 6,910 TOIs with SPOC 2-minute data, on 6,611 stars, were processed with no failures. The Kepler test set holds 519 planet candidates and 1,854 false signals on 1,480 stars. The TESS test set holds 542 planets and 458 false signals on 943 stars, so a random score would reach a PR-AUC of 0.54 there. The TESS split gives the test set a larger share than usual (40%) so that TESS results have usable error bars.

## Light-curve Preparation and Search

Fig. 1 shows the pipeline.

FIG|fig_pipeline.png|full|The TransitVet pipeline. The three models feed a logistic combiner. The combined score sets the verdict, and a separate conformal combiner sets the 95% check. The transit fit, the dip-timing check and the detection chance are shown to the user but do not change the score.

- **Cleaning.** We keep points with quality flag 0. TESS sectors are binned to 30 minutes before detrending, so Kepler and TESS views have similar sampling.
- **Detrending.** For the search we use a time-windowed biweight filter (wōtan) [16] with a 1-day window. Upward outliers above 5 robust standard deviations are removed; dips are kept. For the folded views we use the piecewise spline of AstroNet, so that our views match its inputs.
- **Search.** Box least squares (BLS) [17] from 0.6 d to a third of the data span (at most 500 d). A signal needs a BLS signal-to-noise ratio of at least 7.1. Up to five signals are kept per star, and each is masked before the next search. If every second dip is empty, the period is doubled.
- **Folded views.** As in AstroNet, each signal gives a global view of 2,001 bins over the whole orbit and a local view of 201 bins spanning ±4 transit durations (Fig. 2).

FIG|fig_views.png|col|Global and local views of two Kepler test signals: a planet candidate (top) and a false alarm on a strongly variable star (bottom). These two views are the input to the CNN, the Transformer and Mamba-2.

## Vetting Statistics

From the detrended light curve we compute ten statistics that a human vetter would look at:

- dip depth and signal-to-noise ratio
- odd/even depth difference, in standard deviations
- depth and significance of a dip at half an orbit (secondary eclipse)
- a shape ratio separating U-shaped from V-shaped dips
- number of dips seen
- period and duration
- coverage of the local view

Heavy-tailed statistics are passed through a signed logarithm. A further check measures whether each single dip looks like the median dip (Section III-G).

## Star and Pixel Context

- **TESS Input Catalog.** We take the star radius and the contamination ratio (light from neighbours) from the TESS Input Catalog v8.2. The planet size is estimated from the depth and the star radius.
- **Light-position check.** The flux-weighted centroid shift during the dip is measured, and its significance and implied source offset are used as inputs. Its formal significance is inflated by correlated noise (median about 7 sigma even for Kepler planet candidates). The models learn its real scale, but user warnings use thresholds set on training signals (Kepler: shift above 10 sigma and source more than 30 arcsec away).
- **Gaia DR2 (TESS only).** For each TESS host we query Gaia DR2 [18] at MAST within 60 arcsec. The TIC position is first moved to the Gaia epoch (2015.5) with the star's proper motion. The target is the brightest Gaia source within 3 arcsec, or within 10 arcsec for fast-moving stars. 7,815 of the 7,826 TOI hosts matched. Thirteen numbers enter the TESS model: the star's astrometric excess noise and its significance, fit quality, radial-velocity error, colour excess and parallax signal-to-noise; the number and light of Gaia sources within one and two TESS pixels; the brightest neighbour's magnitude difference and distance; and the dip depth that neighbour would need to fake the signal. The released model set uses Gaia DR3 instead (Section V-L).
- **Difference images (TESS).** For each sector we form the out-of-dip minus in-dip image from the target pixel file and fit a two-dimensional Gaussian to it. Noise is measured at fake dip times between the real ones. The offsets are combined across sectors (at most two per star). This follows the idea of the pipeline difference-image centroid test, but uses a Gaussian instead of the instrument's real point-spread model. It is used as a verdict rule, not as a score input (Section V-D).

## Models

TABLE|The models. All neural models read the same two views. Settings were chosen on validation stars only
| Model | Input | Settings |
|---|---|---|
| Threshold rule | depth, SNR, odd/even | three limits by grid search on training stars |
| Gradient boosting (GB) | vetting statistics, star and pixel context (+ Gaia on TESS) | histogram GB (scikit-learn), up to 500 iterations, learning rate 0.05, early stopping; 5 seeds averaged |
| AstroNet CNN | both views | as Shallue and Vanderburg [3]: 9.9 M parameters, Adam 2×10⁻⁴, batch 256; checkpoint chosen on validation PR-AUC |
| Patch Transformer | 63 global patches of 32 bins + 26 local patches of 8 bins | 4 layers, width 128, 4 heads, pre-norm, 0.55 M parameters; pretraining AdamW 3×10⁻⁴, fine-tuning AdamW 10⁻⁴, both with a one-cycle schedule |
| Mamba-2 | the same 89 patches | 4 bidirectional Mamba-2 blocks in the state-space-duality form, width 64, state 32, 0.16 M parameters, dropout 0.2, weight decay 0.1, time-flip and noise augmentation; AdamW 10⁻³ |

**Pretraining.** The Transformer is pretrained by masking 40% of patches and reconstructing them (mean squared error). This uses 15,456 views without labels: the 11,053 Kepler training signals and 4,403 open TESS TOIs. No validation or test star is used.

**TESS training.** The neural models are trained on Kepler and fine-tuned on TESS training stars. GB is trained on TESS training stars directly.

**Mamba-2 implementation.** We wrote Mamba-2 in plain PyTorch using its matrix ("state-space duality") form. On the released weights it agrees with the step-by-step recurrence to within 2×10⁻¹⁵ in double precision. It has 0.16 M parameters, against 9.9 M for the AstroNet CNN and 0.55 M for the Transformer. Because a folded light curve has no arrow of time, each block runs in both directions.

## Combined Score and the 95% Check

Each model's output is calibrated with isotonic regression on validation stars. The combined score is a logistic regression on the three models' log-odds (GB, Mamba-2 and Transformer), also fitted on validation stars. The fitted weights are 0.54, 0.35 and 0.14 on Kepler, and 0.99, 0.01 and 0.17 on TESS. On TESS the combined score therefore rests almost entirely on gradient boosting.

For the coverage check we split the validation stars in two halves by star. Half A fits a second combiner; half B (1,157 Kepler and 129 TESS signals) calibrates it. With class-conditional (Mondrian) split conformal prediction at α = 0.05, we set two cut-offs, one per class, from the calibration scores. For a new signal, "planet" stays in the prediction set if its nonconformity score is below the planet cut-off, and likewise for "false alarm". If only planet remains, the call is **keep**. If only false alarm remains, the call is **drop**. If both or neither remain, the signal goes to a person. If new signals are exchangeable with the calibration signals, at least 95% of real planets keep "planet" in their set, and at least 95% of false alarms keep "false alarm". The check is a statement about each class, not about the share of keep calls that are planets. In the tool, a signal also goes to a person when the conformal call and the combined score point different ways (keep with a score below 0.5, or drop with a score of 0.5 or more).

## Verdict Rules

The verdict is **candidate** if the combined score is at least 0.5 and **false alarm** otherwise. It becomes **uncertain** in any of these cases:

- the score is between 0.35 and 0.65
- all three single models disagree with it
- fewer than 3 dips are seen
- a second, separate dip appears at the same period
- the difference image points to a neighbour
- for signals with 6 dips or fewer, fewer than 3 single dips are seen at 3 sigma and within 50% of the median depth ("dips alike")

The last rule was added after we raised the search to five signals per star, which produced long-period signals built from one or two odd events. Its thresholds were fixed before testing.

Two further outputs are display only. A batman transit fit [19] gives the period, size ratio and shape. A dip-timing check fits each dip with a trapezoid and uses the timing errors of Carter et al. [20]; it flags timing variations when at least 4 dips are timed, the robust scatter is at least 3 times the errors, and the excess is at least 5 sigma.

## Mathematical Formulation

The models we use are known ones. What this section fixes is how they are joined into one detector and classifier, written as equations in the order in which the code runs them. The symbols match the released implementation.

**Signal model.** A light curve is a set of samples $f_i$ at times $t_i$, $i = 1, \dots, N$. We model it as a slow stellar trend multiplied by a periodic box-shaped dip, plus noise:

EQ|jmodel|f_i = s(t_i)\left[1 - \delta\, b(t_i)\right] + n_i

EQ|jbox|b(t) = \mathbf{1}\left\{|\phi(t)|\,P < D/2\right\}

Here $\delta$ is the fractional depth, $P$ the period, $t_0$ the mid-time of a dip, $D$ the duration, and $\phi(t) = \left((t - t_0)/P + 1/2 \bmod 1\right) - 1/2$ the orbital phase in $[-1/2, 1/2)$. The noise $n_i$ includes white noise, correlated instrument noise and other stellar signals.

**Detrending.** The trend is estimated by a time-windowed biweight location (window 1 d), a robust low-pass filter; dips much shorter than the window pass into the residual $g_i = f_i/\hat{s}(t_i)$, which the search uses.

**Box search.** For a trial $(P, t_0, D)$, let $I$ be the $N_I$ points inside the box and $O$ the $N_O$ points outside. The least-squares depth of a box and its signal-to-noise ratio are

EQ|jbls|\hat{\delta} = \bar{g}_O - \bar{g}_I,\qquad \mathrm{SNR}(P, t_0, D) = \frac{\hat{\delta}}{\sigma\sqrt{1/N_I + 1/N_O}}

with the robust noise level $\sigma = 1.4826\,\mathrm{MAD}(g)$. For white Gaussian noise, {{jbls}} is the normalised output of a matched filter whose template is the box $b$; BLS evaluates it on a grid of periods from 0.6 d to a third of the data span, phases and durations, and keeps the maximum. A detection needs $\max \mathrm{SNR} \ge 7.1$. The found signal is masked and the search repeated, up to five times.

**Folded views.** Each signal is folded at its period into a global view (2,001 bins over the orbit) and a local view (201 bins over $|\phi P| \le 4D$), each shifted and scaled so that its median is 0 and its deepest bin is $-1$.

**Vetting statistics.** A depth $\delta_A$ is measured from in-dip points $A$ against reference points 1.5 to 3 durations from the dip centre, with error $\sigma_A$ from their robust scatter. The depth signal-to-noise ratio is $\delta/\sigma$ over all dips. The odd/even test compares odd and even orbits, the secondary test looks for a dip at phase 1/2, and the shape ratio compares the whole dip with its middle half (the core):

EQ|jstats|z_{\mathrm{oe}} = \frac{|\delta_{\mathrm{odd}} - \delta_{\mathrm{even}}|}{\sqrt{\sigma_{\mathrm{odd}}^2 + \sigma_{\mathrm{even}}^2}}

EQ|jstats2|z_{\mathrm{sec}} = \frac{\delta_{\mathrm{sec}}}{\sigma_{\mathrm{sec}}},\qquad r_{\mathrm{shape}} = \frac{\delta_{\mathrm{full}}}{\delta_{\mathrm{core}}}

An eclipsing binary at twice the found period gives a large $z_{\mathrm{oe}}$, one with a visible secondary eclipse a large $z_{\mathrm{sec}}$, and a V-shaped grazing eclipse a small $r_{\mathrm{shape}}$; a flat-bottomed planet transit gives $r_{\mathrm{shape}}$ near 1.

**Gradient boosting** adds up to 500 regression trees, each fitted to the gradient of the log-loss ($\eta = 0.05$, early stopping), on the statistics and context numbers.

**Patch tokens.** The global view, padded to 2,016 bins, is cut into 63 patches $\mathbf{x}_k \in \mathbb{R}^{32}$, and the local view, padded to 208 bins, into 26 patches $\mathbf{x}_k \in \mathbb{R}^{8}$. Each patch becomes a token

EQ|jtok|\mathbf{e}_k = \mathbf{W}_{v}\,\mathbf{x}_k + \mathbf{c}_{v} + \mathbf{p}_k

with a weight matrix $\mathbf{W}_v$ and embedding $\mathbf{c}_v$ for each view $v$ and a learned position embedding $\mathbf{p}_k$. The Transformer and Mamba-2 read the same 89 tokens.

**Transformer.** Four pre-norm layers of multi-head self-attention (4 heads of 32) with a class token; it is first pretrained to rebuild 40% of masked patches.

**Mamba-2.** Mamba-2 [11] replaces attention by a selective state-space recurrence. Inside each block the tokens pass a linear layer, a short causal convolution and a SiLU, giving for each step $t$ and head an input $\mathbf{x}_t \in \mathbb{R}^{32}$, input-dependent vectors $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^{32}$ and a step size $\Delta_t$. The state $\mathbf{h}_t \in \mathbb{R}^{32 \times 32}$ is updated as

EQ|jssm|\mathbf{h}_t = e^{\Delta_t a}\,\mathbf{h}_{t-1} + \Delta_t\,\mathbf{B}_t\mathbf{x}_t^{\top},\qquad \mathbf{y}_t = \mathbf{h}_t^{\top}\mathbf{C}_t + D\,\mathbf{x}_t

with $\Delta_t = \mathrm{softplus}(\cdot) > 0$ and $a = -e^{a_{\log}} < 0$ learned per head, so the memory decays at a rate that the input itself sets. This is a linear time-varying filter whose pole $e^{\Delta_t a}$ lies inside the unit circle, so it is always stable. It is computed in its matrix (state-space duality) form, and each block scans the tokens forwards and backwards, because a folded light curve has no arrow of time. After 4 blocks, the score is a linear layer on the mean token.

**Calibration and combination.** Each model's raw score $s_m$ is calibrated for display by isotonic regression on validation stars,

EQ|jiso|\hat{g}_m = \operatorname*{arg\,min}_{g \in \mathcal{G}_{\uparrow}} \sum_{i \in \mathrm{val}} \left(y_i - g(s_{m,i})\right)^2

where $\mathcal{G}_{\uparrow}$ is the set of non-decreasing functions. The combined score is a logistic regression on the raw log-odds of the three models,

EQ|jcomb|p = \sigma\left(\beta_0 + \sum_{m=1}^{3}\beta_m\,\ln\frac{s_m}{1 - s_m}\right)

with $s_m$ clipped to $[10^{-4}, 1 - 10^{-4}]$ and $m$ running over GB, Mamba-2 and the Transformer. The weights are fitted on validation stars by L2-regularised maximum likelihood; their values are given in Section III-F.

**The 95% check.** A second combiner of the same form, fitted on half A of the validation stars, gives a score $\tilde{p}$. Its nonconformity is $r(x, 1) = 1 - \tilde{p}(x)$ for the class planet and $r(x, 0) = \tilde{p}(x)$ for false alarm. For class $c$ with $n_c$ calibration signals in half B, the cut-off is an order statistic,

EQ|jq|\hat{q}_c = r_{(k_c)}^{(c)},\qquad k_c = \left\lceil (n_c + 1)(1 - \alpha) \right\rceil

the $k_c$-th smallest nonconformity among the calibration signals of class $c$. The prediction set and its class-conditional guarantee are

EQ|jset|\Gamma(x) = \left\{c \in \{0, 1\} : r(x, c) \le \hat{q}_c\right\}

EQ|jguar|\Pr\left(Y \in \Gamma(X) \mid Y = c\right) \ge 1 - \alpha,\qquad c \in \{0, 1\}

for any new signal exchangeable with the calibration signals of its class, whatever the models are. This is the guarantee of class-conditional (Mondrian) split conformal prediction [12]. In terms of the score, planet is in the set if $\tilde{p} \ge 1 - \hat{q}_1$ and false alarm if $\tilde{p} \le \hat{q}_0$. At $\alpha = 0.05$ the fitted cut-offs are $\hat{q}_1 = 0.711$ and $\hat{q}_0 = 0.245$ on Kepler, so a signal is kept if $\tilde{p} \ge 0.289$, dropped if $\tilde{p} \le 0.245$, and sent to a person in between. On TESS they are $\hat{q}_1 = 0.789$ and $\hat{q}_0 = 0.912$, so a signal is kept only if $\tilde{p} > 0.912$ and dropped only if $\tilde{p} < 0.211$. The wide TESS band follows from the small calibration set and the overlap of the classes, and explains why about a third of TESS signals go to a person (Section V-E).

**Metrics.** PR-AUC is computed as average precision. The 95% intervals come from 2,000 bootstrap samples in which test stars, not signals, are drawn with replacement.

**Expected signal-to-noise ratio.** For the injection test and the detection chance shown in the tool, a planet of radius ratio $k$ and duration $T$ has

EQ|jexp|\mathrm{SNR}_{\mathrm{exp}} = \frac{k^2}{\sigma}\sqrt{N\,T/P}

where $N$ is the number of points and $\sigma$ the robust scatter of the detrended light curve.

## Our Own Detector: a Whitened Matched Filter

The BLS search of Section III-B treats the noise as white and the dip as a box, and it keeps a signal when its SNR passes a fixed 7.1. After detrending, real light curves still hold correlated noise (granulation, spots, pulsation, instrument drifts). Then the BLS SNR is not a calibrated statistic, and the same cut gives a different false-alarm rate on each star. As an alternative built only from detection theory, with no training, we wrote a whitened matched-filter detector (`transitvet/wmf.py`). Whitening before matched filtering is also used in the Kepler mission's own transit search [21]; the implementation, the CFAR normalisation and the test below are ours.

**Noise model and whitening.** On a uniform time grid with gaps given zero weight, the detrended light curve $x[n]$ is modelled as an autoregressive process of order $p \le 24$ (chosen by AIC), with coefficients from the Yule-Walker equations; the prediction-error filter

EQ|jwhite|e[n] = x[n] - \sum_{k=1}^{p} a_k\, x[n-k]

whitens the noise and restarts after each gap. Its robust scatter is $\sigma_e$.

**Matched filter.** The template $h[m]$ is a transit of unit depth and duration $D$ with quadratic limb darkening ($u_1 = 0.40$, $u_2 = 0.25$). It passes the same filter, giving $h_w[m]$. For a dip centred at sample $n$,

EQ|jmf|N[n] = \sum_m e[n+m]\,h_w[m],\qquad E[n] = \sum_m v[n+m]\,h_w[m]^2

EQ|jses|\mathrm{SES}[n] = \frac{N[n]}{\sigma_e\sqrt{E[n]}}

where $v$ marks samples with data, and $N[n]/E[n]$ is the least-squares depth of a dip at $n$. Both sums are computed with the FFT.

**Folding.** For period $P$ and epoch $t_0$, the single events add coherently into the multiple-event statistic

EQ|jmes|\mathrm{MES}(P, t_0, D) = \frac{\sum_{k} N\left[t_0 + kP\right]}{\sigma_e\sqrt{\sum_{k} E\left[t_0 + kP\right]}}

With white Gaussian noise, MES is a standard normal variable at a wrong $(P, t_0)$, so it is the generalised likelihood-ratio statistic for a dip of known shape and unknown depth. At least 3 dips must contribute.

**CFAR normalisation.** For each duration, the periodogram $\mathrm{MES}_{\max}(P)$ has its own noise floor. As in a cell-averaging CFAR detector in radar, the top peak is also standardised against the median and robust spread of all period cells,

EQ|jcfar|z = \frac{\mathrm{MES}_{\max} - \mathrm{med}_P\,\mathrm{MES}_{\max}(P)}{1.4826\,\mathrm{MAD}_P\,\mathrm{MES}_{\max}(P)}

so that one threshold on $z$ aims at the same false-alarm rate on every star.

**Fair test.** Both detectors read the same detrended light curves with each star's catalogued dips removed. The inverted curve (dips turned into bumps) measures each detector's false-alarm level; planets are then injected one at a time, and recovery is compared at thresholds giving the same false-alarm rate.

## Star-blind Training with Counterfactual Twins

Section VI shows that a recovered synthetic planet is called a candidate far more often on a planet host than on a false-alarm host: a model can lower its loss by learning which stars give false alarms, not only what the dip looks like, and the usual test cannot see this because test stars share it. We therefore train with counterfactual twins: two copies of the same star's light curve that differ only in the shape of one added dip.

For a training star with light curve $f(t)$ we draw a period $P$, epoch $t_0$, impact parameter $b$ and a depth $\delta$ that gives an expected signal-to-noise ratio between 7 and 60 (Eq. {{jexp}}), and build

EQ|jtwin|f^{+}(t) = f(t)\, m_{\mathrm{pl}}(t), \qquad f^{-}(t) = f(t)\, m_{\mathrm{EB}}(t)

where $m_{\mathrm{pl}}$ is a limb-darkened planet transit (batman) with $(P, t_0, \delta, b)$ and $m_{\mathrm{EB}}$ is an eclipsing-binary-shaped dip of the same period, epoch, duration $D$ and depth, of one of three kinds: a V-shaped grazing eclipse; a flat eclipse with a second eclipse at phase 0.5 (20 to 80% of the depth); or eclipses whose depths alternate by 30 to 60%. Both twins go through the tool's own feature path (folded views, check numbers, the centroid check, and the star's TIC and Gaia numbers), so every star-level input is identical within a pair. The planet twin is labelled 1 and the binary twin 0. We used 297 TESS training stars (half host a labelled planet, half a labelled false positive), six draws per star and at most the first four sectors, giving 1,800 pairs. No validation or test star was used.

Gradient boosting is trained on the real training signals plus the twins, with the twins weighted so that they carry $\lambda$ times the weight of the real signals. The neural models start from the released weights and are fine-tuned with

EQ|jtwinloss|\mathcal{L} = \mathcal{L}_{\mathrm{real}} + \lambda\,\mathcal{L}_{\mathrm{twin}} + \mu \max\!\left(0,\; m - (z^{+} - z^{-})\right)

where $\mathcal{L}_{\mathrm{real}}$ is the cross-entropy on real signals, $\mathcal{L}_{\mathrm{twin}}$ the mean cross-entropy on both twins, and $z^{\pm}$ the logits of the two twins of one pair. The last term asks the planet twin to out-score its own binary twin by a margin $m$ on the same star; since the star is the same, only the dip shape can do this. We set $\lambda = \mu = 1$, $m = 2$ for the networks (3 epochs) and $\lambda = 0.5$ for gradient boosting (chosen on validation stars). A control fine-tunes on real signals only.

**Host-bias index.** To measure the shortcut, we place planet twins on held-out stars and compute

EQ|jhb|H = \Pr\left(p(x) > p(x')\right)

for an injected planet $x$ on a planet host and $x'$ on a false-alarm host: the AUC with which the score of an injected planet reveals the kind of host star. A star-blind vetter has $H = 0.5$.

# Evaluation Protocol

- **Split by star.** All signals from one star go to the same part. Signals on the same star share noise, systematics and often the same astrophysics (for example, both eclipses of a binary). A split by signal lets a model learn the star rather than the signal.
- **Validation only.** Every choice uses validation stars only: hyperparameters, checkpoints, calibrators, combiner weights, conformal cut-offs and verdict thresholds. Test stars were scored once, at the end.
- **Seeds.** Neural models were trained with 5 seeds (3 for ablations and label-fraction runs). We report the mean ± standard deviation of single models and the score of the 5-model average.
- **Metrics.** The main metric is the area under the precision-recall curve (PR-AUC, average precision). It is more informative than ROC-AUC when classes are unbalanced, as on Kepler, where 22% of test signals are planet candidates. We also report counts at the tool's own rule (score ≥ 0.5), calibration error (ECE, 15 equal-width bins) and conformal coverage.
- **Uncertainty.** Uncertainty on PR-AUC and on differences comes from 2,000 bootstrap resamples of test stars, not of signals.
- **Cross-validation.** As an extra check, 5-fold cross-validation by star uses every labelled star once as a test star (Section V-H). The main tables use the fixed split.

# Results

## Reproducing AstroNet

Under AstroNet's own split by signal (random seed 123; test 1,574 signals), the average of 10 models in our PyTorch reproduction reaches accuracy 0.955 and ROC-AUC 0.989. The original paper reports 0.960 and 0.988. The mean single model reaches 0.951 ± 0.004 and 0.987 ± 0.001. Under a split by star with the same proportions (80/10/10; test 1,576 signals), the 10-model average gives accuracy 0.951, ROC-AUC 0.982 and PR-AUC 0.943, against PR-AUC 0.948 under the split by signal. The two test sets differ, so the gap is not a paired comparison. It is, however, in the direction expected if a split by signal leaks information through shared stars.

## Kepler

TABLE|Kepler test (2,373 signals, split by star 70/15/15). Mean ± s.d. over seeds; the last column is the 5-model average where one exists
| Model | PR-AUC | ROC-AUC | 5-model average PR-AUC |
|---|---|---|---|
| Threshold rule | 0.463 | 0.815 | |
| GB, light-curve statistics only | 0.885 ± 0.005 | 0.972 ± 0.001 | |
| Transformer, no pretraining | 0.923 ± 0.002 | 0.976 ± 0.001 | 0.930 |
| Mamba-2 | 0.926 ± 0.004 | | 0.934 |
| Transformer, pretrained | 0.931 ± 0.002 | 0.979 ± 0.001 | 0.932 |
| AstroNet CNN | 0.941 ± 0.003 | 0.984 ± 0.001 | 0.947 |
| GB with star and pixel context | | 0.986 | 0.947 (5 seeds averaged) |
| **Combined (GB + Mamba-2 + Transformer)** | | **0.991** | **0.963** (95% interval 0.945–0.980) |

A frozen time-series foundation model (MOMENT-1-small) with a logistic probe reached 0.918 and added nothing to the combined score. Replacing Mamba-2 with the AstroNet CNN in the combiner gives 0.968. The difference is within the bootstrap uncertainty, and we ship the Mamba-2 version. At the 0.5 rule, the combined score rejects 1,804 of 1,854 false signals and keeps 482 of 519 planet candidates. Fig. 3 shows the precision-recall curves.

FIG|fig_pr_curves.png|full|Precision-recall curves on the test stars for the three models in the tool and their combination (PR-AUC in brackets). Left: Kepler. Right: TESS.

**Ablations (supplementary material).** For the CNN, the global view alone loses 0.019 PR-AUC and the local view alone loses 0.056. Replacing AstroNet's spline with our biweight detrending changes PR-AUC by +0.004. For GB on light-curve statistics, the dip shape matters most: removing it costs 0.060. Next come period and duration (0.033), the secondary eclipse (0.024) and depth and SNR (0.017). The odd/even statistic adds nothing measurable. Adding the context inputs (light position, planet size, contamination) raises GB from 0.885 to 0.947. Leaving out the planet size alone costs 0.011.

**Pretraining with few labels (Table IV).** Masked-patch pretraining helps the Transformer most when labels are scarce.

TABLE|Kepler test PR-AUC against the share of labelled training stars (3 seeds; 5 at 100%)
| Labels used | Training signals | Transformer, pretrained | Transformer, no pretraining | Gain | AstroNet CNN |
|---|---|---|---|---|---|
| 10% | 1,111 | 0.855 ± 0.008 | 0.830 ± 0.013 | +0.026 | 0.899 ± 0.023 |
| 25% | 2,761 | 0.900 ± 0.003 | 0.900 ± 0.003 | +0.001 | 0.921 ± 0.011 |
| 50% | 5,523 | 0.923 ± 0.005 | 0.914 ± 0.003 | +0.010 | 0.933 ± 0.001 |
| 100% | 11,053 | 0.931 ± 0.002 | 0.923 ± 0.002 | +0.007 | 0.941 ± 0.003 |

At every label fraction the CNN stays ahead of both Transformers. At this data size (about 11,000 training signals), neither attention nor a state-space model beats the convolutional baseline on Kepler views.

## TESS and Transfer from Kepler

TABLE|TESS test PR-AUC (1,000 signals; random = 0.542). Mean ± s.d. over 5 seeds
| Model | Kepler-trained, unchanged | Fine-tuned on TESS | TESS only |
|---|---|---|---|
| GB, light-curve statistics | 0.800 ± 0.005 | | 0.876 ± 0.006 |
| AstroNet CNN | 0.835 ± 0.005 | 0.858 ± 0.006 | 0.822 ± 0.009 |
| Transformer, pretrained | 0.819 ± 0.003 | 0.842 ± 0.002 | 0.795 ± 0.013 |
| Mamba-2 | 0.840 | 0.852 | 0.808 |

For the neural models, pretraining on Kepler and fine-tuning on TESS beats training on TESS alone. This is expected with only 1,243 TESS training signals. Models used unchanged from Kepler are poorly calibrated on TESS: ECE is 0.146 for the CNN and 0.182 for the Transformer. Isotonic calibration on TESS validation stars brings this to 0.058 and 0.060 (supplementary material). In-mission Kepler calibration is already good (ECE 0.018 and 0.022).

The tool's TESS models are the fine-tuned networks (5-model averages: Mamba-2 0.861, Transformer 0.844) and GB with context inputs. Light-curve statistics plus star context carry most of the TESS performance. Planet size and contamination alone lift GB from 0.883 to 0.940. The light-position check helps less on TESS (to 0.890 on its own), because TESS pixels are 21 arcsec wide. The combined score reaches 0.946 without Gaia.

## Gaia Context and Difference Images on TESS

Adding the 13 Gaia numbers to GB raises its TESS test PR-AUC from 0.940 to 0.947, and the combined score from 0.946 to 0.950 (95% interval 0.933–0.964). The gain of the combined score is +0.004, with a bootstrap interval over stars of −0.008 to +0.016, so it is likely but not proven. The effect is clearer at the 0.5 rule and in the coverage check:

- False signals rejected rise from 363 to 382 of 458, while planets kept go from 492 to 493 of 542.
- Signals sent to a person at the 95% level fall from 508 to 318 of 1,000.

Dropping one Gaia number at a time on validation stars shows the radial-velocity error matters most (0.014 PR-AUC), followed by the neighbour-depth test and parallax signal-to-noise (0.005 each). Radial-velocity errors exist only for stars brighter than about G = 13, so about half the stars lack this input. Gradient boosting handles missing values natively.

The difference-image check could be measured for about 70% of TESS test signals. With a threshold chosen on validation stars (offset above 5 sigma and more than 10 arcsec), it flags 19 of 542 test planets (3.5%) and 113 of 458 false signals (24.7%). Used as a score input in an earlier model version it did not change PR-AUC, so we use it as a verdict rule: a flagged candidate becomes uncertain. With the released models, this moves 19 of the 76 false signals that the combined score calls candidates, at the cost of 16 of 493 candidate planets moved to uncertain.

## The 95% Check

TABLE|Class-conditional split conformal prediction at α = 0.05 on test stars. Planet cov. and false cov. are the shares of planets with "planet" and of false signals with "false alarm" in their conformal set. The keep, drop and person counts are the tool's calls, which also send score/check disagreements to a person
| Mission (test signals) | Planet cov. | False cov. | Keep | Drop | Needs a person | Planets dropped |
|---|---|---|---|---|---|---|
| Kepler (2,373) | 95.8% | 95.3% | 532 | 1,786 | 55 | 19 |
| TESS (1,000) | 98.0% | 96.3% | 387 | 295 | 318 | 11 |

Coverage meets the 95% target for both classes on both missions. On Kepler almost every signal gets a firm call: 90.6% of keep calls are planet candidates and 98.9% of drop calls are false. On TESS about a third of signals go to a person, because the classes overlap more and only 129 signals calibrate the cut-offs (Sections V-I and V-L return to this). The tool says when it cannot separate a signal rather than giving a confident score it cannot back up.

## Comparison with ExoMiner++

ExoMiner++ publishes out-of-fold scores for TESS SPOC 2-minute signals from sectors 1–67. We matched our TESS test signals by TIC number and period (within 1%). 542 of the 1,000 matched: 347 planets and 195 false signals. The rest were not detected by the SPOC 2-minute pipeline in those sectors. On these 542 signals, TransitVet reaches a PR-AUC of 0.968 and ExoMiner++ 0.973. The difference is −0.005, with a bootstrap interval over stars of −0.019 to +0.010. The average of the two scores reaches 0.982. This average was examined on the test set, so we treat it as a finding to confirm, not a tuned result.

The comparison is not like for like. ExoMiner++ uses SPOC data-validation products, including difference images, and its own training set. TransitVet starts from light-curve files and catalogues, and also scores dips found by its own search and Kepler stars. We did not establish whether the ExoMiner++ cross-validation folds keep all signals of a star together; if they do not, its out-of-fold scores could be slightly optimistic.

## Errors and Speed

On the Kepler test set, the CNN's 75 false positives are mostly clean, planet-like dips, probably rejected for information it does not see, such as centroid motion; this is the gap the context inputs close. Inference takes microseconds per signal for gradient boosting and about a millisecond for the networks; a whole-star run is dominated by download, detrending and the search (about 2 minutes per TESS star on one core).

## Cross-validation Over All Labelled Stars

To use every labelled star once as a test star, we also ran 5-fold cross-validation by star, refitting every model, the combiner and the 95% check in each fold on that fold's training and validation stars only.

TABLE|Five-fold cross-validation by star over all labelled signals (pooled test-fold scores; interval from 2,000 bootstrap resamples of stars; coverage of the 95% check at α = 0.05)
| Mission | Signals (stars) | Combined PR-AUC (95% interval) | Per fold | Planet cov. | False cov. |
|---|---|---|---|---|---|
| Kepler | 15,737 (9,865) | 0.966 (0.960–0.971) | 0.966 ± 0.004 | 95.0% | 94.5% |
| TESS | 2,502 (2,357) | 0.957 (0.949–0.964) | 0.957 ± 0.004 | 96.0% | 95.2% |

The results are close to the held-out ones and vary little between folds, so the main results do not rest on one lucky split. Kepler false-signal coverage of 94.5% is within the spread expected by chance for about 1,105 calibration signals per fold.

## A Star-aware 95% Check

The check of Section V-E holds on average over stars, not for each kind of star. Before looking at test stars we fixed three groups by TIC temperature (cool below 5,500 K, mid, hot from 6,500 K) and computed the cut-offs of Eq. {{jq}} separately in each group (the Mondrian form of conformal prediction; [12]). On TESS test stars, the global check kept only 88.6% of planets on hot stars (5 of 44 dropped). The star-aware check brought every group to at least 94%, but only 2 calibration planets orbit hot stars on each mission, so a planet can never be ruled out there and every hot-star signal went to a person (TESS: 611 instead of 318). In a fresh injection test (48 planets found on 18 TESS stars), the global check dropped 13, 12 of them on stars that host a false signal; the star-aware check dropped 8, none on hot stars. Fixing hot stars honestly needs more calibration data, which Section V-L provides by cross-fitting.

## Our Detector Against BLS

Table VIII and Fig. 4 compare the whitened matched filter with BLS on 19 TESS test stars (20 inverted light curves, 84 injected planets).

TABLE|Our whitened matched filter (MES) against BLS on TESS test stars. "FA at 7.1": share of inverted light curves (no real dip) whose top peak passes the usual 7.1 cut. "Cut": threshold giving a 10% false-alarm rate on the inverted curves. "Found": injected planets recovered at that cut; "Only": found by this detector and not the other
| Detector | FA at 7.1 | Cut | Found | Only |
|---|---|---|---|---|
| BLS (SNR) | 80% | 13.7 | 31 of 84 | 2 |
| Matched filter (MES) | 40% | 9.1 | 31 of 84 | 2 |

At the usual cut of 7.1, the BLS SNR passed on 80% of the inverted curves, where no real dip exists, and MES on 40%: whitening brings the statistic much closer to a calibrated one. At the same false-alarm rate both found 31 of 84 planets (difference interval −4 to +5), and the CFAR statistic did worse (23). The filter's gain is a statistic whose threshold means more, not a more sensitive search, so the tool keeps BLS.

FIG|fig_wmf.png|col|Left: share of injected planets recovered against expected signal-to-noise ratio, for BLS and the whitened matched filter at the same 10% false-alarm rate. Right: share of inverted light curves (no real dip) whose top peak passes the usual 7.1 cut.

## Star-blind Training

Table IX and Fig. 5 compare the released model set, the control and the star-blind set on TESS test stars. The test twins were built in the same way on 120 test stars (60 planet hosts, 60 false-alarm hosts; 720 pairs), and the full-tool test injected 146 planets into 74 test stars and ran the whole pipeline, search included (67 recovered).

TABLE|Star-blind training on TESS test stars. "Kept" is the share of injected planets with combined score above 0.5; FA = false-alarm; H is the host-bias index of Eq. {{jhb}} (0.5 = the score does not depend on the host). Real test PR-AUC 95% intervals over stars: 0.933–0.964 (released) and 0.921–0.954 (star-blind)
| Measure | Released | Control | Star-blind |
|---|---|---|---|
| Real test PR-AUC | 0.950 | 0.949 | 0.938 |
| Twins: kept, planet hosts | 84.7% | 84.7% | 92.2% |
| Twins: kept, FA hosts | 54.7% | 54.2% | 90.0% |
| Twins: binary rejected | 51.7% | 50.0% | 92.5% |
| Twins: H | 0.735 | 0.741 | 0.621 |
| Full tool: kept, planet hosts (30) | 63.3% | 70.0% | 60.0% |
| Full tool: kept, FA hosts (37) | 37.8% | 37.8% | 56.8% |
| Full tool: H | 0.724 | 0.722 | 0.596 |

FIG|fig_starblind.png|col|Share of injected planets kept (combined score above 0.5) by host type, and of binary-shaped twins rejected, for the main score and the star-blind score. Left: twins on 120 test stars. Right: the full tool, search included, on 74 test stars.

The released models show the host effect clearly. On test twins they keep 84.7% of injected planets on planet hosts but 54.7% on false-alarm hosts ($H = 0.735$), and they reject only about half of the binary-shaped twins, which have exactly the same star inputs. The control behaves like the released set, so extra fine-tuning alone does not change this. The star-blind set keeps 90.0 and 92.2%, rejects 92.5% of binary twins and lowers H to 0.621. In the full tool, the gap between host types falls from 25.5 to 3.2 points (planets kept on false-alarm hosts rise from 37.8 to 56.8%), and H falls from 0.724 to 0.596. Over all 67 recovered planets, the star-blind score keeps 58.2% against 49.3%; 10 planets are kept only by it and 4 only by the released score, and the 95% interval of the difference (−1.5 to +20 points) just includes zero. The cost is a lower PR-AUC on real test signals (0.938 against 0.950), with overlapping intervals.

The twin test is the easier one, since its binary shapes come from the training generator; in the full tool the gain is smaller but in the same direction, and H does not reach 0.5. Because of the small cost on real data, the tool keeps the released score for its verdict and shows the star-blind score next to it. Training with injected planets and false positives is not new [22] [23]; what we add is pairing them on the same star with the same period, epoch and depth, a pairwise loss on the pair, and the index H that measures the host effect directly.

## Model Set v5: Gaia DR3, Steadier and Star-aware Checks, and TLS

The main tables use the Gaia DR2 model set so that every comparison stays like for like; the released tool uses model set v5, tested in the same way.

**Gaia DR3.** DR3 [24] adds RUWE, two image-shape scores, the non-single-star flag, a radial-velocity scatter test and variability flags. Chosen by five-fold cross-validation on non-test stars (0.950 against 0.945), it raises the test PR-AUC of gradient boosting from 0.948 to 0.957 (paired difference +0.009, interval 0.002 to 0.016) and of the combined score to 0.961. It also raises the host-bias index of gradient boosting on test twins from 0.742 to 0.796.

**A steadier check.** Refitting the split check on 20 random half splits of the validation stars sent anywhere from 67 to 542 test signals to a person. We therefore use class-conditional cross-conformal prediction [25]: the validation stars are cut into $K = 5$ folds, fold $k$ is scored by a combiner fitted on the others, and a new signal with fold scores $p_k(x)$ gets for each class $c$ the p-value

EQ|jcross|\pi_c(x) = \frac{1 + \sum_{k=1}^{K} \left|\{ i \in F_k : y_i = c,\ s_i \ge s_{c,k}(x) \}\right|}{1 + n_c}

with $s = 1 - p$ for planets and $s = p$ for false signals; class $c$ stays in the set if $\pi_c(x) > \alpha$. Over 20 fold draws, 216 to 245 test signals go to a person. Its guarantee is weaker in theory than for split conformal prediction, so we report measured coverage.

**A star-aware check with enough hot stars.** The validation stars hold only 5 hot-star planets. A temperature-dependent threshold fitted on them by quantile regression did not help (82–84% of hot-star planets kept). We therefore cross-fitted the whole TESS stack: training and validation stars were cut into five folds by star, and every model and the combiner were refitted on four folds to score the fifth, so all 1,502 signals got a score from models that never saw their star (out-of-fold PR-AUC 0.950), including 47 hot-star planets. The planet side of the check now uses these scores within each star group; the false-signal side keeps Eq. {{jcross}}. On test stars this keeps 98.3% of planets (hot stars 93.2%, 41 of 44, against 84.1) and 95.9% of false signals, wrongly drops 9 planets instead of 17, and sends 262 signals to a person instead of 225. The released models saw slightly more stars than each fold's models, so we report measured coverage rather than claim the formal guarantee.

**Accuracy against star-blindness.** More twin weight lowers H but costs accuracy (Fig. 6): from $\lambda = 0$ to 8, H falls from 0.796 to 0.597 and test PR-AUC from 0.957 to 0.900. This is why the tool shows both scores.

FIG|fig_tradeoff.png|col|Test PR-AUC on real TESS signals against the host-bias index H on test twins, for gradient boosting trained with twin weight λ (Gaia DR3 inputs).

**Search.** Transit Least Squares (TLS) [26] gave no clear gain over BLS on 160 planets injected into 34 test stars: at an equal 10% false-alarm rate BLS found 41 and TLS 37 (interval −12 to +4), and taking the better of the two per curve found 44. On Kepler-910, four long-period artefacts used up the search before its 2.36-day planet; few-dip signals whose single dips do not look alike no longer use up a signal slot, and Kepler-910 b is now found (BLS signal-to-noise 22.9).

# Injection-recovery Test

We added synthetic planets (batman, quadratic limb darkening, circular orbits, periods 0.7 d to a third of the data span) to the raw light curves of held-out test stars and ran the whole pipeline unchanged. After leaving out planets with fewer than 3 dips and those on one giant star, 90 planets on 18 stars remained.

A logistic fit in log signal-to-noise gives 50% recovery at an expected ratio of about 10 and 90% at about 16 (Fig. 7). Above 15, 36 of 37 planets were recovered. The search's own cut-off is 7.1.

FIG|fig_sensitivity.png|full|Left: share of injected planets recovered by the search (blue, with logistic fit) and recovered and called candidate (green, binned) against expected signal-to-noise ratio. Right: each injected planet by period and size.

What a recovered planet was then called depends strongly on the host star:

- On 7 stars whose own TOI is a confirmed or known planet, 13 of 20 recovered planets were called candidates. Three more were uncertain, 4 were called false alarms, and the coverage check said keep for 14.
- On 10 stars whose own TOI is a false positive, only 3 of 27 were called candidates. Six were uncertain, 18 were called false alarms, and the coverage check said keep for 1.

All three models scored these planets low, and removing the Gaia inputs made the score lower, not higher; the cause is not established. A planet around such a star may be missed by the score even when the search finds it, which motivates Sections III-J and V-I. The dashboard turns the recovery curve into each star's chance of catching planets of 1, 2 and 4 Earth radii, with this caveat.

# Open TESS Signals and a Forward Test

We scored all 4,408 TOIs still open on 1 November 2026: 1,304 are strong candidates (score at least 0.5, at least 3 dips, check says keep). ExoMiner++ also scores 2,502 of them; the two place 72% on the same side of 0.5. We froze these calls on 17 November 2026, and a weekly script compares them with NASA's latest TOI table. So far 10 have been resolved: of the 6 we scored at 0.5 or above, 5 became planets; all 4 scored below 0.5 became false positives. The sample is far too small to judge, but it grows each month.

# The Tool

TransitVet is released under the MIT licence. A Streamlit dashboard takes a KIC or TIC number or an uploaded light curve and returns a plain-language report card for each signal (coverage call, star-blind second opinion, detection chance, ExoMiner++ score where one exists). Run from scratch on 48 unseen test stars, it made 35 firm calls on 43 labelled signals found, 32 of them right, and sent 8 to a person.

# Discussion and Limits

- **Labels share our checks.** Official dispositions used some of the same evidence as our context inputs, so part of their gain measures agreement with official vetting.
- **TESS is small.** With 2,502 labelled signals, TESS intervals are wide, and newer architectures did not beat the CNN at this size.
- **Host-star effect.** H stays near 0.6; lowering it further costs accuracy (Fig. 6). Kepler has too few hot-star calibration planets for a star-aware check.
- **Search limits.** Three dips and periods above 0.6 d are needed; planets below an expected signal-to-noise ratio of about 10 are mostly missed by all three detectors. The detector and TLS tests use only 19 and 34 stars.

# Conclusions

Under one strict protocol (split by star, choices on validation stars, test stars used once), a light, open pipeline reaches a PR-AUC of 0.963 on Kepler and 0.950 on TESS (0.961 with Gaia DR3 inputs), within the uncertainty of ExoMiner++ on shared TESS signals. A cross-fitted, star-aware conformal check keeps 98.3% of test planets (93.2% on hot stars) and tells users which signals it cannot place. An injection-recovery test of the whole pipeline exposes a host-star effect; star-blind training with counterfactual twins narrows it at a small cost on real data. Our whitened matched filter and Transit Least Squares both match but do not beat BLS at an equal false-alarm rate. The tool, the scores for 4,408 open TESS signals and the frozen forward test are public.


# Software and Data Availability

NumPy, SciPy, pandas, scikit-learn, PyTorch, Astropy, astroquery, lightkurve, wōtan [16], batman [19], Matplotlib and Streamlit; versions are listed in the repository.

The code, trained models, validation scripts, the scores for the 4,408 open TESS signals and the weekly forward-test tally are available at https://github.com/Girinath11/transitvet. The web dashboard is at https://transitvet.streamlit.app and the project website at https://girinath11.github.io/transitvet. Light curves are at MAST, labels at the NASA Exoplanet Archive, and Gaia data at the Gaia archive and MAST. Further tables and figures are in the supplementary material.



ACK|We thank the ExoMiner++ team for publishing their scores. This paper uses Kepler and TESS data from MAST at STScI (funded by the NASA Science Mission Directorate; STScI is operated by AURA under NASA contract NAS 5-26555), the NASA Exoplanet Archive and ExoFOP (operated by Caltech under contract with NASA), and data from the ESA mission Gaia, processed by the Gaia DPAC. The authors used an AI assistant (Claude, Anthropic) to help write code and edit the text; they checked all code, numbers and text and take full responsibility for the content.

REF|W. J. Borucki et al., "Kepler planet-detection mission: introduction and first results," *Science*, vol. 327, no. 5968, pp. 977–980, 2010.
REF|G. R. Ricker et al., "Transiting Exoplanet Survey Satellite," *J. Astron. Telesc. Instrum. Syst.*, vol. 1, no. 1, p. 014003, 2015.
REF|C. J. Shallue and A. Vanderburg, "Identifying exoplanets with deep learning: A five-planet resonant chain around Kepler-80 and an eighth planet around Kepler-90," *Astron. J.*, vol. 155, no. 2, p. 94, 2018.
REF|L. Yu et al., "Identifying exoplanets with deep learning. III. Automated triage and vetting of TESS candidates," *Astron. J.*, vol. 158, no. 1, p. 25, 2019.
REF|E. Tey et al., "Identifying exoplanets with deep learning. V. Improved light-curve classification for TESS full-frame image observations," *Astron. J.*, vol. 165, no. 3, p. 95, 2023.
REF|H. Salinas, K. Pichara, R. Brahm et al., "Distinguishing a planetary transit from false positives: a Transformer-based classification for planetary transit signals," *Mon. Not. R. Astron. Soc.*, vol. 522, no. 3, pp. 3201, 2023.
REF|H. Valizadegan et al., "ExoMiner: A highly accurate and explainable deep learning classifier that validates 301 new exoplanets," *Astrophys. J.*, vol. 926, no. 2, p. 120, 2022.
REF|H. Valizadegan et al., "ExoMiner++: Enhanced transit classification and a new vetting catalog for 2-minute TESS data," *Astron. J.*, vol. 170, p. 287, 2025.
REF|P. Priyanshu, "One transit is all you need: Detecting exoplanets through learned stellar behaviour with ExoVeil," arXiv:2606.02778, 2026.
REF|A. Dattilo et al., "Identifying exoplanets with deep learning. II. Two new super-Earths uncovered by a neural network in K2 data," *Astron. J.*, vol. 157, no. 5, p. 169, 2019.
REF|T. Dao and A. Gu, "Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality," in *Proc. 41st Int. Conf. Machine Learning (ICML)*, PMLR, vol. 235, 2024.
REF|V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005.
REF|J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094–1111, 2018.
REF|J. L. Coughlin et al., "Planetary candidates observed by Kepler. VII. The first fully uniform catalog based on the entire 48-month data set (Q1–Q17 DR24)," *Astrophys. J. Suppl. Ser.*, vol. 224, no. 1, p. 12, 2016.
REF|N. M. Guerrero et al., "The TESS objects of interest catalog from the TESS prime mission," *Astrophys. J. Suppl. Ser.*, vol. 254, no. 2, p. 39, 2021.
REF|M. Hippke, T. J. David, G. D. Mulders, and R. Heller, "Wōtan: Comprehensive time-series detrending in Python," *Astron. J.*, vol. 158, no. 4, p. 143, 2019.
REF|G. Kovács, S. Zucker, and T. Mazeh, "A box-fitting algorithm in the search for periodic transits," *Astron. Astrophys.*, vol. 391, pp. 369–377, 2002.
REF|Gaia Collaboration, A. G. A. Brown et al., "Gaia Data Release 2: Summary of the contents and survey properties," *Astron. Astrophys.*, vol. 616, p. A1, 2018.
REF|L. Kreidberg, "batman: BAsic Transit Model cAlculatioN in Python," *Publ. Astron. Soc. Pac.*, vol. 127, no. 957, pp. 1161–1165, 2015.
REF|J. A. Carter, J. C. Yee, J. Eastman, B. S. Gaudi, and J. N. Winn, "Analytic approximations for transit light-curve observables, uncertainties, and covariances," *Astrophys. J.*, vol. 689, no. 1, pp. 499–512, 2008.
REF|J. M. Jenkins, "The impact of solar-like variability on the detectability of transiting terrestrial planets," *Astrophys. J.*, vol. 575, no. 1, pp. 493–505, 2002.
REF|A. Chaushev et al., "Classifying exoplanet candidates with convolutional neural networks: Application to the Next Generation Transit Survey," *Mon. Not. R. Astron. Soc.*, vol. 488, no. 4, pp. 5232–5250, 2019.
REF|G. Olmschenk et al., "Identifying planetary transit candidates in TESS full-frame image light curves via convolutional neural networks," *Astron. J.*, vol. 161, no. 6, p. 273, 2021.
REF|Gaia Collaboration, A. Vallenari et al., "Gaia Data Release 3: Summary of the content and survey properties," *Astron. Astrophys.*, vol. 674, p. A1, 2023.
REF|V. Vovk, "Cross-conformal predictors," *Ann. Math. Artif. Intell.*, vol. 74, no. 1–2, pp. 9–28, 2015.
REF|M. Hippke and R. Heller, "Optimized transit detection algorithm to search for periodic transits of small planets," *Astron. Astrophys.*, vol. 623, p. A39, 2019.
