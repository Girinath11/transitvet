TITLE|Detection and Classification of Exoplanet Transit Signals in Kepler and TESS Light Curves Using Signal Processing and Machine Learning
SHORT|Detection and Classification of Exoplanet Transit Signals
AUTHOR|Girinath A|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|girinatha@karunya.edu.in
AUTHOR|Sachin Sarlin K R S|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|sachinsarlin@karunya.edu.in
AUTHOR|Akilan S|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|akilans@karunya.edu.in
AUTHOR|Misham Samuel Daystar|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|mishamsamueldaystar@karunya.edu.in
AUTHOR|R. A. Rakhi|Assistant Professor, Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|rakhira@karunya.edu.in
ABSTRACT|Transit surveys find far more periodic dips than people can check by hand, and most are not planets. We present TransitVet, an open pipeline that takes a Kepler or TESS light curve, searches it for repeating dips, and gives each signal a calibrated score and a three-way call (keep, drop, or needs a person). We first reproduce the AstroNet convolutional network on Kepler DR24 (accuracy 0.955, ROC-AUC 0.989 under its split by signal) and show that a split by star gives lower numbers. Under one protocol (split by star, every choice made on validation stars, test stars used once) we compare a threshold rule, gradient boosting on vetting statistics, AstroNet, a pretrained patch Transformer and a Mamba-2 state-space model. The released tool combines gradient boosting, Mamba-2 and the Transformer through a logistic combiner. On held-out stars it reaches a precision-recall AUC of 0.963 on Kepler (2,373 signals) and 0.950 on TESS (1,000 signals). On 542 TESS test signals also scored by ExoMiner++, the two are within the uncertainty (0.968 and 0.973). Class-conditional split conformal prediction keeps at least 95% coverage for both classes on test stars. An injection-recovery test with 90 synthetic planets shows the search recovers half of them at an expected signal-to-noise ratio of about 10. It also shows that the call on a recovered planet depends strongly on the host star. A star-aware form of the conformal check, calibrated separately for cool, mid and hot host stars, restores 95% coverage in each group (the global check kept only 88.6% of planets on hot TESS stars), at the cost of sending many more signals to a person. Training with counterfactual twins (the same star with a planet-shaped or a binary-shaped dip of the same period and depth) makes the score depend less on the host: in the full tool, injected planets on false-alarm hosts are kept 57 rather than 38% of the time, for a PR-AUC of 0.938 rather than 0.950 on real TESS test signals. We also build a whitened matched-filter detector from detection theory; at the same false-alarm rate it finds as many injected planets as BLS, and its statistic passes the usual 7.1 cut on far fewer noise-only light curves (40 against 80%). We release the code, a web dashboard and scores for 4,408 TESS objects of interest that are still open.
KEYWORDS|Exoplanets, Transit photometry, Kepler, TESS, Deep learning, Gradient boosting, Mamba-2, Transformer, Conformal prediction, Signal processing.

# Introduction

Space photometry missions measure the brightness of hundreds of thousands of stars and search the light curves for small periodic dips. Kepler [1] and TESS [2] have produced tens of thousands of such threshold-crossing events, but only a minority are planets. The rest are eclipsing binaries, light from a nearby eclipsing star that falls in the same pixels, stellar variability, or instrumental noise. Deciding which signals deserve follow-up is called vetting. By hand it is slow, and the catalogues show that people do not always agree.

Machine learning has become a standard aid for vetting. AstroNet [3] showed that a one-dimensional convolutional network on phase-folded light curves ranks Kepler planet candidates above false positives with high accuracy. Later work moved this to TESS [4] [5], added more diagnostic inputs (ExoMiner [7]; ExoMiner++ [8]), and tried attention-based models [6]. Two practical questions remain less explored in the papers we read. First, how much do reported numbers depend on how the data are split? Second, how should a tool show its uncertainty, when a confident wrong answer costs telescope time?

This paper describes TransitVet, a light pipeline that runs from a downloaded light curve to a scored list of signals, and the evaluation behind it. Our contributions are:

- **A reproduction of AstroNet** on Kepler DR24, with its original split by signal and with a stricter split by star (Section V-A).
- **One evaluation protocol** under which a rule, gradient boosting, AstroNet, a pretrained Transformer and a Mamba-2 model are compared on Kepler and TESS. The protocol splits by star, makes every choice on validation stars and uses test stars once (Sections IV and V).
- **A combined score with a coverage check.** Class-conditional split conformal prediction sends signals the models cannot place to a person instead of guessing (Sections III-F and V-E).
- **Context inputs for TESS** from Gaia (DR2 in the main tables, DR3 in the released model set) and the TESS Input Catalog, and a difference-image check (Section III-D, 5.4 and 5.12).
- **An injection-recovery test of the whole pipeline**, which measures both what the search finds and what the classifier then calls it (Section VI).
- **The full chain as equations**, from the light-curve model and the box search (a matched filter) to the bidirectional Mamba-2 recurrence, the combiner and the conformal guarantee, matching the released code (Section III-H).
- **Star-blind training with counterfactual twins.** Each training star is given the same dip twice, once planet-shaped and once binary-shaped, with a pairwise loss, and a host-bias index measures how much a vetter judges the star instead of the dip (Sections III-J and V-K).
- **A star-aware coverage check**, pre-registered on validation stars, that tests and repairs the 95% promise for each kind of host star (Section V-I).
- **Our own detector**, a whitened matched filter with an autoregressive noise model, compared with BLS at an equal false-alarm rate (Sections III-I and V-J).
- **An open tool**: a web dashboard, a command-line batch mode, and scores for 4,408 TESS objects of interest (TOIs) that are still open, with a frozen forward test against future dispositions (Section VII).

We make no claim of planet discoveries. Every positive output is a planet candidate. Conformal prediction has been applied to transit detection before (ExoVeil) [9], so we make no priority claim for it.

# Related Work

**Convolutional vetting on folded views.** Shallue and Vanderburg [3] introduced the global (whole orbit) and local (around the dip) views and a convolutional network trained on the Kepler DR24 autovetter training set. The same idea was adapted to K2 [10] and to TESS. On TESS, Yu et al. [4] built a triage and vetting network for the Quick-Look Pipeline, and Tey et al. [5] improved it, reporting a PR-AUC of 0.965 on full-frame-image signals. These models see only the light curve.

**Models that add diagnostics.** ExoMiner [7] feeds the network the same diagnostics a human vetter uses: odd and even transits, secondary eclipses, centroid motion and difference images. It was used to validate 301 Kepler planets. ExoMiner++ [8] extends this to TESS 2-minute data with transfer learning from Kepler, and publishes scores for all TESS SPOC signals. Our gradient-boosting model follows the same idea with a smaller set of hand-built statistics. ExoMiner++ is the main external comparison in Section V-F.

**Attention and state-space models.** Transformers have been applied to TESS vetting [6]. Masked-patch pretraining, borrowed from vision and language models, lets a Transformer learn from unlabelled light curves. Mamba-2 [11] is a selective state-space model that scales linearly with sequence length. In the vetting papers we read, we did not find it applied to folded light curves. We test both under the same inputs as AstroNet.

**Calibration and uncertainty.** A vetting score is most useful when a score of 0.8 means that about 8 in 10 such signals are planets. Isotonic regression and temperature scaling are standard fixes for a model that is too confident. Conformal prediction [12] [13] gives prediction sets with a coverage guarantee that does not depend on the model. ExoVeil [9] uses conformal prediction to rank transit detections from a learned model of stellar behaviour. We use the class-conditional (Mondrian) form to give a per-class guarantee for vetting.

**Search sensitivity.** Injection-recovery tests are the standard way to measure a transit search's completeness. Most vetting papers report classifier metrics on catalogue signals. We run injections through the full pipeline (search, checks and classifier) because a planet that is found but then called a false alarm is still lost to the user.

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
- **Gaia DR2 (TESS only).** For each TESS host we query Gaia DR2 [18] at MAST within 60 arcsec. The TIC position is first moved to the Gaia epoch (2015.5) with the star's proper motion. The target is the brightest Gaia source within 3 arcsec, or within 10 arcsec for fast-moving stars. 7,815 of the 7,826 TOI hosts matched. Thirteen numbers enter the TESS model: the star's astrometric excess noise and its significance, fit quality, radial-velocity error, BP/RP colour excess and parallax signal-to-noise; the number of Gaia sources within 21 and 42 arcsec (one and two TESS pixels) and the light they add; the magnitude difference and distance of the brightest neighbour; and the dip depth the brightest neighbour would need to fake the signal (log scale).

  DR2 has no RUWE column, so excess noise stands in for it. The released model set v5 uses Gaia DR3 instead, at epoch 2016.0 (Section V-L).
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

**Detrending.** The trend is estimated by the biweight location of the points within a window of width $W = 1$ d centred on each time:

EQ|jbiw|\hat{s}(t) = \frac{\sum_j w(u_j)\, f_j}{\sum_j w(u_j)},\qquad u_j = \frac{f_j - \hat{s}(t)}{c\,\mathrm{MAD}_t}

with weights $w(u) = (1 - u^2)^2$ for $|u| < 1$ and $w(u) = 0$ otherwise,
where $\mathrm{MAD}_t$ is the median absolute deviation in the window and $c = 5$. The equation is solved by iteration. Points far from the local level get zero weight, so a short dip does not pull the trend down. In signal-processing terms this is a robust low-pass filter with a cut-off of about $1/W$; dips much shorter than $W$ pass into the residual $g_i = f_i/\hat{s}(t_i)$, which the search uses.

**Box search.** For a trial $(P, t_0, D)$, let $I$ be the $N_I$ points inside the box and $O$ the $N_O$ points outside. The least-squares depth of a box and its signal-to-noise ratio are

EQ|jbls|\hat{\delta} = \bar{g}_O - \bar{g}_I,\qquad \mathrm{SNR}(P, t_0, D) = \frac{\hat{\delta}}{\sigma\sqrt{1/N_I + 1/N_O}}

with the robust noise level $\sigma = 1.4826\,\mathrm{MAD}(g)$. For white Gaussian noise, {{jbls}} is the normalised output of a matched filter whose template is the box $b$; BLS evaluates it on a grid of periods from 0.6 d to a third of the data span, phases and durations, and keeps the maximum. A detection needs $\max \mathrm{SNR} \ge 7.1$. The found signal is masked and the search repeated, up to five times.

**Folded views.** Each signal is folded at its period. The global view has $K = 2{,}001$ bins over the whole orbit; the local view has 201 bins over $|\phi P| \le 4D$, with bins $0.16D$ wide. Bin $k$ holds the median of the points in it, $v_k$. The view is then shifted and scaled so that its median is 0 and its deepest bin is $-1$:

EQ|jview|\tilde{v}_k = \frac{v_k - \mathrm{med}(\mathbf{v})}{\left|\min_k \left(v_k - \mathrm{med}(\mathbf{v})\right)\right|}

**Vetting statistics.** A depth is measured from a set of in-dip points $A$ against reference points $R$ 1.5 to 3 durations from the dip centre:

EQ|jdepth|\delta_A = \mathrm{med}(g_R) - \bar{g}_A,\qquad \sigma_A = \frac{1.4826\,\mathrm{MAD}(g_R)}{\sqrt{N_A}}

The depth signal-to-noise ratio is $\delta/\sigma$ over all dips. The odd/even test compares odd and even orbits, the secondary test looks for a dip at phase 1/2, and the shape ratio compares the whole dip with its middle half (the core):

EQ|jstats|z_{\mathrm{oe}} = \frac{|\delta_{\mathrm{odd}} - \delta_{\mathrm{even}}|}{\sqrt{\sigma_{\mathrm{odd}}^2 + \sigma_{\mathrm{even}}^2}}

EQ|jstats2|z_{\mathrm{sec}} = \frac{\delta_{\mathrm{sec}}}{\sigma_{\mathrm{sec}}},\qquad r_{\mathrm{shape}} = \frac{\delta_{\mathrm{full}}}{\delta_{\mathrm{core}}}

An eclipsing binary at twice the found period gives a large $z_{\mathrm{oe}}$, one with a visible secondary eclipse a large $z_{\mathrm{sec}}$, and a V-shaped grazing eclipse a small $r_{\mathrm{shape}}$; a flat-bottomed planet transit gives $r_{\mathrm{shape}}$ near 1.

**Gradient boosting.** GB builds an additive model of $M$ regression trees $h_m$ on the statistics and context numbers $\mathbf{z}$,

EQ|jgb|F_M(\mathbf{z}) = F_0 + \eta \sum_{m=1}^{M} h_m(\mathbf{z}),\qquad p_{\mathrm{GB}} = \sigma\left(F_M(\mathbf{z})\right)

where each tree is fitted to the negative gradient of the log-loss $\ell = -y \ln p - (1-y)\ln(1-p)$ at the current model, $\eta = 0.05$, $M \le 500$ with early stopping, and $\sigma(x) = 1/(1 + e^{-x})$.

**Patch tokens.** The global view, padded to 2,016 bins, is cut into 63 patches $\mathbf{x}_k \in \mathbb{R}^{32}$, and the local view, padded to 208 bins, into 26 patches $\mathbf{x}_k \in \mathbb{R}^{8}$. Each patch becomes a token

EQ|jtok|\mathbf{e}_k = \mathbf{W}_{v}\,\mathbf{x}_k + \mathbf{c}_{v} + \mathbf{p}_k

with a weight matrix $\mathbf{W}_v$ and embedding $\mathbf{c}_v$ for each view $v$ and a learned position embedding $\mathbf{p}_k$. The Transformer and Mamba-2 read the same 89 tokens.

**Transformer.** Each of the 4 pre-norm layers applies multi-head attention, with $d_h = 128/4 = 32$ per head,

EQ|jattn|\mathrm{Attn}(\mathbf{Q}, \mathbf{K}, \mathbf{V}) = \mathrm{softmax}\left(\frac{\mathbf{Q}\mathbf{K}^{\top}}{\sqrt{d_h}}\right)\mathbf{V}

followed by a feed-forward layer, each with a residual connection. The score is a linear layer on the final state of an extra class token. In pretraining, a random 40% set $M$ of tokens is replaced by a learned mask token and the model rebuilds the hidden patches:

EQ|jmp|\mathcal{L}_{\mathrm{MP}} = \frac{1}{|M|}\sum_{k \in M} \frac{\left\|\hat{\mathbf{x}}_k - \mathbf{x}_k\right\|^2}{L_k}

where $L_k$ is the patch length (32 or 8), so that global and local patches count equally per bin.

**Mamba-2.** Mamba-2 [11] replaces attention by a selective state-space recurrence. Inside each block the tokens pass a linear layer, a short causal convolution and a SiLU, giving for each step $t$ and head an input $\mathbf{x}_t \in \mathbb{R}^{32}$, input-dependent vectors $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^{32}$ and a step size $\Delta_t$. The state $\mathbf{h}_t \in \mathbb{R}^{32 \times 32}$ is updated as

EQ|jssm|\mathbf{h}_t = e^{\Delta_t a}\,\mathbf{h}_{t-1} + \Delta_t\,\mathbf{B}_t\mathbf{x}_t^{\top},\qquad \mathbf{y}_t = \mathbf{h}_t^{\top}\mathbf{C}_t + D\,\mathbf{x}_t

with $\Delta_t = \mathrm{softplus}(\cdot) > 0$ and $a = -e^{a_{\log}} < 0$ learned per head, so the memory decays at a rate that the input itself sets. This is a linear time-varying filter whose pole $e^{\Delta_t a}$ lies inside the unit circle, so it is always stable. Unrolling {{jssm}} gives the matrix form (state-space duality) that we compute:

EQ|jssd|\mathbf{y}_t = \sum_{s \le t} \exp\left(\sum_{j=s+1}^{t}\Delta_j a\right)\left(\mathbf{C}_t^{\top}\mathbf{B}_s\right)\Delta_s\,\mathbf{x}_s + D\,\mathbf{x}_t

The output is normalised and gated by $\mathrm{SiLU}(\mathbf{z}_t)$, where $\mathbf{z}_t$ is a second linear projection of the token. A folded light curve has no arrow of time, so each block applies the scan forwards and to the reversed sequence and merges both:

EQ|jbi|\mathbf{u}^{(\ell+1)} = \mathbf{u}^{(\ell)} + \mathbf{W}_o\left[\mathrm{SSD}(\bar{\mathbf{u}});\, \overleftarrow{\mathrm{SSD}}(\bar{\mathbf{u}})\right]

where $\bar{\mathbf{u}} = \mathrm{LN}(\mathbf{u}^{(\ell)})$ is the layer-normalised input of block $\ell$ and $\overleftarrow{\mathrm{SSD}}$ runs {{jssd}} on the reversed token order and reverses the result.

After 4 blocks, the score is a linear layer on the mean of the 89 normalised tokens. On the released weights, {{jssd}} and the step-by-step recurrence agree to within $2\times10^{-15}$ in double precision.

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

**Metrics.** PR-AUC is computed as average precision over the score thresholds $n$, and calibration error over $B = 15$ equal-width score bins $S_b$:

EQ|jap|\mathrm{AP} = \sum_n (R_n - R_{n-1})\,P_n

EQ|jece|\mathrm{ECE} = \sum_{b=1}^{B}\frac{|S_b|}{N}\left|\bar{y}_{S_b} - \bar{p}_{S_b}\right|

with $P_n$ and $R_n$ the precision and recall at threshold $n$. The 95% intervals are the 2.5th and 97.5th percentiles of the metric over 2,000 bootstrap samples in which test stars, not signals, are drawn with replacement.

**Expected signal-to-noise ratio.** For the injection test (Section VI) and the detection chance shown in the tool, a planet of radius ratio $k = R_p/R_\star$ on a circular orbit with impact parameter $b = 0.4$ and scaled semi-major axis $a/R_\star$ has duration and expected SNR

EQ|jdur|T = \frac{P}{\pi}\arcsin\left(\frac{\sqrt{(1 + k)^2 - b^2}}{a/R_\star}\right)

EQ|jexp|\mathrm{SNR}_{\mathrm{exp}} = \frac{k^2}{\sigma}\sqrt{N\,T/P}

where $N$ is the number of points and $\sigma$ the robust scatter of the detrended light curve. The share of injected planets found, and found and called candidate, is fitted as a logistic curve in $\log_{10}\mathrm{SNR}_{\mathrm{exp}}$.

## Our Own Detector: a Whitened Matched Filter

The BLS search of Section III-B treats the noise as white and the dip as a box, and it keeps a signal when its SNR passes a fixed 7.1. After detrending, real light curves still hold correlated noise (granulation, spots, pulsation, instrument drifts). Then the BLS SNR is not a calibrated statistic, and the same cut gives a different false-alarm rate on each star. As an alternative built only from detection theory, with no training, we wrote a whitened matched-filter detector (`transitvet/wmf.py`). Whitening before matched filtering is also used in the Kepler mission's own transit search [21]; the implementation, the CFAR normalisation and the test below are ours.

**Noise model and whitening.** On a uniform time grid with gaps given zero weight, the detrended light curve $x[n]$ is modelled as an autoregressive process

EQ|jar|x[n] = \sum_{k=1}^{p} a_k\, x[n-k] + \varepsilon[n]

with $\varepsilon$ white. The coefficients come from the Yule-Walker equations $\mathbf{R}\mathbf{a} = \mathbf{r}$, where $\mathbf{R}$ is the Toeplitz matrix of the autocovariance (computed only over pairs of samples that both exist, after clipping dips and spikes at 4 robust standard deviations), and the order $p \le 24$ minimises $\ln\hat{\sigma}_p^2 + 2p/N$ (AIC). The prediction-error filter

EQ|jwhite|e[n] = x[n] - \sum_{k=1}^{p} a_k\, x[n-k]

whitens the noise; it restarts after each gap. Its robust scatter is $\sigma_e$.

**Matched filter.** The template $h[m]$ is a transit of unit depth and duration $D$ with quadratic limb darkening ($u_1 = 0.40$, $u_2 = 0.25$). It passes the same filter, giving $h_w[m]$. For a dip centred at sample $n$,

EQ|jmf|N[n] = \sum_m e[n+m]\,h_w[m],\qquad E[n] = \sum_m v[n+m]\,h_w[m]^2

EQ|jses|\mathrm{SES}[n] = \frac{N[n]}{\sigma_e\sqrt{E[n]}}

where $v$ marks samples with data, and $N[n]/E[n]$ is the least-squares depth of a dip at $n$. Both sums are computed with the FFT.

**Folding.** For period $P$ and epoch $t_0$, the single events add coherently into the multiple-event statistic

EQ|jmes|\mathrm{MES}(P, t_0, D) = \frac{\sum_{k} N\left[t_0 + kP\right]}{\sigma_e\sqrt{\sum_{k} E\left[t_0 + kP\right]}}

With white Gaussian noise, MES is a standard normal variable at a wrong $(P, t_0)$ and has mean $\delta\sqrt{\sum_k E}/\sigma_e$ at the true one, so it is the generalised likelihood-ratio statistic for a dip of known shape and unknown depth. The filter output is smooth on the scale of $D$, so it is kept every $D/3$; trial periods are spaced so that a dip drifts by at most $\max(D/3, 0.03\ \mathrm{d})$ over the data (the BLS tolerance), and each trial period is folded with one vectorised histogram. At least 3 dips must contribute.

**CFAR normalisation.** For each duration, the periodogram $\mathrm{MES}_{\max}(P)$ has its own noise floor. As in a cell-averaging CFAR detector in radar, the top peak is also standardised against the median and robust spread of all period cells,

EQ|jcfar|z = \frac{\mathrm{MES}_{\max} - \mathrm{med}_P\,\mathrm{MES}_{\max}(P)}{1.4826\,\mathrm{MAD}_P\,\mathrm{MES}_{\max}(P)}

so that one threshold on $z$ aims at the same false-alarm rate on every star.

**Fair test.** Both detectors read the same detrended light curves of 19 TESS test stars, with each star's catalogued TOI dips removed. On each star both first run on the inverted light curve (dips turned into bumps), where no real dip exists, so the top peak measures the false-alarm level. Planets are then injected one at a time (batman, quadratic limb darkening, circular orbits, periods 0.7 to 30 d), and we record whether each detector's top peak is the planet (period within 1%, or half or double). Thresholds on BLS SNR, MES and $z$ are set so that each detector has the same false-alarm rate on the inverted curves, and recovery is compared at that common rate. Both search 0.6 to 40 d with the same seven trial durations.

## Star-blind Training with Counterfactual Twins

Section VI shows that a recovered synthetic planet is called a candidate far more often on a star whose own signal is a planet than on a star whose own signal is a false positive. A model can lower its training loss by learning which stars tend to give false alarms (from Gaia numbers, crowding, the noise of the light curve or other signals in it) and not only what the dip looks like. Such a shortcut is invisible in the usual test, because test stars share it. To remove it, we train with counterfactual twins: two copies of the same star's light curve that differ only in the shape of one added dip.

For a training star with light curve $f(t)$ we draw a period $P$, epoch $t_0$, impact parameter $b$ and a depth $\delta$ that gives an expected signal-to-noise ratio between 7 and 60 (Eq. {{jexp}}), and build

EQ|jtwin|f^{+}(t) = f(t)\, m_{\mathrm{pl}}(t), \qquad f^{-}(t) = f(t)\, m_{\mathrm{EB}}(t)

where $m_{\mathrm{pl}}$ is a limb-darkened planet transit (batman) with $(P, t_0, \delta, b)$ and $m_{\mathrm{EB}}$ is an eclipsing-binary-shaped dip of the same period, epoch, duration $D$ and depth, of one of three kinds: a V-shaped grazing eclipse; a flat eclipse with a second eclipse at phase 0.5 (20 to 80% of the depth); or eclipses whose depths alternate by 30 to 60%. Both twins go through the tool's own feature path (folded views, check numbers, the centroid check, and the star's TIC and Gaia numbers), so every star-level input is identical within a pair. The planet twin is labelled 1 and the binary twin 0. We used 297 TESS training stars (half host a labelled planet, half a labelled false positive), six draws per star and at most the first four sectors, giving 1,800 pairs. No validation or test star was used.

Gradient boosting is trained on the real training signals plus the twins, with the twins weighted so that they carry $\lambda$ times the weight of the real signals. The neural models start from the released weights and are fine-tuned with

EQ|jtwinloss|\mathcal{L} = \mathcal{L}_{\mathrm{real}} + \lambda\,\mathcal{L}_{\mathrm{twin}} + \mu \max\!\left(0,\; m - (z^{+} - z^{-})\right)

where $\mathcal{L}_{\mathrm{real}}$ is the cross-entropy on real signals, $\mathcal{L}_{\mathrm{twin}}$ the mean cross-entropy on both twins, and $z^{\pm}$ the logits of the two twins of one pair. The last term asks the planet twin to out-score its own binary twin by a margin $m$ on the same star; since the star is the same, only the dip shape can do this. We set $\lambda = \mu = 1$ and $m = 2$ for the networks (3 epochs, AdamW, learning rate $10^{-4}$). For gradient boosting, $\lambda$ was the largest of $\{0.25, 0.5, 1\}$ whose validation PR-AUC stayed within 0.01 of $\lambda = 0$, which gave $\lambda = 0.5$. The combiner is refitted on the validation stars. As a control, the same fine-tuning is run on the real signals only ($\lambda = \mu = 0$), so that any gain can be traced to the twins and not to extra training.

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

**Ablations (Table XIII).** For the CNN, the global view alone loses 0.019 PR-AUC and the local view alone loses 0.056. Replacing AstroNet's spline with our biweight detrending changes PR-AUC by +0.004. For GB on light-curve statistics, the dip shape matters most: removing it costs 0.060. Next come period and duration (0.033), the secondary eclipse (0.024) and depth and SNR (0.017). The odd/even statistic adds nothing measurable. Adding the context inputs (light position, planet size, contamination) raises GB from 0.885 to 0.947. Leaving out the planet size alone costs 0.011.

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

For the neural models, pretraining on Kepler and fine-tuning on TESS beats training on TESS alone. This is expected with only 1,243 TESS training signals. Models used unchanged from Kepler are poorly calibrated on TESS: ECE is 0.146 for the CNN and 0.182 for the Transformer. Isotonic calibration on TESS validation stars brings this to 0.058 and 0.060 (Table XIV). In-mission Kepler calibration is already good (ECE 0.018 and 0.022).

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

Coverage meets the 95% target for both classes on both missions (Fig. 4). With the disagreement rule, 96.3% of Kepler planets avoid a drop call and 97.3% of Kepler false signals avoid a keep call. Without it, the conformal sets alone give 569 keep and 18 person calls on Kepler; on TESS the rule changes nothing. On Kepler the classes are well separated, so almost every signal gets a firm call. Of the keep calls, 90.6% are planet candidates; of the drop calls, 98.9% are false. On TESS, about a third of signals go to a person. With 129 calibration signals the cut-offs are noisy, and the classes overlap more. This is the intended behaviour: the tool says when it cannot separate a signal, rather than giving a confident score it cannot back up. Of the TESS keep calls, 95.6% are planets.

FIG|fig_conformal.png|full|Left and centre: scores of the conformal combiner on test stars, for planets and false signals, with the two cut-offs (dashed). Right: share of test signals called keep, needs a person, or drop at the 95% level.

## Comparison with ExoMiner++

ExoMiner++ publishes out-of-fold scores for TESS SPOC 2-minute signals from sectors 1–67. We matched our TESS test signals by TIC number and period (within 1%). 542 of the 1,000 matched: 347 planets and 195 false signals. The rest were not detected by the SPOC 2-minute pipeline in those sectors. On these 542 signals, TransitVet reaches a PR-AUC of 0.968 and ExoMiner++ 0.973. The difference is −0.005, with a bootstrap interval over stars of −0.019 to +0.010. The average of the two scores reaches 0.982. This average was examined on the test set, so we treat it as a finding to confirm, not a tuned result.

The comparison is not like for like. ExoMiner++ uses SPOC data-validation products, including difference images, and its own training set. TransitVet starts from light-curve files and catalogues, and also scores dips found by its own search and Kepler stars. We did not establish whether the ExoMiner++ cross-validation folds keep all signals of a star together; if they do not, its out-of-fold scores could be slightly optimistic.

## Errors, Attention and Speed

- **Errors.** On the Kepler test set, the CNN's 75 false positives are mostly clean, single, planet-like dips (inspected by eye for the 6 most confident). They were probably rejected for information it does not see, such as centroid motion. This is the gap the context inputs close.
- **Attention.** In the last layer, the pretrained Transformer puts 21% of its attention on the local view for planet candidates, against 38% for false positives. Attention maps show where a model looks, not why it decides.
- **Speed.** On four CPU cores, per-signal inference takes 7 µs for GB, 0.68 ms for the Transformer and 1.37 ms for the CNN. A whole-star run is dominated by download, detrending and the BLS search: with the released version, about 2.2 minutes per TESS star and 4.9 minutes per Kepler star on one core, including the difference-image check (medians from the 48-star test in Section VIII).

## Cross-validation Over All Labelled Stars

The test sets above hold 15% of the Kepler stars and 40% of the labelled TESS stars. To use every labelled star once as a test star, we also ran 5-fold cross-validation by star. Stars were shuffled with a fixed seed and cut into five folds. Each fold in turn was the test set; 15% of the remaining stars were validation stars and the rest were training stars. Everything was refitted for each fold on these stars only. On Kepler this meant gradient boosting (5 seeds), masked pretraining and fine-tuning of the Transformer, and Mamba-2, with one seed for each neural model to keep the run to about 7 hours on 4 CPU cores. On TESS it meant gradient boosting with the Gaia numbers (5 seeds) and fine-tuning of both neural models (5 seeds each) from the Kepler-trained weights, which never saw a TESS star. The combiner and the 95% check were refitted on each fold's validation stars. The scores of the five test folds were then pooled. Table VII gives the result.

TABLE|Five-fold cross-validation by star over all labelled signals. PR-AUC is computed on the pooled test-fold scores; the interval comes from 2,000 bootstrap resamples of stars. "Per fold" is the mean ± s.d. of the five fold PR-AUCs. Planet cov. and false cov. are the shares of planets with "planet" and of false signals with "false alarm" in their 95% check set (α = 0.05)
| Mission | Signals (stars) | Combined PR-AUC (95% interval) | Per fold | GB | Mamba-2 | Transformer | Planet cov. | False cov. |
|---|---|---|---|---|---|---|---|---|
| Kepler | 15,737 (9,865) | 0.966 (0.960–0.971) | 0.966 ± 0.004 | 0.950 | 0.926 | 0.921 | 95.0% | 94.5% |
| TESS | 2,502 (2,357) | 0.957 (0.949–0.964) | 0.957 ± 0.004 | 0.951 | 0.860 | 0.846 | 96.0% | 95.2% |

Pooled over all labelled stars, the combined score reaches a PR-AUC of 0.966 on Kepler and 0.957 on TESS. This is close to the held-out results (0.963 and 0.950), and the folds vary little (standard deviation 0.004 and 0.004), so the main results do not rest on one lucky split. As on the test sets, the combined score is above every single model, and gradient boosting is the strongest single model. Coverage is 94.5% for Kepler false signals, a little under the 95% target. Split conformal prediction promises 95% on average over calibration sets, and with about 1,105 Kepler calibration signals per fold, a shortfall of under one point is about the spread expected by chance. Under the tool's rule, 3,783 Kepler signals are kept, 11,560 dropped and 394 sent to a person; on TESS the counts are 1,089, 773 and 640. The Kepler Mamba-2 and Transformer columns come from one seed per fold, so they sit slightly below the 5-model averages of Table III.

## A Star-aware 95% Check

The check in Section V-E uses one pair of cut-offs for every star. Its guarantee holds on average over all stars, not for each kind of star. Our injection test (Section VI) suggested that the scores depend on the host star, so we tested whether the check also keeps its promise for each kind of star. Before looking at the test stars, we looked only at the first validation half and wrote down the plan. On that half, planet coverage fell on hot stars (0.75 for 8 planets at 6,500 to 7,500 K) and false-alarm coverage fell on cool stars (0.89 below 5,000 K). We fixed three groups by the TIC temperature: cool (below 5,500 K), mid (5,500 to 6,500 K, and stars with no temperature) and hot (6,500 K and above). The star-aware check computes the cut-offs of Eq. {{jq}} separately in each group, on the same calibration half. This is the class- and group-conditional ("Mondrian") form of split conformal prediction [12]. When a group has too few calibration signals of one class, k in Eq. {{jq}} is larger than n and the cut-off is infinite, so that class is never ruled out there and the signal goes to a person.

TABLE|The global and the star-aware 95% check on test stars (α = 0.05; conformal sets only, without the disagreement rule). Coverage is the share of planets (P) and of false signals (F) with the right answer in their set; "Person" is the number sent to a person, global → star-aware
| Group (P / F) | Global P / F | Star-aware P / F | Person |
|---|---|---|---|
| Kepler cool (191/362) | 97.4/93.4 | 96.9/97.2 | 5 → 29 |
| Kepler mid (315/526) | 94.9/90.1 | 95.6/94.1 | 12 → 29 |
| Kepler hot (13/966) | 92.3/98.9 | 100/94.1 | 1 → 909 |
| TESS cool (242/109) | 99.2/95.4 | 99.6/100 | 121 → 312 |
| TESS mid (256/213) | 98.4/96.2 | 98.4/93.9 | 152 → 119 |
| TESS hot (44/136) | 88.6/97.1 | 100/100 | 45 → 180 |

On TESS, the global check kept only 88.6% of planets on hot stars (5 of 44 dropped), below its 95% target. This is the host-star effect of Section VI, now seen in real labelled signals. On Kepler, false-alarm coverage on mid stars was 90.1%. The star-aware check brings every group to at least 94%. The cost is large where calibration data is thin. Only 2 Kepler and 2 TESS calibration planets orbit hot stars, so the hot planet cut-off is infinite on both missions and every hot-star signal goes to a person: 909 on Kepler and 180 on TESS. Overall, persons review 967 rather than 18 Kepler signals and 611 rather than 318 TESS signals. An exploratory variant, chosen after seeing the test stars and so not part of the pre-registered test, falls back to the global cut-off when a group has fewer than 19 calibration examples of a class. On Kepler it sends 106 signals to a person, keeps 51 rather than 72 false signals and drops 20 planets.

We read this as follows. The global check hides a real shortfall on hot TESS stars. Fixing it honestly needs more labelled planets around hot stars; until then, the safe answer for those stars is "needs a person". The tool shows the star-aware call next to the global one.

We then repeated the injection test of Section VI on a fresh draw: 87 synthetic planets on 18 TESS test stars (9 that host a labelled planet candidate and 9 that host only a labelled false signal; seeds fixed in advance), with the whole pipeline unchanged. The search found 48. Every found synthetic planet is a real planet, so a "drop" call is an error. The global check dropped 13 of the 48 (27%), far above its 5% target, because the injected planets are not exchangeable with the calibration planets: 12 of the 13 sat on stars that host a false signal. The star-aware check dropped 8 (all on mid stars, 7 of them on false-signal hosts). On hot stars it dropped none of 11, where the global check dropped 5, but it sent all 11 to a person. It kept fewer planets (6 against 14) and sent more to a person (34 against 21). So the star-aware check removes the hot-star errors, but it cannot fix the host effect within a group, and it does so by asking for more human review, not by better separating the classes.

## Our Detector Against BLS

Table IX and Fig. 5 compare the whitened matched filter with the BLS search on 19 TESS test stars (20 inverted light curves and 84 injected planets with at least 3 dips). We planned 24 stars; we stopped at 19 because the archive download and the search on long light curves took too long.

TABLE|Our whitened matched filter (MES) against BLS on TESS test stars. "FA at 7.1": share of inverted light curves (no real dip) whose top peak passes the usual 7.1 cut. "Cut": threshold giving a 10% false-alarm rate on the inverted curves. "Found": injected planets recovered at that cut; "Only": found by this detector and not the other
| Detector | FA at 7.1 | Cut | Found | Only |
|---|---|---|---|---|
| BLS (SNR) | 80% | 13.7 | 31 of 84 | 2 |
| Matched filter (MES) | 40% | 9.1 | 31 of 84 | 2 |

At the usual cut of 7.1, the BLS SNR passed on 80% of the inverted curves, where no real dip exists; the filter's MES passed on 40%. So BLS SNR is far from a calibrated statistic on real TESS noise, and whitening brings MES closer to one, though still not to the white-noise value. When both detectors are held to the same false-alarm rate, they find about the same planets: 31 for the filter and 31 for BLS out of 84. The 95% bootstrap interval over stars for the difference (filter minus BLS) is -4 to +5 planets, so we find no difference in sensitivity. The CFAR statistic $z$ of Eq. {{jcfar}} did worse than plain MES at the same false-alarm rate (23 of 84), so its idea of one threshold for every star did not pay off here. With only 20 inverted curves, the 10% cuts themselves are uncertain. In short, the filter's gain is a statistic whose usual threshold means more, not a more sensitive search. The tool keeps BLS for its search; the filter is released in the code for further tests.

FIG|fig_wmf.png|col|Left: share of injected planets recovered against expected signal-to-noise ratio, for BLS and the whitened matched filter at the same 10% false-alarm rate. Right: share of inverted light curves (no real dip) whose top peak passes the usual 7.1 cut.

## Star-blind Training

Table X and Fig. 6 compare the released model set, the control and the star-blind set on TESS test stars. The test twins were built in the same way on 120 test stars (60 planet hosts, 60 false-alarm hosts; 720 pairs), and the full-tool test injected 146 planets into 74 test stars and ran the whole pipeline, search included (67 recovered).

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

The twin test is the easier one: its binary shapes come from the same simple generator used in training. The full-tool test is harder, since the search sets the period, epoch and duration, and there the gain is smaller but in the same direction. H does not reach 0.5, so some dependence on the host remains. Because the real-data cost is small but not zero, the tool keeps the released score for its verdict and shows the star-blind score next to it for TESS signals. Training with injected planets and injected false positives is not new [22] [23]; what we add is pairing them on the same star with the same period, epoch and depth, a pairwise loss on the pair, and the index H that measures the host effect directly. In the papers we read, we did not find a vetting model trained this way or a direct measure of host-star bias.

## Model Set v5: Gaia DR3, a Steadier Check and TLS

After the tests above we made three changes for TESS and tested each in the same way. The main tables keep the Gaia DR2 model set so that every earlier comparison stays like for like; the released tool now uses model set v5.

**Gaia DR3.** We replaced the Gaia DR2 inputs with Gaia DR3 [24], which MAST also serves. DR3 adds the renormalised unit weight error (RUWE), two image-shape scores (the share of scans with more than one peak and the harmonic amplitude of the fit quality), the non-single-star flag, a radial-velocity scatter test, the variability flag and the duplicated-source flag. All 2,357 TESS hosts in our sets matched. The choice was made by five-fold cross-validation by star on training and validation stars (PR-AUC 0.950 with DR3 against 0.945 with DR2). On test stars, gradient boosting reaches 0.957 against 0.948 (paired bootstrap difference +0.009, 95% interval 0.002 to 0.016), and the combined score reaches 0.961. The calibrator, combiner, 95% check and star-blind set were refitted on the same validation stars. The richer star inputs also raise the host-bias index of gradient boosting on test twins (0.742 to 0.796); its star-blind DR3 version brings it to 0.675. Better star inputs and a star-blind score pull in different directions, which is why the tool shows both.

**A steadier 95% check.** With DR3, the split check of Section V-E became much more cautious (526 of 1,000 test signals sent to a person). To see whether this was the model or the luck of the half split, we refitted the split check on 20 random half splits of the validation stars: the number sent to a person ranged from 67 to 542. We therefore use class-conditional cross-conformal prediction [25]. The validation stars are cut into K = 5 folds; fold k is scored by a combiner fitted on the other folds, and a new signal with fold scores $p_k(x)$ gets, for each class $c$, the p-value

EQ|jcross|\pi_c(x) = \frac{1 + \sum_{k=1}^{K} \left|\{ i \in F_k : y_i = c,\ s_i \ge s_{c,k}(x) \}\right|}{1 + n_c}

where $s = 1 - p$ for planets and $s = p$ for false signals, and $n_c$ is the number of validation signals of class $c$. Class $c$ stays in the set if $\pi_c(x) > \alpha$. Every validation signal now helps calibrate. The theoretical guarantee is weaker than for split conformal prediction [25], so we measure it. On test stars at $\alpha = 0.05$, planet coverage is 96.9% and false-signal coverage 95.9%; the tool keeps 439, drops 336 and sends 225 signals to a person, and over 20 random fold draws that number stays between 216 and 245. On hot stars the shared check still keeps only 84.1% of the 44 planets; the star-aware version of the same check keeps all of them but sends 469 signals to a person.

**Transit Least Squares.** We compared BLS with Transit Least Squares (TLS) [26], which searches with a limb-darkened transit shape instead of a box, in the harness of Section V-J: 34 TESS test stars, their own catalogued dips masked, 160 injected planets and one inverted light curve per star. Both searches saw the same flattened curves binned to 10 minutes, from 0.6 to 40 d. At their usual thresholds, BLS (signal-to-noise 7.1) passed on 76% of the inverted curves and TLS (SDE 9) on 56%; with those thresholds BLS found 55 planets and TLS 59. At the same 10% false-alarm rate, BLS found 41 and TLS 37 (difference −4, 95% interval over stars −12 to +4); 9 planets were found only by BLS and 5 only by TLS. The top peak had the right period for 57 (BLS) and 62 (TLS) planets. The median run time was 18 s for BLS and 12 s for TLS on these binned curves. We found no clear gain from TLS on these stars, so the tool keeps BLS. Taking, for each curve, whichever of the two has the smaller empirical false-alarm probability found 44 planets at a similar false-alarm rate (12%), again within chance of BLS alone.

**A star-aware check with enough hot stars.** The validation stars hold only 5 hot-star planets, which is why the global check keeps 84.1% of hot-star planets and the star-aware check of Section V-I can never rule a planet out there. A threshold that varies smoothly with temperature, fitted by quantile regression on the same validation stars, did not help (hot-star planets kept 82–84%). The fix needs more calibration data, not a cleverer rule. We therefore cross-fitted the whole TESS stack: training and validation stars were cut into five folds by star, and for each fold gradient boosting, Mamba-2, the Transformer and the combiner were refitted on the other four folds exactly as for the released set, so every one of the 1,502 signals received a score from models that never saw its star (out-of-fold PR-AUC 0.950). These scores contain 47 hot-star planets. The planet side of the check now uses them, separately for cool, mid and hot stars, applied to the released combined score; the false-signal side keeps the cross-conformal p-value of Eq. {{jcross}}. On test stars this keeps 98.3% of planets (hot stars 93.2%, 41 of 44) and 95.9% of false signals, wrongly drops 9 planets instead of 17, and sends 262 signals to a person instead of 225. The released models were trained on slightly more stars than each fold, so their scores are not exactly exchangeable with the calibration scores; we therefore report the measured coverage rather than claim the formal guarantee.

**Accuracy against star-blindness.** Training gradient boosting with more twin weight lowers the host-bias index but costs accuracy (Fig. 7): from $\lambda = 0$ to $\lambda = 8$, H falls from 0.796 to 0.597 while test PR-AUC falls from 0.957 to 0.900. Most of the drop in H comes from the first step ($\lambda = 0.5$: H 0.675, PR-AUC 0.945). This is why the tool keeps both scores rather than one star-blind score.

FIG|fig_tradeoff.png|col|Test PR-AUC on real TESS signals against the host-bias index H on test twins, for gradient boosting trained with twin weight λ (Gaia DR3 inputs). H = 0.5 would mean the score does not depend on the host.

**A search that is not used up by artefacts.** On Kepler-910 (KIC 7215603), four long-period artefacts (369–381 d, each built from one or two odd events) were found before the 2.36-day planet, and the duplicate-period rule then stopped the search. Few-dip signals whose single dips do not look alike (Section III-B) are now still reported but no longer use up a signal slot or stop the search. Kepler-910 b is then found at a BLS signal-to-noise ratio of 22.9.

# Injection-recovery Test

We added 125 synthetic planets to the raw light curves of 19 held-out test stars and ran the whole pipeline unchanged. The planets used a batman model with quadratic limb darkening, a circular orbit and an impact parameter from 0 to 0.8. The pipeline covered the search, checks, Gaia inputs, models, verdict and coverage check; the difference-image check was off to save time. Periods were drawn log-uniformly from 0.7 d to a third of the data span (at most 200 d). For 110 of the planets, the size was set so that the expected signal-to-noise ratio was drawn log-uniformly between 3 and 80. The expected ratio is the depth divided by the robust scatter of the flattened curve, times the square root of the number of in-transit points. The other 15 planets came from a first round with sizes drawn log-uniformly from 0.7 to 8 Earth radii. A synthetic planet counts as recovered when a signal matches its period (or half or double) within 1% and its time of dip.

We left out 31 planets with fewer than 3 dips in the data, which the search cannot find by design. We also left out 4 planets on a giant star (60 solar radii), where the injected depth corresponds to a star-sized companion and a false-alarm call is correct. That leaves 90 planets on 18 stars: 88 on 17 TESS stars and 2 on one Kepler star. Kepler runs took about 17 minutes each.

TABLE|Recovery against expected signal-to-noise ratio
| Expected SNR | Planets | Recovered | Called candidate |
|---|---|---|---|
| below 3 | 6 | 0 | 0 |
| 3–7.1 | 31 | 2 | 0 |
| 7.1–10 | 9 | 3 | 1 |
| 10–15 | 7 | 6 | 1 |
| 15–25 | 9 | 9 | 4 |
| 25–50 | 14 | 13 | 6 |
| 50 and above | 14 | 14 | 4 |

A logistic fit in log signal-to-noise gives 50% recovery at an expected ratio of about 10 and 90% at about 16 (Fig. 8). Above 15, 36 of 37 planets were recovered. The search's own cut-off is 7.1.

FIG|fig_sensitivity.png|full|Left: share of injected planets recovered by the search (blue, with logistic fit) and recovered and called candidate (green, binned) against expected signal-to-noise ratio. Right: each injected planet by period and size.

What a recovered planet was then called depends strongly on the host star:

- On 7 stars whose own TOI is a confirmed or known planet, 13 of 20 recovered planets were called candidates. Three more were uncertain, 4 were called false alarms, and the coverage check said keep for 14.
- On 10 stars whose own TOI is a false positive, only 3 of 27 were called candidates. Six were uncertain, 18 were called false alarms, and the coverage check said keep for 1.

We re-ran four of these cases with and without the Gaia inputs. All three models scored the injected planets low, not only the GB model that reads Gaia, and removing Gaia made the score lower, not higher. Several of these hosts are hot stars (about 7,000 to 10,000 K). There, pulsation and other eclipses may make any folded dip look less like a planet, but we have not verified this. One possible reading is that the models have learned that some kinds of stars rarely host planets.

This is a real limit. A planet around such a star may be missed by the score even when the search finds it. By size, 9 of 20 recovered planets under 4 Earth radii were called candidates, 7 of 19 between 4 and 10, and 0 of 8 between 10 and 16. The test is small (90 planets, 18 stars), and the curve is poorly constrained between signal-to-noise 7 and 15.

For each analysed star, the dashboard turns this curve into the chance that the search would recover planets of 1, 2 and 4 Earth radii at periods of 3, 10 and 30 days. The calculation uses the star's own scatter and number of points. Its signal-to-noise estimate matches the one measured in the injection runs (median ratio 0.99, 10th to 90th percentile 0.95 to 1.10, 17 checks). The host-star caveat is shown next to it.

# Open TESS Signals and a Forward Test

We scored all 4,408 TOIs that were still open on 1 November 2026 (Fig. 9). The verdicts are 2,013 candidates, 792 uncertain and 1,603 false alarms. The coverage check says keep for 1,392, drop for 1,028 and sends 1,988 to a person. We call a signal a strong candidate when its score is at least 0.5, it has at least 3 dips and the coverage check says keep. There are 1,304 strong candidates, and 398 of them have an estimated size under 4 Earth radii.

As a consistency check, 66% of APC signals and 33% of PC signals come out as false alarms. ExoMiner++ also scores 2,502 of these signals. The two place 72% on the same side of 0.5, with a Spearman correlation of 0.59. The list is meant for planning follow-up and is released as a table.

FIG|fig_open_signals.png|col|Combined score against estimated planet size for the open TESS signals, coloured by verdict. 636 signals without a usable size estimate are not shown.

To test the tool on labels no model could have seen, we froze these calls on 17 November 2026. A scheduled script compares them each week with NASA's latest TOI table and publishes the tally. At the time of writing, 6 of the open TOIs have been resolved. Of the 5 we scored at 0.5 or above, 4 became planets and 1 a false positive; the 1 we scored below 0.5 became a false positive. This sample is far too small to judge. It is the start of a test that will grow over the coming months.

**Dips alike.** We tested the "dips alike" rule (Section III-G) on 271 held-out signals with 6 dips or fewer, using the dashboard's own loader. On Kepler it moved none of 9 candidate planets. On TESS it moved 11 of 22 candidate false signals and 15 of 69 candidate planets to uncertain. That raised the share of planets among TESS few-dip candidates from 76 to 83%.

# The Tool

TransitVet is released under the MIT licence. A Streamlit dashboard takes a KIC or TIC number, downloads the light curve, and runs the pipeline with a step-by-step view. It returns a plain-language summary and a report card for each signal (score, verdict, coverage-check call, and the checks behind them). It also shows:

- a top-down sketch of the system
- each dip played as sound, for accessibility
- the detection chance (Section VI)
- the next observable dips for a user's site and telescope
- the ExoMiner++ score as a second opinion where one exists

A batch mode writes the same results for many stars. Repeat runs of a star are served from a cache. The code has 45 automated tests, and the repository includes all validation scripts and notes.

**End-to-end check on unseen stars.** To check the released tool as a user runs it, we analysed 48 held-out test stars from scratch (12 Kepler and 36 TESS, drawn at random and not used in any earlier tool test), with the difference-image check on and the coverage check at 95%. All 48 finished without error, in 38 minutes with four workers. Each labelled signal was matched to a TransitVet signal by period (within 1%, or at half or double the period). Table XII gives the calls. Of the 43 labelled signals found, the tool made 35 firm calls, 32 of them right, and sent 8 to a person. The PR-AUC of the combined score over the 43 found signals is 0.935. The sample is small, so these numbers are only a check that the released tool behaves as the test-set results predict. Most Kepler false positives that were not found are not transit-shaped, and the search is designed to skip them.

TABLE|End-to-end run of the released tool on 48 unseen test stars
| Label | Signals | Found | Candidate | Uncertain | False alarm |
|---|---|---|---|---|---|
| Kepler planet candidates | 4 | 3 | 2 | 0 | 1 |
| Kepler false positives | 15 | 8 | 0 | 1 | 7 |
| TESS planets (CP, KP) | 20 | 17 | 13 | 3 | 1 |
| TESS false positives (FP, FA) | 16 | 15 | 1 | 4 | 10 |

# Discussion and Limits

- **Labels share our checks.** Official dispositions were made partly with the same kinds of evidence our context inputs use: centroid shifts, difference images and planet size. Part of the gain from these inputs therefore measures agreement with the official vetting rather than independent evidence. That agreement is what a vetting aid is for, but it is not independent proof.
- **TESS is small.** With 2,502 labelled TESS signals, TESS results carry wide intervals. The split check rests on 129 calibration signals, and its behaviour changes a lot with the split; cross-conformal calibration (Section V-L) is far steadier but has a weaker guarantee in theory.
- **One model does most of the work on TESS.** The TESS combiner gives Mamba-2 a weight of 0.01. On TESS our result rests mainly on gradient boosting with context inputs, and the neural models add little there.
- **Modern architectures did not beat the CNN at this data size.** Mamba-2 matched the pretrained Transformer on Kepler, and a frozen foundation model was below every trained model. We ship Mamba-2 for its smaller size and equal combined performance, not because it is better on its own.
- **Search limits.** The search needs three dips and does not search periods below 0.6 d. Planets below an expected signal-to-noise ratio of about 10 are mostly missed by every search we tried (BLS, TLS, our matched filter).
- **Host-star effect.** Section VI shows that a recovered planet on a star whose own signal is a false positive is usually not called a candidate. Users should read a false-alarm call on such a star with care.
- **Star-aware check and thin groups.** The split star-aware check (Section V-I) has only 2 calibration planets on hot stars on each mission, so it cannot rule out a planet there; for TESS the cross-fitted check of Section V-L removes this limit (47 hot-star planets), but Kepler still has it. It also does not remove the host effect inside a group: in the second injection test, 8 of 48 recovered planets were still dropped, 7 of them on stars that host a false signal.
- **Star-blind training.** Its binary twins come from three simple shapes, so real false positives of other kinds are not covered, and the host-bias index falls to 0.60, not to 0.5. It was done for TESS only, and its full-tool gain rests on 67 recovered planets.
- **Detector test size.** The matched-filter test uses 19 stars and 20 noise-only curves, so the cuts at equal false-alarm rate are uncertain, and a small difference in sensitivity could go unseen.
- **Gaia and pixel scale.** Gaia DR3 improves accuracy but raises the host-bias index (Section V-L). The light-position and difference-image checks cannot resolve neighbours closer than about one pixel (4 arcsec on Kepler, 21 arcsec on TESS).
- **Timing flags.** On Kepler-90, the dip-timing check flags planet d (scatter 4.2 times the expected errors). Published timing work on Kepler-90 covers the outer planets g and h [27] [28]. We found no published timing variation for d, so we treat this flag as unconfirmed.

# Conclusions

Under one strict protocol (split by star, choices on validation stars, test stars used once), a light, open pipeline reaches a PR-AUC of 0.963 on Kepler and 0.950 on TESS. That puts it within the uncertainty of ExoMiner++ on shared TESS signals. A class-conditional conformal check holds its 95% coverage on test stars and tells users which signals it cannot place. An injection-recovery test of the whole pipeline measures what the search can find and exposes a host-star effect in what the classifier then calls it. The global check falls short of 95% on hot TESS stars; a star-aware check repairs this per group, but with so few labelled hot-star planets it can only do so by asking a person. Star-blind training with counterfactual twins narrows the gap between host types from 25 to 3 points in the full tool, at a small cost on real data. Our whitened matched filter matches BLS in sensitivity at an equal false-alarm rate and gives a statistic whose usual threshold means more; Transit Least Squares gave no clear gain over BLS either. Gaia DR3 inputs raise TESS PR-AUC to 0.961, and cross-conformal calibration makes the 95% check far steadier (225 signals to a person, 216 to 245 over fold draws). Run from scratch on 48 unseen test stars, the released tool finished every star and made 32 right calls out of 35 firm ones. The tool, the scores for 4,408 open TESS signals and the frozen forward test are public, so others can check these results and extend them.


# Software and Data Availability

NumPy 2.5, SciPy 1.18, pandas 2.3, scikit-learn 1.9, PyTorch 2.15, Astropy 8.0, astroquery 0.4.11, lightkurve 2.6, wōtan 2.0 [16], batman 2.5.3 [19], Matplotlib 3.11 and Streamlit 1.66.

The code, trained models, validation scripts, the scores for the 4,408 open TESS signals and the weekly forward-test tally are available at https://github.com/Girinath11/transitvet. The web dashboard is at https://transitvet.streamlit.app and the project website at https://girinath11.github.io/transitvet. Kepler and TESS light curves are available from MAST, the label tables from the NASA Exoplanet Archive, and Gaia DR2 from the Gaia archive and MAST.

# Appendix A: Further Tables

This appendix gives the ablations (Table XIII), the calibration errors of single models (Table XIV), the reliability of the combined score (Fig. 10), the Gaia inputs the TESS gradient-boosting model relies on (Fig. 11) and the dip-timing check on Kepler-90 (Fig. 12).


TABLE|Ablations on Kepler test (PR-AUC; CNN 3 seeds, full model 5; GB 5 seeds)
| Variant | PR-AUC | Change |
|---|---|---|
| CNN, both views (full) | 0.941 ± 0.003 | |
| CNN, global view only | 0.922 ± 0.007 | −0.019 |
| CNN, local view only | 0.886 ± 0.005 | −0.056 |
| CNN, biweight instead of spline | 0.945 ± 0.002 | +0.004 |
| GB, all light-curve statistics | 0.885 ± 0.005 | |
| GB without odd/even | 0.885 ± 0.004 | 0.000 |
| GB without secondary eclipse | 0.861 ± 0.002 | −0.024 |
| GB without shape | 0.825 ± 0.005 | −0.060 |
| GB without depth and SNR | 0.868 ± 0.003 | −0.017 |
| GB without period and duration | 0.853 ± 0.005 | −0.033 |

TABLE|Expected calibration error (15 equal-width bins) of single models: raw, after temperature scaling and after isotonic calibration. "Kepler model" means the Kepler model used unchanged
| Model | Data | Raw | Temp. | Isotonic |
|---|---|---|---|---|
| CNN | Kepler test | 0.018 | 0.013 | 0.011 |
| CNN | TESS, Kepler model | 0.146 | 0.106 | 0.058 |
| CNN | TESS, fine-tuned | 0.064 | 0.045 | 0.061 |
| Transformer | Kepler test | 0.022 | 0.019 | 0.011 |
| Transformer | TESS, Kepler model | 0.182 | 0.092 | 0.060 |
| Transformer | TESS, fine-tuned | 0.066 | 0.038 | 0.054 |

FIG|fig_reliability.png|col|Reliability of the combined score on the test stars: the share of signals that are planets in each of 10 equal-width score bins, against the mean score in the bin. The dashed line is perfect calibration. With these bins the calibration error is 0.009 on Kepler and 0.040 on TESS.

FIG|fig_gaia_importance.png|col|Which Gaia inputs the TESS gradient-boosting model relies on.

FIG|fig_kepler90_timing.png|col|Dip timing on Kepler-90 from the timing check.


ACK|We thank the ExoMiner++ team for publishing their scores. This paper includes data collected by the Kepler mission and obtained from the MAST data archive at the Space Telescope Science Institute (STScI). Funding for the Kepler mission is provided by the NASA Science Mission Directorate. STScI is operated by the Association of Universities for Research in Astronomy, Inc., under NASA contract NAS 5-26555. This paper includes data collected by the TESS mission. Funding for the TESS mission is provided by the NASA Science Mission Directorate. This research has made use of the NASA Exoplanet Archive and the Exoplanet Follow-up Observation Program (ExoFOP) website, which are operated by the California Institute of Technology, under contract with the National Aeronautics and Space Administration under the Exoplanet Exploration Program. This work has made use of data from the European Space Agency (ESA) mission Gaia (https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium (DPAC, https://www.cosmos.esa.int/web/gaia/dpac/consortium). Funding for the DPAC has been provided by national institutions, in particular the institutions participating in the Gaia Multilateral Agreement. The authors used an AI assistant (Claude, Anthropic) to help write code and edit the text. The authors checked all code, numbers and text, and take full responsibility for the content.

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
REF|J. Cabrera et al., "The planetary system to KIC 11442793: A compact analogue to the solar system," *Astrophys. J.*, vol. 781, no. 1, p. 18, 2014.
REF|Y. Liang, J. Robnik, and U. Seljak, "Kepler-90: Giant transit-timing variations reveal a super-puff," *Astron. J.*, vol. 161, no. 4, p. 202, 2021.
