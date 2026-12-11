TITLE|Detection and Classification of Exoplanet Transit Signals in Kepler and TESS Light Curves Using Signal Processing and Machine Learning
SHORT|Detection and Classification of Exoplanet Transit Signals
AUTHOR|Girinath A|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|girinatha@karunya.edu.in
AUTHOR|Sachin Sarlin K R S|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|sachinsarlin@karunya.edu.in
AUTHOR|Akilan S|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|akilans@karunya.edu.in
AUTHOR|Misham Samuel Daystar|Department of Electronics and Communication Engineering|Karunya Institute of Technology and Sciences|Coimbatore, India|mishamsamueldaystar@karunya.edu.in
AUTHOR|R. A. Rakhi|Assistant Professor, Dept. of ECE|Karunya Institute of Technology and Sciences|Coimbatore, India|rakhira@karunya.edu.in
ABSTRACT|Programs that sort exoplanet signals give each signal a score, but a score helps only if we know when to trust it. We built an open system that finds dips in a star's light and judges whether each dip looks like a planet. It joins three models (gradient-boosted trees, a Transformer and a Mamba-2 network) into one score, and every setting was chosen on validation stars only. The score reaches a precision-recall AUC of 0.963 on Kepler and 0.961 on TESS. We then test three ways a score can mislead. (1) Uncertainty: a 95% check, set separately for planets and false signals, keeps 98.3% of TESS test planets (93.2% on hot stars, against 84.1% for one rule for all stars) and sends unclear cases to a person. (2) Host-star bias: fake planets added to real light curves are judged partly by the star they sit on; training on twin pairs, the same star with either a planet-like or a binary-like dip, lowers our host-bias index from 0.72 to 0.60, at a measured cost in accuracy. (3) Detection: our whitened matched filter, a standard signal-processing detector, finds as many planets as box least squares at the same false-alarm rate, and its threshold means the same on every star. Finally, a search of 760 bright TESS stars that already host planets gives 13 new transit candidates, the clearest at 18.9 d around TOI-4342 and 9.5 d around TOI-669. Code and models are public.
KEYWORDS|Exoplanet vetting, uncertainty quantification, conformal prediction, matched filtering, shortcut learning, state-space models, Kepler, TESS.

# Introduction

In Kepler [1] and TESS [2] light curves a transiting planet is a shallow, periodic, box-like dip. Detecting it is a classic signal-processing problem, tuned to miss little, so it passes on far more periodic dips than there are planets. Grazing and blended eclipsing binaries, spotted or pulsating stars and spacecraft systematics all imitate a transit. Sorting these impostors from planets, known as vetting, is now commonly assisted by learned classifiers.

The headline figure of such classifiers (Section II) is an area under a curve on held-out catalogue signals. That number says little about an individual call. A follow-up observer needs to know three further things: whether the score's uncertainty is reported honestly, whether the score reacts to the dip or to the star around it, and whether the detector's threshold means the same thing on every star. This paper asks those three questions of one complete, open system.

The work makes the following contributions.

- **A leakage-free benchmark of five scorers.** A rule, gradient boosting, a reproduced AstroNet, a pretrained patch Transformer and Mamba-2 are compared on both missions with stars, not signals, as the unit of splitting (Sections IV and V).
- **A trustworthy reject option.** Conformal prediction with two refinements, cross-conformal calibration for stability and cross-fitted, temperature-grouped scores for hot stars, decides when the system should abstain (Sections III-F and V-E, and Sections V-H and V-K).
- **End-to-end injection and a host-bias measure.** Synthetic transits pass through search and vetting together; a rank statistic, the host-bias index, quantifies how much a call depends on the host (Sections VI and III-J).
- **Counterfactual twin training** that targets that dependence directly, with its accuracy trade-off mapped (Sections III-J and V-J).
- **A detection-theoretic search** (autoregressive whitening, matched filter, CFAR) compared with BLS at equal false-alarm rate (Sections III-I and V-I).
- **Released software, a forward test** on 4,408 unresolved TESS objects of interest (TOIs) **and a blind search** of planet-host stars that yields 13 new candidates (Sections VII and VIII).

To the best of our knowledge, same-star twin pairs trained with a pairwise margin loss, and an index that measures host-star bias, have not been used for transit vetting before. Throughout, a positive output is a planet candidate and not a discovery.

# Related Work

**How we surveyed the literature.** Before building anything we read 20 works and kept the same notes for each one: its aim, method and data, its main result, the gap it leaves, and how it could help us. The works fall into four groups: the missions and labelled catalogues that supply the data [1] [2] [3] [4], the signal-processing tools that clean and search light curves, the machine-learning vetters, and newer methods for sequences and uncertainty. Each paper reports its result on different data, so we did not rank them by their numbers. Instead we listed what each one leaves open, and each paragraph below ends with what we changed in response.

**The base paper and its follow-ons.** AstroNet [5] feeds a global and a local folded view of each signal to a convolutional network; the same design was moved to K2 [6] and to TESS [7] [8]. We re-ran it and obtained 0.955 accuracy against the 0.960 reported. Reading its code, we noted that it splits the data by signal, so two signals from one star can fall on both sides of the split. We changed this: every split in this work is by star. We kept its views and labels but not its network, and the released tool holds no convolutional model.

**Richer vetters.** ExoMiner [9] gives a network the same diagnostic tests a human expert reads, and ExoMiner++ [10] extends it to TESS 2-minute data; it is our outside reference. Salinas et al. [11] showed that an attention model can vet transits. Our note on this group was that each paper reports one model and one score, with no sign of when that score is unsure. We therefore join three models that read the signal in different ways (trees on vetting statistics, a mask-pretrained Transformer and a bidirectional Mamba-2 network; [12]). To the best of our knowledge Mamba-2 has not been used on folded transit views before.

**Uncertainty.** Conformal prediction [13] [14] wraps any model and returns a set of labels that holds the true label at a chosen rate, such as 95%. ExoVeil [15] uses it to rank transit detections. Our note was that one pooled rule can hold its rate on average and still fail on one kind of star. On our data it kept only 84.1% of the planets around hot stars. We changed the rule to cross-conformal calibration [16] on cross-fitted scores, with the planet side set for each star-temperature group.

**Training on fake signals.** Training on injected planets and eclipsing binaries is an established idea [17] [18]. Our note was that these studies judge success on catalogue scores and do not ask whether the score depends on the host star. We added two things: twin pairs, in which the same star carries a planet-like or a binary-like dip with the same period and depth, and a host-bias index that measures the problem. We also test the classifier after the full search, on planets injected into raw light curves, where losses appear that catalogue tests cannot show.

**Detection.** Box least squares [19] treats the noise as white and the dip as a box. Transit least squares [20] uses a more realistic dip shape, and wōtan [20] removes slow trends first. The Kepler pipeline whitens the noise before matched filtering [21]. We tested TLS and kept BLS, since it gave no clear gain. From our signal-processing background we built a whitened matched filter with CFAR normalisation, so that one threshold gives the same false-alarm rate on every star.

# Data and Pipeline

## Data and Labels

Table I summarises the inputs. On Kepler, the inputs are the Q1–Q17 DR24 threshold-crossing events and the autovetter training labels used by AstroNet: planet candidate (PC) = 1; astrophysical false positive (AFP) and non-transiting phenomenon (NTP) = 0 [3]. Light curves are the Kepler long-cadence files from MAST. For TESS we use the TOI table [4], downloaded from the NASA Exoplanet Archive on 1 November 2026, and the SPOC 2-minute light curves. Confirmed (CP) and known (KP) planets are labelled 1; false positives (FP) and false alarms (FA) are labelled 0. Planet candidates (PC) and ambiguous planet candidates (APC) have no final label. We use them for pretraining (without labels) and score them in Section VII.

TABLE|Data sets. Splits are by star: all signals of a star go to the same part
| Set | Signals | Stars | Labels | Split (train / validation / test signals) |
|---|---|---|---|---|
| Kepler DR24 | 15,737 | 9,865 | PC = 1; AFP, NTP = 0 | 70/15/15 by star: 11,053 / 2,311 / 2,373 |
| TESS labelled TOIs | 2,502 | 2,357 | CP, KP = 1 (1,388); FP, FA = 0 (1,114) | 50/10/40 by star: 1,243 / 259 / 1,000 |
| TESS open TOIs | 4,408 | 4,294 | none (3,964 PC, 439 APC, 5 blank) | scored only |

All 6,910 TOIs with SPOC 2-minute data, on 6,611 stars, were processed with no failures. Held-out Kepler stars (1,480) contribute 519 candidates and 1,854 non-planets; held-out TESS stars (943) contribute 542 planets and 458 non-planets, which puts the chance-level PR-AUC on TESS at 0.54. The TESS split gives the test set a larger share than usual (40%) so that TESS results have usable error bars.

## Light-curve Preparation and Search

The processing chain is drawn in Fig. 1.

FIG|fig_block_journal.png|full|Block diagram of the system. A: the detection front end turns the light curve $f(t)$ into candidate periodic signals $(P, t_0, D)$. B: three scorers read the folded views and features. C: their log-odds are fused into $p$, and a conformal layer decides keep, drop or defer. Transit fit, timing check and detection chance are reported to the user but never alter the score.

- **Cleaning.** Only cadences with a zero quality flag are used, and TESS data are averaged into 30-minute bins so that both missions share one sampling rate.
- **Detrending.** Before searching, stellar and instrumental trends are divided out by a robust biweight smoother with a 1-day window (wōtan) [20]; only positive excursions beyond 5 robust standard deviations are clipped, so transits survive. The folded views instead use AstroNet's piecewise spline, which keeps them identical to that model's inputs.
- **Search.** A box least squares periodogram (BLS) [19] scans periods between 0.6 d and one third of the baseline, capped at 500 d, and accepts peaks with signal-to-noise ratio 7.1 or more. The search is iterated, masking each accepted signal, until five are found; a period whose alternate dips are empty is doubled.
- **Folded views.** Following AstroNet, every signal is folded into a 2,001-bin view of the full orbit and a 201-bin close-up covering four durations either side of mid-transit (Fig. 2).


## Vetting Statistics

Ten diagnostics that an expert would inspect are measured on the detrended series:

- dip depth and signal-to-noise ratio
- odd/even depth difference, in standard deviations
- strength of any occultation-like dip at phase 0.5
- a shape ratio separating U-shaped from V-shaped dips
- number of dips seen
- period and duration
- coverage of the local view

A signed logarithm tames the heavy-tailed ones. Section III-G adds a test of whether individual dips resemble the median dip.

## Star and Pixel Context

- **TESS Input Catalog.** We take the star radius and the contamination ratio (light from neighbours) from the TESS Input Catalog v8.2. The planet size is estimated from the depth and the star radius.
- **Light-position check.** The flux-weighted centroid shift during the dip, its significance and the implied source offset are inputs. Correlated noise inflates the significance (median about 7σ even for Kepler candidates), so user warnings use thresholds set on training signals (Kepler: above 10σ and over 30 arcsec).
- **Gaia DR2 (TESS only).** Gaia DR2 [22] is queried within 60 arcsec of each TESS host, with the TIC position moved to epoch 2015.5; the target is the brightest source within 3 arcsec (10 for fast movers), and 7,815 of 7,826 TOI hosts matched. Thirteen numbers enter the TESS model: the star's astrometric excess noise and its significance, fit quality, radial-velocity error, colour excess and parallax signal-to-noise; the number and light of Gaia sources within one and two TESS pixels; the brightest neighbour's magnitude difference and distance; and the dip depth that neighbour would need to fake the signal. The released model set uses Gaia DR3 instead (Section V-K).
- **Difference images (TESS).** For each sector we form the out-of-dip minus in-dip image from the target pixel file and fit a two-dimensional Gaussian to it. Noise is measured at fake dip times between the real ones. The offsets are combined across sectors (at most two per star). Unlike the mission pipeline, we fit a Gaussian rather than the true point-spread function; the result acts as a verdict rule, not a score input (Section V-D).

## Models

TABLE|Scorers compared. The three sequence models share the two folded views, and every hyperparameter was fixed using validation stars
| Model | Input | Settings |
|---|---|---|
| Threshold rule | depth, SNR, odd/even | three limits by grid search on training stars |
| Gradient boosting (GB) | vetting statistics, star and pixel context (+ Gaia on TESS) | histogram GB (scikit-learn), up to 500 iterations, learning rate 0.05, early stopping; 5 seeds averaged |
| AstroNet CNN | both views | as Shallue and Vanderburg [5]: 9.9 M parameters, Adam 2×10⁻⁴, batch 256; checkpoint chosen on validation PR-AUC |
| Patch Transformer | 63 global patches of 32 bins + 26 local patches of 8 bins | 4 layers, width 128, 4 heads, pre-norm, 0.55 M parameters; pretraining AdamW 3×10⁻⁴, fine-tuning AdamW 10⁻⁴, both with a one-cycle schedule |
| Mamba-2 | the same 89 patches | 4 bidirectional Mamba-2 blocks in the state-space-duality form, width 64, state 32, 0.16 M parameters, dropout 0.2, weight decay 0.1, time-flip and noise augmentation; AdamW 10⁻³ |

**Pretraining.** The Transformer is pretrained by masking 40% of patches and reconstructing them (mean squared error). This uses 15,456 views without labels: the 11,053 Kepler training signals and 4,403 open TESS TOIs. No validation or test star is used.

**Transfer to TESS.** Sequence models start from their Kepler weights and are fine-tuned on TESS training stars; the tree model is fitted on TESS from scratch.

**Mamba-2 implementation.** Our plain-PyTorch implementation uses the matrix (state-space duality) form; it matches the sequential recurrence to 2×10⁻¹⁵. With 0.16 M weights it is 60 times smaller than the CNN (9.9 M) and about a third of the Transformer (0.55 M). A phase-folded curve has no preferred direction, so each block scans forwards and backwards.

## Combined Score and the 95% Check

Isotonic regression on validation stars maps each scorer to a probability for display. Fusion is a logistic regression whose inputs are the log-odds of GB, Mamba-2 and the Transformer, again fitted on validation stars; its coefficients are 0.54, 0.35 and 0.14 on Kepler, and 0.99, 0.01 and 0.17 on TESS. With so few TESS labels, the fused TESS score is in effect the tree model.

The reject option needs its own data. Validation stars are divided by star into a fitting part, used for a separate fusion model, and a calibration part of 1,157 Kepler and 129 TESS signals. Class-conditional (Mondrian) split conformal prediction at α = 0.05 derives one threshold per label from these calibration scores, and a label enters a new signal's set when its nonconformity lies under that label's threshold. A set containing only the planet label yields **keep**; one containing only the non-planet label yields **drop**. A set holding both labels, or none, means abstention and a human look. Under exchangeability with the calibration data, the true label is in the set for at least 95% of planets and, separately, of non-planets; this is a per-class guarantee, not a statement about the purity of keep calls. The released tool also defers whenever the conformal call contradicts the fused score (keep below 0.5, or drop at 0.5 and above).

## Verdict Rules

A fused score of 0.5 or more gives the verdict **candidate**; anything lower gives **false alarm**. The verdict is overridden to **uncertain** when any of the following holds:

- the fused score falls in [0.35, 0.65]
- all three single models disagree with it
- the data contain under three transits
- an extra, distinct dip shows up at the same period
- the difference-image centroid lies on a neighbouring star
- for signals with 6 dips or fewer, fewer than 3 single dips are seen at 3 sigma and within 50% of the median depth ("dips alike")

The last rule was added after we raised the search to five signals per star, which produced long-period signals built from one or two odd events. Its thresholds were fixed before testing.

Two further outputs are display only. A batman transit fit [23] gives the period, size ratio and shape. A dip-timing check fits each dip with a trapezoid and uses the timing errors of Carter et al. [24]; it flags timing variations when at least 4 dips are timed, the robust scatter is at least 3 times the errors, and the excess is at least 5 sigma.

## Mathematical Formulation

None of the building blocks is new; the equations fix how the released code chains them.

**Signal model.** Write the photometry as $N$ samples $f_i$ taken at times $t_i$. It is treated as a slowly varying trend times a periodic rectangular dip, with additive noise:

EQ|jmodel|f_i = s(t_i)\left[1 - \delta\, b(t_i)\right] + n_i

EQ|jbox|b(t) = \mathbf{1}\left\{|\phi(t)|\,P < D/2\right\}

Here $\delta$ is the fractional depth, $P$ the period, $t_0$ the mid-time of a dip, $D$ the duration, and $\phi(t) = \left((t - t_0)/P + 1/2 \bmod 1\right) - 1/2$ the orbital phase in $[-1/2, 1/2)$. The noise $n_i$ includes white noise, correlated instrument noise and other stellar signals.

**Detrending.** The trend is estimated by a time-windowed biweight location (window 1 d), a robust low-pass filter; dips much shorter than the window pass into the residual $g_i = f_i/\hat{s}(t_i)$, which the search uses.

**Box search.** Given trial values $(P, t_0, D)$, split the residuals into the set $I$ of $N_I$ in-transit samples and the set $O$ of $N_O$ out-of-transit samples. The least-squares box depth and its significance are

EQ|jbls|\hat{\delta} = \bar{g}_O - \bar{g}_I,\qquad \mathrm{SNR}(P, t_0, D) = \frac{\hat{\delta}}{\sigma\sqrt{1/N_I + 1/N_O}}

where $\sigma = 1.4826\,\mathrm{MAD}(g)$ estimates the noise robustly. For white Gaussian noise, {{jbls}} is the normalised output of a matched filter whose template is the box $b$; BLS evaluates it on a grid of periods from 0.6 d to a third of the data span, phases and durations, and keeps the maximum. A detection needs $\max \mathrm{SNR} \ge 7.1$. The found signal is masked and the search repeated, up to five times.

**Folded views.** Each signal is folded at its period into a global view (2,001 bins over the orbit) and a local view (201 bins over $|\phi P| \le 4D$), each shifted and scaled so that its median is 0 and its deepest bin is $-1$.

**Vetting statistics.** A depth $\delta_A$ is measured from in-dip points $A$ against a reference band lying 1.5–3 durations either side of mid-transit, with error $\sigma_A$ from their robust scatter. The depth signal-to-noise ratio is $\delta/\sigma$ over all dips. The odd/even test compares odd and even orbits, the secondary test looks for a dip at phase 1/2, and the shape ratio compares the whole dip with its middle half (the core):

EQ|jstats|z_{\mathrm{oe}} = \frac{|\delta_{\mathrm{odd}} - \delta_{\mathrm{even}}|}{\sqrt{\sigma_{\mathrm{odd}}^2 + \sigma_{\mathrm{even}}^2}}

EQ|jstats2|z_{\mathrm{sec}} = \frac{\delta_{\mathrm{sec}}}{\sigma_{\mathrm{sec}}},\qquad r_{\mathrm{shape}} = \frac{\delta_{\mathrm{full}}}{\delta_{\mathrm{core}}}

An eclipsing binary at twice the found period gives a large $z_{\mathrm{oe}}$, one with a visible secondary eclipse a large $z_{\mathrm{sec}}$, and a V-shaped grazing eclipse a small $r_{\mathrm{shape}}$; a flat-bottomed planet transit gives $r_{\mathrm{shape}}$ near 1.

**Gradient boosting** adds up to 500 regression trees, each fitted to the gradient of the log-loss ($\eta = 0.05$, early stopping), on the statistics and context numbers.

**Patch tokens.** The global view, padded to 2,016 bins, is cut into 63 patches $\mathbf{x}_k \in \mathbb{R}^{32}$, and the local view, padded to 208 bins, into 26 patches $\mathbf{x}_k \in \mathbb{R}^{8}$. Each patch becomes a token

EQ|jtok|\mathbf{e}_k = \mathbf{W}_{v}\,\mathbf{x}_k + \mathbf{c}_{v} + \mathbf{p}_k

with a weight matrix $\mathbf{W}_v$ and embedding $\mathbf{c}_v$ for each view $v$ and a learned position embedding $\mathbf{p}_k$. The Transformer and Mamba-2 read the same 89 tokens.

**Transformer.** Four pre-norm layers of multi-head self-attention (4 heads of 32) with a class token; it is first pretrained to rebuild 40% of masked patches.

**Mamba-2.** Instead of attention, Mamba-2 [12] uses a state-space recurrence whose parameters depend on the input. Inside each block the tokens pass a linear layer, a short causal convolution and a SiLU, giving for each step $t$ and head an input $\mathbf{x}_t \in \mathbb{R}^{32}$, input-dependent vectors $\mathbf{B}_t, \mathbf{C}_t \in \mathbb{R}^{32}$ and a step size $\Delta_t$. The state $\mathbf{h}_t \in \mathbb{R}^{32 \times 32}$ is updated as

EQ|jssm|\mathbf{h}_t = e^{\Delta_t a}\,\mathbf{h}_{t-1} + \Delta_t\,\mathbf{B}_t\mathbf{x}_t^{\top},\qquad \mathbf{y}_t = \mathbf{h}_t^{\top}\mathbf{C}_t + D\,\mathbf{x}_t

Here the step $\Delta_t = \mathrm{softplus}(\cdot)$ is positive and the per-head coefficient $a = -e^{a_{\log}}$ is negative, so each token controls how quickly the state forgets. This is a linear time-varying filter whose pole $e^{\Delta_t a}$ lies inside the unit circle, so it is always stable. The matrix (state-space duality) form is used for computation, with forward and backward scans in every block. A linear read-out of the averaged token after the fourth block gives the logit.

**Calibration and fusion.** Displayed scores pass through an isotonic map fitted on validation stars, but fusion acts on uncalibrated log-odds:

EQ|jcomb|p = \sigma\left(\beta_0 + \sum_{m=1}^{3}\beta_m\,\ln\frac{s_m}{1 - s_m}\right)

where each $s_m$ is first clipped to $[10^{-4}, 1 - 10^{-4}]$ and $m$ indexes the three scorers. The weights are fitted on validation stars by L2-regularised maximum likelihood; their values are given in Section III-F.

**The 95% check.** An identically shaped fusion model, fitted on the fitting part of the validation stars, outputs $\tilde{p}$. Nonconformity is measured as $r(x, 1) = 1 - \tilde{p}(x)$ against the planet label and $r(x, 0) = \tilde{p}(x)$ against the non-planet label. With $n_c$ calibration examples of class $c$, the threshold is the order statistic

EQ|jq|\hat{q}_c = r_{(k_c)}^{(c)},\qquad k_c = \left\lceil (n_c + 1)(1 - \alpha) \right\rceil

the $k_c$-th smallest nonconformity among the calibration signals of class $c$. The prediction set and its class-conditional guarantee are

EQ|jset|\Gamma(x) = \left\{c \in \{0, 1\} : r(x, c) \le \hat{q}_c\right\}

EQ|jguar|\Pr\left(Y \in \Gamma(X) \mid Y = c\right) \ge 1 - \alpha,\qquad c \in \{0, 1\}

for any new signal exchangeable with the calibration signals of its class, whatever the models are. This is the guarantee of class-conditional (Mondrian) split conformal prediction [13]. In terms of the score, planet is in the set if $\tilde{p} \ge 1 - \hat{q}_1$ and false alarm if $\tilde{p} \le \hat{q}_0$. At $\alpha = 0.05$ the fitted cut-offs are $\hat{q}_1 = 0.711$ and $\hat{q}_0 = 0.245$ on Kepler, so a signal is kept if $\tilde{p} \ge 0.289$, dropped if $\tilde{p} \le 0.245$, and sent to a person in between. On TESS they are $\hat{q}_1 = 0.789$ and $\hat{q}_0 = 0.912$, so a signal is kept only if $\tilde{p} > 0.912$ and dropped only if $\tilde{p} < 0.211$. The wide TESS band follows from the small calibration set and the overlap of the classes, and explains why about a third of TESS signals go to a person (Section V-E).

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

## Counterfactual Twin Pairs Against Host-star Shortcuts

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

- **Split by star.** All signals from one star go to the same part. Signals on the same star share noise, systematics and often the same astrophysics (for example, both eclipses of a binary). Splitting by signal would let a model recognise the star instead of judging the dip.
- **Validation only.** Every choice uses validation stars only: hyperparameters, checkpoints, calibrators, combiner weights, conformal cut-offs and verdict thresholds. The test stars were evaluated a single time, after all choices were frozen.
- **Seeds.** Neural models were trained with 5 seeds (3 for ablations and label-fraction runs). We report the mean ± standard deviation of single models and the score of the 5-model average.
- **Metrics.** The main metric is PR-AUC (average precision), which unlike ROC-AUC stays sensitive under class imbalance (candidates are 22% of Kepler test signals); we also report counts at the tool's 0.5 rule, calibration error (ECE, 15 bins) and conformal coverage.
- **Uncertainty.** Uncertainty on PR-AUC and on differences comes from 2,000 bootstrap resamples of test stars, not of signals.
- **Cross-validation.** A supplementary five-fold, star-grouped cross-validation lets every labelled star serve once as test data (Section V-G); the fixed split remains the basis of the main tables.

# Results

## Reproducing AstroNet

We first re-implemented AstroNet in PyTorch. On its published signal-level split (seed 123, 1,574 test signals) a ten-member ensemble scores 0.955 accuracy and 0.989 ROC-AUC, close to the 0.960 and 0.988 originally reported; individual members give 0.951 ± 0.004 and 0.987 ± 0.001. Re-splitting the same data by star in the same 80/10/10 ratio (1,576 test signals) yields 0.951 accuracy, 0.982 ROC-AUC and 0.943 PR-AUC, compared with 0.948 PR-AUC on the signal-level split. Since the test sets are not identical this is not a paired test, but the drop has the sign that leakage through shared stars would produce.

## Kepler

TABLE|Held-out Kepler stars (2,373 signals; star split 70/15/15). Single-model mean ± s.d. across seeds, and the five-member ensemble where available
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

A linear probe on a frozen time-series foundation model (MOMENT-1-small) scored 0.918 and brought no gain when fused. Fusing the CNN in place of Mamba-2 reaches 0.968, a difference inside the bootstrap interval, so the smaller CNN-free set is released. Thresholded at 0.5, the fused Kepler score removes 1,804 of the 1,854 non-planets and retains 482 of the 519 candidates (curves in Fig. 2).

FIG|fig_pr_curves.png|full|Precision-recall curves on held-out stars for the three released scorers and their fusion, PR-AUC in brackets; Kepler left, TESS right.

**Label efficiency.** Masked-patch pretraining helps most when labels are scarce (0.855 against 0.830 with 10% of the training stars), but the CNN stays ahead at every label budget on Kepler views (supplementary material).

## TESS and Transfer from Kepler

TABLE|PR-AUC on held-out TESS stars (1,000 signals; chance 0.542), mean ± s.d. across five seeds
| Model | Kepler-trained, unchanged | Fine-tuned on TESS | TESS only |
|---|---|---|---|
| GB, light-curve statistics | 0.800 ± 0.005 | | 0.876 ± 0.006 |
| AstroNet CNN | 0.835 ± 0.005 | 0.858 ± 0.006 | 0.822 ± 0.009 |
| Transformer, pretrained | 0.819 ± 0.003 | 0.842 ± 0.002 | 0.795 ± 0.013 |
| Mamba-2 | 0.840 | 0.852 | 0.808 |

With just 1,243 TESS training examples, every sequence model does better when it starts from Kepler weights than when trained from scratch. Models used unchanged from Kepler are poorly calibrated on TESS: ECE is 0.146 for the CNN and 0.182 for the Transformer. Isotonic calibration on TESS validation stars brings this to 0.058 and 0.060 (supplementary material). In-mission Kepler calibration is already good (ECE 0.018 and 0.022).

The tool's TESS models are the fine-tuned networks (5-model averages: Mamba-2 0.861, Transformer 0.844) and GB with context inputs. Light-curve statistics plus star context carry most of the TESS performance. Adding only the planet radius and the contamination ratio takes the tree model from 0.883 to 0.940. The light-position check helps less on TESS (to 0.890 on its own), because TESS pixels are 21 arcsec wide. The combined score reaches 0.946 without Gaia.

## Gaia Context and Difference Images on TESS

The 13 Gaia numbers raise the TESS test PR-AUC of GB from 0.940 to 0.947 and of the combined score from 0.946 to 0.950; the combined gain (+0.004, interval −0.008 to +0.016) is likely but not proven. The effect is clearer at the 0.5 rule and in the coverage check:

- Non-planets removed: 363 → 382 of 458; planets retained: 492 → 493 of 542.
- Signals sent to a person at the 95% level fall from 508 to 318 of 1,000.

Dropping one Gaia number at a time on validation stars shows the radial-velocity error matters most (0.014 PR-AUC), followed by the neighbour-depth test and parallax signal-to-noise (0.005 each). About half the stars (fainter than G ≈ 13) lack a radial-velocity error, which gradient boosting handles natively.

The difference-image check could be measured for about 70% of TESS test signals. With a threshold chosen on validation stars (offset above 5 sigma and more than 10 arcsec), it flags 19 of 542 test planets (3.5%) and 113 of 458 false signals (24.7%). Used as a score input in an earlier model version it did not change PR-AUC, so we use it as a verdict rule: a flagged candidate becomes uncertain. For the released models, the rule demotes 19 of the 76 non-planets that the fused score had promoted, while 16 of 493 genuine candidates are also demoted to uncertain.

## The 95% Check

TABLE|Reject option from class-conditional split conformal prediction (α = 0.05), held-out stars. Planet cov. and false cov. are the shares of planets with "planet" and of false signals with "false alarm" in their conformal set. The keep, drop and person counts are the tool's calls, which also send score/check disagreements to a person
| Mission (test signals) | Planet cov. | False cov. | Keep | Drop | Needs a person | Planets dropped |
|---|---|---|---|---|---|---|
| Kepler (2,373) | 95.8% | 95.3% | 532 | 1,786 | 55 | 19 |
| TESS (1,000) | 98.0% | 96.3% | 387 | 295 | 318 | 11 |

Both classes reach the 95% target on Kepler and on TESS. On Kepler almost every signal gets a firm call: 90.6% of keep calls are planet candidates and 98.9% of drop calls are false. TESS abstains on roughly one signal in three: its classes overlap more, and the thresholds rest on just 129 calibration signals (revisited in Sections V-H and V-K). The tool says when it cannot separate a signal rather than giving a confident score it cannot back up.

## Comparison with ExoMiner++

ExoMiner++ publishes out-of-fold scores for TESS SPOC 2-minute signals from sectors 1–67. We matched our TESS test signals by TIC number and period (within 1%). 542 of the 1,000 matched: 347 planets and 195 false signals. The rest were not detected by the SPOC 2-minute pipeline in those sectors. Over this common subset the PR-AUC is 0.968 for our system and 0.973 for ExoMiner++. The difference is −0.005, with a bootstrap interval over stars of −0.019 to +0.010. The average of the two scores reaches 0.982. This average was examined on the test set, so we treat it as a finding to confirm, not a tuned result.

The comparison is not like for like. ExoMiner++ uses SPOC data-validation products, including difference images, and its own training set. TransitVet starts from light-curve files and catalogues, and also scores dips found by its own search and Kepler stars. We did not establish whether the ExoMiner++ cross-validation folds keep all signals of a star together; if they do not, its out-of-fold scores could be slightly optimistic.

## Star-grouped Five-fold Cross-validation

In each of five star-grouped folds, all scorers, the fusion model and the reject option were refitted from that fold's own training and validation stars, so every labelled star is tested once. Pooled over all labelled signals (bootstrap over stars, 2,000 draws), the combined PR-AUC is 0.966 (0.960–0.971) on Kepler (15,737 signals, 9,865 stars; per fold 0.966 ± 0.004) and 0.957 (0.949–0.964) on TESS (2,502 signals, 2,357 stars; 0.957 ± 0.004). At α = 0.05 the check covers 95.0 and 94.5% of Kepler planets and false signals, and 96.0 and 95.2% on TESS. So the headline numbers do not depend on one partition.

## A Star-aware 95% Check

The check of Section V-E holds on average over stars, not for each kind of star. Three temperature groups were pre-registered from the TIC (below 5,500 K, 5,500–6,500 K, and 6,500 K or hotter), and the thresholds of Eq. {{jq}} were recomputed within each group (Mondrian conformal prediction; [13]). Pooled thresholds retained just 88.6% of hot-star planets in the TESS test set (5 of 44 lost). Grouped thresholds lifted every group to 94% or more, yet with only two hot-star planets for calibration on either mission no hot-star signal could ever be excluded, so all of them were deferred (TESS deferrals 611 against 318). On a separate injection run, 48 recovered planets on 18 TESS stars, pooled thresholds discarded 13 (12 around hosts of non-planet TOIs) and grouped thresholds 8, none of them on hot stars. Fixing hot stars honestly needs more calibration data, which Section V-K provides by cross-fitting.

## Our Detector Against BLS

Table VI and Fig. 3 compare the whitened matched filter with BLS on 19 TESS test stars (20 inverted light curves, 84 injected planets).

TABLE|Our whitened matched filter (MES) against BLS on TESS test stars. "FA at 7.1": share of inverted light curves (no real dip) whose top peak passes the usual 7.1 cut. "Cut": threshold giving a 10% false-alarm rate on the inverted curves. "Found": injected planets recovered at that cut; "Only": found by this detector and not the other
| Detector | FA at 7.1 | Cut | Found | Only |
|---|---|---|---|---|
| BLS (SNR) | 80% | 13.7 | 31 of 84 | 2 |
| Matched filter (MES) | 40% | 9.1 | 31 of 84 | 2 |

At the usual cut of 7.1, the BLS SNR passed on 80% of the inverted curves, where no real dip exists, and MES on 40%: whitening brings the statistic much closer to a calibrated one. At the same false-alarm rate both found 31 of 84 planets (difference interval −4 to +5), and the CFAR statistic did worse (23). What whitening buys is a threshold with a stable meaning, not extra sensitivity; the released search therefore remains BLS.

FIG|fig_wmf.png|col|Left: share of injected planets recovered against expected signal-to-noise ratio, for BLS and the whitened matched filter at the same 10% false-alarm rate. Right: share of inverted light curves (no real dip) whose top peak passes the usual 7.1 cut.

## Star-blind Training

Table VII compares the released model set, the control and the star-blind set on TESS test stars. The test twins were built in the same way on 120 test stars (60 planet hosts, 60 false-alarm hosts; 720 pairs), and the full-tool test injected 146 planets into 74 test stars and ran the whole pipeline, search included (67 recovered).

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


On test twins the released models keep 84.7% of injected planets on planet hosts but 54.7% on false-alarm hosts, and reject only half of the binary twins, although these share every star input; the control behaves the same. The star-blind set keeps 90.0 and 92.2% and rejects 92.5% of binary twins. In the full tool, the gap between host types falls from 25.5 to 3.2 points (planets kept on false-alarm hosts rise from 37.8 to 56.8%), and H falls from 0.724 to 0.596. Over all 67 recovered planets, the star-blind score keeps 58.2% against 49.3%; 10 planets are kept only by it and 4 only by the released score, and the 95% interval of the difference (−1.5 to +20 points) just includes zero. The cost is a lower PR-AUC on real test signals (0.938 against 0.950), with overlapping intervals.

The twin test is easier, since its binary shapes come from the training generator; in the full tool the gain is smaller and H stays above 0.5, so the tool keeps the released score for its verdict and shows the star-blind score beside it. Training with injected planets and false positives is not new [17] [18]; what we add is pairing them on the same star with the same period, epoch and depth, a pairwise loss on the pair, and the index H that measures the host effect directly.

## Model Set v5: Gaia DR3, Steadier and Star-aware Checks, and TLS

The main tables use the Gaia DR2 model set so that every comparison stays like for like; the released tool uses model set v5, tested in the same way.

**Gaia DR3.** DR3 [25] adds RUWE, two image-shape scores, the non-single-star flag, a radial-velocity scatter test and variability flags. Chosen by five-fold cross-validation on non-test stars (0.950 against 0.945), it raises the test PR-AUC of gradient boosting from 0.948 to 0.957 (paired difference +0.009, interval 0.002 to 0.016) and of the combined score to 0.961. It also raises the host-bias index of gradient boosting from 0.742 to 0.796.

**A steadier check.** Over 20 random half splits of the validation stars, the split check sent 67 to 542 test signals to a person, so we use class-conditional cross-conformal prediction [16]: the validation stars are cut into $K = 5$ folds, fold $k$ is scored by a combiner fitted on the others, and a new signal with fold scores $p_k(x)$ gets for each class $c$ the p-value

EQ|jcross|\pi_c(x) = \frac{1 + \sum_{k=1}^{K} \left|\{ i \in F_k : y_i = c,\ s_i \ge s_{c,k}(x) \}\right|}{1 + n_c}

with $s = 1 - p$ for planets and $s = p$ for false signals; class $c$ stays in the set if $\pi_c(x) > \alpha$. Over 20 fold draws, 216 to 245 go to a person.

**Enough hot stars through cross-fitting.** Only five validation planets orbit hot stars, and a quantile-regression threshold on temperature did not help (82–84% kept). We therefore cross-fitted the whole TESS stack over five star folds of the training and validation stars, giving all 1,502 signals a score from models that never saw their star (out-of-fold PR-AUC 0.950), 47 of them hot-star planets. The planet side of the check now uses these scores within each star group; the false-signal side keeps Eq. {{jcross}}. On test stars this keeps 98.3% of planets (hot stars 93.2%, 41 of 44, against 84.1) and 95.9% of false signals, wrongly drops 9 planets instead of 17, and sends 262 signals to a person instead of 225. Because the released models saw more stars than each fold's models, and cross-conformal guarantees are weaker in theory, we report measured coverage only.

**Accuracy against star-blindness.** More twin weight lowers H but costs accuracy: from $\lambda = 0$ to 8, H falls from 0.796 to 0.597 and test PR-AUC from 0.957 to 0.900. This is why the tool shows both scores.

**Search.** Transit Least Squares (TLS) [26] gave no clear gain over BLS on 160 planets injected into 34 test stars: at an equal 10% false-alarm rate BLS found 41 and TLS 37 (interval −12 to +4). Few-dip signals whose single dips differ no longer use up a search slot, which lets the 2.36 d planet Kepler-910 b be found (BLS SNR 22.9).

# Injection-recovery Test

Limb-darkened model transits (batman; circular orbits; periods from 0.7 d to one third of the baseline) were multiplied into the unprocessed photometry of held-out stars, and the full system was run without modification. Excluding injections with under three transits and those on a single giant host left 90 planets around 18 stars.

A logistic fit in log signal-to-noise gives 50% recovery at an expected ratio of about 10 and 90% at about 16 (Fig. 4). Above 15, 36 of 37 planets were recovered. The search's own cut-off is 7.1.

FIG|fig_sensitivity.png|full|Left: share of injected planets recovered by the search (blue, with logistic fit) and recovered and called candidate (green, binned) against expected signal-to-noise ratio. Right: each injected planet by period and size.

The verdict on a recovered injection depended heavily on which star carried it:

- Around 7 hosts of confirmed or known planets, 13 of 20 recovered injections became candidates. Three more were uncertain, 4 were called false alarms, and the coverage check said keep for 14.
- Around 10 hosts whose TOI was a false positive, just 3 of 27 did. Six were uncertain, 18 were called false alarms, and the coverage check said keep for 1.

All three models scored these planets low, and removing the Gaia inputs made the score lower, not higher; the cause is not established. A planet around such a star may be missed by the score even when the search finds it, which motivates Sections III-J and V-I. The dashboard turns the recovery curve into each star's chance of catching planets of 1, 2 and 4 Earth radii, with this caveat.

# Open TESS Signals, a Forward Test and a Blind Search

Every TOI still unresolved on 1 November 2026 (4,408 in total) was scored; 1,304 meet all three conditions of a strong candidate (fused score ≥ 0.5, three or more transits, conformal keep). We froze these calls on 17 November 2026, and a weekly script compares them with NASA's latest TOI table. So far 10 have been resolved: of the 6 we scored at 0.5 or above, 5 became planets; all 4 scored below 0.5 became false positives.

We also ran the unchanged pipeline on bright TESS stars (T < 11.5) that already host a planet. On 760 of 761 such stars (one could not be downloaded) it found 2,939 signals; 1,722 matched no TOI or archived planet on the star by period or transit time, and 87 passed the tool's own rules or a looser eye-check list. Each was then measured again in three separately processed light-curve products, SPOC two-minute data, QLP [27] and TESS-SPOC [28], with catalogued planets masked, and had to reach 7σ in SPOC and 5σ at a similar depth in QLP, the product made by a separate pipeline. Seventy-three failed, mostly dips seen in one product only, known planets at a wrong period, or stellar rotation.

TABLE|New signals passing every check (760 stars searched). Period P, mid-transit time T0 (BJD_TDB − 2457000), depth and duration T14 from a transit-model fit to SPOC two-minute data with known planets masked; brackets give the 1σ error in the last digits. SNR is measured separately in SPOC/QLP/TESS-SPOC. *Period uncertain (see text)
| Star | TIC | P (d) | T0 | Depth (ppm) | T14 (h) | SNR | Grade |
|---|---|---|---|---|---|---|---|
| TOI-4342 | 354944123 | 18.908231(53) | 3131.4643(24) | 1045±207 | 2.44±0.18 | 14/9/7 | strong |
| TOI-669 | 124573851 | 9.529260(53) | 2275.2099(37) | 498±115 | 2.85±0.29 | 10/11/9 | strong |
| TOI-257 | 200723869 | 6.582683(24) | 2123.9002(40) | 109±22 | 4.18±0.19 | 14/10/9 | strong |
| WASP-166 | 408310006 | 40.52553(11)* | 2998.9283(24) | 510±62 | 5.74±0.14 | 16/15/11 | strong |
| HIP 8152 | 164767175 | 5.839281(24) | 3956.5396(45) | 191±43 | 3.24±0.27 | 10/7/4 | moderate |
| HIP 8152 | 164767175 | 40.75354(25) | 4275.9164(69) | 613±105 | 6.25±0.53 | 14/8/3 | moderate |
| TOI-5997 | 39516274 | 14.216047(46) | 2744.0662(24) | 328±49 | 3.07±0.13 | 13/10/10 | moderate |
| TOI-1467 | 240968774 | 3.1541305(64) | 2887.1635(16) | 587±140 | 1.17±0.09 | 9/6/7 | moderate |
| TOI-5493 | 468979441 | 1.952597(18) | 2557.5802(42) | 179±40 | 2.28±0.20 | 7/6/8 | weak |
| KELT-11 | 55092869 | 51.05043(41)* | 3728.4603(37) | 187±29 | 4.45±0.21 | 12/6/5 | weak |
| TOI-5807 | 188646744 | 18.29147(26) | 3364.7732(51) | 145±34 | 7.79±0.33 | 10/5/4 | weak |
| TOI-1824 | 142387023 | 32.23764(37) | 2612.5876(63) | 246±61 | 4.43±0.44 | 8/8/6 | weak |
| Gliese 12 | 52005579 | 9.647842(41) | 2853.5724(26) | 570±131 | 1.18±0.15 | 8/6/8 | weak |

FIG|fig_newcands_2x2.png|col|Four of the new signals in Table VIII folded at their periods, from SPOC (filled) and QLP (open) data separately, with catalogued planets masked.

The clearest new signal is on TOI-4342, an M dwarf with sub-Neptunes at 5.54 and 10.69 d [29]: all nine transits dip, with no dip at half or one third of the period and no secondary eclipse (Table VIII, Fig. 5); a radial-velocity study of that star reports only a probably non-transiting candidate at 47.5 d [30]. TOI-669, with a sub-Neptune at 3.95 d [31], shows 9.529 d dips in all ten transits, 11σ in QLP alone. TOI-257, an evolved F star with a warm sub-Saturn at 18.39 d [32], shows a shallow 6.583 d dip in 15 of 17 transits. TOI-5997 adds 14.216 d beside a validated 5.66 d planet; its data halves differ at 2.6σ. TOI-1467 adds a 1.3 Earth-radius signal at 3.154 d in 24 transits. On Gliese 12, host of a temperate Earth-sized planet at 12.76 d [33], a 9.648 d, 0.7 Earth-radius signal appears in all three products, though its data halves differ at 3σ. KELT-11, an evolved noisy star, shows three dips, so 357.4 d is also possible. On WASP-166, two single dips were noted by Kostov et al. [34]; we find four, which fix the period at 40.53 or 81.05 d. None of the 13 is in the TOI table, the ExoFOP community list or the NASA Exoplanet Archive (9 December 2026), and apart from the two WASP-166 dips, to the best of our knowledge none is published. They remain candidates: difference images cannot exclude a nearby eclipsing binary.

# Discussion and Limits

- **The tool.** The MIT-licensed dashboard turns a KIC or TIC number or a light curve into a plain report card; on 48 unseen test stars it made 35 firm calls, 32 right; a TESS star takes about 2 minutes on one core.
- **Labels share our checks.** Official dispositions used some of our context evidence, so part of the gain is agreement with vetters.
- **TESS is small.** With 2,502 labelled signals, TESS intervals are wide.
- **Host-star effect.** H stays near 0.6; lowering it further costs accuracy (Section V-K). Kepler has too few hot-star calibration planets for a star-aware check.
- **Search limits.** Periods under 0.6 d and signals with fewer than three transits are out of reach, and below an expected signal-to-noise ratio near 10 BLS, TLS and the matched filter all lose most planets.

# Conclusions

With stars kept apart across training, tuning and testing, our fused scorer reaches PR-AUC 0.963 on Kepler and 0.961 on TESS, statistically level with ExoMiner++ where the two overlap. A cross-fitted, temperature-grouped conformal layer keeps 98.3% of TESS test planets, 93.2% around hot stars, and abstains openly on the rest. End-to-end injections reveal that verdicts lean on the host star; counterfactual twin training reduces that lean at a measured cost. Whitened matched filtering gives a threshold that means the same on every star, but no sensitivity gain over BLS. Run blind on bright planet hosts, the same tool, with one extra cross-product test, yields 13 new candidates, the clearest at 18.9 d around TOI-4342 and 9.5 d around TOI-669.


# Software and Data Availability

NumPy, SciPy, pandas, scikit-learn, PyTorch, Astropy, astroquery, lightkurve, wōtan [20], batman [23], Matplotlib and Streamlit; versions are listed in the repository.

The code, trained models, validation scripts, the open-signal scores and the forward-test tally are available at https://github.com/Girinath11/transitvet. The web dashboard is at https://transitvet.streamlit.app. All input data are public at MAST and the NASA Exoplanet Archive.



ACK|The ExoMiner++ authors are thanked for making their scores public. This paper uses Kepler and TESS data from MAST at STScI (funded by the NASA Science Mission Directorate; STScI is operated by AURA under NASA contract NAS 5-26555), the NASA Exoplanet Archive and ExoFOP (operated by Caltech under contract with NASA), and data from the ESA mission Gaia, processed by the Gaia DPAC. An AI assistant (Claude, Anthropic) helped with coding and language editing; every result, number and sentence was verified by the authors, who remain fully responsible for the work.

REF|W. J. Borucki et al., "Kepler planet-detection mission: introduction and first results," *Science*, vol. 327, no. 5968, pp. 977–980, 2010.
REF|G. R. Ricker et al., "Transiting Exoplanet Survey Satellite," *J. Astron. Telesc. Instrum. Syst.*, vol. 1, no. 1, p. 014003, 2015.
REF|J. L. Coughlin et al., "Planetary candidates observed by Kepler. VII. The first fully uniform catalog based on the entire 48-month data set (Q1–Q17 DR24)," *Astrophys. J. Suppl. Ser.*, vol. 224, no. 1, p. 12, 2016.
REF|N. M. Guerrero et al., "The TESS objects of interest catalog from the TESS prime mission," *Astrophys. J. Suppl. Ser.*, vol. 254, no. 2, p. 39, 2021.
REF|C. J. Shallue and A. Vanderburg, "Identifying exoplanets with deep learning: A five-planet resonant chain around Kepler-80 and an eighth planet around Kepler-90," *Astron. J.*, vol. 155, no. 2, p. 94, 2018.
REF|A. Dattilo et al., "Identifying exoplanets with deep learning. II. Two new super-Earths uncovered by a neural network in K2 data," *Astron. J.*, vol. 157, no. 5, p. 169, 2019.
REF|L. Yu et al., "Identifying exoplanets with deep learning. III. Automated triage and vetting of TESS candidates," *Astron. J.*, vol. 158, no. 1, p. 25, 2019.
REF|E. Tey et al., "Identifying exoplanets with deep learning. V. Improved light-curve classification for TESS full-frame image observations," *Astron. J.*, vol. 165, no. 3, p. 95, 2023.
REF|H. Valizadegan et al., "ExoMiner: A highly accurate and explainable deep learning classifier that validates 301 new exoplanets," *Astrophys. J.*, vol. 926, no. 2, p. 120, 2022.
REF|H. Valizadegan et al., "ExoMiner++: Enhanced transit classification and a new vetting catalog for 2-minute TESS data," *Astron. J.*, vol. 170, p. 287, 2025.
REF|H. Salinas, K. Pichara, R. Brahm et al., "Distinguishing a planetary transit from false positives: a Transformer-based classification for planetary transit signals," *Mon. Not. R. Astron. Soc.*, vol. 522, no. 3, pp. 3201, 2023.
REF|T. Dao and A. Gu, "Transformers are SSMs: Generalized models and efficient algorithms through structured state space duality," in *Proc. 41st Int. Conf. Machine Learning (ICML)*, PMLR, vol. 235, 2024.
REF|V. Vovk, A. Gammerman, and G. Shafer, *Algorithmic Learning in a Random World*. New York, NY, USA: Springer, 2005.
REF|J. Lei, M. G'Sell, A. Rinaldo, R. J. Tibshirani, and L. Wasserman, "Distribution-free predictive inference for regression," *J. Amer. Statist. Assoc.*, vol. 113, no. 523, pp. 1094–1111, 2018.
REF|P. Priyanshu, "One transit is all you need: Detecting exoplanets through learned stellar behaviour with ExoVeil," arXiv:2606.02778, 2026.
REF|V. Vovk, "Cross-conformal predictors," *Ann. Math. Artif. Intell.*, vol. 74, no. 1–2, pp. 9–28, 2015.
REF|A. Chaushev et al., "Classifying exoplanet candidates with convolutional neural networks: Application to the Next Generation Transit Survey," *Mon. Not. R. Astron. Soc.*, vol. 488, no. 4, pp. 5232–5250, 2019.
REF|G. Olmschenk et al., "Identifying planetary transit candidates in TESS full-frame image light curves via convolutional neural networks," *Astron. J.*, vol. 161, no. 6, p. 273, 2021.
REF|G. Kovács, S. Zucker, and T. Mazeh, "A box-fitting algorithm in the search for periodic transits," *Astron. Astrophys.*, vol. 391, pp. 369–377, 2002.
REF|M. Hippke, T. J. David, G. D. Mulders, and R. Heller, "Wōtan: Comprehensive time-series detrending in Python," *Astron. J.*, vol. 158, no. 4, p. 143, 2019.
REF|J. M. Jenkins, "The impact of solar-like variability on the detectability of transiting terrestrial planets," *Astrophys. J.*, vol. 575, no. 1, pp. 493–505, 2002.
REF|Gaia Collaboration, A. G. A. Brown et al., "Gaia Data Release 2: Summary of the contents and survey properties," *Astron. Astrophys.*, vol. 616, p. A1, 2018.
REF|L. Kreidberg, "batman: BAsic Transit Model cAlculatioN in Python," *Publ. Astron. Soc. Pac.*, vol. 127, no. 957, pp. 1161–1165, 2015.
REF|J. A. Carter, J. C. Yee, J. Eastman, B. S. Gaudi, and J. N. Winn, "Analytic approximations for transit light-curve observables, uncertainties, and covariances," *Astrophys. J.*, vol. 689, no. 1, pp. 499–512, 2008.
REF|Gaia Collaboration, A. Vallenari et al., "Gaia Data Release 3: Summary of the content and survey properties," *Astron. Astrophys.*, vol. 674, p. A1, 2023.
REF|M. Hippke and R. Heller, "Optimized transit detection algorithm to search for periodic transits of small planets," *Astron. Astrophys.*, vol. 623, p. A39, 2019.
REF|C. X. Huang et al., "Photometry of 10 million stars from the first two years of TESS full frame images: Part I," *Res. Notes AAS*, vol. 4, no. 11, p. 204, 2020.
REF|D. A. Caldwell et al., "TESS Science Processing Operations Center FFI target list products," *Res. Notes AAS*, vol. 4, no. 11, p. 201, 2020.
REF|E. Tey et al., "TESS discovery of twin planets near 2:1 resonance around early M dwarf TOI 4342," *Astron. J.*, vol. 165, no. 3, p. 93, 2023.
REF|L. Parc et al., "Densities of small planets around the M dwarfs TOI-4336 A and TOI-4342 with ESPRESSO," *Astron. Astrophys.*, accepted, arXiv:2601.22115, 2026.
REF|J. M. Akana Murphy et al., "The TESS-Keck Survey. XVI. Mass measurements for 12 planets in eight systems," *Astron. J.*, vol. 166, p. 153, 2023.
REF|B. C. Addison et al., "TOI-257b (HD 19916b): A warm sub-Saturn orbiting an evolved F-type star," *Mon. Not. R. Astron. Soc.*, vol. 502, no. 3, p. 3704, 2021.
REF|M. Kuzuhara et al., "Gliese 12 b: A temperate Earth-sized planet at 12 pc ideal for atmospheric transmission spectroscopy," *Astrophys. J. Lett.*, vol. 967, p. L21, 2024.
REF|V. B. Kostov et al., "The TESS Ten Thousand Catalog: 10,001 uniformly-vetted and -validated eclipsing binary stars detected in full-frame image data by machine learning and analyzed by citizen scientists," arXiv:2506.05631, 2025.
