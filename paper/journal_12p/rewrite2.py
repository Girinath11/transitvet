# Rewrite pass 2: reword Sections 3.8, 3.10, 4, 5, 6, 7, 9, 10 and acknowledgements.
import os
HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, 'manuscript_journal.md')
s = open(P, encoding='utf-8').read()
def rep(old, new):
    global s
    assert s.count(old) == 1, ('not unique/missing', s.count(old), old[:90])
    s = s.replace(old, new)

# 3.8
rep('The models we use are known ones. What this section fixes is how they are joined into one detector and classifier, written as equations in the order in which the code runs them. The symbols match the released implementation.',
    'None of the building blocks is new; the equations below specify how they are chained, step by step as the released code executes them, using the same symbols.')
rep('**Signal model.** A light curve is a set of samples $f_i$ at times $t_i$, $i = 1, \\dots, N$. We model it as a slow stellar trend multiplied by a periodic box-shaped dip, plus noise:',
    '**Signal model.** Write the photometry as $N$ samples $f_i$ taken at times $t_i$. It is treated as a slowly varying trend times a periodic rectangular dip, with additive noise:')
rep('**Box search.** For a trial $(P, t_0, D)$, let $I$ be the $N_I$ points inside the box and $O$ the $N_O$ points outside. The least-squares depth of a box and its signal-to-noise ratio are',
    '**Box search.** Given trial values $(P, t_0, D)$, split the residuals into the set $I$ of $N_I$ in-transit samples and the set $O$ of $N_O$ out-of-transit samples. The least-squares box depth and its significance are')
rep('with the robust noise level $\\sigma = 1.4826\\,\\mathrm{MAD}(g)$.', 'where $\\sigma = 1.4826\\,\\mathrm{MAD}(g)$ estimates the noise robustly.')
rep('**Mamba-2.** Mamba-2 (Dao & Gu 2024) replaces attention by a selective state-space recurrence.',
    '**Mamba-2.** Instead of attention, Mamba-2 (Dao & Gu 2024) uses a state-space recurrence whose parameters depend on the input.')
rep('with $\\Delta_t = \\mathrm{softplus}(\\cdot) > 0$ and $a = -e^{a_{\\log}} < 0$ learned per head, so the memory decays at a rate that the input itself sets.',
    'Here the step $\\Delta_t = \\mathrm{softplus}(\\cdot)$ is positive and the per-head coefficient $a = -e^{a_{\\log}}$ is negative, so each token controls how quickly the state forgets.')
rep('After 4 blocks, the score is a linear layer on the mean token.', 'A linear read-out of the averaged token after the fourth block gives the logit.')
rep('**Calibration and combination.** Each model\'s raw score $s_m$ is calibrated for display by isotonic regression on validation stars,',
    '**Calibration and fusion.** For display, the raw output $s_m$ of scorer $m$ is mapped by an isotonic fit on validation stars,')
rep('The combined score is a logistic regression on the raw log-odds of the three models,', 'Fusion acts on uncalibrated log-odds:')
rep('with $s_m$ clipped to $[10^{-4}, 1 - 10^{-4}]$ and $m$ running over GB, Mamba-2 and the Transformer.',
    'where each $s_m$ is first clipped to $[10^{-4}, 1 - 10^{-4}]$ and $m$ indexes the three scorers.')
rep('Its nonconformity is $r(x, 1) = 1 - \\tilde{p}(x)$ for the class planet and $r(x, 0) = \\tilde{p}(x)$ for false alarm.',
    'Nonconformity is measured as $r(x, 1) = 1 - \\tilde{p}(x)$ against the planet label and $r(x, 0) = \\tilde{p}(x)$ against the non-planet label.')
rep('For class $c$ with $n_c$ calibration signals in half B, the cut-off is an order statistic,',
    'With $n_c$ calibration examples of class $c$, the threshold is the order statistic')
rep('A second combiner of the same form, fitted on half A of the validation stars, gives a score $\\tilde{p}$.',
    'An identically shaped fusion model, fitted on the fitting part of the validation stars, outputs $\\tilde{p}$.')
# 3.10 heading
rep('## 3.10 Star-blind training with counterfactual twins', '## 3.10 Counterfactual twin pairs against host-star shortcuts')
# 4
rep('A split by signal lets a model learn the star rather than the signal.', 'Splitting by signal would let a model recognise the star instead of judging the dip.')
rep('Test stars were scored once, at the end.', 'The test stars were evaluated a single time, after all choices were frozen.')
rep('It is more informative than ROC-AUC when classes are unbalanced, as on Kepler, where 22 per cent of test signals are planet candidates.',
    'Unlike ROC-AUC, it stays sensitive under class imbalance, which matters on Kepler where candidates make up only 22 per cent of the test signals.')
rep('- **Cross-validation.** As an extra check, 5-fold cross-validation by star uses every labelled star once as a test star (Section 5.8). The main tables use the fixed split.',
    '- **Cross-validation.** A supplementary five-fold, star-grouped cross-validation lets every labelled star serve once as test data (Section 5.8); the fixed split remains the basis of the main tables.')
# 5.1
rep('Under AstroNet\'s own split by signal (random seed 123; test 1,574 signals), the average of 10 models in our PyTorch reproduction reaches accuracy 0.955 and ROC-AUC 0.989. The original paper reports 0.960 and 0.988. The mean single model reaches 0.951 ± 0.004 and 0.987 ± 0.001. Under a split by star with the same proportions (80/10/10; test 1,576 signals), the 10-model average gives accuracy 0.951, ROC-AUC 0.982 and PR-AUC 0.943, against PR-AUC 0.948 under the split by signal. The two test sets differ, so the gap is not a paired comparison. It is, however, in the direction expected if a split by signal leaks information through shared stars.',
    'We first re-implemented AstroNet in PyTorch. On its published signal-level split (seed 123, 1,574 test signals) a ten-member ensemble scores 0.955 accuracy and 0.989 ROC-AUC, close to the 0.960 and 0.988 originally reported; individual members give 0.951 ± 0.004 and 0.987 ± 0.001. Re-splitting the same data by star in the same 80/10/10 ratio (1,576 test signals) yields 0.951 accuracy, 0.982 ROC-AUC and 0.943 PR-AUC, compared with 0.948 PR-AUC on the signal-level split. Since the test sets are not identical this is not a paired test, but the drop has the sign that leakage through shared stars would produce.')
# 5.2
rep('**Table 3.** Kepler test (2,373 signals, split by star 70/15/15). Mean ± s.d. over seeds; the last column is the 5-model average where one exists.',
    '**Table 3.** Held-out Kepler stars (2,373 signals; star split 70/15/15). Single-model mean ± s.d. across seeds, and the five-member ensemble where available.')
rep('A frozen time-series foundation model (MOMENT-1-small) with a logistic probe reached 0.918 and added nothing to the combined score. Replacing Mamba-2 with the AstroNet CNN in the combiner gives 0.968. The difference is within the bootstrap uncertainty, and we ship the Mamba-2 version. At the 0.5 rule, the combined score rejects 1,804 of 1,854 false signals and keeps 482 of 519 planet candidates. Figure 3 shows the precision-recall curves.',
    'A linear probe on a frozen time-series foundation model (MOMENT-1-small) scored 0.918 and brought no gain when fused. Fusing the CNN in place of Mamba-2 reaches 0.968, a difference inside the bootstrap interval, so the smaller CNN-free set is released. Thresholded at 0.5, the fused Kepler score removes 1,804 of the 1,854 non-planets and retains 482 of the 519 candidates (curves in Figure 3).')
rep('![Precision-recall curves on the test stars for the three models in the tool and their combination (PR-AUC in brackets). Left: Kepler. Right: TESS.]',
    '![Precision-recall curves on held-out stars for the three released scorers and their fusion, PR-AUC in brackets; Kepler left, TESS right.]')
rep('**Pretraining with few labels (Table 4).** Masked-patch pretraining helps the Transformer most when labels are scarce.',
    '**Label efficiency (Table 4).** The benefit of masked-patch pretraining is largest when few labels are available.')
rep('At every label fraction the CNN stays ahead of both Transformers. At this data size (about 11,000 training signals), neither attention nor a state-space model beats the convolutional baseline on Kepler views.',
    'The CNN leads both Transformer variants at all four label budgets: with roughly 11,000 training examples, neither attention nor state-space layers overtake convolution on Kepler views.')
# 5.3
rep('**Table 5.** TESS test PR-AUC (1,000 signals; random = 0.542). Mean ± s.d. over 5 seeds.',
    '**Table 5.** PR-AUC on held-out TESS stars (1,000 signals; chance 0.542), mean ± s.d. across five seeds.')
rep('For the neural models, pretraining on Kepler and fine-tuning on TESS beats training on TESS alone. This is expected with only 1,243 TESS training signals.',
    'With just 1,243 TESS training examples, every sequence model does better when it starts from Kepler weights than when trained from scratch.')
rep('Planet size and contamination alone lift GB from 0.883 to 0.940.', 'Adding only the planet radius and the contamination ratio takes the tree model from 0.883 to 0.940.')
# 5.4
rep('- False signals rejected rise from 363 to 382 of 458, while planets kept go from 492 to 493 of 542.',
    '- Non-planets removed: 363 → 382 of 458; planets retained: 492 → 493 of 542.')
rep('With the released models, this moves 19 of the 76 false signals that the combined score calls candidates, at the cost of 16 of 493 candidate planets moved to uncertain.',
    'For the released models, the rule demotes 19 of the 76 non-planets that the fused score had promoted, while 16 of 493 genuine candidates are also demoted to uncertain.')
# 5.5
rep('**Table 6.** Class-conditional split conformal prediction at α = 0.05 on test stars.',
    '**Table 6.** Reject option from class-conditional split conformal prediction (α = 0.05), held-out stars.')
rep('Coverage meets the 95 per cent target for both classes on both missions.', 'Both classes reach the 95 per cent target on Kepler and on TESS.')
rep('On TESS about a third of signals go to a person, because the classes overlap more and only 129 signals calibrate the cut-offs (Sections 5.9 and 5.12 return to this).',
    'TESS abstains on roughly one signal in three: its classes overlap more, and the thresholds rest on just 129 calibration signals (revisited in Sections 5.9 and 5.12).')
# 5.6
rep('On these 542 signals, TransitVet reaches a PR-AUC of 0.968 and ExoMiner++ 0.973.', 'Over this common subset the PR-AUC is 0.968 for our system and 0.973 for ExoMiner++.')
# 5.8
rep('## 5.8 Cross-validation over all labelled stars', '## 5.8 Star-grouped five-fold cross-validation')
rep('To use every labelled star once as a test star, we also ran 5-fold cross-validation by star, refitting every model, the combiner and the 95 per cent check in each fold on that fold\'s training and validation stars only.',
    'In each of five star-grouped folds, all scorers, the fusion model and the reject option were refitted from that fold\'s own training and validation stars, so that every labelled star is tested exactly once.')
rep('**Table 7.** Five-fold cross-validation by star over all labelled signals (pooled test-fold scores; interval from 2,000 bootstrap resamples of stars; coverage of the 95 per cent check at α = 0.05).',
    '**Table 7.** Pooled out-of-fold results over all labelled signals (bootstrap over stars, 2,000 draws; reject-option coverage at α = 0.05).')
rep('The results are close to the held-out ones and vary little between folds, so the main results do not rest on one lucky split. Kepler false-signal coverage of 94.5 per cent is within the spread expected by chance for about 1,105 calibration signals per fold.',
    'Fold-to-fold spread is small and the pooled values match the fixed-split figures, so the headline numbers are not an artefact of one partition. The 94.5 per cent non-planet coverage on Kepler lies within the sampling scatter expected from roughly 1,105 calibration signals per fold.')
# 5.9
rep('Before looking at test stars we fixed three groups by TIC temperature (cool below 5,500 K, mid, hot from 6,500 K) and computed the cut-offs of Eq.',
    'Three temperature groups were pre-registered from the TIC (below 5,500 K, 5,500–6,500 K, and 6,500 K or hotter), and the thresholds of Eq.')
rep('separately in each group (the Mondrian form of conformal prediction; Vovk et al. 2005).', 'were recomputed within each group (Mondrian conformal prediction; Vovk et al. 2005).')
rep('On TESS test stars, the global check kept only 88.6 per cent of planets on hot stars (5 of 44 dropped). The star-aware check brought every group to at least 94 per cent, but only 2 calibration planets orbit hot stars on each mission, so a planet can never be ruled out there and every hot-star signal went to a person (TESS: 611 instead of 318). In a fresh injection test (48 planets found on 18 TESS stars), the global check dropped 13, 12 of them on stars that host a false signal; the star-aware check dropped 8, none on hot stars.',
    'Pooled thresholds retained just 88.6 per cent of hot-star planets in the TESS test set (5 of 44 lost). Grouped thresholds lifted every group to 94 per cent or more, yet with only two hot-star planets for calibration on either mission no hot-star signal could ever be excluded, so all of them were deferred (TESS deferrals 611 against 318). On a separate injection run, 48 recovered planets on 18 TESS stars, pooled thresholds discarded 13 (12 around hosts of non-planet TOIs) and grouped thresholds 8, none of them on hot stars.')
# 5.10 / 5.12
rep('The filter\'s gain is a statistic whose threshold means more, not a more sensitive search, so the tool keeps BLS.',
    'What whitening buys is a threshold with a stable meaning, not extra sensitivity; the released search therefore remains BLS.')
rep('**A star-aware check with enough hot stars.** The validation stars hold only 5 hot-star planets.',
    '**Enough hot stars through cross-fitting.** Just five validation planets orbit hot stars.')
# 6
rep('We added synthetic planets (batman, quadratic limb darkening, circular orbits, periods 0.7 d to a third of the data span) to the raw light curves of held-out test stars and ran the whole pipeline unchanged. After leaving out planets with fewer than 3 dips and those on one giant star, 90 planets on 18 stars remained.',
    'Limb-darkened model transits (batman; circular orbits; periods from 0.7 d to one third of the baseline) were multiplied into the unprocessed photometry of held-out stars, and the full system was run without modification. Excluding injections with under three transits and those on a single giant host left 90 planets around 18 stars.')
rep('What a recovered planet was then called depends strongly on the host star:', 'The verdict on a recovered injection depended heavily on which star carried it:')
rep('- On 7 stars whose own TOI is a confirmed or known planet, 13 of 20 recovered planets were called candidates.',
    '- Around 7 hosts of confirmed or known planets, 13 of 20 recovered injections became candidates.')
rep('- On 10 stars whose own TOI is a false positive, only 3 of 27 were called candidates.',
    '- Around 10 hosts whose TOI was a false positive, just 3 of 27 did.')
# 7
rep('We scored all 4,408 TOIs still open on 1 November 2026: 1,304 are strong candidates (score at least 0.5, at least 3 dips, check says keep).',
    'Every TOI still unresolved on 1 November 2026 (4,408 in total) was scored; 1,304 meet all three conditions of a strong candidate (fused score ≥ 0.5, three or more transits, conformal keep).')
# 9
rep('- **Search limits.** Three dips and periods above 0.6 d are needed; planets below an expected signal-to-noise ratio of about 10 are mostly missed by all three detectors.',
    '- **Search limits.** Periods under 0.6 d and signals with fewer than three transits are out of reach, and below an expected signal-to-noise ratio near 10 BLS, TLS and the matched filter all lose most planets.')
# 10
i = s.index('# 10 Conclusions'); j = s.index('# Acknowledgements')
s = s[:i] + '''# 10 Conclusions

Trust in an automatic vetter has to be earned on several fronts at once. With stars kept apart across training, tuning and testing, our fused scorer reaches PR-AUC 0.963 on Kepler and 0.961 on TESS, statistically level with ExoMiner++ where the two overlap. A cross-fitted, temperature-grouped conformal layer keeps 98.3 per cent of TESS test planets, 93.2 per cent around hot stars, and abstains openly on the rest. End-to-end injections reveal that verdicts lean on the host star; counterfactual twin training reduces that lean, and the λ sweep shows what further reduction would cost. On the detection side, whitening plus matched filtering gives a threshold whose meaning holds from star to star, though neither it nor TLS outperforms BLS in sensitivity. Software, models and the frozen forward test are openly available.

''' + s[j:]
# Acknowledgements
rep('We thank the ExoMiner++ team for publishing their scores.', 'The ExoMiner++ authors are thanked for making their scores public.')
rep('The authors used an AI assistant (Claude, Anthropic) to help write code and edit the text; they checked all code, numbers and text and take full responsibility for the content.',
    'An AI assistant (Claude, Anthropic) helped with coding and language editing; every result, number and sentence was verified by the authors, who remain fully responsible for the work.')
open(P, 'w', encoding='utf-8').write(s)
print('ok', len(s.split()))
