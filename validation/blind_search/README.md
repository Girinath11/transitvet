# Blind search for new transit candidates (started 8 Dec 2026)

The released pipeline was run unchanged (`python3 -m transitvet run --file stars_all.txt --mission tess --no-pixel`)
on 761 bright (Tmag < 11.5) TESS stars that host a confirmed or known planet (TOI dispositions CP/KP).

1. `filter.py` keeps signals that match no TOI or archived planet on the same star, by period (x1/3 ... x3)
   or by transit time, then applies the tool's own rules (strict) or a looser eye-check list (tier 2).
2. `autovet.py` / `indep.py` re-measure every survivor separately in SPOC 2-min, QLP and TESS-SPOC light curves,
   with all catalogued planets masked. Pass: >= 7 sigma in SPOC and >= 5 sigma at a depth within 50% in QLP (separate pipeline) when QLP has data.
3. `vetplot.py` (odd/even, phase 0.5, halves, per-event depths), `pixone.py` (difference image), `k2check.py`
   (K2 data for K2-266) are the eye checks.
4. `vetted.json` holds every lead checked and the outcome.

Results (760 of 761 stars; TIC 156514476 could not be fetched because the MAST name resolver failed; 2,939 signals, 1,722 unknown, 87 leads checked, 13 candidates): strong TOI-4342 18.908 d, TOI-669 9.529 d, TOI-257 6.583 d, WASP-166 40.53 or 81.05 d (two dips noted by Kostov et al. 2025); moderate HIP 8152 5.839 d and 40.753 d, TOI-5997 14.216 d, TOI-1467 3.154 d; weak TOI-5493 1.953 d, KELT-11 51.05 or 357.4 d, TOI-5807 18.293 d, TOI-1824 32.237 d, Gliese 12 9.648 d. Rejected by hand after passing the three-product test: TOI-444 14.71 d, TOI-139 118.3 d, K2-77 36.07 d (absent in K2 photometry), TOI-1231 38.78 d. Notes for every lead are in vetted.json.
These are candidates, not planets. Submitting them to ExoFOP as CTOIs is the authors' decision.
