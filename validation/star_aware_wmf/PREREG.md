# Star-aware 95% check: choices fixed BEFORE looking at test stars (7 Dec 2026)
Seen only on validation half A (Kepler): planet coverage of the global check drops on hot stars (Teff 6500-7500: 0.75, n=8; >7500: 0.67, n=3)
and false-alarm coverage drops on cool stars (<5000 K: 0.89; 5000-6000: 0.91).
Groups (TIC v8.2 Teff): cool < 5500 K; mid 5500-6500 K (also: Teff unknown); hot >= 6500 K.
Method: same second combiner as the tool; class-conditional split conformal cut-offs computed separately in each group on half B
(k = ceil((n+1)(1-alpha)); if k > n the cut-off is infinite, so that class can never be ruled out in that group).
alpha = 0.05. Test stars used once for: per-group and overall coverage, keep/drop/person counts, vs the global check.
Then a fresh injection test on TESS test stars, scored with both checks.
