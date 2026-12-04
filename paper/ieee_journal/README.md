# TransitVet paper, IEEE journal (Transactions) format

Journal version in the official IEEE journal template (IEEEtran class v1.8b, `journal` and `letterpaper` options): author line with the affiliation footnote, running head, drop cap, Abstract and Index Terms, Roman-numeral sections, Roman table numbers, "Fig." figure labels, appendix, and numbered IEEE-style references.

- `transitvet_ieee_journal.pdf`: LaTeX build (US Letter, two columns, 12 pages).
- `transitvet_ieee_journal.docx`: Word build with the IEEE Word styles.
- `transitvet_ieee_journal_overleaf.zip`: tex, class and figures; upload to Overleaf with New Project > Upload Project.
- Source: `../journal/manuscript.md`. Rebuild with
  `python3 make_source.py && IEEE_MODE=journal IEEE_SRC=ieee_journal.md IEEE_OUT_DIR=. IEEE_OUT_NAME=transitvet_ieee_journal python3 ../ieee/build_ieee.py && pdflatex transitvet_ieee_journal && pdflatex transitvet_ieee_journal`
  (`make_source.py` turns author-year citations into numbered ones and table/section numbers into Roman numerals).

Before submission: replace the running head "Manuscript submitted for review" with the journal's name once it is chosen (the journal sets the volume and issue), and check the journal's page or word limit. One [CHECK] remains in the text: the cause of the host-star effect has not been tested.
