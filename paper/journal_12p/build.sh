#!/bin/bash
# Build the 12-page journal version: python3 shorten.py, then IEEE source, PDF and Word.
cd "$(dirname "$0")"
python3 shorten.py && TV_MANUSCRIPT=$PWD/manuscript_12p.md TV_SRC_OUT=$PWD/ieee_journal_12p.md python3 ../ieee_journal/make_source.py | tail -1 \
 && IEEE_MODE=journal IEEE_SRC=ieee_journal_12p.md IEEE_OUT_DIR=. IEEE_OUT_NAME=transitvet_journal_12p python3 ../ieee/build_ieee.py | tail -1 \
 && pdflatex -interaction=nonstopmode transitvet_journal_12p >/dev/null; pdflatex -interaction=nonstopmode transitvet_journal_12p > build.log
grep -c Overfull build.log; pdfinfo transitvet_journal_12p.pdf | grep Pages
