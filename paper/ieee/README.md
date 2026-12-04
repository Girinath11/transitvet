# TransitVet paper, IEEE conference format

This is the conference version in the official IEEE conference template (IEEEtran class v1.8b, `conference` and `letterpaper` options (IEEE default US Letter); author blocks, abstract, Index Terms, Roman-numeral sections, acknowledgment and numbered references exactly as in the IEEE template).

- `transitvet_ieee.pdf` is the LaTeX build (US Letter, 6 pages; the 6-page limit common to IEEE conferences).
- `transitvet_ieee.docx` is the Word build on the IEEE conference Word template, US Letter page set-up (margins 0.75/1/0.625 in, 0.25 in column gap).
- `ieee.md` is the single source for both. Edit it, then run
  `python3 build_ieee.py && pdflatex transitvet_ieee && pdflatex transitvet_ieee`.
- `transitvet_ieee_overleaf.zip` contains the tex, the class and the figures. Upload it to Overleaf with New Project > Upload Project.
- For A4 paper, change `letterpaper` to `a4paper` in the first line of the tex. To fit 6 pages, Figs. on signal views, conformal scores, injection sensitivity and open TESS signals are left out; they are in the journal version.
- `transitvet_college_format.*` and `ieee_college_format.md` keep the earlier version laid out like the department's model papers (register numbers under each name).

Before submission: put the conference's own copyright line in the Word footer (the template shows a placeholder), and check the conference's page limit. Section VI-G has one [CHECK]: the cause of the host-star effect has not been tested.
