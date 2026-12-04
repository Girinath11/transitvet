# TransitVet paper, IEEE conference format

This is the conference version in the official IEEE conference template (IEEEtran class v1.8b, `conference` and `a4paper` options; author blocks, abstract, Index Terms, Roman-numeral sections, acknowledgment and numbered references exactly as in the IEEE template).

- `transitvet_ieee.pdf` is the LaTeX build (A4, 7 pages).
- `transitvet_ieee.docx` is the Word build on the IEEE A4 conference Word template (margins 19/43/14.32 mm, two 88.9 mm columns).
- `ieee.md` is the single source for both. Edit it, then run
  `python3 build_ieee.py && pdflatex transitvet_ieee && pdflatex transitvet_ieee`.
- `transitvet_ieee_overleaf.zip` contains the tex, the class and the figures. Upload it to Overleaf with New Project > Upload Project.
- For US-letter paper, remove `a4paper` from the first line of the tex.
- `transitvet_college_format.*` and `ieee_college_format.md` keep the earlier version laid out like the department's model papers (register numbers under each name).

Before submission: put the conference's own copyright line in the Word footer (the template shows a placeholder), and check the conference's page limit. Section VI-G has one [CHECK]: the cause of the host-star effect has not been tested.
