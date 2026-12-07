"""Build the IEEE conference version of the TransitVet paper from ieee.md.

Outputs (in this folder):
  transitvet_ieee.tex / .pdf   IEEEtran conference layout (pdflatex)
  transitvet_ieee.docx         Word file on the IEEE conference Word template (template.docx)
Run:  python3 build_ieee.py && pdflatex transitvet_ieee && pdflatex transitvet_ieee
"""
import re, os, copy, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
# IEEE_MODE=journal builds the IEEE journal (Transactions) layout from another source file into another folder
MODE = os.environ.get('IEEE_MODE', 'conference')
SRC_PATH = os.environ.get('IEEE_SRC', os.path.join(HERE, 'ieee.md'))
OUT_DIR = os.environ.get('IEEE_OUT_DIR', HERE)
OUT_NAME = os.environ.get('IEEE_OUT_NAME', 'transitvet_ieee')
SRC = open(SRC_PATH, encoding='utf-8').read()


# ---------------- parse ----------------
def parse(src):
    meta = dict(authors=[], refs=[])
    blocks = []                      # (kind, data)
    lines = src.split('\n')
    i = 0
    para = []

    def flush():
        if para:
            blocks.append(('p', ' '.join(para)))
            para.clear()
    while i < len(lines):
        l = lines[i].rstrip()
        if l.startswith('TITLE|'):
            meta['title'] = l[6:]
        elif l.startswith('AUTHOR|'):
            meta['authors'].append(l.split('|')[1:])
        elif l.startswith('ABSTRACT|'):
            meta['abstract'] = l[9:]
        elif l.startswith('KEYWORDS|'):
            meta['keywords'] = l[9:]
        elif l.startswith('SHORT|'):
            meta['short'] = l[6:]
        elif l.startswith('ACK|'):
            meta['ack'] = l[4:]
        elif l.startswith('REF|'):
            meta['refs'].append(l[4:])
        elif l.startswith('# '):
            flush(); blocks.append(('h1', l[2:]))
        elif l.startswith('## '):
            flush(); blocks.append(('h2', l[3:]))
        elif l.startswith('- '):
            flush()
            items = []
            while i < len(lines) and lines[i].startswith('- '):
                items.append(lines[i][2:].strip()); i += 1
            blocks.append(('ul', items)); continue
        elif l.startswith('EQ|'):
            flush(); _, lab, tex = l.split('|', 2); blocks.append(('eq', (lab, tex.strip())))
        elif l.startswith('FIG|'):
            flush(); _, f, w, cap = l.split('|', 3); blocks.append(('fig', (f, w, cap)))
        elif l.startswith('TABLE|'):
            flush()
            cap = l[6:]; i += 1
            rows = []
            while i < len(lines) and lines[i].startswith('|'):
                rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
            blocks.append(('table', (cap, rows[0], rows[2:]))); continue
        elif not l.strip():
            flush()
        else:
            para.append(l.strip())
        i += 1
    flush()
    return meta, blocks


META, BLOCKS = parse(SRC)
EQNUM = {d[0]: i + 1 for i, d in enumerate(d for k, d in BLOCKS if k == 'eq')}   # equation label -> number


# ---------------- LaTeX ----------------
def tex_inline(t):
    # inline maths $...$ and equation references {{label}} pass through untouched
    keep = []
    def hold(x):
        keep.append(x); return f'@@{len(keep) - 1}@@'
    t = re.sub(r'\$(.+?)\$', lambda m: hold('$' + m.group(1) + '$'), t)
    t = re.sub(r'\{\{(\w+)\}\}', lambda m: hold('\\eqref{eq:' + m.group(1) + '}'), t)
    t = _tex_text(t)
    return re.sub(r'@@(\d+)@@', lambda m: keep[int(m.group(1))], t)


def _tex_text(t):
    t = t.replace('\\', '\\textbackslash{}')
    for a, b in (('&', '\\&'), ('%', '\\%'), ('#', '\\#'), ('_', '\\_'), ('$', '\\$')):
        t = t.replace(a, b)
    t = re.sub(r'\*\*(.+?)\*\*', r'\\textbf{\1}', t)
    t = re.sub(r'\*(.+?)\*', r'\\textit{\1}', t)
    t = re.sub(r'"(.+?)"', r"``\1''", t)
    t = re.sub(r'\[(\d+)\]', r'\\cite{r\1}', t)
    t = t.replace('\\cite{r', '\\cite{r')
    t = re.sub(r'(\d)×10⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)', lambda m: m.group(1) + '$\\times10^{-' + m.group(2).translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹', '0123456789')) + '}$', t)
    t = re.sub(r'10⁻([⁰¹²³⁴⁵⁶⁷⁸⁹]+)', lambda m: '$10^{-' + m.group(1).translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸⁹', '0123456789')) + '}$', t)
    rep = {'±': '$\\pm$', 'α': '$\\alpha$', '×': '$\\times$', '−': '$-$', '–': '--', 'µ': '$\\mu$', 'ō': '\\={o}',
           'á': "\\'a", '≥': '$\\geq$', '≤': '$\\leq$', 'σ': '$\\sigma$', '≈': '$\\approx$', '→': '$\\rightarrow$'}
    for a, b in rep.items():
        t = t.replace(a, b)
    # no line break inside or before a cross-reference ("Section V-F", "Table III", "Fig. 2"), and normal word space after "et al." / "e.g."
    t = re.sub(r'\b([IVX]+)-([A-H])\b', r'\\mbox{\1-\2}', t)
    # keep short hyphenated terms on one line: Mamba-2, MOMENT-1, 2-minute, 1-day, 5-fold, 0.16 M
    t = re.sub(r'(?<![\w{\\])([A-Za-z]+-\d+|\d+-[a-z]+)(?![\w}])', r'\\mbox{\1}', t)
    t = re.sub(r'\b(Sections?|Tables?|Figs?\.|Eq\.) (?=\\mbox|[IVX]+\b|\d)', r'\1~', t)
    t = re.sub(r'\b(et al|e\.g|i\.e|vs)\. ', r'\1.\\ ', t)
    t = re.sub(r'^\[', '{[}', t)
    return t


def ref_tex(r):
    r = tex_inline(r)
    return r


def latex():
    out = []
    first_par = [False]
    for kind, d in BLOCKS:
        if kind == 'h1':
            if d.lower().startswith('appendix'):
                title = d.split(':', 1)[1].strip() if ':' in d else d
                out.append('\\appendices\n' + f'\\section{{{tex_inline(title)}}}')
            else:
                out.append(f'\\section{{{tex_inline(d)}}}')
            first_par[0] = MODE == 'journal' and len(out) == 1
        elif kind == 'h2':
            out.append(f'\\subsection{{{tex_inline(d)}}}')
        elif kind == 'p':
            t = tex_inline(d)
            if first_par[0]:            # IEEE journal template: drop cap on the first word of the paper
                w, rest = (t.split(' ', 1) + [''])[:2]
                t = '\\IEEEPARstart{' + w[0] + '}{' + w[1:] + '} ' + rest
                first_par[0] = False
            out.append(t + '\n')
        elif kind == 'ul':
            out.append('\\begin{itemize}\n' + '\n'.join('\\item ' + tex_inline(x) for x in d) + '\n\\end{itemize}')
        elif kind == 'eq':
            lab, tex = d
            out.append(f'\\begin{{equation}}\n{tex}\n\\label{{eq:{lab}}}\n\\end{{equation}}')
        elif kind == 'fig':
            f, w, cap = d
            env = 'figure*' if w == 'full' else 'figure'
            width = ('0.95\\textwidth' if MODE == 'journal' else '0.74\\textwidth') if w == 'full' else '\\columnwidth'
            if f == 'fig_pipeline.png':
                width = '0.8\\textwidth'
            pos = 'tp' if w == 'full' else '!htbp'
            out.append(f'\\begin{{{env}}}[{pos}]\n\\centering\n\\includegraphics[width={width}]{{figures/{f}}}\n'
                       f'\\caption{{{tex_inline(cap)}}}\n\\label{{fig:{f[4:-4]}}}\n\\end{{{env}}}')
        elif kind == 'table':
            cap, head, rows = d
            n = len(head)
            wide = sum(max(len(r[j]) for r in [head] + rows) for j in range(n)) > 62
            env = 'table*' if wide else 'table'
            num = [all(re.fullmatch(r'[\d.,%±–\-\s*()]+|–|', r[j]) for r in rows) for j in range(n)]
            spec = ''.join('c' if num[j] and j else 'l' for j in range(n))
            lens = [max(len(r[j]) for r in [head] + rows) for j in range(n)]
            total = sum(lens)
            # set the table at its natural width; only if that is wider than the column (or page) let the long
            # text columns wrap (tabularx X columns). LaTeX measures the natural width, so nothing is guessed.
            xspec = ''.join(('>{\\raggedright\\arraybackslash}X' if not num[j] else '>{\\centering\\arraybackslash}X') if lens[j] > 18 else ('c' if num[j] and j else 'l') for j in range(n))
            if 'X' not in xspec:
                xspec = '>{\\raggedright\\arraybackslash}X' + xspec[1:]
            body = ' \\\\\n'.join(' & '.join(tex_inline(c) for c in r) for r in rows)
            inner = '\\hline\n' + ' & '.join('\\textbf{' + tex_inline(h) + '}' for h in head) + ' \\\\\n\\hline\n' + body + ' \\\\\n\\hline\n'
            target = '\\textwidth' if wide else '\\columnwidth'
            pos = 'tp' if wide else '!htbp'
            out.append(f'\\begin{{{env}}}[{pos}]\n\\caption{{{tex_inline(cap)}}}\n\\centering\\footnotesize\\setlength{{\\tabcolsep}}{{4pt}}\n'
                       f'\\sbox\\tvtab{{\\begin{{tabular}}{{{spec}}}\n{inner}\\end{{tabular}}}}\n'
                       f'\\ifdim\\wd\\tvtab>{target}\\setlength{{\\tabcolsep}}{{2.5pt}}\\sbox\\tvtab{{\\begin{{tabular}}{{{spec}}}\n{inner}\\end{{tabular}}}}\\fi\n'
                       f'\\ifdim\\wd\\tvtab>{target}\n\\begin{{tabularx}}{{{target}}}{{{xspec}}}\n{inner}\\end{{tabularx}}\n'
                       f'\\else\\usebox\\tvtab\\fi\n\\end{{{env}}}')
    # author blocks exactly as in the IEEE conference template: name, then dept, organisation, city/country, e-mail
    ab = []
    for a in META['authors']:
        name, dept, org, city, mail = a
        ab.append('\\IEEEauthorblockN{' + tex_inline(name) + '}\n\\IEEEauthorblockA{\\textit{' + tex_inline(dept) + '} \\\\\n\\textit{' +
                  tex_inline(org) + '}\\\\\n' + tex_inline(city) + ' \\\\\n' + tex_inline(mail) + '}')
    # three blocks per row, each row centred with equal gaps (the long college name goes on two lines so three fit across)
    ab = [b.replace('Institute of Technology and Sciences}', 'Institute of Technology}\\\\\n\\textit{and Sciences}') for b in ab]
    rows = [ab[i:i + 3] for i in range(0, len(ab), 3)]
    authors_tex = '\n\\and[\\hfill\\mbox{}\\par\\vspace{4mm}\\mbox{}\\hfill]\n'.join('\n\\and\n'.join(r) for r in rows)
    if MODE == 'journal':
        names = [a[0] for a in META['authors']]
        mails = ', '.join('\\protect\\url{' + a[-1] + '}' for a in META['authors'])
        nm = [tex_inline(n).replace(' ', '~') for n in names]
        authors_tex = (', '.join(nm[:-1]) + ', and ' + nm[-1] +
                       '%\n\\thanks{The authors are with the ' + tex_inline(META['authors'][0][1]) + ', ' + tex_inline(META['authors'][0][2]) +
                       ', ' + tex_inline(META['authors'][0][3]) + ' (e-mail: ' + mails + ').' +
                       ''.join(' ' + tex_inline(a[0]).replace(' ', '~') + ' is an ' + tex_inline(a[1].split(',')[0]) + ' in the department.'
                               for a in META['authors'] if 'Professor' in a[1]) + '}')
    refs = '\n'.join(f'\\bibitem{{r{i + 1}}} {ref_tex(r)}' for i, r in enumerate(META['refs']))
    return r"""\documentclass[""" + ("journal" if MODE == "journal" else "conference") + r""",letterpaper]{IEEEtran}
\IEEEoverridecommandlockouts
% The preceding line is only needed to identify funding in the first footnote. If that is unneeded, please comment it out.
\usepackage{cite}
\usepackage{amsmath,amssymb,amsfonts}
\usepackage{algorithmic}
\usepackage{graphicx}
\usepackage{textcomp}
\usepackage{xcolor}
\usepackage[utf8]{inputenc}
\usepackage{url}
\usepackage{array,tabularx}
\usepackage{balance}
\usepackage{placeins}
\newsavebox\tvtab
\raggedbottom
% with raggedbottom, the usual bonus for breaking a column before a section heading leaves large gaps; switch it off
\makeatletter\@secpenalty=0\makeatother
% no page with only a line or two of text between floats: such pages become float-only pages
\renewcommand{\textfraction}{0.2}
\renewcommand{\topfraction}{0.8}
\renewcommand{\dbltopfraction}{0.8}
\renewcommand{\floatpagefraction}{0.75}
\renewcommand{\dblfloatpagefraction}{0.75}
\renewcommand{\arraystretch}{1.12}
\def\BibTeX{{\rm B\kern-.05em{\sc i\kern-.025em b}\kern-.08em
    T\kern-.1667em\lower.7ex\hbox{E}\kern-.125emX}}
\begin{document}

\title{""" + tex_inline(META['title']) + r"""}

\author{""" + authors_tex + r"""}
""" + (r"""
\markboth{Manuscript submitted for review}%
{""" + tex_inline(META['authors'][0][0].split()[0]) + r""" \MakeLowercase{\textit{et al.}}: """ + tex_inline(META.get('short', 'TransitVet')) + r"""}
""" if MODE == 'journal' else '') + r"""

\maketitle

\begin{abstract}
""" + tex_inline(META['abstract']) + r"""
\end{abstract}

\begin{IEEEkeywords}
""" + tex_inline(META['keywords'].rstrip('.')) + r"""
\end{IEEEkeywords}

""" + '\n'.join(out) + r"""

\section*{Acknowledgment}
""" + tex_inline(META['ack']) + r"""

""" + ('\\balance\n' if MODE != 'journal' else '\\FloatBarrier\n') + r"""\begin{thebibliography}{00}
""" + refs + r"""
\end{thebibliography}

\end{document}
"""


open(os.path.join(OUT_DIR, OUT_NAME + '.tex'), 'w', encoding='utf-8').write(latex())
print('tex ok')


# ---------------- Word (IEEE conference template) ----------------
def omml_all():
    """Every maths snippet of the paper as a Word equation (OMML), converted by pandoc in one run."""
    import subprocess, tempfile, zipfile
    from lxml import etree
    texts = []
    def strings(x):
        if isinstance(x, str):
            yield x
        else:
            for y in x:
                yield from strings(y)
    for kind, d in BLOCKS:
        if kind == 'eq':
            texts.append(d[1])
        else:
            for y in strings(d):
                texts += re.findall(r'\$(.+?)\$', y)
    for x in (META.get('abstract', ''), META.get('ack', '')):
        texts += re.findall(r'\$(.+?)\$', x)
    texts = list(dict.fromkeys(texts))
    if not texts:
        return {}
    with tempfile.TemporaryDirectory() as td:
        md = os.path.join(td, 'm.md'); dx = os.path.join(td, 'm.docx')
        open(md, 'w', encoding='utf-8').write('\n\n'.join(f'MATHPARA\n\n${t}$' for t in texts) + '\n')
        subprocess.run(['pandoc', md, '-f', 'markdown', '-o', dx], check=True)
        xml = zipfile.ZipFile(dx).read('word/document.xml')
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
          'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
    root = etree.fromstring(xml)
    found = [p.find('.//m:oMath', ns) for p in root.iter('{%s}p' % ns['w'])
             if p.find('.//m:oMath', ns) is not None]
    assert len(found) == len(texts), (len(found), len(texts))
    return dict(zip(texts, found))


def build_docx(template, out):
    import docx
    from docx.shared import Pt, Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    d = docx.Document(template)
    body = d.element.body
    sects = [copy.deepcopy(s) for s in body.iter(qn('w:sectPr'))]
    s_title, s_auth3, s_body2, s_final = sects[0], sects[1], sects[-2], sects[-1]
    for ch in list(body):
        body.remove(ch)
    body.append(s_final)

    def para(style=None, align=None):
        p = d.add_paragraph(style=style)
        if align is not None:
            p.alignment = align
        return p

    MATH = omml_all()

    def add_math(p, tex):
        p._p.append(copy.deepcopy(MATH[tex]))

    def runs(p, text, size=None):
        # inline maths $...$ (Word equations), equation references {{label}}, **bold**, *italic*
        for chunk in re.split(r'(\$.+?\$)', text):
            if chunk.startswith('$') and chunk.endswith('$') and len(chunk) > 1:
                add_math(p, chunk[1:-1]); continue
            chunk = re.sub(r'\{\{(\w+)\}\}', lambda m: f'({EQNUM[m.group(1)]})', chunk)
            _runs(p, chunk, size)
        return p

    def _runs(p, text, size=None):
        for part in re.split(r'(\*\*.+?\*\*|\*.+?\*)', text):
            if not part:
                continue
            if part.startswith('**'):
                r = p.add_run(part[2:-2]); r.bold = True
            elif part.startswith('*'):
                r = p.add_run(part[1:-1]); r.italic = True
            else:
                r = p.add_run(part)
            if size:
                r.font.size = Pt(size)
        return p

    def end_section(p, sect, ncols=None):
        s = copy.deepcopy(sect)
        if ncols is not None:
            s.find(qn('w:cols')).set(qn('w:num'), str(ncols))
            s.find(qn('w:cols')).set(qn('w:space'), '160')
        p._p.get_or_add_pPr().append(s)

    t = runs(para('papertitle'), META['title'])
    end_section(t, s_title)
    groups = [META['authors'][:3], META['authors'][3:]]
    for g in groups:
        p = para('Author')
        for i, a in enumerate(g):
            name, *aff = a
            if i:
                p.add_run().add_break(docx.enum.text.WD_BREAK.COLUMN)
            r = p.add_run(name); r.font.size = Pt(11)
            for x in aff:
                r = p.add_run(); r.add_break()
                r = p.add_run(x); r.font.size = Pt(8.5)
                r.italic = ('Dept.' in x or 'Institute' in x)
        if g is groups[-1]:
            p.paragraph_format.space_after = Pt(14)
        end_section(p, s_auth3, len(g))
    p = para('Abstract')
    r = p.add_run('Abstract—'); r.bold = True; r.italic = True
    r = p.add_run(META['abstract']); r.bold = True
    p = para('Keywords')
    r = p.add_run('Keywords—'); r.bold = True; r.italic = True
    r = p.add_run(META['keywords']); r.bold = True; r.italic = True

    figdir = os.path.join(OUT_DIR, 'figures')
    for kind, dd in BLOCKS:
        if kind == 'h1':
            runs(para('Heading1'), dd)
        elif kind == 'h2':
            runs(para('Heading2'), dd)
        elif kind == 'p':
            runs(para('BodyText'), dd)
        elif kind == 'ul':
            for x in dd:
                runs(para('bulletlist'), x)
        elif kind == 'eq':
            lab, tex = dd
            p = para('BodyText')
            pf = p.paragraph_format; pf.first_line_indent = 0; pf.left_indent = 0
            pf.tab_stops.add_tab_stop(Inches(1.7), docx.enum.text.WD_TAB_ALIGNMENT.CENTER)
            pf.tab_stops.add_tab_stop(Inches(3.45), docx.enum.text.WD_TAB_ALIGNMENT.RIGHT)
            p.add_run('\t'); add_math(p, tex); p.add_run(f'\t({EQNUM[lab]})')
        elif kind == 'fig':
            f, w, cap = dd
            p = para(None, WD_ALIGN_PARAGRAPH.CENTER)
            p.add_run().add_picture(os.path.join(figdir, f), width=Inches(3.45))
            runs(para('figurecaption'), cap)
        elif kind == 'table':
            cap, head, rows = dd
            runs(para('tablehead'), cap)
            tb = d.add_table(rows=1 + len(rows), cols=len(head))
            tb.style = 'Table Grid'
            tb.alignment = 1
            tb.autofit = False
            lens = [max(len(re.sub(r'\*', '', r_[j])) for r_ in [head] + rows) + 3 for j in range(len(head))]
            widths = [Inches(3.4 * L / sum(lens)) for L in lens]
            tblPr = tb._tbl.tblPr
            lay = tblPr.makeelement(qn('w:tblLayout'), {qn('w:type'): 'fixed'}); tblPr.append(lay)
            for row_ in tb.rows:
                for j, c in enumerate(row_.cells):
                    c.width = widths[j]
            for j, col in enumerate(tb.columns):
                col.width = widths[j]
            for j, h in enumerate(head):
                c = tb.cell(0, j); c.paragraphs[0].style = 'tablecolhead'
                runs(c.paragraphs[0], '**' + h + '**' if not h.startswith('**') else h, 8)
            for i, row in enumerate(rows):
                for j, v in enumerate(row):
                    c = tb.cell(i + 1, j); c.paragraphs[0].style = 'tablecopy'
                    runs(c.paragraphs[0], v, 8)
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            para('BodyText')
    p = para('Heading5')
    p.add_run('Acknowledgment')
    runs(para('BodyText'), META['ack'])
    p = para('Heading5'); p.add_run('References')
    last = None
    for r_ in META['refs']:
        last = runs(para('references'), r_)
    end_section(last, s_body2)
    # drop images and other parts left over from the template's own body
    used = set(re.findall(r'r:(?:embed|id)="([^"]+)"', d.element.xml))
    for rid, rel in list(d.part.rels.items()):
        if 'image' in rel.reltype and rid not in used:
            d.part.drop_rel(rid)
    # page set-up of the IEEE US Letter conference template (IEEE's default): margins top 0.75 in, bottom 1 in,
    # left/right 0.625 in; two columns of 3.5 in with 0.25 in between them
    from docx.shared import Inches
    for sec in d.sections:
        sec.page_width, sec.page_height = Inches(8.5), Inches(11)
        sec.top_margin, sec.bottom_margin, sec.left_margin, sec.right_margin = Inches(0.75), Inches(1), Inches(0.625), Inches(0.625)
    for cols in d.element.body.iter(qn('w:cols')):
        if cols.get(qn('w:num')) == '2':
            cols.set(qn("w:space"), str(int(0.25 * 1440)))
    d.core_properties.author = 'Girinath A'
    d.core_properties.title = META['title']
    d.save(out)


if __name__ == '__main__':
    tpl = os.path.join(HERE, 'ieee_template.docx')
    if os.path.exists(tpl):
        build_docx(tpl, os.path.join(OUT_DIR, OUT_NAME + '.docx'))
        print('docx ok')
