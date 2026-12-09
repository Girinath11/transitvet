"""Convert the journal manuscript (../journal/manuscript.md, author-year style) into the IEEE source format
(ieee_journal.md) used by ../ieee/build_ieee.py: numbered citations [n], Roman table and section numbers, Fig. n.

Run:  python3 make_source.py && IEEE_MODE=journal IEEE_SRC=ieee_journal.md IEEE_OUT_DIR=. IEEE_OUT_NAME=transitvet_ieee_journal \
      python3 ../ieee/build_ieee.py && pdflatex transitvet_ieee_journal && pdflatex transitvet_ieee_journal
"""
import os, re
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
s = open(os.environ.get('TV_MANUSCRIPT', os.path.join(HERE, '..', 'journal', 'manuscript.md')), encoding='utf-8').read()   # TV_MANUSCRIPT: e.g. the 12-page version
ieee_src = open(os.path.join(HERE, '..', 'ieee', 'ieee.md'), encoding='utf-8').read()

ROMAN = ['I', 'II', 'III', 'IV', 'V', 'VI', 'VII', 'VIII', 'IX', 'X', 'XI', 'XII', 'XIII', 'XIV', 'XV']
LET = 'ABCDEFGHIJKLMNOP'

# ---------- references in IEEE style (same wording as the conference paper where it has them) ----------
ieee_refs = [l[4:] for l in ieee_src.split('\n') if l.startswith('REF|')]
def from_conf(word):
    return next(r for r in ieee_refs if word in r)
REFS = {   # key: (first author surname, year) as cited in the manuscript
    ('Borucki', '2010'): from_conf('Borucki'),
    ('Cabrera', '2014'): 'J. Cabrera et al., "The planetary system to KIC 11442793: A compact analogue to the solar system," *Astrophys. J.*, vol. 781, no. 1, p. 18, 2014.',
    ('Carter', '2008'): 'J. A. Carter, J. C. Yee, J. Eastman, B. S. Gaudi, and J. N. Winn, "Analytic approximations for transit light-curve observables, uncertainties, and covariances," *Astrophys. J.*, vol. 689, no. 1, pp. 499–512, 2008.',
    ('Chaushev', '2019'): 'A. Chaushev et al., "Classifying exoplanet candidates with convolutional neural networks: Application to the Next Generation Transit Survey," *Mon. Not. R. Astron. Soc.*, vol. 488, no. 4, pp. 5232–5250, 2019.',
    ('Coughlin', '2016'): from_conf('Coughlin'),
    ('Olmschenk', '2021'): 'G. Olmschenk et al., "Identifying planetary transit candidates in TESS full-frame image light curves via convolutional neural networks," *Astron. J.*, vol. 161, no. 6, p. 273, 2021.',
    ('Dao', '2024'): from_conf('Dao'),
    ('Dattilo', '2019'): 'A. Dattilo et al., "Identifying exoplanets with deep learning. II. Two new super-Earths uncovered by a neural network in K2 data," *Astron. J.*, vol. 157, no. 5, p. 169, 2019.',
    ('Gaia', '2018'): from_conf('Gaia Collaboration'),
    ('Gaia', '2023'): 'Gaia Collaboration, A. Vallenari et al., "Gaia Data Release 3: Summary of the content and survey properties," *Astron. Astrophys.*, vol. 674, p. A1, 2023.',
    ('HippkeHeller', '2019'): 'M. Hippke and R. Heller, "Optimized transit detection algorithm to search for periodic transits of small planets," *Astron. Astrophys.*, vol. 623, p. A39, 2019.',
    ('Guerrero', '2021'): from_conf('Guerrero'),
    ('Hippke', '2019'): from_conf('Hippke'),
    ('Jenkins', '2002'): 'J. M. Jenkins, "The impact of solar-like variability on the detectability of transiting terrestrial planets," *Astrophys. J.*, vol. 575, no. 1, pp. 493–505, 2002.',
    ('Kovács', '2002'): from_conf('Kovács'),
    ('Kreidberg', '2015'): from_conf('Kreidberg'),
    ('Lei', '2018'): from_conf('Lei'),
    ('Liang', '2021'): 'Y. Liang, J. Robnik, and U. Seljak, "Kepler-90: Giant transit-timing variations reveal a super-puff," *Astron. J.*, vol. 161, no. 4, p. 202, 2021.',
    ('Priyanshu', '2026'): from_conf('Priyanshu'),
    ('Ricker', '2015'): from_conf('Ricker'),
    ('Salinas', '2023'): from_conf('Salinas'),
    ('Shallue', '2018'): from_conf('Shallue'),
    ('Tey', '2023'): from_conf('Tey'),
    ('TeyB', '2023'): 'E. Tey et al., "TESS discovery of twin planets near 2:1 resonance around early M dwarf TOI 4342," *Astron. J.*, vol. 165, no. 3, p. 93, 2023.',
    ('AkanaMurphy', '2023'): 'J. M. Akana Murphy et al., "The TESS-Keck Survey. XVI. Mass measurements for 12 planets in eight systems," *Astron. J.*, vol. 166, p. 153, 2023.',
    ('Addison', '2021'): 'B. C. Addison et al., "TOI-257b (HD 19916b): A warm sub-Saturn orbiting an evolved F-type star," *Mon. Not. R. Astron. Soc.*, vol. 502, no. 3, p. 3704, 2021.',
    ('Collier', '2026'): 'M. Collier et al., "Assessing the impact of high-resolution imaging on statistical validation of TESS planet candidates," arXiv:2608.21560, 2026.',
    ('Kuzuhara', '2024'): 'M. Kuzuhara et al., "Gliese 12 b: A temperate Earth-sized planet at 12 pc ideal for atmospheric transmission spectroscopy," *Astrophys. J. Lett.*, vol. 967, p. L21, 2024.',
    ('Kostov', '2025'): 'V. B. Kostov et al., "The TESS Ten Thousand Catalog: 10,001 uniformly-vetted and -validated eclipsing binary stars detected in full-frame image data by machine learning and analyzed by citizen scientists," arXiv:2506.05631, 2025.',
    ('Parc', '2026'): 'L. Parc et al., "Densities of small planets around the M dwarfs TOI-4336 A and TOI-4342 with ESPRESSO," *Astron. Astrophys.*, accepted, arXiv:2601.22115, 2026.',
    ('Huang', '2020'): 'C. X. Huang et al., "Photometry of 10 million stars from the first two years of TESS full frame images: Part I," *Res. Notes AAS*, vol. 4, no. 11, p. 204, 2020.',
    ('Caldwell', '2020'): 'D. A. Caldwell et al., "TESS Science Processing Operations Center FFI target list products," *Res. Notes AAS*, vol. 4, no. 11, p. 201, 2020.',
    ('Valizadegan', '2022'): from_conf('ExoMiner: A highly'),
    ('Valizadegan', '2025'): from_conf('ExoMiner++'),
    ('Vovk', '2005'): from_conf('Vovk'),
    ('Vovk', '2015'): 'V. Vovk, "Cross-conformal predictors," *Ann. Math. Artif. Intell.*, vol. 74, no. 1–2, pp. 9–28, 2015.',
    ('Yu', '2019'): from_conf('L. Yu'),
}
order = []
def num(key):
    if key not in order:
        order.append(key)
    return order.index(key) + 1

# ---------- split the manuscript ----------
abstract = s[s.index('# Abstract') + 10:s.index('**Keywords:**')].strip()
body = s[s.index('# 1 Introduction'):s.index('# Acknowledgements')]
ack = s[s.index('# Acknowledgements') + 18:s.index('# Software')].strip()
software = s[s.index('# Software') + 10:s.index('# Data availability')].strip()
data_av = s[s.index('# Data availability') + 19:s.index('# References')].strip()
appendix = s[s.index('# Appendix A'):] if '# Appendix A' in s else ''

# section numbers -> Roman (and subsection letters)
sec_map = {}
for m in re.finditer(r'^# (\d+) ', body, re.M):
    sec_map[m.group(1)] = ROMAN[int(m.group(1)) - 1]
for m in re.finditer(r'^## (\d+)\.(\d+) ', body, re.M):
    sec_map[f'{m.group(1)}.{m.group(2)}'] = f'{ROMAN[int(m.group(1)) - 1]}-{LET[int(m.group(2)) - 1]}'

text = body + '\n# Software and Data Availability\n\n' + software + '\n\n' + data_av + '\n\n' + appendix

# table and figure numbers in order of appearance
tabs = re.findall(r'^\*\*Table ([0-9A]+)\.\*\*', text, re.M)
tab_map = {t: ROMAN[i] for i, t in enumerate(tabs)}
figs_in_order = re.findall(r'^!\[', text, re.M)
fig_labels = [str(i) for i in range(1, 10)] + ['A1', 'A2', 'A3']
fig_map = {f: str(i + 1) for i, f in enumerate(fig_labels[:len(figs_in_order)])}


def cites(t):
    t = t.replace('Tey et al. 2023a', 'Tey et al. 2023').replace('Tey et al. (2023a)', 'Tey et al. (2023)').replace('Tey et al. 2023b', 'TeyB et al. 2023').replace('Akana Murphy et al. 2023', 'AkanaMurphy et al. 2023')
    t = re.sub(r'\(BLS; Kovács et al\. 2002\)', lambda m: f'(BLS) [{num(("Kovács", "2002"))}]', t)
    t = re.sub(r'\(TLS; Hippke & Heller 2019\)', lambda m: f'(TLS) [{num(("HippkeHeller", "2019"))}]', t)
    # parenthetical groups: (Shallue & Vanderburg 2018), (Yu et al. 2019; Tey et al. 2023), (Gaia Collaboration 2018)
    def group(m):
        parts = [p.strip() for p in m.group(1).split(';')]
        keys = []
        for p in parts:
            mm = re.match(r"([A-Z][\w'áō\-]+)(?: Collaboration)?(?: et al\.| & [A-Z][\w\-]+)?,? (\d{4})", p)
            if not mm:
                return m.group(0)
            keys.append((mm.group(1), mm.group(2)))
        if not all(k in REFS for k in keys):
            return m.group(0)
        return ' ' + ', '.join(f'[{num(k)}]' for k in keys)
    t = re.sub(r" ?\(((?:[A-Z][\w'áō\-]+(?: Collaboration)?(?: et al\.| & [A-Z][\w\-]+)? \d{4}(?:; )?)+)\)", group, t)
    # narrative: Shallue & Vanderburg (2018), Kovács et al. (2002), Hippke et al. 2019 inside software lists
    def narr(m):
        k = (m.group(1), m.group(3))
        return f'{m.group(0)[:m.start(2) - m.start(0)].rstrip()} [{num(k)}]' if k in REFS else m.group(0)
    t = re.sub(r"([A-Z][\w'áō\-]+)( et al\.| & [A-Z][\w\-]+)? \((\d{4})\)",
               lambda m: (m.group(1) + (m.group(2) or '') + f' [{num((m.group(1), m.group(3)))}]') if (m.group(1), m.group(3)) in REFS else m.group(0), t)
    # anything left, e.g. (ExoMiner, Valizadegan et al. 2022; ...) or (ExoVeil; Priyanshu 2026)
    t = re.sub(r"([A-Z][\w'áō\-]+)(?: Collaboration)?(?: et al\.| & [A-Z][\w\-]+)? (\d{4})\b",
               lambda m: f'[{num((m.group(1), m.group(2)))}]' if (m.group(1), m.group(2)) in REFS else m.group(0), t)
    t = re.sub(r',? \[(\d+)\]', r' [\1]', t)
    t = re.sub(r'\((\w[\w+]*);? \[(\d+)\]\)', r'(\1) [\2]', t)
    return t


def refs_in_text(t):
    t = re.sub(r'\bTables? ([0-9A]+)(?: and ([0-9A]+))?', lambda m: ('Tables ' if m.group(2) else 'Table ') + tab_map.get(m.group(1), m.group(1)) +
               (f' and {tab_map.get(m.group(2), m.group(2))}' if m.group(2) else ''), t)
    t = re.sub(r'\bFigures? ([0-9A]+)', lambda m: 'Fig. ' + fig_map.get(m.group(1), m.group(1)), t)
    t = re.sub(r'\bSections? (\d+(?:\.\d+)?)(?: and (\d+(?:\.\d+)?))?',
               lambda m: ('Sections ' if m.group(2) else 'Section ') + sec_map.get(m.group(1), m.group(1)) +
               (f' and {sec_map.get(m.group(2), m.group(2))}' if m.group(2) else ''), t)
    t = t.replace(' per cent', '%')
    return t


SMALL = {'a', 'an', 'and', 'the', 'of', 'in', 'on', 'for', 'to', 'with', 'from', 'by', 'at', 'or'}
def title_case(h):
    w = h.split(' ')
    return ' '.join(x if (x[:1].isupper() or any(c.isdigit() for c in x)) else (x if (i and x in SMALL) else x[:1].upper() + x[1:])
                    for i, x in enumerate(w))


out = []
lines = text.split('\n')
i = 0
while i < len(lines):
    l = lines[i]
    if l.startswith('# '):
        h = re.sub(r'^# (\d+ )?', '', l).strip()
        out.append('# ' + title_case(refs_in_text(h)))
    elif l.startswith('## '):
        h = re.sub(r'^## (\d+\.\d+ )?', '', l).strip()
        out.append('## ' + title_case(refs_in_text(h)))
    elif re.match(r'^\*\*Table [0-9A]+\.\*\*', l):
        cap = re.sub(r'^\*\*Table [0-9A]+\.\*\*\s*', '', l).strip().rstrip('.')
        i += 1
        while i < len(lines) and not lines[i].startswith('|'):
            i += 1
        out.append('TABLE|' + refs_in_text(cites(cap)))
        while i < len(lines) and lines[i].startswith('|'):
            out.append(refs_in_text(cites(lines[i]))); i += 1
        continue
    elif l.startswith('EQ|'):
        out.append(l)                       # display equation: passed through unchanged
    elif l.startswith('!['):
        m = re.match(r'!\[(.*)\]\(\.\./figures/(.+?)\)', l)
        cap, f = m.group(1), m.group(2)
        w, h = Image.open(os.path.join(HERE, 'figures', f)).size
        out.append(f'FIG|{f}|{"full" if (w / h > 2.0 or f == "fig_pipeline.png") and f not in ("fig_reliability.png", "fig_wmf.png") else "col"}|{refs_in_text(cites(cap))}')
    elif re.match(r'^\d+\. ', l):
        out.append('- ' + refs_in_text(cites(re.sub(r'^\d+\. ', '', l))))
    else:
        out.append(refs_in_text(cites(l)))
    i += 1

title = re.search(r'^title: "(.*)"', s, re.M).group(1)
authors = [l for l in ieee_src.split('\n') if l.startswith('AUTHOR|')]
authors = [re.sub(r'\|Dept\. of ECE\|', '|Department of Electronics and Communication Engineering|', a) for a in authors]
kw = next(l for l in ieee_src.split('\n') if l.startswith('KEYWORDS|'))
_km = re.search(r'^\*\*Index Terms:\*\* (.*)$', s, re.M)
if _km: kw = 'KEYWORDS|' + _km.group(1)
abstract = refs_in_text(cites(' '.join(abstract.split())))
_sm = re.search(r'^short: "(.*)"', s, re.M)
short = _sm.group(1) if _sm else 'Detection and Classification of Exoplanet Transit Signals'
head = [f'TITLE|{title}', f'SHORT|{short}'] + authors + [f'ABSTRACT|{abstract}', kw]
refs = [f'REF|{REFS[k]}' for k in order]
missing = [k for k in REFS if k not in order]
src = '\n'.join(head) + '\n\n' + '\n'.join(out) + '\n\nACK|' + ' '.join(refs_in_text(cites(ack)).split()) + '\n\n' + '\n'.join(refs) + '\n'
# nested sub-bullets (not supported in the IEEE build): fold them into the parent bullet as one sentence
def fold(m):
    items = [x.strip()[2:].strip() for x in m.group(2).strip('\n').split('\n')]
    return m.group(1) + ' ' + '; '.join(items[:-1]) + '; and ' + items[-1] + '.'
src = re.sub(r'(^- .*:)((?:\n  - .*)+)', fold, src, flags=re.M)
src = re.sub(r'(\w) & (\w)', r'\1 and \2', src)
src = re.sub(r'(\w)-([a-z])', lambda m: m.group(0), src)
open(os.environ.get('TV_SRC_OUT', os.path.join(HERE, 'ieee_journal.md')), 'w', encoding='utf-8').write(src)
left = re.findall(r"[A-Z][\w'\-]+(?: et al\.)? (?:19|20)\d\d\b", src) + re.findall(r'Table [0-9]A?\d?\b(?! [IVX])', src)
print('refs used', len(order), 'uncited', missing, '| leftover author-year or arabic table refs:', left[:10])
