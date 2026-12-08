# Measure wording overlap between the journal and the conference paper (6-word sequences), prose only.
import re, sys
def toks(s): return re.findall(r"[a-z0-9]+", s.lower())
conf = open('../ieee/ieee.md').read(); c = toks(conf); n = 6
cs = set(tuple(c[i:i+n]) for i in range(len(c)-n))
md = open('manuscript_journal.md').read(); md = md[:md.index('# References')]
sec = ''; tot = cov_all = 0
for line in md.split('\n'):
    if line.startswith('#'): sec = line
    if line.startswith(('EQ|', '![', '|')) or 'NAS 5-26555' in line: continue
    for snt in re.split(r'(?<=[.!?])\s+', line):
        t = toks(snt)
        if len(t) < n: continue
        cov = [0]*len(t)
        for i in range(len(t)-n+1):
            if tuple(t[i:i+n]) in cs:
                for k in range(n): cov[i+k] = 1
        tot += len(t); cov_all += sum(cov)
        if '-v' in sys.argv and sum(cov)/len(t) > 0.4: print(f'{sum(cov)/len(t):.2f}|{sec[:25]}|{snt[:150]}')
print('prose overlap with conference: %.1f%%' % (100*cov_all/tot))
