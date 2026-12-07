"""Analyses that run in the background, apart from the page.

Why: Streamlit re-runs the whole page script whenever the browser reconnects (a short network drop, a busy
hosted server, a laptop waking up) or a control is touched. An analysis that ran inside the page script was then
stopped and started again from the beginning: on the hosted dashboard it went Search -> Detrend -> Search ...
and never finished. Here the analysis runs in its own thread on the server; the page only looks at how far it
got, so a re-run or a reconnect just picks the same job up again.

A job records every live-view step (examples.Recorder), so the finished run can be replayed step by step."""
import os
import threading
import time
import traceback
import uuid

from . import examples as EX
from . import pipeline as P

# How many analyses may run at the same time on this server; the rest wait their turn. The hosted dashboard has
# about 2 shared cores and 2.7 GB of memory: two or three long Kepler runs at once could run it out of memory and
# restart the whole app (every visitor's run lost). One at a time keeps each run as fast as the server allows.
MAX_RUNNING = max(1, int(os.environ.get('TV_MAX_JOBS', 1)))
_SLOTS = threading.BoundedSemaphore(MAX_RUNNING)
KEEP_SECONDS = 3 * 3600          # a finished job nobody collected is dropped after this
STAGE_OF = {'loaded': 'clean', 'flatten': 'flatten', 'search': 'search', 'peak': 'search', 'searched': 'search',
            'fold': 'fold', 'check': 'check', 'pixel_start': 'check', 'pixel': 'check', 'verdict': 'verdict'}


class Stopped(Exception):
    pass


class Job:
    def __init__(self, label):
        self.key = uuid.uuid4().hex
        self.label = label
        self.status = 'running'           # running (also while waiting for its turn) / done / error / stopped
        self.waiting = True
        self.stage = 'download'
        self.stage_times = {'download': time.time()}
        self.log = []
        self.search = (0, 0, 0)            # (search number, periods tried, periods in all)
        self.rec = EX.Recorder()
        self.result = self.error = self.trace = None
        self.meta = None
        self.created = self.started = time.time()
        self.finished = None
        self._stop = False

    # ---- called from the analysis thread
    def progress(self, msg):
        self.log.append(msg)
        if self._stop:
            raise Stopped()

    def set_stage(self, st):
        if st and st != self.stage:
            self.stage = st
            self.stage_times.setdefault(st, time.time())

    def stage_event(self, name, **d):
        self.rec(name, **d)
        self.set_stage(STAGE_OF.get(name))
        if name == 'search':
            self.search = (d['k'], sum(len(p[0]) for p in d['parts']), d['n'])
        if self._stop:
            raise Stopped()

    @property
    def seconds(self):
        return (self.finished or time.time()) - self.started


_JOBS = {}
_LOCK = threading.Lock()


def _prune():
    now = time.time()
    with _LOCK:
        for k in [k for k, j in _JOBS.items() if j.finished and now - j.finished > KEEP_SECONDS]:
            _JOBS.pop(k, None)


def start(loader, args, scorer, pixel, label, cache=None):
    """Start an analysis in the background and return its Job at once.
    loader(*args) -> (segs, meta), as pipeline.load_star / pipeline.load_file. cache=(target, mission, pixel) stores a
    finished star run in the server's run cache (examples.store)."""
    _prune()
    job = Job(label)

    def work():
        got = False
        try:
            while not _SLOTS.acquire(timeout=1.0):     # wait for a free slot; Stop works while waiting
                if job._stop:
                    raise Stopped()
            got = True
            job.waiting = False
            job.started = time.time(); job.stage_times = {'download': job.started}
            job.progress('Reading the uploaded file ...' if loader is P.load_file else 'Downloading the light curve from NASA MAST ...')
            segs, meta = loader(*args)
            meta['_pixel'] = pixel
            job.meta = meta
            job.progress(f"Loaded {meta['target']} ({meta['mission'].upper()}, {meta['n_files']} file(s), {sum(len(s[0]) for s in segs):,} points)")
            for x in meta.get('notes', []):
                job.progress('  ' + x)
            job.rec.loaded(segs, meta)
            job.set_stage('clean')
            res = P.run(segs, meta, scorer, job.progress, stage=job.stage_event)
            if cache:
                EX.store(*cache, job.rec, res)
            job.result, job.status = res, 'done'
        except Stopped:
            job.status = 'stopped'
        except Exception as e:
            job.error, job.trace, job.status = e, traceback.format_exc(), 'error'
        finally:
            job.finished = time.time()
            if got:
                _SLOTS.release()

    with _LOCK:
        _JOBS[job.key] = job
    threading.Thread(target=work, name=f'transitvet-{label}', daemon=True).start()
    return job


def queue_position(job):
    """How many jobs are ahead of this waiting job (0 = next)."""
    with _LOCK:
        waiting = [j for j in _JOBS.values() if j.status == 'running' and j.waiting]
    waiting.sort(key=lambda j: j.created)
    return waiting.index(job) if job in waiting else 0


def get(key):
    with _LOCK:
        return _JOBS.get(key)


def stop(key):
    """Ask a job to stop at its next step (a thread cannot be killed mid-step)."""
    j = get(key)
    if j:
        j._stop = True


def forget(key):
    with _LOCK:
        _JOBS.pop(key, None)


def blob(job):
    """The finished job in the form examples.replay plays back."""
    return dict(target=job.label, events=job.rec.events, res=job.result, made=time.strftime('%Y-%m-%d'))
