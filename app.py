"""TransitVet dashboard.  Run:  streamlit run app.py"""
import gc, json, os, sys, io, time, zipfile
os.environ.setdefault('TV_LAZY_MODELS', '1')   # load only the networks a star needs (less memory, e.g. on Streamlit Cloud)
import numpy as np, pandas as pd, streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from transitvet import jobs as JOBS
from transitvet import pipeline as P, plots, extras as E, planner as PL, ui_theme as UI, live as LV, examples as EX, sonify, system_view, sensitivity as SENS, places as PLACES

st.set_page_config(page_title='TransitVet', page_icon='🪐', layout='wide')
st.markdown(UI.CSS, unsafe_allow_html=True)
st.session_state['_plans_tmp'] = []     # planner rows collected during this run only (the batch tab reads them)


with st.sidebar:
    st.header('Your telescope')
    st.caption('Used by the follow-up planner. Default: Coimbatore, India. Press "Update planner" after changing a value.')
    # a form: typing here does not rerun the page, so it can never interrupt an analysis that is running
    with st.form('site_form', border=False):
        SITE = dict(lat=st.number_input('Latitude (°N)', -90.0, 90.0, 10.94, 0.01, key='lat'),
                    lon=st.number_input('Longitude (°E)', -180.0, 180.0, 76.74, 0.01, key='lon'),
                    height_m=st.number_input('Height above sea (m)', 0.0, 5000.0, 450.0, 10.0, key='hgt'),
                    aperture_cm=st.number_input('Telescope aperture (cm)', 5.0, 400.0, 20.0, 1.0, key='ap'),
                    tz_hours=st.number_input('Time zone (hours from UTC)', -12.0, 14.0, 5.5, 0.5, key='tz'),
                    nights=int(st.slider('Nights ahead', 1, 60, 14, key='nights')))
        st.form_submit_button('Update planner', width='stretch')
    _where = st.cache_data(show_spinner=False)(PLACES.describe)(round(SITE['lat'], 2), round(SITE['lon'], 2))
    SITE['place'] = _where
    if _where:
        st.markdown(f"📍 **Your site:** {_where}")
        st.caption(f"Latitude {SITE['lat']:.2f}°, longitude {SITE['lon']:.2f}° · {SITE['aperture_cm']:.0f} cm telescope · "
                   f"next {SITE['nights']} nights · place names from GeoNames")
    st.caption('Planning estimates only: weather, the moon, comparison stars and your camera also matter.')
    st.header('Checks')
    PIXEL = st.checkbox('Pixel check (camera images)', value=True,
                        help='Downloads the Target Pixel Files (TESS: about 100 MB per sector, up to 3 sectors; Kepler: about 1 MB per quarter) '
                             'and makes difference images to see whether the dip comes from the target star or a neighbour.')
    st.header('Display')
    ANIMATE = st.checkbox('Step-by-step animation', value=True,
                          help='Plays an animated scene for every step (download, flatten, search, fold, checks, models), drawn from the '
                               "star's real data. It adds about a minute; untick it to see the results as soon as they are ready.")


UPLOAD_TYPES = ['fits', 'fit', 'gz', 'csv', 'txt', 'dat', 'tsv', 'tbl']


def _zip_member_ok(n):
    """A light-curve file inside a ZIP (not a folder, not the hidden '__MACOSX/._x' copies a Mac adds)."""
    b = n.rsplit('/', 1)[-1]
    return (not n.endswith('/') and not n.startswith('__MACOSX') and not b.startswith('.')
            and b.lower().endswith(('.fits', '.fit', '.fits.gz', '.csv', '.txt', '.dat', '.tsv', '.tbl')))


def _fail(msg):
    """Show a plain error, with the technical details folded away (copy them when reporting a problem)."""
    import traceback
    st.error(msg)
    with st.expander('Technical details (copy this if you report the problem)'):
        st.code(traceback.format_exc())


def plan_signal(res, r):
    """Observable dips of one signal from the site in the sidebar (empty list if no star position)."""
    stp = res.get('star') or {}
    if not all(np.isfinite(stp.get(k, np.nan)) for k in ('ra', 'dec')):
        return None, 'star position unknown (no TIC match)'
    if PL.never_visible(stp['dec'], SITE['lat']):
        return [], f"never above 30° from latitude {SITE['lat']:.1f}° (star declination {stp['dec']:.0f}°)"
    m = res['meta']['mission']; ft = r.get('fit') or {}
    per = ft['period'] if ft.get('fit_ok') else r['period']; t0 = (ft['t0'] if ft.get('fit_ok') else r['t0']) + E.TIME_OFFSET[m]
    err_h = 0.1 * r['duration'] / max(res['time_span_days'] / per, 1.0) * 24
    vmag = stp.get('vmag', np.nan)
    if not np.isfinite(vmag):
        vmag = stp.get('tmag', np.nan) + 0.5      # rough V from TESS magnitude
    ev = PL.plan(stp['ra'], stp['dec'], per, t0, r['duration'], err_h, r.get('depth_ppm', np.nan), vmag,
                 SITE['lat'], SITE['lon'], SITE['height_m'], SITE['aperture_cm'], SITE['nights'], SITE['tz_hours'])
    return ev, ''


@st.cache_resource(show_spinner='Loading models...')
def get_scorer():
    return P.Scorer()


def _show(fig, **kw):
    """Draw a matplotlib figure, then free it (Streamlit redraws on every click; open figures would pile up in memory)."""
    st.pyplot(fig, **kw); plots.plt.close(fig)


def analyse(loader, *args, cache=None):
    with st.status(f'Analysing {args[0]} ... watch each step below', expanded=True) as box:
        view = LV.LiveView(st, args[0], animate=ANIMATE)
        if loader is P.load_file:
            view.set('download', 'Reading your uploaded file.')
        with st.expander('Technical log', expanded=False):
            log = st.empty()
        lines = []
        def progress(msg):
            lines.append(msg); log.code('\n'.join(lines[-12:]))
        progress('Reading the uploaded file ...' if loader is P.load_file else 'Downloading the light curve from NASA MAST ...')
        segs, meta = loader(*args)
        meta['_pixel'] = PIXEL
        progress(f"Loaded {meta['target']} ({meta['mission'].upper()}, {meta['n_files']} file(s), {sum(len(s[0]) for s in segs):,} points)")
        if loader is P.load_file:
            notes = meta.get('notes', [])
            for x in notes:
                progress('  ' + x)
        rec = EX.Recorder() if cache else None
        view.loaded(segs, meta)
        if rec:
            rec.loaded(segs, meta)
        res = P.run(segs, meta, get_scorer(), progress, stage=EX.Tee(view, rec) if rec else view)
        if rec:
            EX.store(*cache, rec, res)
        box.update(label=f"{meta['target']}: {len(res['signals'])} signal(s) in {res['seconds']:.0f} s · open to replay the steps", state='complete', expanded=False)
    gc.collect()
    return res


def replay_saved(blob):
    """Example stars: replay a saved real run (see transitvet/examples.py) instead of re-downloading and re-searching."""
    tg = blob['target']
    with st.status(f'{tg}: replaying a saved run of the full analysis ...', expanded=True) as box:
        view = LV.LiveView(st, tg + ' · replay', animate=ANIMATE)
        res = EX.replay(view, blob)
        box.update(label=f"{tg}: {len(res['signals'])} signal(s) · {'earlier run on this server' if blob.get('cached') else 'saved run'} from {blob['made']} (took {blob['events'][-1][0]:.0f} s) · open to replay the steps",
                   state='complete', expanded=False)
    return res



def _detect_chance(res, open_=False):
    """'Chance we'd catch a planet like this', from this star's own noise and the injection-recovery curve."""
    rows = SENS.star_table(res)
    if not rows:
        return
    with st.expander('Chance we would catch a planet like this around this star', expanded=open_):
        tab = pd.DataFrame({f"{p:g}-day orbit": [next(x for x in rows if x['size'] == r and x['period'] == p) for r in SENS.SIZES]
                            for p in SENS.PERIODS}, index=[f"{r:g} Earth radii" for r in SENS.SIZES])
        show = tab.map(lambda x: x['note'] or ('under 1%' if x['p_found'] < 0.01 else f"{100 * x['p_found']:.0f}%"))
        st.dataframe(show, width='stretch')
        cv = SENS.load_curve() or {}
        bh = cv.get('by_host') or {}
        ph, fh = bh.get('planet host') or {}, bh.get('false-alarm host') or {}
        extra = (f" Being found is not the same as being called a candidate: in the test, {ph.get('candidate', 0)} of {ph.get('found', 0)} "
                 f"found fake planets on stars with a known planet were called candidates, but only {fh.get('candidate', 0)} of "
                 f"{fh.get('found', 0)} on stars whose own signal was a false alarm.") if ph and fh else ''
        st.caption('Chance that the search finds such a planet, read from our injection-recovery test (fake planets added to real '
                   'held-out stars, whole pipeline run) at this star\'s own noise level and number of points. An estimate for planning: '
                   'it assumes a circular orbit and even coverage.' + extra)

def show_result(res, key):
    scorer = get_scorer()
    m = res['meta']
    st.subheader(f"{m['target']}  ·  {m['mission'].upper()}")
    st.caption(f"{res['n_points']:,} points over {res['time_span_days']:.0f} days · analysed in {res['seconds']:.0f} s · source: {m['source']}")
    if m.get('notes') is not None:     # an uploaded file: say how it was read
        st.caption('How the file was read: ' + '; '.join(m['notes']) + '.')
        if not m['target'].upper().startswith(('KIC', 'TIC')):
            st.warning('No star number (KIC or TIC) was given, so the star\'s size, crowding, neighbours and catalogue match are missing. '
                       'The scores lean on these, TESS ones most of all (pi Mensae c scores 0.95 with its TIC number and 0.12 without). '
                       'Type the star number above the Analyse file button, or put it in the file name, and run again.')
    stp = res.get('star') or {}
    if m['target'].upper().startswith(('KIC', 'TIC')) and not stp and res['signals']:
        st.warning('NASA MAST did not answer the star lookup just now, so star size and crowding are missing and the scores can '
                   'differ from a normal run. Run it again in a minute.')
    if stp:
        fmt = lambda v, f, u='': (format(v, f) + u) if v == v else 'unknown'
        st.caption(f"Star (TIC {stp.get('tic')}): radius {fmt(stp.get('star_rad', float('nan')), '.2f', ' Sun')} · "
                   f"temperature {fmt(stp.get('star_teff', float('nan')), '.0f', ' K')} · "
                   f"light from neighbours {fmt(100 * stp.get('contratio', float('nan')), '.1f', '%')} (TESS Input Catalog)")
    if not res['signals']:
        st.info('No repeating dip strong enough was found (BLS signal-to-noise below 7.1).')
        _show(plots.lightcurve_figure(res)); _detect_chance(res, open_=True); return None
    table = P.summary_table(res)
    c = st.columns(3)
    for col, v in zip(c, ['candidate', 'uncertain', 'false alarm']):
        col.metric({'candidate': 'Candidates', 'uncertain': 'Uncertain', 'false alarm': 'False alarms'}[v], int((table.verdict == v).sum()))
    cols = ['signal', 'verdict', 'trust_check_95', 'star_aware_check_95', 'star_blind_score', 'p_main', 'catalogue', 'catalogue_name', 'period_days', 'planet_size_earth_radii',
            'duration_hours', 'depth_ppm', 'nasa_exominer_pp', 'p_gradient_boosting', 'p_cnn', 'p_mamba', 'p_transformer', 'light_shift_sigma',
            'source_offset_arcsec', 'pixel_offset_arcsec', 'pixel_sigma', 'flags']
    cols = [k for k in cols if k in table and not (k.startswith('p_') and table[k].isna().all())]   # only the models this model set uses
    lines = []
    for i, r in enumerate(res['signals'], 1):
        tr = (r.get('triage') or {}).get('call')
        ts = r.get('triage_star') or {}
        say = {'candidate': 'looks like a **planet candidate**', 'uncertain': 'is **uncertain**', 'false alarm': 'looks like a **false alarm**'}[r['verdict']]
        nm = (r.get('known') or {}).get('name')
        lines.append(f"- Signal {i} ({r['period']:.2f}-day orbit{', ' + nm if nm else ''}) {say}: score {r['scores'][r['main_model']]:.2f}"
                     + (f", 95% check{' (star-aware, ' + r['triage']['group'] + ' star)' if (r.get('triage') or {}).get('group') else ''} says *{tr}*" if tr else '') + (f" (star-aware check for a {ts['group']} star: *{ts['call']}*)" if ts.get('call') else '') + (f"; star-blind second opinion {r['star_blind']:.2f}" if r.get('star_blind') is not None else '') + (f". Main warning: {r['flags'][0]}" if r['flags'] and r['verdict'] != 'candidate' else '') + '.')
    st.markdown('**In short**\n' + '\n'.join(lines))
    st.caption('A score is the models\' estimate, calibrated so 0.8 means about 8 in 10 such signals were planet candidates. '
               '"Candidate" means worth following up, not a confirmed planet.')
    with st.expander('Table of all signals', expanded=False):
        st.dataframe(table[cols], hide_index=True, width='stretch')
    if len(res['signals']) > 1:
        sv = system_view.page(res)
        if sv:
            st.markdown('**The system from above**')
            LV.html_frame(sv, 400)
    _show(plots.lightcurve_figure(res))
    _detect_chance(res)
    for i, r in enumerate(res['signals'], 1):
        with st.expander(f"Signal {i}: {r['verdict'].upper()} · period {r['period']:.4f} d · depth {r['depth_ppm']:.0f} ppm", expanded=i == 1):
            kn = r.get('known', {})
            msg = f"**Official lists ({E.CATALOG_DATE}):** {kn.get('status', 'not checked')}" + (f" · {kn['name']} ({kn['disposition']})" if kn.get('name') else '')
            (st.success if 'known planet' in kn.get('status', '') else st.warning if 'false positive' in kn.get('status', '') else st.info)(msg)
            exm = r.get('exominer')
            if exm:
                if exm.get('score') == exm.get('score'):
                    st.write(f"**NASA ExoMiner++ second opinion** (published catalogue, TESS sectors 1-67): score **{exm['score']:.2f}** "
                             f"(longest NASA pipeline run {exm['best_run']}; {exm['n_runs']} run(s) range {exm['score_range']}); NASA label: {exm['nasa_label']}"
                             + (f"; {exm['note']}" if exm['note'] else '') + '. Not used in our score.')
                else:
                    st.caption('NASA ExoMiner++: ' + exm['note'])
            _show(plots.signal_figure(r, i))
            try:
                st.markdown('**Hear it**: three orbits as sound, brightness sets the pitch, so each dip is a short drop.')
                st.audio(sonify.tone(r['global_astronet']), format='audio/wav')
            except Exception:
                pass
            s = r['scores']
            st.write(f"Chance of being a planet candidate (calibrated): **{P.MODEL_NAMES[r['main_model']]} {s[r['main_model']]:.2f}** "
                     f"(main model for {m['mission'].upper()}) · " + ' · '.join(f"{P.MODEL_NAMES[k]} {v:.2f}" for k, v in s.items() if k != r['main_model']))
            c1, c2 = st.columns([3, 2])
            icon = {'pass': '✅ looks like a planet', 'warn': '⚠️ points to a false alarm', 'n/a': '➖ could not check'}
            c1.markdown('**Report card**')
            c1.dataframe(pd.DataFrame([dict(check=a, found=b, result=icon[c]) for a, b, c in P.report_card(r)]),
                         hide_index=True, width='stretch')
            ft = r.get('fit') or {}
            if ft.get('fit_ok'):
                c2.markdown('**Transit fit**')
                c2.write(f"Period {ft['period']:.5f} ± {ft['period_err']:.5f} d  \nSize ratio {ft['rp_rs']:.3f} ± {ft['rp_rs_err']:.3f}"
                         + (f"  \nPlanet size {ft['planet_radius_re']:.1f} ± {ft['planet_radius_err']:.1f} Earth radii" if 'planet_radius_re' in ft else ''))
            c2.markdown('**Next dips (UTC, rough)**')
            c2.dataframe(pd.DataFrame(r.get('next_dips', [])), hide_index=True, width='stretch')
            pf = plots.pixel_figure(r)
            if pf is not None:
                st.markdown('**Where does the dip come from?** (difference imaging)')
                _show(pf, width='content')
                src = r.get('px_source') or {}
                if src.get('tic'):
                    st.caption(f"Closest catalogue star to the dip's source: TIC {src['tic']} (TESS magnitude {src['tmag']:.1f}), "
                               f"{src['sep_from_target_arcsec']:.0f} arcsec from the target.")
            for fl in r['flags']:
                st.warning(fl)
            try:
                card = plots.share_card(m['target'], m['mission'], r, i, P.report_card(r))
                st.download_button('Share this result (image)', card, f"transitvet_{m['target'].replace(' ', '_')}_signal{i}.png",
                                   mime='image/png', key=f'card{key}{i}', on_click='ignore')
            except Exception as e:
                st.caption(f'Share image unavailable: {e}')
            if r['verdict'] != 'false alarm':
                st.markdown(f"**Can you observe the next dips?** ({SITE['aperture_cm']:.0f} cm telescope{', ' + SITE['place'] if SITE.get('place') else ''}, next {SITE['nights']} nights)")
                try:
                    ev, why = plan_signal(res, r)
                    if ev is None or not ev:
                        st.caption(why or 'No predicted dips in this window.')
                    else:
                        d = pd.DataFrame(ev)
                        good = d[d.observable]
                        if good.empty:
                            st.caption('No dip in this window happens at night with the star high enough. Try more nights.')
                        else:
                            st.dataframe(good[['mid_local', 'start_local', 'end_local', 'min_altitude', 'snr', 'rating', 'timing_err_min']].rename(columns={
                                'mid_local': 'dip middle (local)', 'start_local': 'start watching', 'end_local': 'stop',
                                'min_altitude': 'lowest altitude (°)', 'snr': 'expected SNR', 'rating': 'detectable?', 'timing_err_min': 'timing ± (min)'}),
                                hide_index=True, width='stretch')
                            g2 = good.assign(target=res['meta']['target'], signal=i, verdict=r['verdict'], period_days=round(r['period'], 4))
                            st.session_state.setdefault('_plans_tmp', []).append(
                                g2[['target', 'signal', 'verdict', 'period_days', 'mid_local', 'start_local', 'end_local', 'min_altitude', 'snr', 'rating']])
                except Exception as e:
                    st.caption(f'Planner unavailable: {e}')
    man = P.manifest(res, scorer)
    d1, d2 = st.columns(2)
    d1.download_button('Download table (CSV)', table.to_csv(index=False), f"transitvet_{m['target'].replace(' ', '_')}.csv", key=f'csv{key}', on_click='ignore')
    d2.download_button('Download run manifest (JSON)', json.dumps(man, indent=1, default=str), f"transitvet_{m['target'].replace(' ', '_')}_manifest.json", key=f'man{key}', on_click='ignore')
    return table


st.markdown(UI.HERO, unsafe_allow_html=True)
tab1, tab5, tab4, tab2, tab3 = st.tabs(['One star', 'New candidates we found', 'Open TESS candidates', 'Batch', 'About the models'])

EXAMPLES = [('TIC 1333933', 'Known hot Jupiter (TOI-7719.01)', 'saved run, ~1 min walkthrough'),
            ('TIC 184952758', 'A dip that comes from a nearby star', 'saved run, ~1 min walkthrough'),
            ('TIC 261136679', 'Pi Mensae: a small planet, 7 years of data', 'saved run, ~1 min walkthrough'),
            ('KIC 11442793', 'Kepler-90: a star with many planets', 'saved run, ~1 min walkthrough'),
            ('KIC 8394721', 'Kepler-79: planets that tug on each other (timing variations)', 'saved run, ~1 min walkthrough'),
            ('KIC 6182849', 'False alarm: deep dip plus a second eclipse (Kepler)', 'saved run, ~1 min walkthrough'),
            ('TIC 176831592', 'False alarm: dip plus a second eclipse (TESS, TOI-463)', 'saved run, ~1 min walkthrough'),
            ('TIC 219508169', 'Still open: TOI-2016.01, top of our ranked list', 'saved run, ~1 min walkthrough'),
            ('TIC 147923561', 'Still open: TOI-5715.01, about 1.3 Earth sizes', 'saved run, ~1 min walkthrough')]


# ---- analyses run in the background (transitvet/jobs.py), so a page re-run or a reconnect never restarts them
def _start_bg(slot, loader, args, label, cache=None):
    _drop_bg(slot)
    j = JOBS.start(loader, args, get_scorer(), PIXEL, label, cache=cache)
    st.session_state[f'_bg_{slot}'] = j.key
    st.query_params[f'job_{slot}'] = j.key      # a reload of the page (new session) finds the job again
    for k in (f'res_{slot}', f'_err_{slot}', f'_replay_{slot}'):
        st.session_state.pop(k, None)


def _drop_bg(slot):
    st.query_params.pop(f'job_{slot}', None)
    k = st.session_state.pop(f'_bg_{slot}', None)
    if k:
        JOBS.stop(k); JOBS.forget(k)


def _stop_bg(slot):
    _drop_bg(slot)
    st.session_state[f'_stopped_{slot}'] = True


@st.fragment(run_every=2.0)
def _bg_progress(key):
    """Redrawn every 2 s while the job runs; when it ends, the whole page re-runs once to show the result."""
    j = JOBS.get(key)
    if j is None or j.status != 'running':
        st.rerun()
    if j.waiting:
        n = JOBS.queue_position(j)
        st.info(f"**{j.label}** is waiting its turn: the server runs one analysis at a time so it never runs out of memory. "
                f"{'It starts next' if n == 0 else f'{n} other analysis(es) are ahead of it'} (waiting {time.time() - j.created:.0f} s). "
                'You can leave this tab open; it starts by itself.')
        return
    done_at = j.stage_times
    order = [k for k, _, _ in LV.STAGES]
    cur = order.index(j.stage) if j.stage in order else 0
    cells = []
    for i, (k, name, what) in enumerate(LV.STAGES):
        if i < cur:
            nxt = next((done_at[o] for o in order[i + 1:] if o in done_at), None)
            took = f" {nxt - done_at[k]:.0f} s" if (nxt and k in done_at) else ''
            cells.append(f"✅ **{name}**{took}")
        elif i == cur:
            extra = ''
            if k == 'search' and j.search[2]:
                extra = f" · search {j.search[0] + 1}: {100 * j.search[1] / j.search[2]:.0f}% of orbits tried"
            cells.append(f"⏳ **{name}** (running {time.time() - done_at.get(k, j.started):.0f} s{extra})")
        else:
            cells.append(f"○ {name}")
    st.markdown(f"**Analysing {j.label}** · {j.seconds:.0f} s so far\n\n" + ' → '.join(cells))
    st.code('\n'.join(j.log[-10:]) or '...', language=None)
    st.caption('This runs on the server by itself: touching other controls, a short network drop or the page reconnecting does '
               'not restart it. Keep this tab open; the result and a step-by-step replay appear here when it is done.')


def _bg_panel(slot):
    """While a background job runs: Stop button + live progress; True. When it has ended: keep its result
    (or error) in the session and return False."""
    key = st.session_state.get(f'_bg_{slot}')
    if not key and JOBS.get(st.query_params.get(f'job_{slot}', '')):   # the page was reloaded while a job ran
        key = st.session_state[f'_bg_{slot}'] = st.query_params.get(f'job_{slot}')
    if not key:
        return False
    j = JOBS.get(key)
    if j is None:          # the server restarted (new deployment, out of memory): the job is gone
        st.session_state.pop(f'_bg_{slot}', None); st.query_params.pop(f'job_{slot}', None)
        st.warning('The server restarted, so this analysis was lost. Please start it again.')
        return False
    if j.status == 'running':
        st.button(f'⏹ Stop analysing {j.label}', key=f'stop_{slot}', on_click=_stop_bg, args=(slot,),
                  help='Stops this analysis at its next step.')
        _bg_progress(key)
        return True
    st.session_state.pop(f'_bg_{slot}', None); st.query_params.pop(f'job_{slot}', None); JOBS.forget(key)
    if j.status == 'done':
        st.session_state[f'res_{slot}'] = j.result
        st.session_state[f'_replay_{slot}'] = JOBS.blob(j)
    elif j.status == 'error':
        st.session_state[f'_err_{slot}'] = (f'Could not analyse {j.label}: {j.error}', j.trace)
    gc.collect()
    return False


def _bg_show_end(slot, hint=''):
    """After a job: its error (until the next run), or a one-time step-by-step replay of the finished run."""
    err = st.session_state.get(f'_err_{slot}')
    if err:
        st.error(err[0] + hint)
        with st.expander('Technical details (copy this if you report the problem)'):
            st.code(err[1])
    blob = st.session_state.pop(f'_replay_{slot}', None)
    if blob and blob.get('events'):
        res = blob['res']
        with st.status(f"{blob['target']}: replaying the finished analysis step by step ...", expanded=True) as box:
            view = LV.LiveView(st, blob['target'], animate=ANIMATE)
            try:
                EX.replay(view, blob, seconds=10.0)
            except Exception:
                pass          # the replay is only a display; the result is already kept
            box.update(label=f"{blob['target']}: {len(res['signals'])} signal(s) in {res['seconds']:.0f} s · open to see the steps",
                       state='complete', expanded=False)


def _pick(t):
    st.session_state['target'] = t
    st.session_state['_go'] = True


def _back_one():
    _drop_bg('one')
    for k in ('res_one', 'res_saved', '_go', '_err_one', '_replay_one'):
        st.session_state.pop(k, None)
    st.session_state['target'] = ''


# a link like https://transitvet.streamlit.app/?star=TIC+219508169 opens that star at once (used by the website's candidate list)
_qs = st.query_params.get('star')
if _qs and st.session_state.get('_qs_done') != _qs:
    _qs = ' '.join(_qs.replace('+', ' ').split())[:40]
    if _qs.upper().startswith(('TIC ', 'KIC ')) and _qs.split()[-1].isdigit():
        st.session_state['_qs_done'] = st.query_params.get('star')
        _pick(_qs.upper())

with tab1:
    c1, c2, c3 = st.columns([3, 1, 1], vertical_alignment='bottom')
    target = c1.text_input('Star', placeholder='e.g. TIC 1333933 or KIC 11442793', key='target')
    mission = c2.selectbox('Mission', ['auto', 'kepler', 'tess'])
    go = c3.button('Analyse', type='primary', width='stretch') or st.session_state.pop('_go', False)

    def _examples():
        ex = st.columns(5) + st.columns(4)
        for col, (tid, what, dur) in zip(ex, EXAMPLES):
            col.button(f'{tid}', key=f'ex_{tid}', help=f'{what} ({dur})', on_click=_pick, args=(tid,), width='stretch')
            col.caption(f'{what} · {dur}')
    if go and target:
        tgt, mis, live = ' '.join(target.split()), None if mission == 'auto' else mission, st.session_state.pop('_live', False)
        _drop_bg('one')
        for k in ('res_one', '_err_one', '_replay_one'):
            st.session_state.pop(k, None)
        blob = None if live else (EX.saved(tgt) if mis is None else None) or EX.cached(tgt, mis, PIXEL)
        st.session_state['res_saved'] = (blob['made'], bool(blob.get('cached'))) if blob else None
        if blob:          # a saved or earlier run: replay it (about 16 s) instead of running it again
            st.session_state['res_one'] = blob['res']; st.session_state['_replay_one'] = dict(blob, target=tgt)
        else:
            _start_bg('one', P.load_star, (tgt, mis), tgt, cache=(tgt, mis, PIXEL))
    if st.session_state.pop('_stopped_one', None):
        st.info('Analysis stopped. Pick another star, or press Analyse to start again.')
    busy = bool(st.session_state.get('_bg_one')) or bool(JOBS.get(st.query_params.get('job_one', '')))
    if 'res_one' not in st.session_state and not busy and not st.session_state.get('_err_one'):
        st.markdown(UI.WELCOME, unsafe_allow_html=True)
        st.caption('Try an example:')
        _examples()
    nav = st.empty()       # filled below once a result is on screen
    area_one = st.empty()  # one slot for the running analysis AND the result: a new run replaces the old result at once
    with area_one.container():
        if not _bg_panel('one'):
            _bg_show_end('one', '. Check the ID (KIC or TIC number) and your internet connection.')
        if 'res_one' in st.session_state:
            # a result is on screen: go back to the start page, or open another example star straight away
            with nav.container():
                b1, b2 = st.columns([1, 4], vertical_alignment='top')
                b1.button('← Back to start', key='back_one', on_click=_back_one, width='stretch')
                with b2.expander('Try another example star', expanded=False):
                    _examples()
        if 'res_one' in st.session_state:          # kept across reruns, so the result stays while you use other controls
            if st.session_state.get('res_saved'):
                a, b = st.columns([4, 1], vertical_alignment='center')
                made, was_cached = st.session_state['res_saved']
                a.caption((f"Someone analysed this star on this server earlier ({made}), so it opened from that run. " if was_cached else
                           f"This example opened from a saved run of the full analysis ({made}), so you don't wait. ") + 'Same code and models as a live run.')
                b.button('Run it live', key='run_live', on_click=lambda: st.session_state.update(_live=True, _go=True), width='stretch')
            try:
                show_result(st.session_state['res_one'], 'one')
            except Exception as e:
                _fail(f'Could not show the result: {e}')
    st.divider()
    up = st.file_uploader('...or upload one light-curve file (Kepler/TESS FITS, or CSV / TXT with time and flux columns)',
                          type=UPLOAD_TYPES, key='one_up')
    up_m = st.selectbox('Mission of the uploaded file (auto works it out; a KIC or TIC number in the file name sets it for you)',
                        ['auto', 'kepler', 'tess'], key='one_m')
    up_id = st.text_input('Star number of the file (optional, e.g. TIC 261136679; needed only if the file name has none)', key='one_id',
                          help='The models use the star\'s size, crowding and neighbours. Without the star number they are missing, '
                               'and TESS scores in particular get much less reliable.')
    if up is not None and st.button('Analyse file'):
        _start_bg('file', P.load_file, (up.name, up.getvalue(), None if up_m == 'auto' else up_m, up_id.strip() or None), up.name)
    if st.session_state.pop('_stopped_file', None):
        st.info('Analysis of the file stopped.')
    area_file = st.empty()
    with area_file.container():
        if not _bg_panel('file'):
            _bg_show_end('file')
        if 'res_file' in st.session_state:         # kept across reruns, like the star result above
            try:
                show_result(st.session_state['res_file'], 'file')
            except Exception as e:
                _fail(f'Could not show the result: {e}')
            st.button('Clear this result', key='clear_file', on_click=lambda: [st.session_state.pop(k, None) for k in ('res_file', '_err_file')])

with tab2:
    st.write('Analyse many stars at once: paste star IDs (one per line), or upload several light-curve files or a ZIP of them.')
    ids = st.text_area('Star IDs', placeholder='KIC 11442793\nKIC 8462852\nTIC 261136679')
    files = st.file_uploader('Light-curve files', type=UPLOAD_TYPES + ['zip'], accept_multiple_files=True, key='batch_up')
    b_m = st.selectbox('Mission for CSV / TXT files (auto works it out from each file)', ['auto', 'kepler', 'tess'], key='b_m')
    b_m = None if b_m == 'auto' else b_m
    if st.button('Run batch', type='primary'):
        jobs = [(P.load_star, (x.strip(), None)) for x in ids.splitlines() if x.strip()]
        for f in files or []:
            if f.name.lower().endswith('.zip'):
                with zipfile.ZipFile(io.BytesIO(f.getvalue())) as z:
                    jobs += [(P.load_file, (n, z.read(n), b_m)) for n in z.namelist() if _zip_member_ok(n)]
            else:
                jobs.append((P.load_file, (f.name, f.getvalue(), b_m)))
        tables, bar = [], st.progress(0.0)
        st.session_state['_plans_tmp'] = []
        for k, (fn, args) in enumerate(jobs):
            name = args[0]
            try:
                with st.expander(f'{name}', expanded=False):
                    t = show_result(analyse(fn, *args), f'b{k}')
                if t is not None:
                    tables.append(t)
            except Exception as e:
                _fail(f'{name}: {e}')
            bar.progress((k + 1) / max(len(jobs), 1))
        if tables:
            allt = pd.concat(tables).sort_values('p_main', ascending=False)
            st.session_state['batch_table'] = allt
            st.session_state['batch_plans'] = list(st.session_state.get('_plans_tmp', []))
    if 'batch_table' in st.session_state:
        allt = st.session_state['batch_table']
        st.subheader('All signals, ranked by score')
        if st.checkbox('Show only candidates that are not in the official lists (the ones worth a closer look)'):
            allt = allt[(allt.verdict == 'candidate') & allt.catalogue.str.startswith('not in')]
        st.dataframe(allt, hide_index=True, width='stretch')
        plans = st.session_state.get('batch_plans', [])
        if plans:
            st.subheader('Observing plan: dips you can catch')
            pl = pd.concat(plans).sort_values(['mid_local'])
            st.caption(f"From latitude {SITE['lat']:.2f}, longitude {SITE['lon']:.2f} ({SITE.get('place') or 'your site'}), {SITE['aperture_cm']:.0f} cm telescope. Sorted by date; 'clear' dips first are the best targets.")
            st.dataframe(pl, hide_index=True, width='stretch')
        st.download_button('Download ranked table (CSV)', allt.to_csv(index=False), 'transitvet_batch.csv', on_click='ignore')

with tab5:
    _here5 = os.path.dirname(__file__)
    _bs = os.path.join(_here5, 'validation', 'blind_search')
    st.markdown('**13 new transit candidates found by TransitVet in a blind search of 760 bright TESS stars that already host a planet.** '
                'Each repeating dip was found by this same pipeline, then measured again in three separately processed versions of the '
                'TESS data (SPOC, QLP, TESS-SPOC) with the known planets masked, and fitted with a transit model. To the best of our '
                'knowledge none is in the TOI list, the ExoFOP community list or the NASA Exoplanet Archive (checked 9 December 2026). '
                'They are **candidates, not confirmed planets**: a nearby eclipsing binary star is not ruled out, and confirmation needs '
                'telescope follow-up.')
    try:
        nc = pd.read_csv(os.path.join(_bs, 'TransitVet_CTOI_table.csv'), dtype={'TIC': str})
    except OSError:
        nc = None
    if nc is not None:
        k5 = st.columns(4)
        k5[0].metric('Stars searched', '760'); k5[1].metric('New candidates', f'{len(nc)}')
        k5[2].metric('Strong', f"{int((nc.Grade == 'strong').sum())}"); k5[3].metric('Smaller than 2 Earth sizes', f"{int((nc.Radius_Earth_approx.astype(float) < 2).sum())}")
        g = st.selectbox('Show', ['All', 'strong', 'moderate', 'weak'], key='nc_grade')
        v5 = nc if g == 'All' else nc[nc.Grade == g]
        v5 = v5.assign(analyse='https://transitvet.streamlit.app/?star=TIC+' + v5.TIC)
        st.dataframe(v5[['Star', 'analyse', 'Grade', 'Period_days', 'Period_err_days', 'Epoch_BJD_TDB', 'Depth_ppm', 'Depth_err_ppm',
                         'Duration_hours', 'Radius_Earth_approx', 'Transits_fitted', 'Next_transits', 'Note']],
                     hide_index=True, width='stretch', height=420,
                     column_config={'analyse': st.column_config.LinkColumn('TIC (click to analyse live)', display_text=r'TIC\+(\d+)'),
                                    'Period_days': st.column_config.NumberColumn('orbit (days)', format='%.6f'), 'Period_err_days': st.column_config.NumberColumn('± (days)', format='%.6f'),
                                    'Epoch_BJD_TDB': st.column_config.NumberColumn('mid-transit (BJD)', format='%.4f'),
                                    'Depth_ppm': 'depth (ppm)', 'Depth_err_ppm': '± (ppm)', 'Duration_hours': 'duration (h)',
                                    'Radius_Earth_approx': 'size (Earth = 1)', 'Transits_fitted': 'transits', 'Next_transits': 'next predicted transits (UTC)'})
        st.caption('Click a TIC number to run the full analysis on that star yourself (opens in a new tab); the new signal appears next to the '
                   'known planets. WASP-166 and KELT-11 have uncertain periods (81.05 d and 357.4 d are also possible). Every check is in '
                   'validation/blind_search/ (vetted.json) in the repository.')
        pick = st.selectbox('See the light curve of one candidate', [f"{r.Star}, {float(r.Period_days):.3f} d ({r.Grade})" for r in nc.itertuples()], key='nc_pick')
        r5 = nc.iloc[[f"{r.Star}, {float(r.Period_days):.3f} d ({r.Grade})" for r in nc.itertuples()].index(pick)]
        fn = os.path.join(_bs, 'fit_figures', f"TransitVet_{r5.Star.replace(' ', '-')}_P{float(r5.Period_days):.3f}.png")
        if os.path.exists(fn):
            st.image(fn, caption='Real TESS data folded at the candidate period (grey: 2-minute points, black: binned), with the fitted transit (red).')
        st.write(f"**Next predicted transits:** {r5.Next_transits}")
        st.caption(r5.Note)
        with open(os.path.join(_bs, 'TransitVet_CTOI_table.csv'), 'rb') as fh:
            st.download_button('Download the table (CSV)', fh.read(), 'TransitVet_new_candidates.csv', 'text/csv')

with tab4:
    st.markdown('**4,408 TESS signals that are still open on ExoFOP, scored with these models.** They are candidates for follow-up, not '
                'confirmed planets. Click a TIC number to analyse that star (opens in a new tab).')
    _here = os.path.dirname(__file__)
    try:
        cand = pd.read_csv(os.path.join(_here, 'validation', 'unlabelled_tess_scores.csv'))
    except OSError:
        cand = None
    if cand is not None:
        strong = (cand.verdict == 'candidate') & (cand.check_95 == 'keep')
        k = st.columns(4)
        k[0].metric('Open signals scored', f'{len(cand):,}'); k[1].metric('Strong candidates', f'{int(strong.sum()):,}')
        k[2].metric('Strong and under 4 Earth sizes', f'{int((strong & (cand.planet_radius_re < 4)).sum()):,}'); k[3].metric('Look like false alarms', f'{int((cand.verdict == "false alarm").sum()):,}')
        f1, f2, f3 = st.columns([2, 2, 3])
        show = f1.selectbox('Show', ['Strong candidates', 'Small strong candidates (under 4 Earth sizes)', 'Needs a person', 'All'], key='cand_show')
        q = f3.text_input('Search a TOI or TIC number', key='cand_q').strip().upper().replace('TOI', '').replace('TIC', '').strip(' -')
        rmax = f2.slider('Longest orbit (days)', 1, int(np.ceil(cand.period_days.max())), int(np.ceil(cand.period_days.max())), key='cand_p')
        v = cand[cand.period_days <= rmax]
        if show.startswith('Strong'):
            v = v[(v.verdict == 'candidate') & (v.check_95 == 'keep')]
        if show.startswith('Small'):
            v = v[v.planet_radius_re < 4]
        if show == 'Needs a person':
            v = v[v.check_95 == 'needs a human']
        if q:
            v = v[v.toi.map(lambda x: f'{x:.2f}').str.startswith(q) | v.tic.astype(str).str.startswith(q)]
        v = v.assign(analyse='https://transitvet.streamlit.app/?star=TIC+' + v.tic.astype(str))
        st.dataframe(v[['toi', 'analyse', 'exofop_disp', 'period_days', 'planet_radius_re', 'n_dips', 'score', 'verdict', 'check_95', 'exominer', 'notes']],
                     hide_index=True, width='stretch', height=460,
                     column_config={'analyse': st.column_config.LinkColumn('TIC (click to analyse)', display_text=r'TIC\+(\d+)'),
                                    'score': st.column_config.ProgressColumn('score', min_value=0, max_value=1, format='%.3f'), 'toi': st.column_config.NumberColumn('TOI', format='%.2f'),
                                    'exofop_disp': 'ExoFOP', 'period_days': st.column_config.NumberColumn('orbit (days)', format='%.3f'), 'n_dips': 'dips',
                                    'check_95': '95% check',
                                    'planet_radius_re': st.column_config.NumberColumn('size (Earth = 1)', format='%.1f'),
                                    'exominer': st.column_config.NumberColumn('NASA ExoMiner++', format='%.2f')})
        st.caption(f'{len(v):,} shown. Scored on 17 Nov 2026 with the TESS models (labels we trained on date from 1 Nov 2026). Full method: validation/UNLABELLED_TESS.md.')
        try:
            F = json.load(open(os.path.join(_here, 'docs', 'forward.json')))
            st.markdown(f"**Forward check: were we right?** Every Monday a script compares these frozen calls with NASA's latest TOI list. "
                        f"As of {F['checked']}, {F['resolved']} of {F['scored']:,} have been resolved (too few to judge yet).")
            st.dataframe(pd.DataFrame([dict(our_call=k2, resolved=x['n'], now_planets=x['planets'], now_false_alarms=x['false_alarms']) for k2, x in F['summary'].items()]),
                         hide_index=True)
        except (OSError, ValueError, KeyError):
            pass

with tab3:
    st.markdown("""
**What happens to each star**
1. Light curve from NASA's MAST archive (Kepler long cadence, or TESS 2-minute data averaged to 30 minutes).
2. Slow brightness changes removed (biweight filter for the search; a spline fit, the standard Kepler method, for the model inputs).
3. Box Least Squares search for repeating dips (up to 5 per star, orbits up to 500 days with at least 3 dips, signal-to-noise at least 7.1).
4. Each dip folded into a whole-orbit view and a zoomed view, plus check numbers (odd/even dips, dip at half phase, shape).
5. New checks: does the star's light move on the camera during the dip (light-position check)? How big is the object, given the
   star's size from the TESS Input Catalog? How much light comes from neighbouring stars? For TESS stars, Gaia DR3 adds the star's
   own wobble (RUWE), image-shape scores, Gaia's non-single-star flag and velocity scatter (signs of a hidden companion) and its neighbours within 42 arcsec.
6. Three models score it (gradient boosting with all check numbers, a Mamba-2 state-space model, and a Transformer), and a **combined score** joins them.
   Scores are calibrated on validation stars, so 0.8 means "about 80% of such signals were planet candidates".
7. A transit model is fitted for a sharper period, the planet size with an error bar, and the dip shape.
8. Each signal is matched against the official Kepler (KOI) and TESS (TOI) lists, for display only (never used in the score).
9. For TESS signals, NASA's ExoMiner++ score is shown as a second opinion when the signal is in its published catalogue
   (TESS 2-min data, sectors 1-67; Valizadegan, Martinho et al. 2025). On our 542 shared test signals: ExoMiner++ PR-AUC 0.973,
   TransitVet 0.968 (difference within the uncertainty); the average of the two: 0.982.
10. **Trust check**: conformal prediction turns the combined score into keep / drop / needs a human, with a guarantee
   that about 95% of real planets are never dropped. For TESS the planet side is star-aware (cool, mid, hot stars) and calibrated on
   cross-fitted scores: the whole model stack was refitted 5 times so that all 1,502 training and validation signals could calibrate it
   (47 hot-star planets instead of 5). The false-alarm side uses cross-conformal calibration over 5 folds of validation stars.
   Test stars: TESS 98.3% of planets kept (hot stars 93.2%, was 84.1%), 95.9% of false alarms, 262 of 1,000 sent to a person;
   Kepler keeps the split check (96.3%). If this call and the score disagree, it says 'needs a human'.
   A second **star-aware check** is shown next to it: the same 95% rule, calibrated separately for cool (below 5,500 K), mid and hot
   (6,500 K and above) host stars, because one shared rule kept fewer than 95% of planets on hot TESS stars in our test (88.6%).
   Where a star group has too few calibration examples, that check says 'needs a human' instead of guessing.
   For TESS, a **star-blind second opinion** is also shown: the same three models retrained with counterfactual twins (each training
   star given the same dip twice, once planet-shaped and once binary-shaped), so the score follows the dip, not the host star. On test stars it kept
   57% of found injected planets on false-alarm host stars against 38% for the main score; its PR-AUC on real test signals is 0.938 (main score 0.950).
11. **Pixel check** (difference images): which camera pixels get darker during the dip? On TESS, a dip coming from more than
   10 arcsec away (over 5 sigma) raises a warning and turns a candidate into 'uncertain' (test stars: 25% of false alarms flagged, 3.5% of planets).
12. **Follow-up planner**: for your site and telescope (sidebar), the next dips that are at night with the star above 30 degrees,
   and the expected signal-to-noise (clear / marginal / too faint).
13. **Dip timing**: each dip is timed; if the dips do not keep a regular clock (often other planets pulling), the report card says so. Display only.
14. **Single dips look alike**: for signals with 6 dips or fewer, at least 3 single dips must look like the typical one, or a candidate becomes uncertain.
15. **Extras**: a top-down view of the system (orbit sizes to scale with each other) and the dip played as sound.

**Main score**: the combined score. In our held-out test it reached PR-AUC 0.963 on Kepler (Mamba-2 alone: 0.934) and 0.950 on TESS (best single model before: 0.883).
**Verdict**: candidate if the combined score is at least 0.5, false alarm if below; *uncertain* if the score is between 0.35 and 0.65, all three single models disagree with it,
fewer than 3 dips were seen, a second separate dip shows up at the same period, the pixel check points to a neighbour,
or (6 dips or fewer) fewer than 3 single dips look alike.

**Known limits**: the light-position check cannot see a nearby star closer than about a pixel (4 arcsec Kepler, 21 arcsec TESS);
TESS labels are fewer and scores there are less reliable; the period found by the search can differ from the official catalogue period;
next-dip times get less exact the further they are from the data; very small planets can be missed by the search
(for example Kepler-910 b, under 1 Earth radius). In our injection test, planets around stars whose own signal was a false alarm
were mostly called false alarms even when the search found them, so read a false-alarm call on such a star with care.
""")
    st.json(get_scorer().manifest)
