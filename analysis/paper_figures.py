
# %% [markdown]
# # Irrigation gives higher yields through cooler fields — analysis
# 
# Run the cells in order. Each cell is preceded by a note on what it produces. Cells marked **needs NRD field records** use the Nebraska Natural Resources District records, which are not public; without them, those cells (or the parts of them that use the records) raise errors and can be skipped. See the README for the data layout.

# %% [markdown]
# ## Configuration
# 
# Paths to the data and output folders.

# %%
# ═════════════════════════════════════════════════════════════════
# 0. CONFIGURATION — paths to the input data and the output folder
#    Set DATA to the repository's data/ folder. The layout of data/ is
#    described in the README. Figures and intermediate results are written to OUT.
# ═════════════════════════════════════════════════════════════════
import os, io, glob, shutil

DATA = os.environ.get('LST_YIELD_DATA', os.path.abspath('../data'))
OUT = os.environ.get('LST_YIELD_OUT', os.path.abspath('../figures'))
EXP = DATA + '/exports'          # Earth Engine exports (LST histograms)
MY = EXP                         # older cells refer to MY for the 1-km exports

# the field-histogram folders are stored zipped in the repository; unzip once
import zipfile
for z in glob.glob(f'{EXP}/*.zip'):
    if not os.path.isdir(z[:-4]):
        zipfile.ZipFile(z).extractall(EXP)
for d in (OUT, OUT + '/results'):
    os.makedirs(d, exist_ok=True)

IMG = {'modis': 'modis_zoom.png', 'colorbar': 'colorbar.png',
       'landsat': 'landsat_zoom.png', 'cdl': 'cdl_zoom.png'}
IMG = {k: f'{DATA}/images/{v}' for k, v in IMG.items()}

# The Nebraska NRD field records are not public (see README). Cells marked
# "needs NRD field records" only run when these files are present.
HAS_NRD = (os.path.exists(f'{DATA}/GEE_exports/Nebraska_data.csv')
           and bool(glob.glob(f'{DATA}/nrd/*.csv')))

def n_csv(p): return len(glob.glob(p + '/*.csv')) if os.path.isdir(p) else 0
for name, have in [
    ('county LST histograms, maize', n_csv(EXP + '/LST_county_hist')),
    ('county LST histograms, soybean', n_csv(EXP + '/LST_county_hist_soy')),
    ('field irrigation probabilities, maize', n_csv(EXP + '/LST_field_p')),
    ('field irrigation probabilities, soybean', n_csv(EXP + '/LST_field_p_soy')),
    ('field LST histograms 30 m, maize', n_csv(EXP + '/LST_csb_hist_maize')),
    ('field LST histograms 30 m, soybean', n_csv(EXP + '/LST_csb_hist_soy')),
    ('field LST histograms 1 km, maize', n_csv(EXP + '/LST_csb_hist_maize_1km')),
    ('MODIS county-scene files', n_csv(DATA + '/modis')),
    ('NASS county yields', sum(os.path.exists(f'{DATA}/GEE_exports/{n}') for n in
                               ('yield_Nebraska_3March2026.csv', 'soy_yield_30March.csv'))),
    ('statewide map GeoTIFFs (Fig. 1)', len(glob.glob(DATA + '/GEE_statewide/*.tif'))),
    ('image panels (Fig. 1)', sum(os.path.exists(p) for p in IMG.values())),
]:
    print(f'{name:42s} {have:5d} files')
print('NRD field records available:', HAS_NRD)


# %% [markdown]
# ## County pipeline
# 
# Reads the county LST histograms and NASS yields, defines the shared helper functions, and runs the county-level model for both crops.

# %%
# ═════════════════════════════════════════════════════════════════
# 1. COUNTY PIPELINE — scene means, yield response, damage scores,
#    systematic grid, Monte Carlo, bootstrap (reads Exports 1 and 2)
# ═════════════════════════════════════════════════════════════════
# ============================================================
# COUNTY YIELD RESPONSE + DAMAGE DECOMPOSITION — any crop  (added by Claude)
# Same method as current_2 (Cells 1-3 + stabilized damage cell), vectorized:
#   - scene means by irrigation class from Export 1 (LST, p) histograms
#   - quantile bins (20/group), county + year FE bin regression (Eq. 2)
#   - GCV-penalized cubic smoothing spline, weights sqrt(scene counts)
#   - FIXED design for every refit: bin edges + spline penalty from the central fit
#   - systematic grid (5 offsets x 3 prior strengths), Monte Carlo (50 block draws),
#     bootstrap of county-years, warm-side damage decomposition (Eqs. 3-8)
# Usage:  R = run_crop('soy')   ->  saves OUT/results/<crop>_results.pkl
# ============================================================
import os, io, ast, time, numpy as np, pandas as pd
from scipy.interpolate import make_smoothing_spline

LST_C = np.arange(60) + 0.5               # 1 C bins, 0-60 C
P_C = (np.arange(20) + 0.5) * 0.05        # 0.05 p bins
D = 62                                    # days Jul-Aug
N_BINS = 20
OUT_DIR = OUT + '/results'
os.makedirs(OUT_DIR, exist_ok=True)

CFG = {
    'soy':   dict(e1='LST_county_hist_soy', e2='LST_field_p_soy', frac='frac_lst_of_soy',
                  yld=DATA + '/GEE_exports/soy_yield_30March.csv', offset=1.98),
    'maize': dict(e1='LST_county_hist', e2='LST_field_p', frac='frac_lst_of_maize',
                  yld=DATA + '/GEE_exports/yield_Nebraska_3March2026.csv', offset=1.66),
}

# exports are read from My Drive
SRC = EXP  # local copies of the Export 1/2 folders (made in cell 0)


def _blobs(prefix, must=''):
    d = os.path.join(SRC, prefix)
    return sorted(os.path.join(prefix, f) for f in os.listdir(d) if f.endswith('.csv') and must in f)


def _csv(name):
    return pd.read_csv(os.path.join(SRC, name))


def ckey(s):
    return str(s).strip().replace(' County', '').strip().upper()


# ---------------- loading ----------------
def load_e1(crop, min_frac=0.5):
    c = CFG[crop]
    parts = []
    for b in _blobs(c['e1'], 'JJAUG'):
        df = _csv(b)
        df['date_dt'] = pd.to_datetime(df['date'], errors='coerce')
        df = df[df.date_dt.dt.month.isin([7, 8]) & (pd.to_numeric(df[c['frac']], errors='coerce') >= min_frac)]
        for r in df[['scene_id', 'GEOID', 'NAME', 'year', 'date_dt', 'lst_p_hist']].itertuples(index=False):
            s = str(r.lst_p_hist)
            if s in ('', '[]', 'nan', 'None'):
                continue
            try:
                arr = np.array(ast.literal_eval(s), dtype=np.int64)
            except Exception:
                continue
            if arr.ndim != 2 or len(arr) == 0:
                continue
            parts.append(pd.DataFrame({
                'scene': str(r.scene_id) + '|' + str(r.GEOID), 'county': ckey(r.NAME),
                'year': int(r.year), 'month': int(r.date_dt.month),
                'lst_bin': arr[:, 0] // 20, 'p_bin': arr[:, 0] % 20, 'count': arr[:, 1]}))
    L = pd.concat(parts, ignore_index=True)
    L['sid'] = L.groupby('scene', sort=False).ngroup()
    L['cy'] = L.groupby(['county', 'year'], sort=False).ngroup()
    SM = L.groupby('sid')[['county', 'year', 'month', 'cy', 'scene']].first()
    CY = L.groupby('cy')[['county', 'year']].first()
    return L, SM, CY


def load_e2(crop, CY):
    c = CFG[crop]
    key = {(r.county, int(r.year)): cy for cy, r in CY.iterrows()}
    look = {}
    for b in _blobs(c['e2']):
        df = _csv(b)
        for r in df[['NAME', 'year', 'field_p_hist', 'field_id_map']].itertuples(index=False):
            cy = key.get((ckey(r.NAME), int(r.year)))
            if cy is None:
                continue
            try:
                arr = np.array(ast.literal_eval(str(r.field_p_hist)), dtype=np.int64)
            except Exception:
                continue
            if arr.ndim != 2 or len(arr) == 0:
                continue
            npix = pd.Series(arr[:, 1]).groupby(arr[:, 0] // 20).sum().values.astype(float)
            look[cy] = npix                       # pixels per 800 m block
    return look


def load_yield(crop):
    y = pd.read_csv(CFG[crop]['yld'])
    y = y[y['Geo Level'].astype(str).str.strip().str.upper().eq('COUNTY')].copy()
    y['county'] = y['County'].map(ckey)
    y['year'] = pd.to_numeric(y['Year'], errors='coerce')
    y['Value'] = pd.to_numeric(y['Value'].astype(str).str.replace(',', ''), errors='coerce')
    di = y['Data Item'].astype(str).str.upper()
    non = di.str.contains('NON-IRRIGATED')
    irr = di.str.contains('IRRIGATED') & ~non
    yi = y[irr].groupby(['county', 'year']).Value.mean().rename('irr')
    yn = y[non].groupby(['county', 'year']).Value.mean().rename('non')
    return pd.concat([yi, yn], axis=1).reset_index()


# ---------------- scene aggregation ----------------
def scene_means(L, w_irr, offset_c=0.0):
    t = LST_C[L.lst_bin.values] + offset_c
    cnt = L['count'].values.astype(float)
    ci = cnt * w_irr
    cn = cnt - ci
    ns = int(L.sid.max()) + 1
    si, sn = np.bincount(L.sid, ci, ns), np.bincount(L.sid, cn, ns)
    ti, tn = np.bincount(L.sid, ci * t, ns), np.bincount(L.sid, cn * t, ns)
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(si > 0, ti / si, np.nan), np.where(sn > 0, tn / sn, np.nan)


def logit_adjust(p, s, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return 1 / (1 + np.exp(-np.log(p / (1 - p)) * s))


# ---------------- bins + regression ----------------
def qbins(temps, n=N_BINS):
    q = np.unique(np.percentile(temps, np.linspace(0, 100, n + 1)))
    return np.concatenate([[-np.inf], q[1:-1], [np.inf]])


def bin_index(temps, edges):
    return np.clip(np.searchsorted(edges, temps, side='right') - 1, 0, len(edges) - 2)


def build_design(SM, temps, edges, yld, col):
    """County-year exposure table (days per bin) joined to log-yield anomaly."""
    ok = np.isfinite(temps)
    nb = len(edges) - 1
    df = pd.DataFrame({'cy': SM.cy.values[ok], 'b': bin_index(temps[ok], edges)})
    E = pd.crosstab(df.cy, df.b).reindex(columns=range(nb), fill_value=0)
    E = E.div(E.sum(1), axis=0) * D
    info = SM.groupby('cy')[['county', 'year']].first()
    X = E.join(info).merge(yld[['county', 'year', col]], on=['county', 'year'], how='inner')
    X = X[X[col] > 0].copy()
    X['y'] = np.log(X[col] / X.groupby('county')[col].transform('mean'))
    return X


def fit_bins(X, nb, ref):
    """OLS of log-yield anomaly on bin exposures + county + year FE. Returns coefs (ref = 0)."""
    feats = [b for b in range(nb) if b != ref]
    A = X[feats].values
    Cd = pd.get_dummies(X['county'], drop_first=True).values.astype(float)
    Yd = pd.get_dummies(X['year'], drop_first=True).values.astype(float)
    M = np.column_stack([A, Cd, Yd, np.ones(len(X))])
    beta = np.linalg.lstsq(M, X['y'].values, rcond=None)[0]
    out = np.zeros(nb)
    out[feats] = beta[:len(feats)]
    return out


def bin_centers(temps, edges):
    idx = bin_index(temps, edges)
    nb = len(edges) - 1
    cnt = np.bincount(idx, minlength=nb)
    cen = np.bincount(idx, temps, minlength=nb) / np.maximum(cnt, 1)
    return cen, cnt


# ---------------- GCV smoothing spline ----------------
def _spl(x, y, w, lam):
    return make_smoothing_spline(x, y, w=w, lam=lam)


def gcv_lambda(x, y, w):
    n = len(x)
    best = (np.inf, None)
    for lam in np.logspace(-3, 4, 50):
        H = np.column_stack([_spl(x, np.eye(n)[i], w, lam)(x) for i in range(n)])
        r = y - H @ y
        tr = np.trace(H)
        if n - tr <= 0.5:
            continue
        g = n * np.sum(w * r ** 2) / (n - tr) ** 2
        if g < best[0]:
            best = (g, lam)
    return best[1]


def spline_curve(cen, coef, cnt, lam, temps, Tref, grid):
    m = (cnt > 10) & np.isfinite(cen)
    o = np.argsort(cen[m])
    x, y, w = cen[m][o], coef[m][o], np.sqrt(cnt[m][o])
    sp = _spl(x, y, w, lam)
    lo, hi = np.percentile(temps, [1, 99])
    f = lambda T: sp(np.clip(T, lo, hi)) - sp(Tref)
    return f, f(grid)


# ---------------- damage decomposition ----------------
def damage_scores(SM, ti, tn, f_irr, f_non, Tref, cap=None):
    def g(f, T):
        v = np.where(T >= Tref, np.minimum(0.0, f(T)), 0.0)
        if cap is not None:
            v = np.where(T > cap, 0.0, v)
        return v
    out = {}
    for i, T in (('irr', ti), ('non', tn)):
        ok = np.isfinite(T)
        for j, f in (('irr', f_irr), ('non', f_non)):
            v = g(f, T[ok])
            out[(i, j)] = pd.Series(v).groupby(SM.cy.values[ok]).mean() * D
    common = out[('irr', 'irr')].index.intersection(out[('non', 'non')].index)
    s = {k: float(v.loc[common].mean()) for k, v in out.items()}
    base = s[('non', 'non')]
    red = lambda k: (s[k] - base) / abs(base) if base != 0 else np.nan
    return dict(N=len(common), base=base,
                exposure=red(('irr', 'non')), sensitivity=red(('non', 'irr')), combined=red(('irr', 'irr')))


# ---------------- one full fit given scene temps ----------------
def fit_all(SM, ti, tn, yld, design, grid, X_override=None):
    res = {}
    for g, T, col in (('irr', ti, 'irr'), ('non', tn, 'non')):
        e, ref, lam, temps0 = design[g]
        X = build_design(SM, T, e, yld, col) if X_override is None else X_override[g]
        coef = fit_bins(X, len(e) - 1, ref)
        cen, cnt = bin_centers(temps0, e)
        f, curve = spline_curve(cen, coef, cnt, lam, temps0, design['Tref'], grid)
        res[g] = dict(coef=coef - coef[ref], f=f, curve=curve, X=X)
    return res


# ---------------- driver ----------------
def run_crop(crop, n_mc=50, n_boot=200, seed=20260831):
    t0 = time.time()
    c = CFG[crop]
    print(f'[{crop}] loading Export 1 ...')
    L, SM, CY = load_e1(crop)
    yld = load_yield(crop)
    grid = np.linspace(0, 60, 601)
    w_central = (P_C[L.p_bin.values] >= 0.5).astype(float)
    ti, tn = scene_means(L, w_central)
    Tref = float(np.nanmean(tn))
    print(f'[{crop}] {SM.shape[0]:,} county-scenes, {len(CY)} county-years, '
          f'years {SM.year.min()}-{SM.year.max()}, Tref = {Tref:.2f} C  ({time.time()-t0:.0f}s)')

    # fixed design from central fit
    design = {'Tref': Tref}
    for g, T in (('irr', ti), ('non', tn)):
        temps0 = T[np.isfinite(T)]
        e = qbins(temps0)
        cen, cnt = bin_centers(temps0, e)
        ref = int(np.argmin(np.abs(np.where(cnt > 0, cen, np.inf) - Tref)))
        X = build_design(SM, T, e, yld, g)
        coef = fit_bins(X, len(e) - 1, ref)
        m = (cnt > 10) & np.isfinite(cen)
        o = np.argsort(cen[m])
        lam = gcv_lambda(cen[m][o], (coef - coef[ref])[m][o], np.sqrt(cnt[m][o]))
        design[g] = (e, ref, lam, temps0)
        print(f'  {g}: {len(X)} county-years with yield, GCV lambda = {lam:.3g}')

    central = fit_all(SM, ti, tn, yld, design, grid)
    dmg_central = damage_scores(SM, ti, tn, central['irr']['f'], central['non']['f'], Tref)
    p95_irr = float(np.nanpercentile(ti, 95))
    dmg_common = damage_scores(SM, ti, tn, central['irr']['f'], central['non']['f'], Tref, cap=p95_irr)

    # systematic grid
    off = c['offset']
    sys_curves = {'irr': [], 'non': []}
    sys_dmg = []
    for o_ in (-off, -off / 2, 0.0, off / 2, off):
        for s_ in (0.5, 1.0, 2.0):
            w = (logit_adjust(P_C, s_)[L.p_bin.values] >= 0.5).astype(float)
            a, b = scene_means(L, w, o_)
            r = fit_all(SM, a, b, yld, design, grid)
            for g in ('irr', 'non'):
                sys_curves[g].append(r[g]['curve'])
            sys_dmg.append(dict(offset=o_, strength=s_,
                                **damage_scores(SM, a, b, r['irr']['f'], r['non']['f'], Tref)))
    print(f'  systematic grid done ({time.time()-t0:.0f}s)')

    # Monte Carlo (block-correlated draws, as in Cell 3)
    look = load_e2(crop, CY)
    cyL = L.cy.values
    mc_curves = {'irr': [], 'non': []}
    mc_dmg = []
    for it in range(n_mc):
        rng = np.random.default_rng(seed + it)
        frac = np.full((len(CY), 20), np.nan)
        for cy, npix in look.items():
            u = rng.random(len(npix))
            o = np.argsort(u)
            cw = np.concatenate([[0], np.cumsum(npix[o])])
            frac[cy] = cw[np.searchsorted(u[o], P_C)] / cw[-1]
        w = frac[cyL, L.p_bin.values]
        w = np.where(np.isfinite(w), w, np.nan)
        a, b = scene_means(L.assign(count=np.where(np.isfinite(w), L['count'], 0)), np.nan_to_num(w))
        r = fit_all(SM, a, b, yld, design, grid)
        for g in ('irr', 'non'):
            mc_curves[g].append(r[g]['curve'])
        mc_dmg.append(damage_scores(SM, a, b, r['irr']['f'], r['non']['f'], Tref))
    print(f'  Monte Carlo ({n_mc}) done ({time.time()-t0:.0f}s)')

    # bootstrap county-years (central classification, fixed design)
    rng = np.random.default_rng(seed + 10 ** 6)
    boot = {'irr': [], 'non': []}
    for _ in range(n_boot):
        Xo = {}
        for g in ('irr', 'non'):
            X = central[g]['X']
            Xo[g] = X.iloc[rng.integers(0, len(X), len(X))]
        r = fit_all(SM, ti, tn, yld, design, grid, X_override=Xo)
        for g in ('irr', 'non'):
            boot[g].append(r[g]['curve'])
    print(f'  bootstrap ({n_boot}) done ({time.time()-t0:.0f}s)')

    # cooling stats (same county-scene)
    d = ti - tn
    ok = np.isfinite(d)
    nq = pd.qcut(tn[ok], 5, labels=False)
    cool = dict(mean_irr=float(np.nanmean(ti)), med_irr=float(np.nanmedian(ti)),
                mean_non=Tref, med_non=float(np.nanmedian(tn)),
                n_irr=int(np.isfinite(ti).sum()), n_non=int(np.isfinite(tn).sum()), n_pair=int(ok.sum()),
                dT_mean=float(d[ok].mean()), dT_median=float(np.median(d[ok])),
                dT_p5=float(np.percentile(d[ok], 5)), dT_p95=float(np.percentile(d[ok], 95)),
                frac_cooler=float((d[ok] < 0).mean()),
                dT_by_quintile=[float(d[ok][nq == k].mean()) for k in range(5)],
                p95_irr=p95_irr, p95_non=float(np.nanpercentile(tn, 95)))

    R = dict(crop=crop, Tref=Tref, grid=grid, ti=ti, tn=tn, scene_month=SM.month.values, scene_cy=SM.cy.values,
             central={g: central[g]['curve'] for g in ('irr', 'non')},
             coefs={g: central[g]['coef'] for g in ('irr', 'non')},
             centers={g: bin_centers(design[g][3], design[g][0])[0] for g in ('irr', 'non')},
             counts={g: bin_centers(design[g][3], design[g][0])[1] for g in ('irr', 'non')},
             edges={g: design[g][0] for g in ('irr', 'non')}, lam={g: design[g][2] for g in ('irr', 'non')},
             sys={g: np.array(v) for g, v in sys_curves.items()},
             mc={g: np.array(v) for g, v in mc_curves.items()},
             boot={g: np.array(v) for g, v in boot.items()},
             dmg_central=dmg_central, dmg_common=dmg_common,
             dmg_mc=pd.DataFrame(mc_dmg), dmg_sys=pd.DataFrame(sys_dmg), cool=cool,
             n_cy_yield={g: len(central[g]['X']) for g in ('irr', 'non')})
    pd.to_pickle(R, os.path.join(OUT_DIR, f'{crop}_results.pkl'))
    print(f'[{crop}] saved {OUT_DIR}/{crop}_results.pkl  ({time.time()-t0:.0f}s)')
    R['_ctx'] = (L, SM, yld, design, grid)
    return R


def summarize(R):
    c, dc, dm, ds = R['cool'], R['dmg_central'], R['dmg_mc'], R['dmg_sys']
    print(f"== {R['crop'].upper()} ==  Tref {R['Tref']:.1f} C")
    print(f"LST irr mean {c['mean_irr']:.2f} (median {c['med_irr']:.2f}) vs non {c['mean_non']:.2f} (median {c['med_non']:.2f}); "
          f"n {c['n_irr']:,}/{c['n_non']:,}")
    print(f"same-scene cooling: mean {-c['dT_mean']:.2f}, median {-c['dT_median']:.2f}, 5-95% "
          f"{-c['dT_p95']:.2f}-{-c['dT_p5']:.2f}, cooler in {100*c['frac_cooler']:.1f}% of {c['n_pair']:,}")
    print('cooling by non-irr LST quintile:', [round(-x, 1) for x in c['dT_by_quintile']])
    print(f"95th pct LST irr {c['p95_irr']:.1f} vs non {c['p95_non']:.1f}")
    print(f"county-years with yield: {R['n_cy_yield']}")
    print(f"DAMAGE central (N={dc['N']}): base {dc['base']:.4f} | exposure {100*dc['exposure']:.1f}% | "
          f"sensitivity {100*dc['sensitivity']:.1f}% | combined {100*dc['combined']:.1f}%")
    for k in ('base', 'exposure', 'sensitivity', 'combined'):
        q = np.percentile(dm[k], [50, 2.5, 97.5]) * (1 if k == 'base' else 100)
        print(f"  MC {k}: {q[0]:.3f} [{q[1]:.3f}, {q[2]:.3f}] | systematic "
              f"[{ds[k].min()*(1 if k=='base' else 100):.3f}, {ds[k].max()*(1 if k=='base' else 100):.3f}]")
    cc = R['dmg_common']
    print(f"common support (<= irr p95): base {cc['base']:.4f}, exposure {100*cc['exposure']:.1f}%, "
          f"sensitivity {100*cc['sensitivity']:.1f}%")

print('pipeline functions defined')


R_maize = run_crop('maize')
R_soy = run_crop('soy')


# %% [markdown]
# ## Figure functions and field records
# 
# Plotting helpers used by all later cells; loads the NRD field records when they are available.

# %%
# ═════════════════════════════════════════════════════════════════
# 2. FIGURE + FIELD-RECORD FUNCTIONS (field records, NRD regression)
# ═════════════════════════════════════════════════════════════════
# ============================================================
# FIGURES v4 — maize + soy, Nature style  (added by Claude)
# Needs: pipeline cell (run_crop results R_maize, R_soy) and Drive mounted.
# Saves PDF + PNG to OUT
# ============================================================
import os, glob, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from scipy.spatial import cKDTree

FIG_DIR = OUT
os.makedirs(FIG_DIR, exist_ok=True)
MM = 1 / 25.4
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 7, 'axes.labelsize': 7, 'axes.titlesize': 7, 'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'legend.fontsize': 6, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'lines.linewidth': 1.0, 'pdf.fonttype': 42,
    'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
COL = {'irr': '#1565C0', 'non': '#C62828'}
LAB = {'irr': 'Irrigated', 'non': 'Non-irrigated'}
WCOL = {'dryland': '#C62828', '2–6 in': '#90CAF9', '6–10 in': '#1E88E5', '≥10 in': '#0D47A1'}
WLAB = {'dryland': 'Dryland', '2–6 in': 'Irrigated, 2–6 in', '6–10 in': 'Irrigated, 6–10 in', '≥10 in': 'Irrigated, ≥10 in'}
CROPNAME = {'maize': 'Maize', 'soy': 'Soybean'}
XLIM = (12, 50)


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(FIG_DIR, f'{name}.{ext}'), dpi=400, bbox_inches='tight')
    print('saved', os.path.join(FIG_DIR, name + '.pdf'))


def plabel(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontsize=8, fontweight='bold', va='bottom')


# ---------------- satellite (county) yield response ----------------
def _temps(R, g):
    T = R['ti'] if g == 'irr' else R['tn']
    return T[np.isfinite(T)]


def _coef_offset(R, g):
    """Spline curve is centred at Tref; shift bin coefficients by the same constant.
    For a smoothing spline the weighted residuals sum to zero, so sp(Tref) follows exactly."""
    cc, cf, n = R['centers'][g], R['coefs'][g], R['counts'][g]
    k = (n > 10) & np.isfinite(cc)
    w = np.sqrt(n[k])
    cur = np.interp(cc[k], R['grid'], R['central'][g])
    return np.sum(w * (cf[k] - cur)) / np.sum(w)


def response_panel(ax, R, mode='boot', show_bins=True, legend=True):
    x = R['grid']
    for g in ('non', 'irr'):
        lo, hi = np.percentile(_temps(R, g), [5, 95])
        m = (x >= lo) & (x <= hi)
        cen = R['central'][g]
        if mode == 'boot':
            sd = R['boot'][g].std(0)
        else:
            sd = np.sqrt(R['boot'][g].var(0) + R['mc'][g].var(0))
        ax.fill_between(x[m], (cen - 1.96 * sd)[m], (cen + 1.96 * sd)[m], color=COL[g], alpha=0.18, lw=0)
        if mode == 'full':
            S = R['sys'][g]
            ax.plot(x[m], S.min(0)[m], ':', color=COL[g], lw=0.7)
            ax.plot(x[m], S.max(0)[m], ':', color=COL[g], lw=0.7)
        ax.plot(x[m], cen[m], color=COL[g], lw=1.4, label=LAB[g])
        if show_bins:
            cc, cf, n = R['centers'][g], R['coefs'][g], R['counts'][g]
            k = (n > 10) & (cc >= lo) & (cc <= hi)
            ax.plot(cc[k], cf[k] - _coef_offset(R, g), 'o', ms=2.2, mfc='white', mec=COL[g], mew=0.6, zorder=3)
    ax.axhline(0, color='0.65', lw=0.5, zorder=0)
    ax.axvline(R['Tref'], color='0.65', lw=0.5, ls='--', zorder=0)
    ax.set_xlim(*XLIM)
    ax.set_ylabel('Change in log yield per day')
    ax.tick_params(labelbottom=False)
    if legend:
        ax.legend(loc='lower left')


def dist_strip(ax, series, colors, bins, xlabel):
    for T, c in zip(series, colors):
        T = np.asarray(T)
        T = T[np.isfinite(T)]
        if len(series) <= 2:
            ax.hist(T, bins=bins, density=True, histtype='stepfilled', color=c, alpha=0.18, lw=0)
        ax.hist(T, bins=bins, density=True, histtype='step', color=c, lw=0.8)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(*XLIM)
    ax.set_xlabel(xlabel)


def sat_block(fig, ss, R, mode='boot', label=None, title=True, legend=True):
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    response_panel(ax, R, mode=mode, legend=legend)
    dist_strip(axh, [R['tn'], R['ti']], [COL['non'], COL['irr']], np.arange(10, 56, 1),
               'County-scene land surface temperature (°C)')
    if title:
        ax.set_title(f"{CROPNAME[R['crop']]}, county records", loc='left')
    if label:
        plabel(ax, label)
    return ax, axh


def fig_yield_response(R, mode='boot'):
    fig = plt.figure(figsize=(89 * MM, 78 * MM))
    sat_block(fig, GridSpec(1, 1)[0], R, mode=mode, label=None, title=False)
    tag = 'main' if mode == 'boot' else 'uncertainty'
    save(fig, f"yield_response_{R['crop']}_{tag}")
    return fig


# ---------------- field (NRD) ground truth ----------------
def gt_data(crop):
    D_ = DATA
    fs = sorted(glob.glob(f'{D_}/nrd/NRD_LST_perscene_{"corn" if crop == "maize" else "soy"}_*.csv'))
    sc = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    sc = sc.rename(columns={'mean': 'lst', 'water_num': 'water', 'act_yield_bu/ac': 'yield_bu'})
    if crop == 'maize':
        ny = pd.read_csv(f'{D_}/GEE_exports/Nebraska_data.csv')
        ny = ny[ny.planted_crop == 'corn'].rename(columns={'act_yield_bu/ac': 'yield_bu'})
        sc = sc.drop(columns=[c for c in ('yield_bu', 'irr_system') if c in sc.columns])
        sc = sc.merge(ny[['field_id', 'yield_bu', 'irr_system']].drop_duplicates('field_id'), on='field_id', how='inner')
    sc['date'] = pd.to_datetime(sc['date'])
    sc = sc[sc.date.dt.month.isin([7, 8]) & sc.date.dt.year.between(2003, 2015)]
    sc = sc.dropna(subset=['lst', 'water', 'lon', 'lat'])
    sc = sc[(sc.lst > 0) & (sc.lst < 60)].copy()
    sc['irr_system'] = sc.irr_system.astype(str).str.strip().str.lower()
    sc['is_dry'] = (sc.status == 'dryland') & (sc.water <= 0)
    sc['is_irr'] = (sc.status == 'irrigated') & (sc.irr_system == 'pivot') & (sc.water > 2)
    sc = sc[sc.is_dry | sc.is_irr].copy()
    sc['fid'] = sc.field_id.astype(str) + '_' + sc.crop_year.astype(str)
    sc['grp'] = np.where(sc.is_dry, 'dryland',
                         pd.cut(sc.water, [2, 6, 10, 1e4], labels=['2–6 in', '6–10 in', '≥10 in']).astype(str))
    sc['x'] = sc.lon * 111.32 * np.cos(np.radians(sc.lat))
    sc['y'] = sc.lat * 110.57
    # yield anomaly: log yield minus NRD-year mean, centred on each group's mean
    fy = sc[sc.yield_bu > 0].drop_duplicates('fid')[['fid', 'nrd_name', 'crop_year', 'yield_bu', 'grp']].copy()
    fy['ly'] = np.log(fy.yield_bu)
    fy['anom'] = fy.ly - fy.groupby(['nrd_name', 'crop_year']).ly.transform('mean')
    fy['anom_c'] = fy.anom - fy.groupby('grp').anom.transform('mean')
    Y = sc.merge(fy[['fid', 'anom_c']], on='fid')
    # local cooling vs dryland within 5 km, same scene; station Tmax
    stn = pd.read_csv(f'{D_}/results/ghcn_ne_julaug_2003_2015.csv', parse_dates=['date'])
    by_date = {d: g for d, g in stn.groupby('date')}
    out = []
    for d, g in sc.groupby('date'):
        s = by_date.get(d)
        if s is None or s.empty:
            continue
        tree = cKDTree(np.c_[s.slon * 111.32 * np.cos(np.radians(s.slat)), s.slat * 110.57])
        dist, idx = tree.query(g[['x', 'y']].to_numpy(), k=1)
        gg = g.copy()
        gg['tmax_c'] = s.tmax_c.values[idx]
        gg['stn_km'] = dist
        out.append(gg)
    M = pd.concat(out, ignore_index=True)
    M = M[M.stn_km <= 50]
    rows = []
    for _, scn in M.groupby(['date', 'nrd_name']):
        dry = scn.is_dry.to_numpy()
        if dry.sum() < 1:
            continue
        pts = scn[['x', 'y']].to_numpy()
        dr = np.where(dry)[0]
        tree = cKDTree(pts[dr])
        lst = scn.lst.to_numpy()
        dT = np.full(len(scn), np.nan)
        nn = np.zeros(len(scn), int)
        for i in range(len(scn)):
            nb = [dr[j] for j in tree.query_ball_point(pts[i], 5.0) if dr[j] != i]
            if nb:
                dT[i] = lst[i] - lst[nb].mean()
                nn[i] = len(nb)
        o = scn.copy()
        o['dT'] = dT
        o['n_dry_nbr'] = nn
        rows.append(o)
    P = pd.concat(rows).dropna(subset=['dT'])
    return dict(crop=crop, sc=sc, Y=Y, P=P, fy=fy)


def _binned(d, xcol, ycol, edges, min_fy):
    d = d.assign(_b=pd.cut(d[xcol], edges))
    rows = []
    for _, g in d.groupby('_b', observed=True):
        fm = g.groupby('fid')[ycol].mean()
        if len(fm) >= min_fy:
            rows.append((g[xcol].mean(), fm.mean(), fm.std() / np.sqrt(len(fm)), len(fm)))
    return pd.DataFrame(rows, columns=['x', 'y', 'se', 'n'])


def gt_yield_panel(ax, G, groups=('dryland', '2–6 in', '6–10 in', '≥10 in'), min_fy=5, legend=True):
    for k in groups:
        b = _binned(G['Y'][G['Y'].grp == k], 'lst', 'anom_c', np.arange(14, 52, 2), min_fy)
        if len(b):
            ax.fill_between(b.x, b.y - b.se, b.y + b.se, color=WCOL[k], alpha=0.18, lw=0)
            ax.plot(b.x, b.y, color=WCOL[k], lw=1.2, marker='o', ms=2.2, label=WLAB[k])
    ax.axhline(0, color='0.65', lw=0.5, zorder=0)
    ax.set_xlim(*XLIM)
    ax.set_ylabel('Log yield anomaly')
    ax.tick_params(labelbottom=False)
    if legend:
        ax.legend(loc='lower left')


def gt_block(fig, ss, G, label=None, title=True, legend=True):
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    gt_yield_panel(ax, G, legend=legend)
    ks = ['dryland', '2–6 in', '6–10 in', '≥10 in']
    dist_strip(axh, [G['Y'][G['Y'].grp == k].lst for k in ks], [WCOL[k] for k in ks],
               np.arange(10, 56, 1), 'Field land surface temperature (°C)')
    if title:
        ax.set_title(f"{CROPNAME[G['crop']]}, field records", loc='left')
    if label:
        plabel(ax, label)
    return ax, axh


def fig_groundtruth(G):
    """a: local cooling vs station Tmax; b: yield anomaly vs field LST (all groups). Strips under each."""
    fig = plt.figure(figsize=(183 * MM, 72 * MM))
    gs = GridSpec(1, 2, wspace=0.28)
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    P = G['P'][(G['P'].tmax_c >= 18) & (G['P'].tmax_c <= 42)]
    for k in ['dryland', '2–6 in', '6–10 in', '≥10 in']:
        b = _binned(P[P.grp == k], 'tmax_c', 'dT', np.arange(18, 46, 4), 10)
        if len(b):
            ax.fill_between(b.x, b.y - b.se, b.y + b.se, color=WCOL[k], alpha=0.18, lw=0)
            ax.plot(b.x, b.y, color=WCOL[k], lw=1.2, marker='o', ms=2.2, label=WLAB[k])
    ax.axhline(0, color='0.65', lw=0.5, ls='--')
    ax.set_xlim(18, 42)
    ax.set_ylabel('Field LST − nearby dryland LST (°C)')
    ax.tick_params(labelbottom=False)
    ax.legend(loc='lower left')
    for k in ['dryland', '2–6 in', '6–10 in', '≥10 in']:
        T = P[P.grp == k].tmax_c
        axh.hist(T, bins=np.arange(18, 43, 1), density=True, histtype='step', color=WCOL[k], lw=0.8)
    axh.set_yticks([]); axh.spines['left'].set_visible(False); axh.set_xlim(18, 42)
    axh.set_xlabel('Station maximum air temperature (°C)')
    plabel(ax, 'a')
    gt_block(fig, gs[1], G, label='b', title=False, legend=False)
    save(fig, f"groundtruth_{G['crop']}")
    return fig


def fig_2x2(Rm, Rs, Gm, Gs):
    fig = plt.figure(figsize=(183 * MM, 150 * MM))
    gs = GridSpec(2, 2, wspace=0.25, hspace=0.32)
    a, _ = sat_block(fig, gs[0, 0], Rm, label='a', legend=True)
    b, _ = sat_block(fig, gs[0, 1], Rs, label='b', legend=False)
    c, _ = gt_block(fig, gs[1, 0], Gm, label='c', legend=True)
    d, _ = gt_block(fig, gs[1, 1], Gs, label='d', legend=False)
    for top in (a, b):
        top.set_ylim(min(a.get_ylim()[0], b.get_ylim()[0]), max(a.get_ylim()[1], b.get_ylim()[1]))
    for bot in (c, d):
        bot.set_ylim(min(c.get_ylim()[0], d.get_ylim()[0]), max(c.get_ylim()[1], d.get_ylim()[1]))
    save(fig, 'fig_yield_response_2x2')
    return fig


def gt_numbers(G):
    P = G['P']
    pi = P[P.is_irr & (P.n_dry_nbr >= 5)]
    print(f"[{G['crop']}] local cooling (irrigated, >=5 dryland nbrs): mean {-pi.dT.mean():.2f} C, "
          f"median {-pi.dT.median():.2f}, cooler {100*(pi.dT<0).mean():.0f}%, "
          f"{len(pi)} field-scenes / {pi.fid.nunique()} field-years")
    print(G['fy'].groupby('grp').size().rename('field-years with yield').to_string())

print('figure functions defined')


# ============================================================
# FIGURES v4b + NRD exposure/sensitivity decomposition  (added by Claude)
# Run after the "FIGURES v4" cell. Overrides styling and the field-record binning:
#   - Arial-metric font (Liberation Sans), thinner lines, unfilled distributions
#   - simple figure titles
#   - field-record yield panels binned exactly as the original maize figure (cell 97):
#     2 C bins from 15 C, station-matched scenes, bins above each group's 99th-pct LST dropped
# ============================================================
import subprocess, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from matplotlib import font_manager

subprocess.run('apt-get -qq install -y fonts-liberation > /dev/null 2>&1', shell=True)
for f in font_manager.findSystemFonts():
    if 'Liberation' in f:
        font_manager.fontManager.addfont(f)
mpl.rcParams.update({
    'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'lines.linewidth': 0.9, 'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.titleweight': 'normal', 'figure.titlesize': 8})
BAND_ALPHA = 0.15


def suptitle(fig, s, y=1.0):
    fig.suptitle(s, x=0.5, y=y, fontsize=8)


def response_panel(ax, R, mode='boot', show_bins=True, legend=True):
    x = R['grid']
    for g in ('non', 'irr'):
        lo, hi = np.percentile(_temps(R, g), [5, 95])
        m = (x >= lo) & (x <= hi)
        cen = R['central'][g]
        sd = R['boot'][g].std(0) if mode == 'boot' else np.sqrt(R['boot'][g].var(0) + R['mc'][g].var(0))
        ax.fill_between(x[m], (cen - 1.96 * sd)[m], (cen + 1.96 * sd)[m], color=COL[g], alpha=BAND_ALPHA, lw=0)
        if mode == 'full':
            S = R['sys'][g]
            ax.plot(x[m], S.min(0)[m], ':', color=COL[g], lw=0.6)
            ax.plot(x[m], S.max(0)[m], ':', color=COL[g], lw=0.6)
        ax.plot(x[m], cen[m], color=COL[g], lw=1.1, label=LAB[g])
        if show_bins:
            cc, cf, n = R['centers'][g], R['coefs'][g], R['counts'][g]
            k = (n > 10) & (cc >= lo) & (cc <= hi)
            ax.plot(cc[k], cf[k] - _coef_offset(R, g), 'o', ms=1.8, mfc=COL[g], mec='none', alpha=0.6, zorder=3)
    ax.axhline(0, color='0.6', lw=0.4, zorder=0)
    ax.axvline(R['Tref'], color='0.6', lw=0.4, ls='--', zorder=0)
    ax.set_xlim(*XLIM)
    ax.set_ylabel('Change in log yield per day')
    ax.tick_params(labelbottom=False)
    ax.minorticks_on()
    if legend:
        ax.legend(loc='lower left', handlelength=1.5)


def dist_strip(ax, series, colors, bins, xlabel):
    for T, c in zip(series, colors):
        T = np.asarray(T)
        T = T[np.isfinite(T)]
        ax.hist(T, bins=bins, density=True, histtype='step', color=c, lw=0.7)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlim(*XLIM)
    ax.set_xlabel(xlabel)
    ax.minorticks_on()


# ---- field-record binning, as in the original maize figure ----
def _binned_yield(d, min_fy=5, view_pctl=99):
    thr = np.percentile(d.lst, view_pctl)
    d = d.assign(_b=pd.cut(d.lst, np.arange(15, 51, 2)))
    rows = []
    for _, g in d.groupby('_b', observed=True):
        fm = g.groupby('fid')['anom_c'].mean()
        if len(fm) >= min_fy:
            rows.append((g.lst.mean(), fm.mean(), fm.std() / np.sqrt(len(fm)), len(fm)))
    b = pd.DataFrame(rows, columns=['x', 'y', 'se', 'n'])
    return b[b.x <= thr] if len(b) else b


def gt_yield_panel(ax, G, groups=('dryland', '2–6 in', '6–10 in', '≥10 in'), legend=True):
    Y = G.get('Ym', G['Y'])
    for k in groups:
        b = _binned_yield(Y[Y.grp == k])
        if len(b):
            ax.fill_between(b.x, b.y - b.se, b.y + b.se, color=WCOL[k], alpha=BAND_ALPHA, lw=0)
            ax.plot(b.x, b.y, color=WCOL[k], lw=1.0, marker='o', ms=1.8, mec='none', label=WLAB[k])
    ax.axhline(0, color='0.6', lw=0.4, zorder=0)
    ax.set_xlim(*XLIM)
    ax.set_ylabel('Log yield anomaly')
    ax.tick_params(labelbottom=False)
    ax.minorticks_on()
    if legend:
        ax.legend(loc='lower left', handlelength=1.5)


def gt_block(fig, ss, G, label=None, title=True, legend=True):
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    gt_yield_panel(ax, G, legend=legend)
    ks = ['dryland', '2–6 in', '6–10 in', '≥10 in']
    Y = G.get('Ym', G['Y'])
    dist_strip(axh, [Y[Y.grp == k].lst for k in ks], [WCOL[k] for k in ks],
               np.arange(10, 56, 1), 'Field land surface temperature (°C)')
    if title:
        ax.set_title(f"{CROPNAME[G['crop']]}, field records", loc='left')
    if label:
        plabel(ax, label)
    return ax, axh


def add_station_matched(G):
    """Restrict the yield sample to field-scenes with a station Tmax (as the original figure did)."""
    stn = pd.read_csv(DATA + '/results/ghcn_ne_julaug_2003_2015.csv', parse_dates=['date'])
    sc = G['sc']
    out = []
    by_date = {d: g for d, g in stn.groupby('date')}
    for d, g in sc.groupby('date'):
        s = by_date.get(d)
        if s is None or s.empty:
            continue
        tree = cKDTree(np.c_[s.slon * 111.32 * np.cos(np.radians(s.slat)), s.slat * 110.57])
        dist, _ = tree.query(g[['x', 'y']].to_numpy(), k=1)
        out.append(g.loc[dist <= 50, ['fid', 'date']])
    keys = pd.concat(out).drop_duplicates()
    G['Ym'] = G['Y'].merge(keys, on=['fid', 'date'])
    return G


def fig_yield_response(R, mode='boot'):
    fig = plt.figure(figsize=(89 * MM, 80 * MM))
    sat_block(fig, GridSpec(1, 1)[0], R, mode=mode, label=None, title=False)
    suptitle(fig, f"{CROPNAME[R['crop']]} yield response to land surface temperature", y=0.98)
    save(fig, f"yield_response_{R['crop']}_{'main' if mode == 'boot' else 'uncertainty'}")
    return fig


def fig_groundtruth(G):
    fig = plt.figure(figsize=(183 * MM, 74 * MM))
    gs = GridSpec(1, 2, wspace=0.28)
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0], height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    P = G['P'][(G['P'].tmax_c >= 18) & (G['P'].tmax_c <= 42)]
    ks = ['dryland', '2–6 in', '6–10 in', '≥10 in']
    for k in ks:
        b = _binned(P[P.grp == k], 'tmax_c', 'dT', np.arange(18, 46, 4), 10)
        if len(b):
            ax.fill_between(b.x, b.y - b.se, b.y + b.se, color=WCOL[k], alpha=BAND_ALPHA, lw=0)
            ax.plot(b.x, b.y, color=WCOL[k], lw=1.0, marker='o', ms=1.8, mec='none', label=WLAB[k])
    ax.axhline(0, color='0.6', lw=0.4, ls='--')
    ax.set_xlim(18, 42)
    ax.set_ylabel('Field LST − nearby dryland LST (°C)')
    ax.tick_params(labelbottom=False)
    ax.minorticks_on()
    ax.legend(loc='lower left', handlelength=1.5)
    for k in ks:
        axh.hist(P[P.grp == k].tmax_c, bins=np.arange(18, 43, 1), density=True, histtype='step', color=WCOL[k], lw=0.7)
    axh.set_yticks([]); axh.spines['left'].set_visible(False); axh.set_xlim(18, 42); axh.minorticks_on()
    axh.set_xlabel('Station maximum air temperature (°C)')
    ax.set_title('Local irrigation cooling', loc='left')
    plabel(ax, 'a')
    b_ax, _ = gt_block(fig, gs[1], G, label='b', title=False, legend=False)
    b_ax.set_title('Yield response to field temperature', loc='left')
    suptitle(fig, f"{CROPNAME[G['crop']]} field records (NRD flow-meter data)", y=1.0)
    save(fig, f"groundtruth_{G['crop']}")
    return fig


def fig_2x2(Rm, Rs, Gm, Gs):
    fig = plt.figure(figsize=(183 * MM, 152 * MM))
    gs = GridSpec(2, 2, wspace=0.25, hspace=0.34)
    a, _ = sat_block(fig, gs[0, 0], Rm, label='a', legend=True)
    b, _ = sat_block(fig, gs[0, 1], Rs, label='b', legend=False)
    c, _ = gt_block(fig, gs[1, 0], Gm, label='c', legend=True)
    d, _ = gt_block(fig, gs[1, 1], Gs, label='d', legend=False)
    for p, q in ((a, b), (c, d)):
        lo, hi = min(p.get_ylim()[0], q.get_ylim()[0]), max(p.get_ylim()[1], q.get_ylim()[1])
        p.set_ylim(lo, hi); q.set_ylim(lo, hi)
    suptitle(fig, 'Yield response of irrigated and non-irrigated maize and soybean to land surface temperature', y=0.99)
    save(fig, 'fig_yield_response_2x2')
    return fig


# ============================================================
# NRD field-level exposure vs sensitivity decomposition (percent reductions)
#   log Y_f = sum_{h != 30-34} b_{h,g} E_{f,h} + a_g + NRD x year FE,   E = 62 x scene share in bin h
#   hot-day loss for exposure of group a and response of group b:  L(a,b) = sum_{h in 34-38, >=38} Ebar_{a,h} b_{h,b}
#   reductions vs dryland baseline L(dry,dry): exposure = L(g,dry), sensitivity = L(dry,g), combined = L(g,g)
#   95% CIs from 5,000 draws of b ~ N(b_hat, cluster-robust cov)   (exposures Ebar held fixed)
# ============================================================
HB = ['lt26', '26_30', '30_34', '34_38', 'ge38']
HOT = ['34_38', 'ge38']


def _design(G, grouping):
    sc = G['sc']
    Y = sc[sc.yield_bu > 0].copy()
    nsc = Y.groupby('fid').size()
    Y = Y[Y.fid.isin(nsc[nsc >= 3].index)]
    Y['hb'] = pd.cut(Y.lst, [-np.inf, 26, 30, 34, 38, np.inf], labels=HB, right=False)
    E = Y.groupby(['fid', 'hb'], observed=False).size().unstack(fill_value=0)
    E = E.div(E.sum(1), axis=0) * 62
    E.columns = [str(c) for c in E.columns]
    fy = Y.drop_duplicates('fid').set_index('fid')[['nrd_name', 'crop_year', 'yield_bu', 'grp', 'water']]
    R = fy.join(E, how='inner').reset_index()
    R['g'] = R.grp.map(grouping)
    R = R.dropna(subset=['g'])
    R['ly'] = np.log(R.yield_bu)
    R['nrdyr'] = R.nrd_name.astype(str) + '_' + R.crop_year.astype(str)
    return R


def nrd_decomposition(G, grouping=None, n_draw=5000, seed=1):
    if grouping is None:
        grouping = {'dryland': 'dry', '2–6 in': 'w2_6', '6–10 in': 'w6_10', '≥10 in': 'w10'}
    R = _design(G, grouping)
    gnames = list(dict.fromkeys(grouping.values()))
    terms = []
    for g in gnames:
        for h in [h for h in HB if h != '30_34']:
            col = f'E_{h}_{g}'
            R[col] = R[h] * (R.g == g)
            terms.append(col)
    m = smf.ols('ly ~ ' + ' + '.join(terms) + ' + C(g) + C(nrdyr)', R).fit(
        cov_type='cluster', cov_kwds={'groups': pd.factorize(R.nrdyr)[0]})
    hot_terms = [f'E_{h}_{g}' for g in gnames for h in HOT]
    b = m.params[hot_terms].values
    V = m.cov_params().loc[hot_terms, hot_terms].values
    draws = np.random.default_rng(seed).multivariate_normal(b, V, n_draw)
    Ebar = R.groupby('g')[HOT].mean()

    def loss(beta, a, bgrp):
        i = gnames.index(bgrp) * len(HOT)
        return sum(Ebar.loc[a, h] * beta[..., i + j] for j, h in enumerate(HOT))

    base, base_d = loss(b, 'dry', 'dry'), loss(draws, 'dry', 'dry')
    rows = []
    for g in gnames[1:]:
        for lab, a, bb in (('Exposure only', g, 'dry'), ('Sensitivity only', 'dry', g), ('Combined', g, g)):
            v, vd = loss(b, a, bb), loss(draws, a, bb)
            red, red_d = 1 - v / base, 1 - vd / base_d
            rows.append(dict(group=g, scenario=lab, loss=v, loss_lo=np.percentile(vd, 2.5), loss_hi=np.percentile(vd, 97.5),
                             reduction=100 * red, red_lo=100 * np.percentile(red_d, 2.5), red_hi=100 * np.percentile(red_d, 97.5)))
    out = pd.DataFrame(rows)
    print(f"[{G['crop']}] N = {len(R)} field-years {R.g.value_counts().to_dict()}, clusters = {R.nrdyr.nunique()}")
    print(f"  dryland baseline hot-day loss (bins >= 34 C): {base:.3f} [{np.percentile(base_d,2.5):.3f}, {np.percentile(base_d,97.5):.3f}]")
    print('  mean hot days per season:'); print(Ebar.round(2).to_string())
    print(out.round(3).to_string(index=False))
    return out, Ebar, m

print('v4b styling + NRD decomposition defined')


# county strips under the yield-response panels: counts of county-scenes instead of density
def sat_block(fig, ss, R, mode='boot', label=None, title=True, legend=True):
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    response_panel(ax, R, mode=mode, legend=legend)
    for T, c in ((R['tn'], COL['non']), (R['ti'], COL['irr'])):
        T = T[np.isfinite(T)]
        axh.hist(T, bins=np.arange(10, 56, 1), histtype='step', color=c, lw=0.7)
    axh.set_xlim(*XLIM); axh.minorticks_on(); axh.set_ylabel('County-scenes')
    axh.set_xlabel('County-scene land surface temperature (°C)')
    if title:
        ax.set_title(f"{CROPNAME[R['crop']]}, county records", loc='left')
    if label:
        plabel(ax, label)
    return ax, axh



if HAS_NRD:
    G_maize = add_station_matched(gt_data('maize'))
    G_soy = add_station_matched(gt_data('soy'))
    print('field records loaded')
else:
    G_maize = G_soy = None
    print('NRD field records not available: cells that use them will not run')


# %% [markdown]
# ## House style
# 
# Fonts, sizes and colors for all figures.

# %%
# ═════════════════════════════════════════════════════════════════
# 3. HOUSE STYLE — one font, one size scale, one palette, no titles,
#    panel letters a, b, c … at the same position everywhere.
#    Widths: 89 mm (single column) or 183 mm (double column).
#    Run after cell 2; overrides the older styling in cell 2.
# ═════════════════════════════════════════════════════════════════
import matplotlib as mpl, matplotlib.pyplot as plt, numpy as np
from matplotlib.axes import Axes
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.transforms import offset_copy

MM = 1 / 25.4
W1, W2 = 89 * MM, 183 * MM
FS, FS_SMALL, FS_LETTER = 7, 6, 8
mpl.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica', 'DejaVu Sans'],
    'font.size': FS, 'axes.labelsize': FS, 'axes.titlesize': FS, 'xtick.labelsize': FS_SMALL,
    'ytick.labelsize': FS_SMALL, 'legend.fontsize': FS_SMALL, 'legend.frameon': False,
    'axes.linewidth': 0.5, 'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'lines.linewidth': 0.9, 'lines.markersize': 2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'savefig.dpi': 400, 'figure.dpi': 150})

# one palette for every figure
COL = {'irr': '#1565C0', 'non': '#C62828'}
WCOL = {'dryland': '#C62828', '2–6 in': '#90CAF9', '6–10 in': '#1E88E5', '≥10 in': '#0D47A1'}
SENSOR = {'Landsat': '#1565C0', 'MODIS': '#E69F00'}
BAND_ALPHA = 0.15

# no titles anywhere (column labels go in captions)
Axes.set_title = lambda self, *a, **k: None
def suptitle(fig, s, y=1.0):
    return None

# panel letters: same font, size and offset (in points) on every panel
def plabel(ax, s, dx=-22, dy=4):
    tr = offset_copy(ax.transAxes, fig=ax.figure, x=dx, y=dy, units='points')
    ax.text(0, 1, s, transform=tr, fontsize=FS_LETTER, fontweight='bold', va='bottom', ha='left')

def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(f'{OUT}/{name}.{ext}', dpi=400, bbox_inches='tight', pad_inches=0.02)
    print('saved', f'{OUT}/{name}.pdf')

def image_panel(ax, path, letter=None):
    ax.imshow(plt.imread(path)); ax.set_axis_off()
    if letter:
        plabel(ax, letter, dx=0, dy=2)
print('style set: widths 89 / 183 mm; font', mpl.rcParams['font.sans-serif'][0], FS, 'pt')


# %% [markdown]
# ## Earlier figure set and supplementary figures
# 
# Supplementary Fig. S1 (`SI1_county_yields`); Supplementary Figs. S4 and S5 (`SI2_dT_distribution`, `GT_dT_distribution_soy`, need NRD field records). Also writes earlier versions of figures that are not in the paper.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# 4. PAPER FIGURES (current layout)  — all saved to My Drive/paper_figures
#    Fig 1   MODIS vs Landsat            (a,b images; c–f panels)
#    Fig 2   yield response              (a,b county; c,d field records)
#    ED 1    cooling                     (a,b images; c–f panels)
#    ED 2    yield-response uncertainty  (a maize, b soybean)
#    SI 1    county yields by irrigation status
#    SI 2    local cooling (ΔT) distribution, maize field records
#    GT      ground-truth figures for maize and soybean (cooling vs Tmax; yield vs field LST)
# ═════════════════════════════════════════════════════════════════
import os, ast, glob, numpy as np, pandas as pd, matplotlib as mpl
from scipy.spatial import cKDTree

# ---------- data for Fig 1: MODIS (unchanged processing: config p05, Jul–Aug) ----------
def _hist_mean(x, tmin=-5.0):
    try:
        a = np.array(ast.literal_eval(str(x).strip()), dtype=float)
    except Exception:
        return np.nan, 0
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] != 2:
        return np.nan, 0
    bl, cn = a[:, 0], a[:, 1]
    bw = float(np.median(np.diff(bl))) if len(bl) > 1 else 0.5
    c = bl + bw / 2
    m = c >= tmin
    t = cn[m].sum()
    return (float((c[m] * cn[m]).sum() / t), t) if t > 0 else (np.nan, 0)

def _wmean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float); m = np.isfinite(x) & (w > 0)
    return float((x[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan

def load_modis():
    mr = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(DATA + '/modis/MODIS_*.csv'))], ignore_index=True)
    mr = mr[mr['config'].astype(str).str.strip().str.lower() == 'p05'].copy()
    mr['date'] = pd.to_datetime(mr['date'], errors='coerce'); mr = mr[mr.date.dt.month.isin([7, 8])]
    nn = mr['hist_non_fixed'].apply(_hist_mean); ii = mr['hist_irrig_fixed'].apply(_hist_mean)
    mr['m_non'], mr['n_non'] = nn.str[0], nn.str[1]; mr['m_irr'], mr['n_irr'] = ii.str[0], ii.str[1]
    mr['GEOID'] = mr['GEOID'].astype(str).str.extract(r'(\d+)')[0].str.zfill(5)
    g = (mr.groupby(['GEOID', 'date'])
           .apply(lambda d: pd.Series({'mean_non': _wmean(d.m_non, d.n_non), 'mean_irrig': _wmean(d.m_irr, d.n_irr)}),
                  include_groups=False).reset_index())
    g = g.dropna(subset=['mean_non', 'mean_irrig']); g['dT'] = g.mean_irrig - g.mean_non
    return g

def landsat_scenes(R):
    SM = R['_ctx'][1]
    sc = SM['scene'].astype(str)
    d = pd.DataFrame({'GEOID': sc.str.split('|').str[1].str.extract(r'(\d+)')[0].str.zfill(5).values,
                      'date': pd.to_datetime(sc.str.extract(r'_(\d{8})_')[0], format='%Y%m%d', errors='coerce').values,
                      'mean_irrig': R['ti'], 'mean_non': R['tn']})
    d = d.dropna(subset=['mean_non', 'mean_irrig']); d['dT'] = d.mean_irrig - d.mean_non
    return d

MOD_CACHE = OUT + '/results/modis_county_scene.pkl'
modis = pd.read_pickle(MOD_CACHE) if os.path.exists(MOD_CACHE) else load_modis()
modis.to_pickle(MOD_CACHE); land = landsat_scenes(R_maize)
key = lambda d: d.GEOID + '_' + d.date.dt.strftime('%Y-%m-%d')
lk, mk = land.assign(k=key(land)).groupby('k').dT.mean(), modis.assign(k=key(modis)).groupby('k').dT.mean()
common = lk.index.intersection(mk.index)
STATS = {}
STATS['modis'] = dict(n_modis=len(modis), modis_mean=-modis.dT.mean(), n_land=len(land), land_mean=-land.dT.mean(),
                      n_common=len(common), land_common=-lk[common].mean(), modis_common=-mk[common].mean())

# ---------- shared panel helpers ----------
def scatter_11(ax, x, y, color, lim=(10, 55)):
    ax.scatter(x, y, s=1.2, color=color, alpha=0.15, lw=0, rasterized=True)
    ax.plot(lim, lim, ls='--', color='k', lw=0.6, label='1:1')
    cf = np.polyfit(x, y, 2); xx = np.linspace(np.percentile(x, 0.5), np.percentile(x, 99.5), 200)
    ax.plot(xx, np.polyval(cf, xx), color=COL['non'], lw=1.0, label='Quadratic fit')
    ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_aspect('equal'); ax.minorticks_on()

# all four screenshots cover the same area (part of Chase County, NE)
EXTENT = (-102.040, -101.667, 40.393, 40.662)        # lon min, lon max, lat min, lat max

def image_cell(fig, ss, path, letter, extent=EXTENT, ylabel=True):
    img = plt.imread(path); h, w = img.shape[:2]
    ax = fig.add_subplot(ss)
    ax.imshow(img, extent=extent, aspect='auto', interpolation='none')
    ax.set_box_aspect(h / w)                            # keep the screenshot's pixel aspect
    ax.set_xticks(np.linspace(extent[0], extent[1], 5)); ax.set_yticks(np.linspace(extent[2], extent[3], 5))
    ax.xaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.2f'))
    ax.set_xlabel('Longitude (°)')
    if ylabel: ax.set_ylabel('Latitude (°)')
    for sp in ax.spines.values(): sp.set_visible(True)
    ax.set_anchor('C')
    if letter:
        plabel(ax, letter)
    return ax

from matplotlib.colors import ListedColormap, Normalize
def lst_cmap():
    """Colour scale sampled from the Earth Engine legend screenshot (25–53 °C)."""
    im = plt.imread(IMG['colorbar'])[..., :3]
    sat = im.max(2) - im.min(2)
    r = int(np.argmax((sat > 0.4).sum(1)))
    cols = np.where(sat[r] > 0.4)[0]
    return ListedColormap(im[r, cols[0]:cols[-1] + 1])

def colorbar_cell(fig, ss, path=None, width=0.5, vmin=25, vmax=53):
    ax = fig.add_subplot(ss); pos = ax.get_position(); W = pos.width * width
    ax.set_position([pos.x0 + (pos.width - W) / 2, pos.y0 + pos.height * 0.45, W, pos.height * 0.35])
    cb = mpl.colorbar.ColorbarBase(ax, cmap=lst_cmap(), norm=Normalize(vmin, vmax), orientation='horizontal',
                                   ticks=[25, 32, 39, 46, 53])
    cb.set_label('Land surface temperature (°C)'); cb.outline.set_linewidth(0.5)
    return ax

def align_columns(fig, ref_axes, rows):
    """Give every axis in each column the same left edge and width as the reference
    (square, equal-aspect) x-y plot in that column, so all rows line up."""
    fig.canvas.draw()
    for ref, axs in zip(ref_axes, rows):
        ref.apply_aspect(); p = ref.get_position()
        for ax in axs:
            q = ax.get_position(); ax.set_position([p.x0, q.y0, p.width, q.height])

# ---------- Fig 1: MODIS vs Landsat ----------
def fig1_modis():
    fig = plt.figure(figsize=(160 * MM, 225 * MM))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1, 0.12, 1.15, 1.0], hspace=0.45, wspace=0.2)
    im_a = image_cell(fig, gs[0, 0], IMG['landsat'], 'a'); im_b = image_cell(fig, gs[0, 1], IMG['modis'], 'b')   # each image above its own x-y plot
    for a_, s_ in ((im_a, 'Landsat LST, 30 m'), (im_b, 'MODIS LST, 1 km')): a_.text(1.0, 1.02, s_, transform=a_.transAxes, ha='right', va='bottom')
    colorbar_cell(fig, gs[1, :], width=0.45)
    COLS = [[im_a], [im_b]]; REF = []
    for j, (d, s, l) in enumerate([(land, 'Landsat', 'c'), (modis, 'MODIS', 'd')]):
        ax = fig.add_subplot(gs[2, j]); REF.append(ax)
        scatter_11(ax, d.mean_non, d.mean_irrig, SENSOR[s], lim=(0, 60))
        ax.set_xlabel('Non-irrigated maize LST (°C)'); ax.set_ylabel('Irrigated maize LST (°C)')
        ax.text(0.97, 0.04, f'{s} ({"30 m" if s == "Landsat" else "1 km"})', transform=ax.transAxes, ha='right')
        if j == 0: ax.legend(loc='upper left', handlelength=1.5)
        plabel(ax, l)
    ax = fig.add_subplot(gs[3, 0]); bins = np.arange(-20, 8.25, 0.25)
    for d, s in [(land.dT, 'Landsat'), (modis.dT, 'MODIS')]:
        ax.hist(d, bins=bins, density=True, histtype='step', color=SENSOR[s], lw=0.9, label=f'{s} (mean {d.mean():.1f} °C)')
        ax.axvline(d.mean(), color=SENSOR[s], lw=0.8, ymax=0.75)
    ax.axvline(0, color='k', ls='--', lw=0.6, ymax=0.75); ax.set_xlim(-20, 8)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.35)   # headroom so the legend clears the mean lines
    ax.set_xlabel('Irrigated − non-irrigated LST (°C)'); ax.set_ylabel('Density')
    ax.legend(loc='upper left', handlelength=1.5); ax.minorticks_on(); plabel(ax, 'e'); COLS[0].append(ax)
    ax = fig.add_subplot(gs[3, 1]); edges = np.arange(8, 56, 3)
    for d, s in [(land, 'Landsat'), (modis, 'MODIS')]:
        g = d.groupby(pd.cut(d.mean_non, edges), observed=True).dT.agg(['mean', 'sem', 'count']); g = g[g['count'] >= 50]
        xc = [iv.mid for iv in g.index]
        ax.fill_between(xc, g['mean'] - 1.96 * g['sem'], g['mean'] + 1.96 * g['sem'], color=SENSOR[s], alpha=BAND_ALPHA, lw=0)
        ax.plot(xc, g['mean'], color=SENSOR[s], marker='o', ms=2, label=s)
    ax.axhline(0, color='k', ls='--', lw=0.6)
    ax.set_xlabel('Non-irrigated maize LST (°C)'); ax.set_ylabel('Irrigated − non-irrigated LST (°C)')
    ax.legend(loc='lower left', handlelength=1.5); ax.minorticks_on(); plabel(ax, 'f'); COLS[1].append(ax)
    align_columns(fig, REF, COLS)
    save(fig, 'Fig1_modis_vs_landsat'); return fig

# ---------- ED 1: cooling ----------
def ed1_cooling(Rm, Rs):
    fig = plt.figure(figsize=(160 * MM, 225 * MM))
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1, 0.12, 1.15, 1.0], hspace=0.45, wspace=0.2)
    im_a = image_cell(fig, gs[0, 0], IMG['landsat'], 'a'); im_b = image_cell(fig, gs[0, 1], IMG['cdl'], 'b')
    for a_, s_ in ((im_a, 'Landsat LST, 30 m'), (im_b, 'Cropland Data Layer')): a_.text(1.0, 1.02, s_, transform=a_.transAxes, ha='right', va='bottom')
    COLS = [[im_a], [im_b]]; REF = []
    colorbar_cell(fig, gs[1, 0], width=0.9)
    for j, (R, l1, l2) in enumerate([(Rm, 'c', 'e'), (Rs, 'd', 'f')]):
        ok = np.isfinite(R['ti']) & np.isfinite(R['tn']); x, y = R['tn'][ok], R['ti'][ok]
        ax = fig.add_subplot(gs[2, j]); REF.append(ax); scatter_11(ax, x, y, COL['irr'])
        ax.set_xlabel('Non-irrigated LST (°C)'); ax.set_ylabel('Irrigated LST (°C)')
        ax.text(0.97, 0.04, CROPNAME[R['crop']], transform=ax.transAxes, ha='right')
        if j == 0: ax.legend(loc='upper left', handlelength=1.5)
        plabel(ax, l1)
        d = y - x; ax = fig.add_subplot(gs[3, j])
        ax.text(0.03, 0.70, CROPNAME[R['crop']], transform=ax.transAxes, ha='left', va='top')
        ax.hist(d, bins=np.arange(-20, 6.5, 0.5), histtype='step', color=COL['irr'], lw=0.9)
        ax.axvline(0, color='k', ls='--', lw=0.6)
        ax.axvline(d.mean(), color=COL['non'], lw=0.8, label=f'Mean {d.mean():.1f} °C')
        ax.axvline(np.median(d), color=COL['non'], lw=0.8, ls=':', label=f'Median {np.median(d):.1f} °C')
        ax.set_xlim(-20, 6); ax.set_xlabel('Irrigated − non-irrigated LST (°C)'); ax.set_ylabel('County-scenes')
        ax.legend(loc='upper left', handlelength=1.5); ax.minorticks_on(); plabel(ax, l2); COLS[j].append(ax)
    align_columns(fig, REF, COLS)
    save(fig, 'ED1_cooling'); return fig

# ---------- ED 2: uncertainty ----------
def ed2_uncertainty(Rm, Rs):
    fig = plt.figure(figsize=(W2, 80 * MM)); gs = GridSpec(1, 2, figure=fig, wspace=0.25)
    a, _ = sat_block(fig, gs[0], Rm, mode='full', label='a', title=False, legend=True)
    b, _ = sat_block(fig, gs[1], Rs, mode='full', label='b', title=False, legend=False)
    lo, hi = min(a.get_ylim()[0], b.get_ylim()[0]), max(a.get_ylim()[1], b.get_ylim()[1]); a.set_ylim(lo, hi); b.set_ylim(lo, hi)
    save(fig, 'ED2_uncertainty'); return fig

# ---------- SI 1: county yields ----------
def si1_yields():
    fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={'wspace': 0.25})
    for ax, crop, l in zip(axs, ('maize', 'soy'), 'ab'):
        y = load_yield(crop)
        for g in ('irr', 'non'):
            s = y.dropna(subset=[g]).groupby('year')[g]
            q = s.quantile([0.25, 0.5, 0.75]).unstack()
            ax.fill_between(q.index, q[0.25], q[0.75], color=COL[g], alpha=BAND_ALPHA, lw=0)
            ax.plot(q.index, q[0.5], color=COL[g], marker='o', ms=2, label=LAB[g])
        ax.set_xlabel('Year'); ax.set_ylabel(f'{CROPNAME[crop]} yield (bu ac$^{{-1}}$)'); ax.minorticks_on()
        if l == 'a': ax.legend(loc='upper left', handlelength=1.5)
        plabel(ax, l)
    save(fig, 'SI1_county_yields'); return fig

# ---------- SI 2: ΔT distribution (field records) ----------
def si2_dT(G, name='SI2_dT_distribution'):
    P = G['P']; P = P[P.is_irr & (P.n_dry_nbr >= 5)]; dt = P.dT   # same sample as the paper's 1.9 °C (>=5 dryland neighbours)
    cool = P[P.tmax_c <= P.tmax_c.quantile(1 / 3)].dT; hot = P[P.tmax_c >= P.tmax_c.quantile(2 / 3)].dT
    STATS['dT_' + G['crop']] = dict(n=len(dt), mean=dt.mean(), cool=cool.mean(), hot=hot.mean(), frac_cooler=(dt < 0).mean())
    fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={'wspace': 0.25})
    ax = axs[0]; ax.hist(dt, bins=np.arange(-15, 10.5, 0.5), histtype='step', color=COL['irr'], lw=0.9)
    ax.axvline(0, color='k', lw=0.6); ax.axvline(dt.mean(), color=COL['non'], ls='--', lw=0.8, label=f'Mean {dt.mean():.2f} °C')
    ax.set_xlabel('ΔT, irrigated − non-irrigated (°C)'); ax.set_ylabel('Field-scenes'); ax.legend(loc='upper left'); plabel(ax, 'a')
    ax.text(0.97, 0.95, CROPNAME[G['crop']], transform=ax.transAxes, ha='right', va='top')
    ax = axs[1]; bins = np.arange(-12, 8, 0.5)
    for d, c, lab in [(cool, WCOL['2–6 in'], 'Cool days'), (hot, COL['non'], 'Hot days')]:
        ax.hist(d, bins=bins, density=True, histtype='step', color=c, lw=0.9, label=f'{lab} (mean {d.mean():.2f} °C)')
    ax.axvline(0, color='k', lw=0.6); ax.set_xlabel('ΔT, irrigated − non-irrigated (°C)'); ax.set_ylabel('Density')
    ax.legend(loc='upper left'); plabel(ax, 'b')
    for a in axs: a.minorticks_on()
    save(fig, name); return fig

# ---------- SI 2, old method (as in the original notebook) ----------
#   reference = mean LST of ALL dryland fields within 10 km (>= 1 dryland, >= 4 fields in the NRD-scene);
#   cool / hot days = thirds of 'scene_bg' = mean LST of all fields in that NRD and scene (NOT station Tmax)
def paired_old(G, r_km=10.0, min_dry=1, min_tot=4):
    out = []
    for _, s in G['sc'].groupby(['date', 'nrd_name']):
        if len(s) < min_tot or s.is_dry.sum() < min_dry:
            continue
        dry = s[s.is_dry]; tree = cKDTree(dry[['x', 'y']].to_numpy()); dl = dry.lst.to_numpy()
        pts, lst = s[['x', 'y']].to_numpy(), s.lst.to_numpy()
        dT = np.array([lst[i] - dl[idx].mean() if len(idx := tree.query_ball_point(pts[i], r_km)) >= min_dry else np.nan
                       for i in range(len(s))])
        out.append(s.assign(dT=dT, scene_bg=s.lst.mean()))
    P = pd.concat(out).dropna(subset=['dT'])
    return P[P.is_irr]

def si2_dT_old(G, name='SI2_dT_distribution_oldmethod'):
    P = paired_old(G); dt = P.dT
    q1, q2 = P.scene_bg.quantile([1 / 3, 2 / 3])
    cool, hot = P[P.scene_bg <= q1].dT, P[P.scene_bg >= q2].dT
    STATS['dTold_' + G['crop']] = dict(n=len(dt), mean=dt.mean(), cool=cool.mean(), hot=hot.mean(), frac_cooler=(dt < 0).mean())
    fig, axs = plt.subplots(1, 2, figsize=(W2, 62 * MM), gridspec_kw={'wspace': 0.25})
    ax = axs[0]; ax.hist(dt, bins=np.arange(-15, 10.5, 0.5), histtype='step', color=COL['irr'], lw=0.9)
    ax.axvline(0, color='k', lw=0.6); ax.axvline(dt.mean(), color=COL['non'], ls='--', lw=0.8, label=f'Mean {dt.mean():.2f} °C')
    ax.set_xlabel('ΔT, irrigated − dryland (°C)'); ax.set_ylabel('Field-scenes'); ax.legend(loc='upper left'); plabel(ax, 'a')
    ax = axs[1]; bins = np.arange(-12, 8, 0.5)
    for d, c, lab in [(cool, WCOL['2–6 in'], 'Cool scenes'), (hot, COL['non'], 'Hot scenes')]:
        ax.hist(d, bins=bins, density=True, histtype='step', color=c, lw=0.9, label=f'{lab} (mean {d.mean():.2f} °C)')
    ax.axvline(0, color='k', lw=0.6); ax.set_xlabel('ΔT, irrigated − dryland (°C)'); ax.set_ylabel('Density')
    ax.legend(loc='upper left'); plabel(ax, 'b')
    for a in axs: a.minorticks_on()
    save(fig, name); return fig

# ---------- yield response pinned to zero across a reference range ----------
#   range = [25th pct of non-irrigated, 75th pct of irrigated] scene LST; curve := 0 inside,
#   shifted to stay continuous outside; damage counted only above the upper edge
def ref_range(R, shift=0.0):
    return np.percentile(_temps(R, 'non'), 25) + shift, np.percentile(_temps(R, 'irr'), 75) + shift

def _pin(C, x, lo, hi):
    C = np.array(C, float); one = C.ndim == 1; C = np.atleast_2d(C)
    a = np.array([np.interp(lo, x, c) for c in C]); b = np.array([np.interp(hi, x, c) for c in C])
    out = C.copy(); out[:, x < lo] -= a[:, None]; out[:, (x >= lo) & (x <= hi)] = 0; out[:, x > hi] -= b[:, None]
    return out[0] if one else out

def pin_R(R, shift=0.0):
    lo, hi = ref_range(R, shift); x = R['grid']; R2 = dict(R)
    for k in ('central', 'boot', 'mc', 'sys'):
        R2[k] = {g: _pin(R[k][g], x, lo, hi) for g in ('irr', 'non')}
    R2['coefs'] = {}
    for g in ('irr', 'non'):
        cc = R['centers'][g]; f = R['central'][g]
        S = np.where(cc < lo, np.interp(lo, x, f), np.where(cc > hi, np.interp(hi, x, f), np.interp(cc, x, f)))
        R2['coefs'][g] = R['coefs'][g] - _coef_offset(R, g) - S
    R2['Tref'], R2['range'] = hi, (lo, hi)
    return R2

def pinned_damage(R, shift=0.0):
    R2 = pin_R(R, shift); lo, hi = R2['range']; L, SM = R['_ctx'][0], R['_ctx'][1]; x = R['grid']
    f = {g: (lambda T, c=R2['central'][g]: np.interp(T, x, c)) for g in ('irr', 'non')}
    d = damage_scores(SM, R['ti'], R['tn'], f['irr'], f['non'], hi)
    return dict(shift=shift, lo=lo, hi=hi, **d)

def fig2_pinned(Rm, Rs, Gm, Gs):
    fig = plt.figure(figsize=(W2, 152 * MM)); gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.34)
    P = [pin_R(Rm), pin_R(Rs)]
    a, _ = sat_block(fig, gs[0, 0], P[0], label='a', title=False, legend=True)
    b, _ = sat_block(fig, gs[0, 1], P[1], label='b', title=False, legend=False)
    c, _ = gt_block(fig, gs[1, 0], Gm, label='c', title=False, legend=True)
    d, _ = gt_block(fig, gs[1, 1], Gs, label='d', title=False, legend=False)
    for ax, R2 in ((a, P[0]), (b, P[1])):
        ax.axvspan(*R2['range'], color='0.88', lw=0, zorder=0)
    for p, q in ((a, b), (c, d)):
        lo, hi = min(p.get_ylim()[0], q.get_ylim()[0]), max(p.get_ylim()[1], q.get_ylim()[1]); p.set_ylim(lo, hi); q.set_ylim(lo, hi)
    save(fig, 'Fig2_yield_response_pinned'); return fig

fig1_modis(); plt.show()
fig_2x2(R_maize, R_soy, G_maize, G_soy); save(plt.gcf(), 'Fig2_yield_response'); plt.show()
ed1_cooling(R_maize, R_soy); plt.show()
ed2_uncertainty(R_maize, R_soy); plt.show()
si1_yields(); plt.show()
si2_dT(G_maize); plt.show()
si2_dT_old(G_maize); plt.show()
fig2_pinned(R_maize, R_soy, G_maize, G_soy); plt.show()

# ---------- ground-truth (NRD flow-meter) figures, both crops ----------
#   a: local cooling vs station Tmax by water group; b: yield anomaly vs field LST
for G in (G_maize, G_soy):
    fig_groundtruth(G); plt.show()
si2_dT(G_soy, 'GT_dT_distribution_soy'); plt.show()


# %% [markdown]
# ## Numbers for the text (cooling, MODIS, field records)
# 
# Printed values only.
# 
# **needs NRD field records** (in part)

# %%
D = 62   # days in Jul–Aug (guard: used by damage_scores)
# ═════════════════════════════════════════════════════════════════
# 5. NUMBERS QUOTED IN THE PAPER (current analysis)
# ═════════════════════════════════════════════════════════════════
print('━━ County cooling, yield response and damage (Results §1, §3; Table 1) ━━')
for R in (R_maize, R_soy):
    summarize(R); print()

m = STATS['modis']
print('━━ MODIS vs Landsat (Results §1, Fig. 1) ━━')
print(f"MODIS county-scenes {m['n_modis']:,}: mean cooling {m['modis_mean']:.2f} °C")
print(f"Landsat county-scenes {m['n_land']:,}: mean cooling {m['land_mean']:.2f} °C")
print(f"days seen by both {m['n_common']:,}: Landsat {m['land_common']:.2f} °C vs MODIS {m['modis_common']:.2f} °C\n")

print('━━ Field records: local cooling (Results §1, SI Fig. 2) ━━')
for G in (G_maize, G_soy):
    gt_numbers(G)
    P = G['P'][G['P'].is_irr & (G['P'].n_dry_nbr >= 5)]
    t = P.tmax_c.quantile([1 / 3, 2 / 3]).values
    print(f"  cooling coolest third {-P[P.tmax_c <= t[0]].dT.mean():.1f} °C, hottest third {-P[P.tmax_c >= t[1]].dT.mean():.1f} °C")
    if G['crop'] == 'maize':
        h = P[(P.tmax_c >= 33) & (P.tmax_c <= 37)]
        print('  near 35 °C station max, cooling by water group:', (-h.groupby('grp').dT.mean()).round(1).to_dict())
    Dd = G['P'][G['P'].is_dry & (G['P'].n_dry_nbr >= 5)]
    print(f"  dryland vs dryland neighbours: mean {Dd.dT.mean():+.2f} °C")
for c in ('maize', 'soy'):
    d = STATS['dT_' + c]
    print(f"SI2 {c}: n {d['n']:,}, mean {d['mean']:+.2f}, cool days {d['cool']:+.2f}, hot days {d['hot']:+.2f}, cooler {100*d['frac_cooler']:.0f}%")
print()

print('━━ Field-level heat sensitivity (Results §2, ED Table 1) ━━')
for G in (G_maize, G_soy):
    out, Ebar, mod = nrd_decomposition(G)
    ci = mod.conf_int()
    rows = []
    for g in ['dry', 'w2_6', 'w6_10', 'w10']:
        r = {'group': g}
        for h in ['34_38', 'ge38']:
            k = f'E_{h}_{g}'
            r[h] = f"{100*mod.params[k]:+.1f} [{100*ci.loc[k,0]:+.1f}, {100*ci.loc[k,1]:+.1f}]"
        rows.append(r)
    print(pd.DataFrame(rows).to_string(index=False)); print()

d = STATS['dTold_maize']
print(f"SI2 maize, OLD method (10 km, split by scene warmth): n {d['n']:,}, mean {d['mean']:+.2f}, "
      f"cool {d['cool']:+.2f}, hot {d['hot']:+.2f}, cooler {100*d['frac_cooler']:.0f}%\n")

print('━━ Yield response pinned to zero over [p25 non-irrigated, p75 irrigated] (central estimate) ━━')
for R in (R_maize, R_soy):
    rows = [pinned_damage(R, s) for s in (-2, -1, 0, 1, 2)]
    df = pd.DataFrame(rows)
    for k in ('exposure', 'sensitivity', 'combined'):
        df[k] = (100 * df[k]).round(1)
    df['base'] = df['base'].round(4); df['lo'] = df['lo'].round(1); df['hi'] = df['hi'].round(1)
    print(R['crop'].upper(), '(shift = both edges moved by this many °C)')
    print(df[['shift', 'lo', 'hi', 'N', 'base', 'exposure', 'sensitivity', 'combined']].to_string(index=False)); print()


# %% [markdown]
# ## Field-level (30 m) pipeline
# 
# Main analysis: field LST histograms for every county and scene, yield response, Monte Carlo and offset sensitivity.

# %%

# ═════════════════════════════════════════════════════════════════
# 6. FIELD-LEVEL PIPELINE (Export 3, CSB field polygons)
#    • every field-scene temperature is one observation; each field in a county
#      gets that county's yield (exposure = share of the class's field-scenes in
#      each temperature bin × 62 days, per county-year)
#    • response pinned to zero over [p25 non-irrigated, p75 irrigated] field LST;
#      damage counted only above the upper edge
#    • Monte Carlo: one draw per field per year (irrigated if u < p), applied to
#      every scene of that year
#    • systematic grid (5 offsets × 3 prior strengths) and county-year bootstrap
#      as in cell 1
#    Needs cells 0–1 (helpers: fit_bins, gcv_lambda, _spl, load_yield, ckey,
#    logit_adjust, LST_C, P_C, D, CFG) and cell 3 (style) for the figure.
# ═════════════════════════════════════════════════════════════════
import ast, glob, os, time, numpy as np, pandas as pd

D = 62
GRID = np.linspace(0, 60, 601)


# ---------------- loading ----------------
def load_e3(crop, min_frac=0.5, src=None):
    src = src or f'{EXP}/LST_csb_hist_{crop}'
    fs = sorted(glob.glob(f'{src}/*.csv'))
    cols = {k: [] for k in ('scene', 'county', 'year', 'month', 'code', 'n')}
    n_rows = n_use = 0
    for f in fs:
        df = pd.read_csv(f)
        n_rows += len(df)
        df['date_dt'] = pd.to_datetime(df['date'], errors='coerce')
        df = df[df.date_dt.dt.month.isin([7, 8]) & (pd.to_numeric(df.frac_lst_of_crop, errors='coerce') >= min_frac)]
        n_use += len(df)
        for r in df[['scene_id', 'GEOID', 'NAME', 'year', 'date_dt', 'field_hist']].itertuples(index=False):
            s = str(r.field_hist)
            if s in ('', '[]', 'nan', 'None'):
                continue
            a = np.array(ast.literal_eval(s), dtype=np.int64)
            if a.ndim != 2 or not len(a):
                continue
            k = len(a)
            cols['scene'] += [f'{r.scene_id}|{r.GEOID}'] * k
            cols['county'] += [ckey(r.NAME)] * k
            cols['year'] += [int(r.year)] * k
            cols['month'] += [int(r.date_dt.month)] * k
            cols['code'].append(a[:, 0]); cols['n'].append(a[:, 1])
    code, n = np.concatenate(cols['code']), np.concatenate(cols['n'])
    L = pd.DataFrame({'scene': cols['scene'], 'county': cols['county'], 'year': cols['year'],
                      'month': cols['month'], 'lst_bin': code // 20, 'p_bin': code % 20, 'n': n.astype(float)})
    L['sid'] = L.groupby('scene', sort=False).ngroup()
    L['cy'] = L.groupby(['county', 'year'], sort=False).ngroup()
    SM = L.groupby('sid')[['county', 'year', 'month', 'cy', 'scene']].first()
    CY = L.groupby('cy')[['county', 'year']].first()
    years = sorted(L.year.unique())
    print(f'[{crop}] {len(fs)} files, {n_rows:,} county-scenes ({n_use:,} usable), {len(SM):,} with fields, '
          f'{len(CY)} county-years, years {years[0]}–{years[-1]} ({len(years)}), {L.n.sum():,.0f} field-scenes')
    return L, SM, CY


# ---------------- weighted helpers ----------------
def wq(x, w, q):
    """Weighted percentile(s), q in 0–100."""
    o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w); c = (c - 0.5 * w) / c[-1]
    r = np.interp(np.atleast_1d(q) / 100, c, x)
    return float(r[0]) if np.isscalar(q) else r

def qbins_w(T, w, n=20):
    q = np.unique(wq(T, w, np.linspace(0, 100, n + 1)))
    return np.concatenate([[-np.inf], q[1:-1], [np.inf]])

def bidx(T, edges):
    return np.clip(np.searchsorted(edges, T, side='right') - 1, 0, len(edges) - 2)

def centers_w(T, w, edges):
    b = bidx(T, edges); nb = len(edges) - 1
    cnt = np.bincount(b, w, minlength=nb)
    return np.bincount(b, w * T, minlength=nb) / np.maximum(cnt, 1e-12), cnt


# ---------------- design + fit ----------------
def exposure_table(L, CY, T, wt, edges, yld, col):
    nb = len(edges) - 1; ncy = len(CY)
    E = np.bincount(L.cy.values * nb + bidx(T, edges), wt, minlength=ncy * nb).reshape(ncy, nb)
    tot = E.sum(1)
    keep = tot > 0
    E = pd.DataFrame(E[keep] / tot[keep, None] * D, index=CY.index[keep])
    X = E.join(CY).merge(yld[['county', 'year', col]], on=['county', 'year'], how='inner')
    X = X[X[col] > 0].copy()
    X['y'] = np.log(X[col] / X.groupby('county')[col].transform('mean'))
    return X

def spline_w(cen, coef, cnt, lam, lo99, hi99):
    m = (cnt > 10) & np.isfinite(cen)
    o = np.argsort(cen[m])
    sp = _spl(cen[m][o], coef[m][o], np.sqrt(cnt[m][o]), lam)
    return lambda T: sp(np.clip(T, lo99, hi99))

def pinned(f, lo, hi):
    a, b = float(np.ravel(f(lo))[0]), float(np.ravel(f(hi))[0])   # f may return a length-1 array
    return lambda T: np.where(T < lo, f(T) - a, np.where(T > hi, f(T) - b, 0.0))

def damage_w(L, T, w, f_irr, f_non, hi):
    """Field-weighted heat damage per county-year (log units over Jul–Aug)."""
    n, cy = L.n.values, L.cy.values
    out = {}
    for i, wt in (('irr', n * w), ('non', n * (1 - w))):
        tot = pd.Series(wt).groupby(cy).sum()
        for j, f in (('irr', f_irr), ('non', f_non)):
            v = np.where(T > hi, np.minimum(0.0, f(T)), 0.0)
            out[(i, j)] = (pd.Series(wt * v).groupby(cy).sum() / tot * D)[tot > 0]
    common = out[('irr', 'irr')].index.intersection(out[('non', 'non')].index)
    s = {k: float(v.loc[common].mean()) for k, v in out.items()}
    base = s[('non', 'non')]
    red = lambda k: (s[k] - base) / abs(base) if base != 0 else np.nan
    return dict(N=len(common), base=base, exposure=red(('irr', 'non')),
                sensitivity=red(('non', 'irr')), combined=red(('irr', 'irr')))

def fit_once(L, CY, yld, T, w, design, X_override=None):
    res = {}
    for g, wt in (('irr', L.n.values * w), ('non', L.n.values * (1 - w))):
        e, ref, lam, cen0, cnt0, lo99, hi99 = design[g]
        X = exposure_table(L, CY, T, wt, e, yld, g) if X_override is None else X_override[g]
        coef = fit_bins(X, len(e) - 1, ref)
        f = spline_w(cen0, coef, cnt0, lam, lo99, hi99)
        fp = pinned(f, *design['range'])
        res[g] = dict(coef=coef, f_raw=f, f=fp, curve=fp(GRID), X=X)
    return res


# ---------------- final response: piecewise linear with a fixed kink, 0 at the kink ----------------
PW_KINK = {'maize': 36.5, 'soy': 35.0}   # maize: estimated breakpoint; soybean: chosen (breakpoint poorly constrained)

def pw_fit(L, CY, yld, T, wt, g, k):
    """County + year FE regression of log yield on the days-weighted basis [T - k, max(T - k, 0)].
    Returns the two slopes (below the kink, change above it) and the county-year table (for bootstraps)."""
    cy = L.cy.values; ncy = len(CY); tot = np.bincount(cy, wt, ncy); keep = tot > 0
    B = np.column_stack([T - k, np.maximum(T - k, 0)])
    E = np.column_stack([np.bincount(cy, wt * B[:, j], ncy) for j in range(2)])[keep] / tot[keep, None] * D
    X = pd.DataFrame(E, index=CY.index[keep]).join(CY)
    X = X.merge(yld[['county', 'year', g]], on=['county', 'year'], how='inner')
    X = X[X[g] > 0].copy()
    X['y'] = np.log(X[g] / X.groupby('county')[g].transform('mean'))
    return pw_ols(X), X

def pw_ols(X):
    M = np.column_stack([X[[0, 1]].values,
                         pd.get_dummies(X['county'], drop_first=True).values.astype(float),
                         pd.get_dummies(X['year'], drop_first=True).values.astype(float), np.ones(len(X))])
    return np.linalg.lstsq(M, X['y'].values, rcond=None)[0][:2]

def pw_curve(b, k, T=None):
    T = GRID if T is None else T
    return b[0] * (T - k) + b[1] * np.maximum(T - k, 0)

def pw_damage(L, T, w, b_non, k, lo99, hi99):
    """Non-irrigated line (0 at k) applied to each class's field temperatures; only days above k with
    negative values count; the line is held constant beyond the non-irrigated 1st–99th percentile."""
    n, cy = L.n.values, L.cy.values
    v = np.where(T > k, np.minimum(0.0, pw_curve(b_non, k, np.clip(T, lo99, hi99))), 0.0)
    out = {}
    for i, wt in (('irr', n * w), ('non', n * (1 - w))):
        tot = pd.Series(wt).groupby(cy).sum()
        out[i] = (pd.Series(wt * v).groupby(cy).sum() / tot * D)[tot > 0]
    common = out['irr'].index.intersection(out['non'].index)
    base, expo = float(out['non'].loc[common].mean()), float(out['irr'].loc[common].mean())
    return dict(N=len(common), base=base, exposure=100 * (expo - base) / abs(base) if base else np.nan)


# ---------------- driver ----------------
def run_field(crop, n_mc=50, n_boot=200, seed=20261026, shifts=(-2, -1, 0, 1, 2)):
    t0 = time.time()
    L, SM, CY = load_e3(crop)
    yld = load_yield(crop)
    T0 = LST_C[L.lst_bin.values]
    w0 = (P_C[L.p_bin.values] >= 0.5).astype(float)
    n = L.n.values
    wi, wn = n * w0, n * (1 - w0)
    lo, hi = float(wq(T0, wn, 25)), float(wq(T0, wi, 75))
    design = {'range': (lo, hi)}
    for g, wt in (('irr', wi), ('non', wn)):
        e = qbins_w(T0, wt)
        cen, cnt = centers_w(T0, wt, e)
        ref = int(np.argmin(np.abs(np.where(cnt > 0, cen, np.inf) - (lo + hi) / 2)))
        X = exposure_table(L, CY, T0, wt, e, yld, g)
        coef = fit_bins(X, len(e) - 1, ref)
        m = (cnt > 10) & np.isfinite(cen); o = np.argsort(cen[m])
        lam = gcv_lambda(cen[m][o], coef[m][o], np.sqrt(cnt[m][o]))
        lo99, hi99 = wq(T0, wt, [1, 99])
        design[g] = (e, ref, lam, cen, cnt, float(lo99), float(hi99))
        print(f'  {g}: {len(X)} county-years with yield, GCV lambda = {lam:.3g}')
    print(f'  reference range {lo:.1f}–{hi:.1f} °C  ({time.time()-t0:.0f}s)')

    central = fit_once(L, CY, yld, T0, w0, design)
    dmg = damage_w(L, T0, w0, central['irr']['f'], central['non']['f'], hi)
    kk = PW_KINK[crop]; lo99n, hi99n = design['non'][5], design['non'][6]
    pwc = {g: pw_fit(L, CY, yld, T0, n * (w0 if g == 'irr' else 1 - w0), g, kk) for g in ('irr', 'non')}
    pw_dmg = pw_damage(L, T0, w0, pwc['non'][0], kk, lo99n, hi99n)
    pw_sys, pw_mc, pw_boot_dmg, pw_boot = [], [], [], {'irr': [], 'non': []}
    pw_sys_curves, pw_mc_curves = {'irr': [], 'non': []}, {'irr': [], 'non': []}

    # reference-range shifts (central classification; same spline, range moved)
    dmg_shift = []
    for s in shifts:
        l2, h2 = lo + s, hi + s
        fi, fn = pinned(central['irr']['f_raw'], l2, h2), pinned(central['non']['f_raw'], l2, h2)
        dmg_shift.append(dict(shift=s, lo=l2, hi=h2, **damage_w(L, T0, w0, fi, fn, h2)))

    # systematic grid: offsets × prior strengths
    off = CFG[crop]['offset']
    sys_curves, sys_dmg = {'irr': [], 'non': []}, []
    for o_ in (-off, -off / 2, 0.0, off / 2, off):
        for s_ in (0.5, 1.0, 2.0):
            w = (logit_adjust(P_C, s_)[L.p_bin.values] >= 0.5).astype(float)
            T = T0 + o_
            r = fit_once(L, CY, yld, T, w, design)
            for g in ('irr', 'non'):
                sys_curves[g].append(r[g]['curve'])
            sys_dmg.append(dict(offset=o_, strength=s_, **damage_w(L, T, w, r['irr']['f'], r['non']['f'], hi)))
            bsy = {g: pw_fit(L, CY, yld, T, n * (w if g == 'irr' else 1 - w), g, kk)[0] for g in ('irr', 'non')}
            for g in ('irr', 'non'): pw_sys_curves[g].append(pw_curve(bsy[g], kk))
            pw_sys.append(dict(offset=o_, strength=s_, **pw_damage(L, T, w, bsy['non'], kk, lo99n, hi99n)))
    print(f'  systematic grid done ({time.time()-t0:.0f}s)')

    # Monte Carlo: one draw per field per year
    fields = L.groupby(['sid', 'p_bin']).n.sum().reset_index()
    fields['cy'] = SM.cy.values[fields.sid.values]
    N = fields.groupby(['cy', 'p_bin']).n.max()                  # fields per county-year and p bin
    Ncy, Nk = N.index.get_level_values(0).values, N.index.get_level_values(1).values
    Nn = np.rint(N.values).astype(int)
    rng = np.random.default_rng(seed)
    mc_curves, mc_dmg = {'irr': [], 'non': []}, []
    for it in range(n_mc):
        frac = np.zeros((len(CY), 20))
        frac[Ncy, Nk] = rng.binomial(Nn, P_C[Nk]) / np.maximum(Nn, 1)
        w = frac[L.cy.values, L.p_bin.values]
        r = fit_once(L, CY, yld, T0, w, design)
        for g in ('irr', 'non'):
            mc_curves[g].append(r[g]['curve'])
        mc_dmg.append(damage_w(L, T0, w, r['irr']['f'], r['non']['f'], hi))
        bmc = {g: pw_fit(L, CY, yld, T0, n * (w if g == 'irr' else 1 - w), g, kk)[0] for g in ('irr', 'non')}
        for g in ('irr', 'non'): pw_mc_curves[g].append(pw_curve(bmc[g], kk))
        pw_mc.append(pw_damage(L, T0, w, bmc['non'], kk, lo99n, hi99n))
    print(f'  Monte Carlo ({n_mc}) done ({time.time()-t0:.0f}s)')

    # bootstrap county-years (central classification)
    boot = {'irr': [], 'non': []}
    rngb = np.random.default_rng(seed + 1)
    for _ in range(n_boot):
        Xo = {g: central[g]['X'].iloc[rngb.integers(0, len(central[g]['X']), len(central[g]['X']))] for g in ('irr', 'non')}
        r = fit_once(L, CY, yld, T0, w0, design, X_override=Xo)
        for g in ('irr', 'non'):
            boot[g].append(r[g]['curve'])
        bb = {g: pw_ols(pwc[g][1].iloc[rngb.integers(0, len(pwc[g][1]), len(pwc[g][1]))]) for g in ('irr', 'non')}
        for g in ('irr', 'non'):
            pw_boot[g].append(pw_curve(bb[g], kk))
        pw_boot_dmg.append(pw_damage(L, T0, w0, bb['non'], kk, lo99n, hi99n))
    print(f'  bootstrap ({n_boot}) done ({time.time()-t0:.0f}s)')

    # cooling: class-mean field LST per county-scene
    sid = L.sid.values; ns = len(SM)
    si, sn = np.bincount(sid, wi, ns), np.bincount(sid, wn, ns)
    with np.errstate(invalid='ignore', divide='ignore'):
        ti = np.where(si > 0, np.bincount(sid, wi * T0, ns) / si, np.nan)
        tn = np.where(sn > 0, np.bincount(sid, wn * T0, ns) / sn, np.nan)
    d = ti - tn; ok = np.isfinite(d)
    q = pd.qcut(tn[ok], 5, labels=False)
    cool = dict(n_pair=int(ok.sum()), dT_mean=float(d[ok].mean()), dT_median=float(np.median(d[ok])),
                dT_p5=float(np.percentile(d[ok], 5)), dT_p95=float(np.percentile(d[ok], 95)),
                frac_cooler=float((d[ok] < 0).mean()),
                dT_by_quintile=[float(d[ok][q == k].mean()) for k in range(5)],
                p95_scene_irr=float(np.nanpercentile(ti, 95)), p95_scene_non=float(np.nanpercentile(tn, 95)),
                p95_field_irr=float(wq(T0, wi, 95)), p95_field_non=float(wq(T0, wn, 95)),
                share_irr_fields=float(wi.sum() / n.sum()))

    # bin coefficients (dots) on the pinned scale
    dots = {}
    for g in ('irr', 'non'):
        e, ref, lam, cen, cnt = design[g][:5]
        f = central[g]['f_raw']
        S = np.where(cen < lo, f(lo), np.where(cen > hi, f(hi), f(cen)))
        dots[g] = (cen, central[g]['coef'] - S, cnt)

    PW = dict(kink=kk, b={g: pwc[g][0] for g in ('irr', 'non')}, central={g: pw_curve(pwc[g][0], kk) for g in ('irr', 'non')},
              boot={g: np.array(v) for g, v in pw_boot.items()}, dmg=pw_dmg, dmg_boot=pd.DataFrame(pw_boot_dmg),
              dmg_mc=pd.DataFrame(pw_mc), dmg_sys=pd.DataFrame(pw_sys),
              mc_curves={g: np.array(v) for g, v in pw_mc_curves.items()}, sys_curves={g: np.array(v) for g, v in pw_sys_curves.items()})
    print(f"  piecewise (kink {kk} °C): base {pw_dmg['base']:+.4f}, exposure {pw_dmg['exposure']:.1f}%")
    RF = dict(pw=PW, crop=crop, grid=GRID, range=(lo, hi), design=design, central={g: central[g]['curve'] for g in ('irr', 'non')},
              boot={g: np.array(v) for g, v in boot.items()}, mc={g: np.array(v) for g, v in mc_curves.items()},
              sys={g: np.array(v) for g, v in sys_curves.items()}, dots=dots,
              dmg=dmg, dmg_shift=pd.DataFrame(dmg_shift), dmg_mc=pd.DataFrame(mc_dmg), dmg_sys=pd.DataFrame(sys_dmg),
              cool=cool, ti=ti, tn=tn, T=T0, wi=wi, wn=wn,
              n_cy_yield={g: len(central[g]['X']) for g in ('irr', 'non')}, n_fields=float(n.sum()))
    pd.to_pickle({k: v for k, v in RF.items() if k not in ('T', 'wi', 'wn')}, f'{OUT}/results/{crop}_field_results.pkl')
    print(f'[{crop}] done ({time.time()-t0:.0f}s)')
    return RF


def summarize_field(RF):
    c, d, mc, sy = RF['cool'], RF['dmg'], RF['dmg_mc'], RF['dmg_sys']
    lo, hi = RF['range']
    pct = lambda s: 100 * s
    print(f"== {RF['crop'].upper()} (field level, CSB) ==  reference range {lo:.1f}–{hi:.1f} °C; "
          f"{RF['n_fields']:,.0f} field-scenes, {100*c['share_irr_fields']:.1f}% irrigated")
    print(f"cooling (class-mean field LST, same county-scene): mean {-c['dT_mean']:.2f}, median {-c['dT_median']:.2f}, "
          f"5–95% {-c['dT_p95']:.2f}–{-c['dT_p5']:.2f}, cooler in {100*c['frac_cooler']:.1f}% of {c['n_pair']:,}")
    print('cooling by non-irr LST quintile:', [round(-x, 1) for x in c['dT_by_quintile']])
    print(f"95th pct LST — county-scene means: irr {c['p95_scene_irr']:.1f} vs non {c['p95_scene_non']:.1f}; "
          f"fields: irr {c['p95_field_irr']:.1f} vs non {c['p95_field_non']:.1f}")
    print(f"county-years with yield: {RF['n_cy_yield']}")
    print(f"DAMAGE central (N={d['N']}): base {d['base']:.4f} | exposure {pct(d['exposure']):.1f}% | "
          f"sensitivity {pct(d['sensitivity']):.1f}% | combined {pct(d['combined']):.1f}%")
    for k in ('base', 'exposure', 'sensitivity', 'combined'):
        f = 1 if k == 'base' else 100
        q = np.percentile(mc[k], [2.5, 97.5]) * f
        print(f"  {k:11s} MC [{q[0]:.3f}, {q[1]:.3f}] | offset/prior grid [{sy[k].min()*f:.3f}, {sy[k].max()*f:.3f}]")
    ds = RF['dmg_shift'].copy()
    for k in ('exposure', 'sensitivity', 'combined'):
        ds[k] = (100 * ds[k]).round(1)
    ds[['lo', 'hi']] = ds[['lo', 'hi']].round(1); ds['base'] = ds['base'].round(4)
    print('reference-range shifts:'); print(ds[['shift', 'lo', 'hi', 'N', 'base', 'exposure', 'sensitivity', 'combined']].to_string(index=False))


# ---------------- run (each crop with CSB files; partial years flagged) ----------------
RFD, NFILES = {}, {}
for crop in ('maize', 'soy'):
    NFILES[crop] = len(glob.glob(f'{EXP}/LST_csb_hist_{crop}/*.csv'))
    if NFILES[crop] == 0:
        print(f'[{crop}] no CSB files yet'); continue
    if NFILES[crop] < 4 * 21:
        print(f'[{crop}] {NFILES[crop]}/84 LST files exported (covers all yield years, 2003–2018)')
    RFD[crop] = run_field(crop); summarize_field(RFD[crop]); print()
RF_maize, RF_soy = RFD['maize'], RFD.get('soy')


# %% [markdown]
# ## Field-level response: setup
# 
# Prepares the fits used by the figure cells.

# %%
# ═════════════════════════════════════════════════════════════════
# 7. FIELD-LEVEL RESPONSE: SETUP AND FUNCTIONAL FORMS (each crop in cell 6)
#    Regression as in cell 6 (log-yield anomaly ~ days in field-LST bins +
#    county + year FE). Curves are 0 at Tref = mean non-irrigated class-mean
#    LST per county-scene. Two functional forms:
#      • smoothing spline through the 20 bin coefficients (λ from GCV) — main
#      • piecewise linear with a fitted kink
#    Everything for one crop is kept in FS[crop].
# ═════════════════════════════════════════════════════════════════
import warnings; warnings.filterwarnings('ignore', category=DeprecationWarning)

def spl_data(S, g, coef):
    e, ref, _, cen, cnt = S['des'][g][:5]
    m = (cnt > 10) & np.isfinite(cen); o = np.argsort(cen[m])
    return cen[m][o], coef[m][o], np.sqrt(cnt[m][o])

def raw_curve(c, g, tref):
    return c[g]['f_raw'](GRID) - float(c[g]['f_raw'](tref))

def wstrip(ax, data, bins, xlabel):
    for g in ('non', 'irr'):
        x, w = data[g]
        ax.hist(x, bins=bins, weights=w, density=True, histtype='step', color=COL[g], lw=0.9, label=LAB[g])
    ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlabel(xlabel); ax.minorticks_on()

# ---- other forms: regress on the class's mean of a basis B(T) per county-year ----
def basis_table(S, g, Bf):
    H = S['HIST'][g]; tot = H.sum(1); keep = tot > 0
    E = (H[keep] / tot[keep, None]) @ Bf(LST_C) * D
    X = pd.DataFrame(E, index=S['CY'].index[keep]).join(S['CY'])
    X = X.merge(S['yld'][['county', 'year', g]], on=['county', 'year'], how='inner')
    X = X[X[g] > 0].copy()
    X['y'] = np.log(X[g] / X.groupby('county')[g].transform('mean'))
    return X, E.shape[1]

def ols_fe(X, k):
    M = np.column_stack([X[list(range(k))].values,
                         pd.get_dummies(X['county'], drop_first=True).values.astype(float),
                         pd.get_dummies(X['year'], drop_first=True).values.astype(float), np.ones(len(X))])
    b, *_ = np.linalg.lstsq(M, X['y'].values, rcond=None)
    return b[:k], float(np.sum((X['y'].values - M @ b) ** 2))

def kinked(k):
    return lambda T: (lambda T: np.column_stack([T, np.maximum(T - k, 0)]))(np.atleast_1d(np.asarray(T, float)))

def rcs(knots):                          # natural (restricted) cubic spline
    t = np.asarray(knots, float); K = len(t); s = (t[-1] - t[0]) ** 2
    p3 = lambda u: np.maximum(u, 0) ** 3
    def f(T):
        T = np.atleast_1d(np.asarray(T, float)); cols = [T]
        for j in range(K - 2):
            cols.append((p3(T - t[j]) - p3(T - t[K - 2]) * (t[K - 1] - t[j]) / (t[K - 1] - t[K - 2])
                         + p3(T - t[K - 1]) * (t[K - 2] - t[j]) / (t[K - 1] - t[K - 2])) / s)
        return np.column_stack(cols)
    return f

def fit_form(S, g, Bf):
    X, k = basis_table(S, g, Bf); b, _ = ols_fe(X, k)
    f = lambda T: Bf(T) @ b - (Bf([S['Tref']]) @ b)[0]
    return dict(curve=f(GRID), f=f)

def kink_search(S, g):
    ssr = {k: ols_fe(*basis_table(S, g, kinked(k)))[1] for k in np.arange(24, 41, 1.0)}
    return min(ssr, key=ssr.get)

def field_setup(crop):
    R_ = RFD[crop]
    L, SM, CY = load_e3(crop); yld = load_yield(crop)
    T0 = LST_C[L.lst_bin.values]; w0 = (P_C[L.p_bin.values] >= 0.5).astype(float); n = L.n.values
    ti, tn = R_['ti'], R_['tn']; ok = np.isfinite(ti) & np.isfinite(tn)
    S = dict(crop=crop, RF=R_, L=L, SM=SM, CY=CY, yld=yld, T0=T0, w0=w0, wi=n * w0, wn=n * (1 - w0),
             des=R_['design'], lo=R_['range'][0], hi=R_['range'][1], ti=ti, tn=tn, ok=ok,
             Tref=float(np.nanmean(tn[ok])), partial=False,   # yields by irrigation end in 2018; all yield years are exported

             STRIP={'irr': (ti[ok], None), 'non': (tn[ok], None)})
    S['c'] = fit_once(L, CY, yld, T0, w0, S['des'])
    S['CEN'] = {g: raw_curve(S['c'], g, S['Tref']) for g in ('irr', 'non')}
    S['mask'] = {}
    for g in ('irr', 'non'):
        x = spl_data(S, g, S['c'][g]['coef'])[0]; S['mask'][g] = (GRID >= x.min()) & (GRID <= x.max())
    ncy = len(CY); cyv, lb = L.cy.values, L.lst_bin.values
    S['HIST'] = {g: np.bincount(cyv * 60 + lb, S['w' + g[0]], ncy * 60).reshape(ncy, 60) for g in ('irr', 'non')}
    FORMS = {'Smoothing spline': {g: dict(curve=S['CEN'][g],
                                          f=(lambda T, fr=S['c'][g]['f_raw'], tr=S['Tref']: fr(T) - float(fr(tr))))
                                  for g in ('irr', 'non')}}
    KINK = {}
    for g in ('irr', 'non'):
        KINK[g] = kink_search(S, g)
        FORMS.setdefault('Piecewise linear', {})[g] = fit_form(S, g, kinked(KINK[g]))
    S.update(FORMS=FORMS, KINK=KINK)
    print(f"[{crop}]{' PARTIAL' if S['partial'] else ''} Tref {S['Tref']:.1f} °C; reference range {S['lo']:.1f}–{S['hi']:.1f} °C; "
          f"kink irr {KINK['irr']:.0f}, non {KINK['non']:.0f} °C")
    return S

FS = {crop: field_setup(crop) for crop in RFD}

# shared x-axis and strip bins across crops
allv = np.concatenate([np.r_[S['ti'][S['ok']], S['tn'][S['ok']], GRID[S['mask']['irr'] | S['mask']['non']]] for S in FS.values()])
XL = (np.floor(allv.min()) - 1, np.ceil(allv.max()) + 1)
BA = np.arange(XL[0], XL[1] + 1, 1)


# %% [markdown]
# ## Field-level response: uncertainty draws
# 
# Bootstrap and Monte Carlo draws.

# %%
# ═════════════════════════════════════════════════════════════════
# 8. FIELD-LEVEL RESPONSE: UNCERTAINTY DRAWS (smoothing spline, each crop)
#    sampling: 200 county-year bootstraps; classification: 50 Monte Carlo
#    draws (one irrigated/non draw per field per year); systematic: LST offset
#    (±offset, ±offset/2, 0) × prior strength (0.5, 1, 2) = 15 configurations.
#    Bin edges and spline penalty fixed at their central values.
# ═════════════════════════════════════════════════════════════════
def ensembles(S, n_boot=200, n_mc=50, seed=8):
    L, SM, CY, yld, T0, w0, des, c, Tref = (S[k] for k in ('L', 'SM', 'CY', 'yld', 'T0', 'w0', 'des', 'c', 'Tref'))
    E = {k: {'irr': [], 'non': []} for k in ('boot', 'mc', 'sys')}
    rb = np.random.default_rng(seed)
    for _ in range(n_boot):
        Xo = {g: c[g]['X'].iloc[rb.integers(0, len(c[g]['X']), len(c[g]['X']))] for g in ('irr', 'non')}
        r = fit_once(L, CY, yld, T0, w0, des, X_override=Xo)
        for g in ('irr', 'non'): E['boot'][g].append(raw_curve(r, g, Tref))
    fl = L.groupby(['sid', 'p_bin']).n.sum().reset_index(); fl['cy'] = SM.cy.values[fl.sid.values]
    Nf = fl.groupby(['cy', 'p_bin']).n.max()
    Ncy, Nk = Nf.index.get_level_values(0).values, Nf.index.get_level_values(1).values
    Nn = np.rint(Nf.values).astype(int)
    rm = np.random.default_rng(seed + 4)
    for _ in range(n_mc):
        frac = np.zeros((len(CY), 20)); frac[Ncy, Nk] = rm.binomial(Nn, P_C[Nk]) / np.maximum(Nn, 1)
        r = fit_once(L, CY, yld, T0, frac[L.cy.values, L.p_bin.values], des)
        for g in ('irr', 'non'): E['mc'][g].append(raw_curve(r, g, Tref))
    off = CFG[S['crop']]['offset']
    for o_ in (-off, -off / 2, 0.0, off / 2, off):
        for s_ in (0.5, 1.0, 2.0):
            w = (logit_adjust(P_C, s_)[L.p_bin.values] >= 0.5).astype(float)
            r = fit_once(L, CY, yld, T0 + o_, w, des)
            for g in ('irr', 'non'): E['sys'][g].append(raw_curve(r, g, Tref + o_))
    return E

for crop, S in FS.items():
    S['ENS'] = ensembles(S)
    print(crop, {k: len(v['irr']) for k, v in S['ENS'].items()})


# %% [markdown]
# ## Earlier yield-response figure
# 
# Defines plotting functions used later; the figures it writes are not in the paper.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# 9. FIG 2 (field level): yield response, two functional forms, one panel per crop
#    Solid = smoothing spline, dotted = piecewise linear; shading = 2.5–97.5%
#    range of the county-year bootstraps of the smoothing spline (same style in
#    the regional figure). Strip = class-mean field LST per county-scene.
#    Saves: Fig2_field (a, b) and Fig2_field_2x2 (a, b = field-level response;
#    c, d = flow-meter field records, gt_block from cell 2)
# ═════════════════════════════════════════════════════════════════
from matplotlib.lines import Line2D
FSTY = {'Smoothing spline': dict(ls='-', lw=1.1, zorder=4),
        'Piecewise linear': dict(ls=(0, (1, 1)), lw=0.9, zorder=3)}

def crop_tag(S):
    return CROPNAME[S['crop']] + (', ' + S['region'] if 'region' in S else '') + (' (partial)' if S['partial'] else '')

def fig2_panel(fig, ss, S, label, legend, anchor=None):
    g2 = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g2[0]), fig.add_subplot(g2[1])
    # display only: shift each class so its piecewise-linear fit is 0 at its kink
    #   (flat, non-damaging range at 0); damage scores are unaffected
    def kink_offset(g):
        if anchor is not None:   # alternative display: spline of each class is 0 at the anchor temperature
            return float(np.ravel(S['FORMS']['Smoothing spline'][g]['f'](np.array([float(anchor)])))[0])
        k = S.get('KINK', {}).get(g)
        if k is None:
            return 0.0
        return float(np.ravel(S['FORMS']['Piecewise linear'][g]['f'](np.array([float(k)])))[0])
    OFF = {g: kink_offset(g) for g in ('non', 'irr')}
    ys = []
    for g in ('non', 'irr'):
        m = S['mask'][g]; B = np.array(S['ENS']['boot'][g]) - OFF[g]
        env = np.percentile(B, [2.5, 97.5], axis=0); ys += [env[0][m].min(), env[1][m].max()]
        ax.fill_between(GRID[m], env[0][m], env[1][m], color=COL[g], alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(GRID[m], S['CEN'][g][m] - OFF[g], color='white', lw=2.0, zorder=3)
        for name, kw in FSTY.items():
            y = S['FORMS'][name][g]['curve'][m] - OFF[g]; ax.plot(GRID[m], y, color=COL[g], **kw); ys += [y.min(), y.max()]
    pad = 0.1 * (max(ys) - min(ys)); ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.axhline(0, color='0.6', lw=0.4, zorder=0); ax.set_xlim(*XL); ax.tick_params(labelbottom=False); ax.minorticks_on()
    ax.set_ylabel('Change in log yield per day')
    ax.text(0.97, 0.97, crop_tag(S), transform=ax.transAxes, ha='right', va='top')
    if legend:
        h1 = [Line2D([], [], color=COL[g], lw=1.1, label=LAB[g]) for g in ('non', 'irr')]
        h2 = [Line2D([], [], color='0.3', label=n, **{k: v for k, v in kw.items() if k != 'zorder'}) for n, kw in FSTY.items()]
        l1 = ax.legend(handles=h1, loc='lower left', handlelength=1.5); ax.add_artist(l1)
        ax.legend(handles=h2, loc='lower center', bbox_to_anchor=(0.6, 0.0), handlelength=2.2)
    wstrip(axh, S['STRIP'], BA, 'Field land surface temperature (°C)'); axh.set_xlim(*XL)
    plabel(ax, label)
    return ax

nc = len(FS)
fig = plt.figure(figsize=(W2 if nc > 1 else W1, 85 * MM)); gs = GridSpec(1, nc, figure=fig, wspace=0.28)
axs = [fig2_panel(fig, gs[j], S, 'ab'[j], j == 0) for j, S in enumerate(FS.values())]
if not any(S['partial'] for S in FS.values()):     # shared y-axis once every crop is complete
    lo_, hi_ = min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs)
    for a in axs: a.set_ylim(lo_, hi_)
save(fig, 'Fig2_field_v1'); plt.show()

# ---- Fig 2, 2×2: field-level response (a, b) + flow-meter field records (c, d) ----
fig = plt.figure(figsize=(W2, 170 * MM)); gs = GridSpec(2, 2, figure=fig, wspace=0.28, hspace=0.3)
top = [fig2_panel(fig, gs[0, j], S, 'ab'[j], j == 0) for j, S in enumerate(FS.values())]
if not any(S['partial'] for S in FS.values()):
    lo_, hi_ = min(a.get_ylim()[0] for a in top), max(a.get_ylim()[1] for a in top)
    for a in top: a.set_ylim(lo_, hi_)
bot = []
for j, G in enumerate([G_maize, G_soy]):
    ax_, axh_ = gt_block(fig, gs[1, j], G, label='cd'[j], title=False, legend=(j == 0))
    for a in (ax_, axh_): a.set_xlim(*XL)                 # same x-axis as panels a, b
    bot.append(ax_)
lo_, hi_ = min(a.get_ylim()[0] for a in bot), max(a.get_ylim()[1] for a in bot)
for a in bot: a.set_ylim(lo_, hi_)
save(fig, 'Fig2_field_2x2_v1'); plt.show()


# %% [markdown]
# ## Earlier uncertainty figure
# 
# Not in the paper.

# %%
# ═════════════════════════════════════════════════════════════════
# 10. EXTENDED DATA: uncertainty of the field-level response (row per crop)
#     Sampling (bootstrap) is shown in Fig 2; here Monte Carlo and offset × prior
#     draws = thin lines; thick line = central smoothing spline. Intervals are reported as numbers (cell 14).
#     Saves: ED_field_uncertainty
# ═════════════════════════════════════════════════════════════════
ETXT = {'boot': 'Sampling: 95% range of {} county-year bootstraps', 'mc': 'Irrigation classification: {} Monte Carlo draws',
        'sys': 'LST offset × prior strength: {} configurations'}
ELW = {'boot': 0.15, 'mc': 0.3, 'sys': 0.5}; EAL = {'boot': 0.25, 'mc': 0.35, 'sys': 0.6}

nr = len(FS)
fig = plt.figure(figsize=(140 * MM, 80 * MM * nr)); gs = GridSpec(nr, 2, figure=fig, wspace=0.2, hspace=0.3)
axs = []
for i, S in enumerate(FS.values()):
    for j, k in enumerate(['mc', 'sys']):
        g2 = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[i, j], height_ratios=[3, 1], hspace=0.08)
        ax, axh = fig.add_subplot(g2[0]), fig.add_subplot(g2[1])
        for g in ('non', 'irr'):
            m = S['mask'][g]
            if k == 'boot':                       # bootstrap = shading (2.5–97.5%)
                env = np.percentile(np.array(S['ENS'][k][g]), [2.5, 97.5], axis=0)
                ax.fill_between(GRID[m], env[0][m], env[1][m], color=COL[g], alpha=BAND_ALPHA, lw=0, zorder=2)
            else:
                for cv in S['ENS'][k][g]:
                    ax.plot(GRID[m], np.asarray(cv)[m], color=COL[g], lw=ELW[k], alpha=EAL[k], zorder=2)
            ax.plot(GRID[m], S['CEN'][g][m], color='white', lw=2.0, zorder=3)
            ax.plot(GRID[m], S['CEN'][g][m], color=COL[g], lw=1.1, zorder=4, label=LAB[g])
        ax.axhline(0, color='0.6', lw=0.4, zorder=0); ax.set_xlim(*XL); ax.tick_params(labelbottom=False); ax.minorticks_on()
        ax.text(0.03, 0.97, ETXT[k].format(len(S['ENS'][k]['irr'])), transform=ax.transAxes, va='top', fontsize=5.5)
        if j == 0:
            ax.set_ylabel(f"{crop_tag(S)}\nChange in log yield per day")
            if i == 0: ax.legend(loc='lower left', handlelength=1.5)
        wstrip(axh, S['STRIP'], BA, 'Field land surface temperature (°C)'); axh.set_xlim(*XL)
        plabel(ax, 'abcd'[2 * i + j]); axs.append(ax)
lo_, hi_ = min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs)
for a in axs: a.set_ylim(lo_, hi_)
save(fig, 'ED_field_uncertainty'); plt.show()


# %% [markdown]
# ## Breakpoint and anchoring functions
# 
# Defines `breakpoint_setup` and related functions used by the final figures.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# 10b. DAMAGE SCORES ANCHORED AT THE KINK (matches the Fig 2 display)
#     Response of class j is shifted so its piecewise-linear fit is 0 at its kink;
#     only days above that kink with negative values count as heat damage.
#     Each response is held constant beyond its own group's 1st–99th percentile.
#     Central (p >= 0.5) classification; county-years where both classes are observed.
# ═════════════════════════════════════════════════════════════════
def wpct(x, w, q):
    o = np.argsort(x); c = np.cumsum(w[o]); return np.interp(np.asarray(q) / 100 * c[-1], c, x[o])

def kink_damage(S, form):
    H = S['HIST']; tot = {g: H[g].sum(1) for g in ('irr', 'non')}
    ok = (tot['irr'] > 0) & (tot['non'] > 0)
    resp = {}
    for j in ('irr', 'non'):
        k = float(S['KINK'][j]); pw = S['FORMS']['Piecewise linear'][j]['f']; f = S['FORMS'][form][j]['f']
        off = float(np.ravel(pw(np.array([k])))[0])
        lo, hi = wpct(LST_C, H[j].sum(0), [1, 99])
        v = np.ravel(f(np.clip(LST_C, lo, hi))) - off
        resp[j] = np.where(LST_C > k, np.minimum(0.0, v), 0.0)
    s = {(i, j): float(np.mean((H[i][ok] @ resp[j]) / tot[i][ok] * D)) for i in ('irr', 'non') for j in ('irr', 'non')}
    base = s[('non', 'non')]; red = lambda key: 100 * (s[key] - base) / abs(base)
    return dict(N=int(ok.sum()), base=base, exposure=red(('irr', 'non')),
                sensitivity=red(('non', 'irr')), combined=red(('irr', 'irr')))

for crop, S in FS.items():
    print(f"{CROPNAME[crop]}: kink non {S['KINK']['non']:.0f} °C, irr {S['KINK']['irr']:.0f} °C")
    for form in ('Smoothing spline', 'Piecewise linear'):
        r = kink_damage(S, form)
        print(f"  {form:17s} N {r['N']:,} | base {r['base']:+.4f} | exposure {r['exposure']:.1f}% | "
              f"sensitivity {r['sensitivity']:.1f}% | combined {r['combined']:.1f}%")


# ── Alternative anchor: flat-then-decline (degree-day) hinge, zero slope below the threshold ──
hinge = lambda k: (lambda T: np.maximum(np.atleast_1d(np.asarray(T, float)) - k, 0)[:, None])

def hinge_search(S, g, ks=np.arange(20, 41, 0.5)):
    ssr = {k: ols_fe(*basis_table(S, g, hinge(k)))[1] for k in ks}
    return min(ssr, key=ssr.get), ssr

def anchored_damage(S, curves):
    """curves[j] = (response on LST_C already zero at the anchor, anchor T)."""
    H = S['HIST']; tot = {g: H[g].sum(1) for g in ('irr', 'non')}
    ok = (tot['irr'] > 0) & (tot['non'] > 0)
    resp = {j: np.where(LST_C > k, np.minimum(0.0, v), 0.0) for j, (v, k) in curves.items()}
    s = {(i, j): float(np.mean((H[i][ok] @ resp[j]) / tot[i][ok] * D)) for i in ('irr', 'non') for j in ('irr', 'non')}
    base = s[('non', 'non')]; red = lambda key: 100 * (s[key] - base) / abs(base)
    return dict(N=int(ok.sum()), base=base, exposure=red(('irr', 'non')),
                sensitivity=red(('non', 'irr')), combined=red(('irr', 'irr')))

for crop, S in FS.items():
    H = S['HIST']; out = {}
    for j in ('irr', 'non'):
        k, ssr = hinge_search(S, j)
        Bf = hinge(k); X, kk = basis_table(S, j, Bf); b, _ = ols_fe(X, kk)
        lo, hi = wpct(LST_C, H[j].sum(0), [1, 99]); Tc = np.clip(LST_C, lo, hi)
        fs = S['FORMS']['Smoothing spline'][j]['f']
        out[j] = dict(k=k, slope=float(np.ravel(b)[0]), hinge=np.ravel(Bf(Tc) @ b),
                      spline=np.ravel(fs(Tc)) - float(np.ravel(fs(np.array([k])))[0]))
        top = sorted(ssr, key=ssr.get)[:5]
        print(f"{CROPNAME[crop]} {j}: hinge threshold {k:.1f} °C, slope {out[j]['slope']:+.5f}/°C/day; 5 best k: {top}")
    for name in ('hinge', 'spline'):
        r = anchored_damage(S, {j: (out[j][name], out[j]['k']) for j in ('irr', 'non')})
        print(f"  anchored at hinge threshold, {name:6s}: N {r['N']:,} | base {r['base']:+.4f} | exposure {r['exposure']:.1f}% | "
              f"sensitivity {r['sensitivity']:.1f}% | combined {r['combined']:.1f}%")


# ── How the exposure share depends on the anchor temperature (spline, zero at T_a, damage above T_a) ──
for crop, S in FS.items():
    H = S['HIST']; row = []
    for Ta in np.arange(25, 35.5, 1.0):
        cur = {}
        for j in ('irr', 'non'):
            lo, hi = wpct(LST_C, H[j].sum(0), [1, 99]); fs = S['FORMS']['Smoothing spline'][j]['f']
            cur[j] = (np.ravel(fs(np.clip(LST_C, lo, hi))) - float(np.ravel(fs(np.array([Ta])))[0]), Ta)
        r = anchored_damage(S, cur); row.append(f"{Ta:.0f}: {r['exposure']:.0f}% ({-r['base']:.3f})")
    print(f"{CROPNAME[crop]} exposure (baseline) by anchor °C | " + ' | '.join(row))


# ── Fig 2 redrawn for each anchor temperature T_a ──
#    The piecewise-linear fit is refitted with its kink fixed at T_a, and each class's curves
#    (piecewise line, spline, bootstrap band) are shifted so that line is 0 at T_a.
#    Damage: days above T_a with negative values, using (i) the anchored line and (ii) the spline
#    shifted by the same constant; each response held constant beyond its group's 1st–99th pct.
#    Saves anchors/Fig2_anchor_XX (one per anchor) and anchors/Fig2_anchor_overview.
os.makedirs(f'{OUT}/anchors', exist_ok=True)
ANCHORS = np.arange(25, 36, 1.0)

def anchored_setup(S, Ta):
    PW = {g: fit_form(S, g, kinked(float(Ta))) for g in ('irr', 'non')}
    S2 = dict(S); S2['FORMS'] = {'Smoothing spline': S['FORMS']['Smoothing spline'], 'Piecewise linear': PW}
    S2['KINK'] = {'irr': float(Ta), 'non': float(Ta)}
    H = S['HIST']; out = {}
    for j in ('irr', 'non'):
        lo, hi = wpct(LST_C, H[j].sum(0), [1, 99]); Tc = np.clip(LST_C, lo, hi)
        off = float(np.ravel(PW[j]['f'](np.array([float(Ta)])))[0])
        out[j] = {'line': np.ravel(PW[j]['f'](Tc)) - off,
                  'spline': np.ravel(S['FORMS']['Smoothing spline'][j]['f'](Tc)) - off}
    dmg = {form: anchored_damage(S, {j: (out[j][form], float(Ta)) for j in ('irr', 'non')}) for form in ('line', 'spline')}
    return S2, dmg

def mark_anchor(ax, Ta, d):
    ax.axvline(Ta, color='0.4', lw=0.6, ls='--', zorder=1)
    ax.text(0.03, 0.97, f"kink fixed at {Ta:.0f} °C\nexposure removes {d['line']['exposure']:.0f}% (line), "
            f"{d['spline']['exposure']:.0f}% (spline)", transform=ax.transAxes, ha='left', va='top', fontsize=6)

AS = {}
for Ta in ANCHORS:
    fig = plt.figure(figsize=(W2, 85 * MM)); gs = GridSpec(1, len(FS), figure=fig, wspace=0.28); axs = []
    for j, (crop, S) in enumerate(FS.items()):
        AS[(crop, Ta)] = anchored_setup(S, Ta); S2, d = AS[(crop, Ta)]
        ax = fig2_panel(fig, gs[j], S2, 'ab'[j], j == 0); mark_anchor(ax, Ta, d); axs.append(ax)
    lo_, hi_ = min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs)
    for a in axs: a.set_ylim(lo_, hi_)
    save(fig, f'anchors/Fig2_anchor_{Ta:.0f}'); plt.close(fig)

nr = len(ANCHORS)
fig = plt.figure(figsize=(W2, 55 * MM * nr)); gs = GridSpec(nr, len(FS), figure=fig, hspace=0.35, wspace=0.28)
for i, Ta in enumerate(ANCHORS):
    for j, (crop, S) in enumerate(FS.items()):
        S2, d = AS[(crop, Ta)]; ax = fig2_panel(fig, gs[i, j], S2, '', i == 0 and j == 0); mark_anchor(ax, Ta, d)
save(fig, 'anchors/Fig2_anchor_overview'); plt.show()
for form in ('line', 'spline'):
    print(f"exposure share, {form}:")
    print(pd.DataFrame({CROPNAME[c]: {f'{Ta:.0f}': f"{AS[(c, Ta)][1][form]['exposure']:.0f}% ({-AS[(c, Ta)][1][form]['base']:.3f})"
                                      for Ta in ANCHORS} for c in FS}).T.to_string())


# ── Fig 2 with the data-estimated breakpoint ──
#    Breakpoint: kink of the piecewise-linear fit to the NON-IRRIGATED response, chosen by least squares
#    on a 0.5 °C grid over 20–42 °C (one breakpoint per crop, used for both classes).
#    Both classes' piecewise lines are refitted with that kink; line AND spline (and band) are each 0 at it.
BP = {}
for crop, S in FS.items():
    ks = np.arange(20, 42.01, 0.5)
    for g in ('non', 'irr'):
        ssr = {k: ols_fe(*basis_table(S, g, kinked(k)))[1] for k in ks}
        kb = min(ssr, key=ssr.get); best = sorted(ssr, key=ssr.get)[:5]
        rel = {k: 100 * (ssr[k] / ssr[kb] - 1) for k in (25., 28., 30., 32., 35., 37.)}
        print(f"{CROPNAME[crop]} {g}: breakpoint {kb:.1f} °C; 5 best {best}; SSR above best (%) " +
              ', '.join(f'{k:.0f}: {v:.2f}' for k, v in rel.items()))
        if g == 'non': BP[crop] = float(kb)

def breakpoint_setup(S, kb):
    PW = {g: fit_form(S, g, kinked(kb)) for g in ('irr', 'non')}
    S2 = dict(S); S2['KINK'] = {'irr': kb, 'non': kb}
    at = lambda f: float(np.ravel(f(np.array([kb])))[0])
    delta = {g: at(S['FORMS']['Smoothing spline'][g]['f']) - at(PW[g]['f']) for g in ('irr', 'non')}
    SP = {g: dict(curve=S['FORMS']['Smoothing spline'][g]['curve'] - delta[g],
                  f=(lambda T, f0=S['FORMS']['Smoothing spline'][g]['f'], d=delta[g]: np.ravel(f0(T)) - d)) for g in ('irr', 'non')}
    S2['FORMS'] = {'Smoothing spline': SP, 'Piecewise linear': PW}
    S2['CEN'] = {g: S['CEN'][g] - delta[g] for g in ('irr', 'non')}
    S2['ENS'] = dict(S['ENS']); S2['ENS']['boot'] = {g: np.array(S['ENS']['boot'][g]) - delta[g] for g in ('irr', 'non')}
    H = S['HIST']; cur = {}
    for form in ('Piecewise linear', 'Smoothing spline'):
        c_ = {}
        for j in ('irr', 'non'):
            lo, hi = wpct(LST_C, H[j].sum(0), [1, 99]); Tc = np.clip(LST_C, lo, hi)
            c_[j] = (np.ravel(S2['FORMS'][form][j]['f'](Tc)) - at(PW[j]['f']), kb)
        cur[form] = anchored_damage(S, c_)
    return S2, cur

FSB = {}
for crop, S in FS.items():
    FSB[crop], d = breakpoint_setup(S, BP[crop])
    for form, r in d.items():
        print(f"  {CROPNAME[crop]} breakpoint {BP[crop]:.1f} °C, {form:16s}: base {r['base']:+.4f} | exposure {r['exposure']:.1f}% | "
              f"sensitivity {r['sensitivity']:.1f}% | combined {r['combined']:.1f}%")

fig = plt.figure(figsize=(W2, 85 * MM)); gs = GridSpec(1, len(FSB), figure=fig, wspace=0.28)
axs = [fig2_panel(fig, gs[j], S, 'ab'[j], j == 0) for j, S in enumerate(FSB.values())]
for ax, crop in zip(axs, FSB): ax.axvline(BP[crop], color='0.4', lw=0.6, ls='--', zorder=1)
lo_, hi_ = min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs)
for a in axs: a.set_ylim(lo_, hi_)
save(fig, 'Fig2_field_breakpoint'); plt.show()

fig = plt.figure(figsize=(W2, 170 * MM)); gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)
top = [fig2_panel(fig, gs[0, j], S, 'ab'[j], j == 0) for j, S in enumerate(FSB.values())]
for ax, crop in zip(top, FSB): ax.axvline(BP[crop], color='0.4', lw=0.6, ls='--', zorder=1)
lo_, hi_ = min(a.get_ylim()[0] for a in top), max(a.get_ylim()[1] for a in top)
for a in top: a.set_ylim(lo_, hi_)
bot = []
for j, G in enumerate([G_maize, G_soy]):
    ax_, axh_ = gt_block(fig, gs[1, j], G, label='cd'[j], title=False, legend=(j == 0))
    for a in (ax_, axh_): a.set_xlim(*XL)
    bot.append(ax_)
lo_, hi_ = min(a.get_ylim()[0] for a in bot), max(a.get_ylim()[1] for a in bot)
for a in bot: a.set_ylim(lo_, hi_)
save(fig, 'Fig2_field_2x2_breakpoint'); plt.show()


# ── Anchor figures, final version: maize fixed at its estimated breakpoint; only soybean varies ──
#    Soybean kink fixed at each anchor T_a; line and spline (and band) of each class are 0 at the kink.
#    Overwrites anchors/Fig2_anchor_XX and anchors/Fig2_anchor_overview.
def label_kink(ax, k, d, estimated):
    ax.axvline(k, color='0.4', lw=0.6, ls='--', zorder=1)
    ax.text(0.03, 0.97, (f"breakpoint {k:.1f} °C (estimated)" if estimated else f"kink fixed at {k:.0f} °C") +
            f"\nexposure removes {d['Piecewise linear']['exposure']:.0f}% (line), {d['Smoothing spline']['exposure']:.0f}% (spline)",
            transform=ax.transAxes, ha='left', va='top', fontsize=6)

MZ = breakpoint_setup(FS['maize'], BP['maize'])
SOY = {Ta: breakpoint_setup(FS['soy'], float(Ta)) for Ta in ANCHORS}

def anchor_row(fig, ss_m, ss_s, Ta, labels, legend):
    axm = fig2_panel(fig, ss_m, MZ[0], labels[0], legend); label_kink(axm, BP['maize'], MZ[1], True)
    axs_ = fig2_panel(fig, ss_s, SOY[Ta][0], labels[1], False); label_kink(axs_, Ta, SOY[Ta][1], False)
    return axm, axs_

for Ta in ANCHORS:
    fig = plt.figure(figsize=(W2, 85 * MM)); gs = GridSpec(1, 2, figure=fig, wspace=0.28)
    axs = anchor_row(fig, gs[0], gs[1], Ta, 'ab', True)
    lo_, hi_ = min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs)
    for a in axs: a.set_ylim(lo_, hi_)
    save(fig, f'anchors/Fig2_anchor_{Ta:.0f}'); plt.close(fig)

nr = len(ANCHORS)
fig = plt.figure(figsize=(W2, 55 * MM * nr)); gs = GridSpec(nr, 2, figure=fig, hspace=0.35, wspace=0.28)
for i, Ta in enumerate(ANCHORS):
    anchor_row(fig, gs[i, 0], gs[i, 1], Ta, ('', ''), i == 0)
save(fig, 'anchors/Fig2_anchor_overview'); plt.show()
print(f"maize (breakpoint {BP['maize']:.1f} °C): " + ', '.join(f"{k}: {v['exposure']:.1f}% (base {-v['base']:.3f})" for k, v in MZ[1].items()))
print(pd.DataFrame({f'{Ta:.0f}': {form: f"{SOY[Ta][1][form]['exposure']:.0f}% ({-SOY[Ta][1][form]['base']:.3f})"
                                  for form in ('Piecewise linear', 'Smoothing spline')} for Ta in ANCHORS}).to_string())


# %% [markdown]
# ## Final piecewise-linear fits
# 
# Extended Data Fig. 3 (`ED_uncertainty_piecewise`); functions used by Fig. 3.
# 
# **needs NRD field records** (in part)

# %%
# ══════════════════════════════════════════════════════════════════
# FINAL FIG 2 (2x2): satellite panels with fixed breakpoints (maize 36.5 °C = estimated;
#   soybean 35 °C = chosen, breakpoint poorly constrained); line and spline of each class are 0 at the kink.
#   Field-record panels: ±1 s.e. band of the binned field means plus, for each irrigation group, a piecewise-linear fit
#   (kink by weighted least squares) and a smoothing spline (penalty by GCV), both fitted to the binned
#   field means weighted by the number of field-years per bin. Each group is shown and fitted only
#   within the 1st–99th percentile of its field-scene LST with >= 25 field-years per bin (irrigated groups);
#   dryland fields use all bins with >= 5 field-years (no trim); no markers.
#   Saves Fig2_field (a, b) and Fig2_field_2x2 (overwrites the cell-9 versions).
# ═════════════════════════════════════════════════════════════════
from scipy.interpolate import make_smoothing_spline
BP_FINAL = {'maize': BP['maize'], 'soy': 35.0}
FS_FINAL = {crop: breakpoint_setup(FS[crop], BP_FINAL[crop]) for crop in FS}
for crop, (S2, d) in FS_FINAL.items():
    print(f"{CROPNAME[crop]} breakpoint {BP_FINAL[crop]:.1f} °C: " +
          ' | '.join(f"{k}: exposure {v['exposure']:.1f}%, base {-v['base']:.3f}" for k, v in d.items()))

GT_GROUPS = ('dryland', '2–6 in', '6–10 in', '≥10 in')
GT_PCT = (1, 99)      # each group shown/fitted within these percentiles of its field-scene LST
GT_MIN_FY = {'dryland': 5, 'irr': 25}   # field-years needed per bin: all dryland data, well-sampled irrigated bins only
GT_LAM = 5.0          # fixed spline penalty (larger = smoother)

def gt_fits(b, k):
    """Piecewise-linear fit with the kink fixed at k, and a smoothing spline; both shifted to 0 at k.
    Fitted to the binned field means, weighted by field-years per bin."""
    x, y, w = b.x.values, b.y.values, b.n.values.astype(float)
    # a slope above the kink needs at least 2 bins above it; otherwise fit one straight line
    kinked_ok = (x > k).sum() >= 2
    X = np.column_stack([np.ones_like(x), x, np.maximum(x - k, 0)]) if kinked_ok else np.column_stack([np.ones_like(x), x])
    beta = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    if not kinked_ok: beta = np.r_[beta, 0.0]
    xs = np.linspace(x[0], x[-1], 200)
    line = beta[0] + beta[1] * xs + beta[2] * np.maximum(xs - k, 0) - (beta[0] + beta[1] * k)
    spl, s_off = None, beta[0] + beta[1] * k
    if len(x) >= 5:
        f = make_smoothing_spline(x, y, w=w / w.mean(), lam=GT_LAM)
        s_off = float(f(k)); spl = f(xs) - s_off
    return xs, line, spl, s_off, beta

def gt_yield_panel_fit(ax, G, legend=True):
    k0 = BP_FINAL[G['crop']]; out = {}      # same breakpoint as the satellite panel of that crop
    for k in GT_GROUPS:
        d = G['Y'][G['Y'].grp == k]; dry = (k == 'dryland')
        min_fy = GT_MIN_FY['dryland' if dry else 'irr']
        lo_p, hi_p = (-np.inf, np.inf) if dry else np.percentile(d.lst, GT_PCT)   # dryland: no percentile trim
        b = _binned(d, 'lst', 'anom_c', np.arange(14, 52, 2), min_fy)
        b = b[(b.x >= lo_p) & (b.x <= hi_p)].reset_index(drop=True)
        if len(b) < 4 or not (b.x.iloc[0] < k0 < b.x.iloc[-1]):
            print(f"  {CROPNAME[G['crop']]} {k}: data do not span the {k0:.1f} °C kink; not drawn"); continue
        c = WCOL[k]
        xs, line, spl, s_off, beta = gt_fits(b, k0)
        ax.fill_between(b.x, b.y - b.se - s_off, b.y + b.se - s_off, color=c,
                        alpha=0.10 if k != 'dryland' else 0.13, lw=0, zorder=1)
        if spl is not None: ax.plot(xs, spl, color=c, lw=1.2, zorder=4, solid_capstyle='round')
        ax.plot(xs, line, color=c, lw=0.8, ls=(0, (1, 1.2)), zorder=3)
        out[k] = dict(bins=', '.join(f'{x:.0f}:{n}' for x, n in zip(b.x, b.n)), range=(lo_p, hi_p), kink=k0, slope_below=beta[1], slope_above=beta[1] + beta[2], n_bins=len(b))
    ax.axhline(0, color='0.65', lw=0.5, zorder=0); ax.set_xlim(*XLIM)
    ax.set_ylabel('Log yield anomaly (0 at kink)'); ax.tick_params(labelbottom=False)
    if legend:
        h = [Line2D([], [], color=WCOL[k], lw=1.2, label=WLAB[k]) for k in GT_GROUPS]
        l1 = ax.legend(handles=h, loc='lower left', handlelength=1.5); ax.add_artist(l1)
        h2 = [Line2D([], [], color='0.3', lw=1.2, label='Smoothing spline'),
              Line2D([], [], color='0.3', lw=0.8, ls=(0, (1, 1.2)), label='Piecewise linear')]
        ax.legend(handles=h2, loc='lower center', bbox_to_anchor=(0.62, 0.0), handlelength=2.2)
    return out

def gt_block_fit(fig, ss, G, label=None, legend=True):
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[3, 1], hspace=0.08)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    out = gt_yield_panel_fit(ax, G, legend=legend)
    dist_strip(axh, [G['Y'][G['Y'].grp == k].lst for k in GT_GROUPS], [WCOL[k] for k in GT_GROUPS],
               np.arange(10, 56, 1), 'Field land surface temperature (°C)')
    if label: plabel(ax, label)
    return ax, axh, out

# ═════════════════════════════════════════════════════════════════
# FINAL FIG 2 LAYOUT (main = piecewise linear, supplement = smoothing spline)
#   a, b  satellite (county yields): fixed-kink line 0 at the kink (maize 36.5 °C, soybean 35 °C);
#         band = 2.5–97.5% of 200 county-year bootstraps (RFD[crop]['pw'] from cell 6).
#   c, d  field records: fixed-kink line per irrigation group, 0 at the crop's kink; band = 2.5–97.5%
#         of 200 bootstraps over field-years. Dryland: all bins with >= 5 field-years; irrigated groups:
#         1st–99th pct of their LST and >= 25 field-years per bin. Kinked only if >= 2 bins above the kink.
#   Strips: shaded field-scene LST distributions. x-range 5–55 °C.
# ═════════════════════════════════════════════════════════════════
XR = (5, 55); NB_GT = 200
WLAB = dict(WLAB, dryland='Non-irrigated')   # field-record legend label
GT_NAME = 'field records'

def shaded_strip(axh, dists, xlabel):
    for x, wgt, col in dists:
        wgt = np.asarray(wgt, float); wgt = wgt / wgt.sum() / np.gradient(x)
        axh.fill_between(x, 0, wgt, step='mid', color=col, alpha=0.18, lw=0)
        axh.step(x, wgt, where='mid', color=col, lw=0.7)
    axh.set_yticks([]); axh.spines['left'].set_visible(False); axh.set_ylim(bottom=0)
    axh.set_xlim(*XR); axh.set_xlabel(xlabel)

def shaded_hist(axh, series, bins, xlabel='Field land surface temperature (°C)'):
    for x, w, col in series:
        x = np.asarray(x, float); ok = np.isfinite(x); w = None if w is None else np.asarray(w, float)[ok]
        axh.hist(x[ok], bins=bins, weights=w, density=True, histtype='stepfilled', color=col, alpha=0.15, lw=0)
        axh.hist(x[ok], bins=bins, weights=w, density=True, histtype='step', color=col, lw=0.8)
    axh.set_yticks([]); axh.spines['left'].set_visible(False); axh.set_xlim(*XR); axh.set_xlabel(xlabel)

def panel_axes(fig, ss):
    g = GridSpecFromSubplotSpec(2, 1, subplot_spec=ss, height_ratios=[4, 1], hspace=0.06)
    ax, axh = fig.add_subplot(g[0]), fig.add_subplot(g[1], sharex=None)
    ax.axhline(0, color='0.65', lw=0.5, zorder=0); ax.set_xlim(*XR); ax.tick_params(labelbottom=False); ax.minorticks_on()
    return ax, axh

def sat_curves(crop, form):
    """Central curve and bootstrap band per class, 0 at the kink."""
    S = FS[crop]; out = {}
    if form == 'line':
        P = RFD[crop]['pw']
        for g in ('non', 'irr'):
            out[g] = (P['central'][g], np.percentile(P['boot'][g], [2.5, 97.5], axis=0))
    else:
        S2, _ = FS_FINAL[crop]
        for g in ('non', 'irr'):
            k = BP_FINAL[crop]; f = S2['FORMS']['Smoothing spline'][g]['f']
            off = float(np.ravel(f(np.array([k])))[0])
            B = np.array(S2['ENS']['boot'][g]) - off
            out[g] = (S2['CEN'][g] - off, np.percentile(B, [2.5, 97.5], axis=0))
    return out

def sat_panel(fig, ss, crop, form, label, legend):
    S = FS[crop]; ax, axh = panel_axes(fig, ss); cur = sat_curves(crop, form)
    for g in ('non', 'irr'):
        m = S['mask'][g]; cen, (lo, hi) = cur[g]
        ax.fill_between(GRID[m], lo[m], hi[m], color=COL[g], alpha=BAND_ALPHA, lw=0, zorder=2)
        ax.plot(GRID[m], cen[m], color=COL[g], lw=1.3, zorder=4, label=LAB[g])
    ax.set_ylabel('Change in log yield per day')
    ax.text(1.0, 1.02, f"{CROPNAME[crop]} · satellite, county yields", transform=ax.transAxes, ha='right', va='bottom')
    if legend: ax.legend(loc='lower left', handlelength=1.5)
    shaded_hist(axh, [(S['STRIP'][g][0], S['STRIP'][g][1], COL[g]) for g in ('non', 'irr')], BA)   # same data as before (class-mean field LST per county-scene), shaded
    plabel(ax, label)
    return ax

def gt_tables(G, k, all_data=False):
    """Binned field-year means per group (bins fixed by the inclusion rules) and the field-year x bin matrix."""
    out = {}
    for grp in GT_GROUPS:
        d = G['Y'][G['Y'].grp == grp]; dry = (grp == 'dryland')
        lo_p, hi_p = (-np.inf, np.inf) if (dry or all_data) else np.percentile(d.lst, GT_PCT)
        b = _binned(d, 'lst', 'anom_c', np.arange(14, 52, 2), 1 if all_data else GT_MIN_FY['dryland' if dry else 'irr'])
        b = b[(b.x >= lo_p) & (b.x <= hi_p)].reset_index(drop=True)
        if len(b) < 4 or not (b.x.iloc[0] < k < b.x.iloc[-1]): continue
        d = d.assign(_b=pd.cut(d.lst, np.arange(14, 52, 2)))
        fm = d.groupby(['_b', 'fid'], observed=True).anom_c.mean().unstack()      # bins x field-years
        centers = d.groupby('_b', observed=True).lst.mean()
        keep = [i for i, x in enumerate(centers.values) if np.any(np.isclose(b.x.values, x))]
        fm = fm.iloc[keep]; xb = centers.values[keep]
        out[grp] = (xb, fm.values)                      # NaN where a field-year has no scene in the bin
    return out

def gt_line(x, y, w, k, xs):
    kinked_ok = (x > k).sum() >= 2
    X = np.column_stack([x - k, np.maximum(x - k, 0)]) if kinked_ok else (x - k)[:, None]
    X1 = np.column_stack([np.ones_like(x), X])
    beta = np.linalg.lstsq(X1 * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    s1 = beta[1]; s2 = beta[2] if kinked_ok else 0.0
    return s1 * (xs - k) + s2 * np.maximum(xs - k, 0), (s1, s1 + s2)

def gt_spline(x, y, w, k, xs):
    f = make_smoothing_spline(x, y, w=w / w.mean(), lam=GT_LAM)
    return f(xs) - float(f(k)), None

def gt_fit_boot(xb, M, k, form, rng, nb=NB_GT):
    """Central fit and field-year bootstrap band (each draw reweights field-years by multinomial counts)."""
    P = np.isfinite(M); Y = np.where(P, M, 0.0); nf = M.shape[1]
    xs = np.linspace(xb[0], xb[-1], 200); fit = gt_line if form == 'line' else gt_spline
    def one(cw):
        n = (P * cw).sum(1); y = (Y * cw).sum(1) / np.maximum(n, 1e-12)
        return fit(xb, y, n.astype(float), k, xs)
    cen, slopes = one(np.ones(nf))
    B = np.array([one(rng.multinomial(nf, np.full(nf, 1 / nf)).astype(float))[0] for _ in range(nb)])
    return xs, cen, np.percentile(B, [2.5, 97.5], axis=0), slopes

def gt_panel(fig, ss, G, form, label, legend, rng, all_data=False):
    crop = G['crop']; k = BP_FINAL[crop]; ax, axh = panel_axes(fig, ss); res = {}
    for grp, (xb, M) in gt_tables(G, k, all_data).items():
        xs, cen, (lo, hi), slopes = gt_fit_boot(xb, M, k, form, rng)
        ax.fill_between(xs, lo, hi, color=WCOL[grp], alpha=0.13 if grp == 'dryland' else 0.10, lw=0, zorder=2)
        ax.plot(xs, cen, color=WCOL[grp], lw=1.3, zorder=4, label=WLAB[grp]); res[grp] = slopes
    ax.set_ylabel('Log yield anomaly')
    ax.text(1.0, 1.02, f"{CROPNAME[crop]} · {GT_NAME}, field yields", transform=ax.transAxes, ha='right', va='bottom')
    if legend: ax.legend(loc='lower left', handlelength=1.5)
    shaded_hist(axh, [(G['Y'][G['Y'].grp == grp].lst, None, WCOL[grp]) for grp in GT_GROUPS], np.arange(10, 56, 1))   # same data as before, shaded
    plabel(ax, label)
    return ax, res

def make_fig2(form, name, all_data=False):
    rng = np.random.default_rng(20261104)
    fig = plt.figure(figsize=(W2, 165 * MM)); gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.30)
    top = [sat_panel(fig, gs[0, j], crop, form, 'ab'[j], j == 0) for j, crop in enumerate(('maize', 'soy'))]
    lo_, hi_ = min(a.get_ylim()[0] for a in top), max(a.get_ylim()[1] for a in top)
    for a in top: a.set_ylim(lo_, hi_)
    slopes = {}
    for j, G in enumerate((G_maize, G_soy)):
        _, slopes[G['crop']] = gt_panel(fig, gs[1, j], G, form, 'cd'[j], j == 0, rng, all_data)
    save(fig, name); plt.show()
    return slopes

SL = make_fig2('line', 'Fig2_field_2x2')
for crop, d in SL.items():
    for grp, s in d.items():
        print(f"{CROPNAME[crop]:8s} {grp:8s} slope below {s[0]:+.4f}, above {s[1]:+.4f} log yield per °C")
make_fig2('spline', 'SI_Fig2_spline')
# exploratory: field records with ALL bins (no percentile window, >= 1 field-year per bin)
SL_ALL = make_fig2('line', 'Fig2_field_2x2_alldata', all_data=True)
for crop, d in SL_ALL.items():
    for grp, s in d.items():
        print(f"ALL DATA {CROPNAME[crop]:8s} {grp:8s} slope below {s[0]:+.4f}, above {s[1]:+.4f} log yield per °C")
for crop in ('maize', 'soy'):
    P = RFD[crop]['pw']; f = lambda s: np.percentile(s, [2.5, 97.5])
    print(f"{CROPNAME[crop]} damage (line, kink {P['kink']} °C): base {-P['dmg']['base']:.3f}, exposure {P['dmg']['exposure']:.1f}% | "
          f"bootstrap {f(P['dmg_boot'].exposure).round(1)} | MC {f(P['dmg_mc'].exposure).round(1)} | "
          f"offset×prior {P['dmg_sys'].exposure.min():.1f}–{P['dmg_sys'].exposure.max():.1f} | "
          f"base boot {f(-P['dmg_boot'].base).round(3)}, MC {f(-P['dmg_mc'].base).round(3)}, sys {(-P['dmg_sys'].base).min():.3f}–{(-P['dmg_sys'].base).max():.3f}")


# ── Extended Data: classification uncertainty of the final piecewise fits (rows = crop; left = Monte Carlo, right = classifier thermal offsets; prior strength does not change p >= 0.5) ──
fig = plt.figure(figsize=(W2, 150 * MM)); gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.30); axs = []   # same spacing as Fig 3
for i, crop in enumerate(('maize', 'soy')):
    S = FS[crop]; P = RFD[crop]['pw']
    for j, (key, lab) in enumerate((('mc_curves', '50 Monte Carlo classifications'), ('sys_curves', '5 classifier thermal offsets'))):
        ax = fig.add_subplot(gs[i, j]); ax.axhline(0, color='0.65', lw=0.5, zorder=0)
        for g in ('non', 'irr'):
            m = S['mask'][g]
            for cv in P[key][g]: ax.plot(GRID[m], cv[m], color=COL[g], lw=0.4, alpha=0.35, zorder=2)
            ax.plot(GRID[m], P['central'][g][m], color=COL[g], lw=1.4, zorder=4, label=LAB[g])
        ax.set_xlim(*XR); ax.minorticks_on(); ax.set_xlabel('Field land surface temperature (°C)')
        if j == 0: ax.set_ylabel('Change in log yield per day')
        ax.text(1.0, 1.02, f"{CROPNAME[crop]} · {lab}", transform=ax.transAxes, ha='right', va='bottom')
        if i == 0 and j == 0: ax.legend(loc='lower left', handlelength=1.5)
        plabel(ax, 'abcd'[2 * i + j]); axs.append(ax)
    lo_, hi_ = min(a.get_ylim()[0] for a in axs[2*i:2*i+2]), max(a.get_ylim()[1] for a in axs[2*i:2*i+2])
    for a in axs[2*i:2*i+2]: a.set_ylim(lo_, hi_)
save(fig, 'ED_uncertainty_piecewise'); plt.show()


# %% [markdown]
# ## Numbers for the text (fits and damage)
# 
# Printed values only.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# NUMBERS FOR THE TEXT: final piecewise fits (kink 0), damage with uncertainty, field-record slopes
# ═════════════════════════════════════════════════════════════════
q = lambda s: np.percentile(s, [2.5, 97.5])
for crop in ('maize', 'soy'):
    P = RFD[crop]['pw']; b = P['b']
    print(f"{CROPNAME[crop]}: kink {P['kink']} °C | non slope below {b['non'][0]:+.5f}, above {b['non'][0] + b['non'][1]:+.5f}"
          f" | irr slope below {b['irr'][0]:+.5f}, above {b['irr'][0] + b['irr'][1]:+.5f}  (log yield per day per °C)")
    for T in (38, 40, 42):
        print(f"   one day at {T} °C: non {pw_curve(b['non'], P['kink'], np.array([T]))[0]:+.4f}, irr {pw_curve(b['irr'], P['kink'], np.array([T]))[0]:+.4f}")
    d = P['dmg']; bt, mc, sy = P['dmg_boot'], P['dmg_mc'], P['dmg_sys']
    print(f"   damage N {d['N']}: base {-d['base']:.4f} | exposure {d['exposure']:.1f}% | boot {q(bt.exposure).round(1)} | "
          f"MC {q(mc.exposure).round(1)} | sys {sy.exposure.min():.1f}–{sy.exposure.max():.1f}")
    print(f"   base: boot {q(-bt.base).round(4)} | MC {q(-mc.base).round(4)} | sys {(-sy.base).min():.4f}–{(-sy.base).max():.4f}")
for crop, d in SL.items():
    for grp, s in d.items():
        print(f"field records {CROPNAME[crop]:8s} {grp:8s} slope above kink {s[1]:+.4f} (below {s[0]:+.4f}) log yield per °C")

print('EAST/WEST (piecewise, same kinks):' + ('' if 'EW' in globals() else ' run again after the REGIONAL cell'))
for crop, pair in (EW.items() if 'EW' in globals() else []):
    for G in pair:
        P = G['pw']; d = P['dmg']; b = P['b']['non']
        print(f"  {crop:5s} {G['region']:4s}: counties {G['n_counties']} | mean cooling {G['cool']:.2f} °C | non slope above kink {b[0] + b[1]:+.5f} | "
              f"base {-d['base']:.4f} (boot {np.percentile(-P['dmg_boot'].base, [2.5, 97.5]).round(4)}) | exposure {d['exposure']:.1f}%")

print('FIG 1f BINS (irrigated − non-irrigated LST by non-irrigated LST, county-scenes >= 50 per bin):')
try:
    _landF = landsat_scenes(RFM)   # RFM is defined in the FIG 1 cell below; run this cell again after it
except NameError:
    _landF = None; print('  (run after the FIG 1 cell to get these numbers)')
for d, s in ([(_landF, 'Landsat'), (modis, 'MODIS')] if _landF is not None else []):
    g = d.groupby(pd.cut(d.mean_non, np.arange(8, 56, 3)), observed=True).dT.agg(['mean', 'count']); g = g[g['count'] >= 50]
    print(f"  {s:8s} " + ', '.join(f"{iv.mid:.1f}:{m:+.2f}(n{n})" for iv, m, n in zip(g.index, g['mean'], g['count'])))
    print(f"  {s:8s} n {len(d):,}, mean dT {d.dT.mean():+.2f}; scenes with non-irr LST >= 45: mean {d.dT[d.mean_non >= 45].mean():+.2f} (n {(d.mean_non >= 45).sum()})")

print('FIELD-RECORD EXPOSURE (degree days above the kink per season; share removed vs non-irrigated):')
rngx = np.random.default_rng(11)
for G in (G_maize, G_soy):
    k = BP_FINAL[G['crop']]; Y = G['Y']
    cap = np.percentile(Y[Y.grp == 'dryland'].lst, 99)
    dd = (Y.assign(e=np.maximum(np.minimum(Y.lst, cap) - k, 0))
            .groupby(['grp', 'fid']).e.mean() * 62)            # per field-year: degree days above k per season
    base = dd.loc['dryland']
    for grp in GT_GROUPS[1:]:
        v = dd.loc[grp]; sh = 100 * (1 - v.mean() / base.mean())
        bs = [100 * (1 - rngx.choice(v.values, len(v)).mean() / rngx.choice(base.values, len(base)).mean()) for _ in range(500)]
        print(f"  {CROPNAME[G['crop']]:8s} {grp:8s}: DD {v.mean():.1f} vs non-irrigated {base.mean():.1f} (n {len(v)} vs {len(base)}) -> share removed {sh:.0f}% [{np.percentile(bs, 2.5):.0f}, {np.percentile(bs, 97.5):.0f}]")
    allirr = dd.drop('dryland', level=0)
    print(f"  {CROPNAME[G['crop']]:8s} all irrigated: share removed {100 * (1 - allirr.mean() / base.mean()):.0f}%")


# %% [markdown]
# ## Field-level class means
# 
# Helper functions for Figs. 1 and 2.

# %%
# ═════════════════════════════════════════════════════════════════
# 11. FIG 1 AND ED FIG 1 WITH LANDSAT FIELD-LEVEL CLASS MEANS (CSB fields)
#     Landsat side = mean LST of irrigated vs non-irrigated CSB fields per
#     county-scene (instead of pixel class means). MODIS unchanged (1 km).
#     A crop without CSB files falls back to pixels (printed below).
#     Saves NEW files only (old names + '_field'). MODIS numbers in cell 14.
# ═════════════════════════════════════════════════════════════════
def field_R(crop, R_pixels):
    if crop not in FS:
        return R_pixels, 'PIXELS (no CSB files yet)'
    S = FS[crop]
    return (dict(_ctx=(S['L'], S['SM'], S['CY']), ti=S['ti'], tn=S['tn'], crop=crop),
            f"CSB fields{' (PARTIAL: %d/84 files)' % NFILES[crop] if S['partial'] else ''}")
(RFM, maize_src), (RFS, soy_src) = field_R('maize', R_maize), field_R('soy', R_soy)
print(f'maize: {maize_src} | soybean: {soy_src}')

def cool_summary(R, name):
    ok = np.isfinite(R['ti']) & np.isfinite(R['tn']); d = R['ti'][ok] - R['tn'][ok]
    q = pd.qcut(R['tn'][ok], 5, labels=False)
    print(f"{name:22s} n {ok.sum():,} | cooling mean {-d.mean():.2f}, median {-np.median(d):.2f} °C | "
          f"cooler in {100*(d < 0).mean():.1f}% | by quintile {[round(float(-d[q == k].mean()), 1) for k in range(5)]} | "
          f"p95 irr {np.percentile(R['ti'][ok], 95):.1f} vs non {np.percentile(R['tn'][ok], 95):.1f}")

# swap the Landsat inputs, save under new names, then restore
_land_old, _save_old = land, save
land = landsat_scenes(RFM)
def save(fig, name):
    _save_old(fig, name + '_field')
try:
    fig1_modis(); plt.show()            # saves Fig1_modis_vs_landsat_field
    ed1_cooling(RFM, RFS); plt.show()   # saves ED1_cooling_field
finally:
    land, save = _land_old, _save_old


# %% [markdown]
# ## Figs. 1 and 2, Extended Data Fig. 1
# 
# `Fig1_statewide`, `Fig2_landsat_vs_modis`, `ED1_cooling_data`.

# %%
# ═════════════════════════════════════════════════════════════════
# 15. NEW FIG 1 (statewide map + Landsat/MODIS zooms) and NEW FIG 2 (Landsat vs MODIS comparison)
#     Inputs: GeoTIFFs and the zoom-box GeoJSON exported by statewide_cdl_map.js to My Drive/GEE_statewide
#     Saves: statewide_previews/<version> (one preview per exported version), Fig1_statewide, Fig2_landsat_vs_modis
# ═════════════════════════════════════════════════════════════════
import glob, json
try:
    import rasterio
except ImportError:
    import subprocess; subprocess.run(['pip', 'install', '-q', 'rasterio']); import rasterio
from matplotlib.patches import Patch

SW = DATA + '/GEE_statewide'
VERSION = 'A_truecolor_cdl_box'   # true-colour background with crops; the bold black box is drawn here on top of the thin GEE box
os.makedirs(f'{OUT}/statewide_previews', exist_ok=True)

tifs = sorted(glob.glob(f'{SW}/NE_statewide_*.tif'))
print(f'{len(tifs)} statewide GeoTIFFs found')
gj = glob.glob(f'{SW}/NE_zoom_box*.geojson')
BOXC = np.array(json.load(open(gj[0]))['features'][0]['geometry']['coordinates'][0]) if gj else \
       np.array([[-102.04, 40.39], [-101.67, 40.39], [-101.67, 40.66], [-102.04, 40.66], [-102.04, 40.39]])

NE_LON, NE_LAT = (-104.06, -95.31), (40.00, 43.00)   # Nebraska bounds

def read_rgb(path):
    with rasterio.open(path) as r:
        a = np.moveaxis(r.read([1, 2, 3]), 0, -1); b = r.bounds
    return a, (b.left, b.right, b.bottom, b.top)

def deg_axes(ax):
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):.0f}°W'))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0f}°N'))
    ax.set_aspect(1 / np.cos(np.deg2rad(41.5)))
    ax.xaxis.set_major_locator(plt.MultipleLocator(1)); ax.yaxis.set_major_locator(plt.MultipleLocator(1))   # approximately equal-area look at Nebraska's latitude

HS, WS = 0.28, 0.30   # row and column spacing shared by the multi-panel figures
MAP_W = 1800

def state_panel(ax, path, box=True, legend=True):
    a, ext = read_rgb(path) if isinstance(path, str) else path
    if a.shape[1] > MAP_W:   # downsample (area average) so the PDF stays small; 1800 px across the ~150-mm map is ~300 dpi
        from PIL import Image as PILImage
        a = np.asarray(PILImage.fromarray(a.astype(np.uint8)).resize((MAP_W, round(a.shape[0] * MAP_W / a.shape[1])), PILImage.BOX))
    ax.imshow(a, extent=ext, interpolation='none')
    if box:   # bold black box with a thin white halo so it stands out on any background
        import matplotlib.patheffects as pe
        ax.plot(BOXC[:, 0], BOXC[:, 1], color='k', lw=2.0, solid_joinstyle='miter', zorder=5)
    deg_axes(ax)
    ax.set_xlim(NE_LON[0] - 0.05, NE_LON[1] + 0.05); ax.set_ylim(NE_LAT[0] - 0.04, NE_LAT[1] + 0.04)   # tight around the state
    if legend:   # tucked into the empty south-west corner below the panhandle (Colorado notch)
        ax.legend(handles=[Patch(color='#f2c500', label='Maize'), Patch(color='#2f8f3a', label='Soybean')],
                  loc='lower left', bbox_to_anchor=(0.005, 0.01), frameon=False, handlelength=1.2, borderaxespad=0.2)

# previews of every exported version
for f in tifs:
    name = os.path.basename(f).replace('.tif', '')
    fig, ax = plt.subplots(figsize=(W2, 95 * MM))
    state_panel(ax, f, box=True, legend=('only' not in name))   # bold box drawn here on every version
    ax.set_title(name, fontsize=6, loc='left')
    save(fig, f'statewide_previews/{name}'); plt.show()

# ---- new Fig 1: a statewide map, b Landsat zoom, c MODIS zoom ----
sel = [f for f in tifs if VERSION in f] or [f for f in tifs if 'nobox' in f] or tifs[:1]   # fall back to whatever has been exported
if sel and VERSION not in sel[0]: print(f'{VERSION} not exported yet; using {os.path.basename(sel[0])} for Fig 1')
if sel:
    # a: statewide map (full width); b: CDL zoom, c: Landsat LST zoom, d: MODIS LST zoom (same area, the black box in a)
    fig = plt.figure(figsize=(W2, 150 * MM))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.6, 1, 0.07], hspace=HS, wspace=WS)
    # a: opaque crop colours (from the plain export) pasted onto the true-colour basemap, so they match the legend and panel b
    E_ = [f for f in tifs if 'E_truecolor_only' in f]; C_ = [f for f in tifs if 'C_plain_cdl_box' in f]
    src_a = sel[0]
    if E_ and C_:
        bg_, ext_ = read_rgb(E_[0]); cr_, _ = read_rgb(C_[0])
        if bg_.shape == cr_.shape:
            crop_px = np.all(cr_ == (242, 197, 0), -1) | np.all(cr_ == (47, 143, 58), -1)
            comp_ = bg_.copy(); comp_[crop_px] = cr_[crop_px]; src_a = (comp_, ext_)
            print(f'Fig 1a: opaque crops on {crop_px.mean():.1%} of pixels')
    ax = fig.add_subplot(gs[0, :]); state_panel(ax, src_a); plabel(ax, 'a')
    ax.text(1.0, 1.02, 'Cropland Data Layer, statewide', transform=ax.transAxes, ha='right', va='bottom')
    # b: the zoom box cropped from the statewide export (same crop colours as the legend in a)
    #    (a 4-pixel inset drops the thin box line painted by GEE; the extent passed on is the true crop extent)
    from PIL import Image as PILImage
    # white background: take the plain version (opaque crops on light grey) and turn the grey background white
    src_b = ([f for f in tifs if 'C_plain_cdl_box' in f] or sel)[0]
    a_rgb, (L_, R_, B_, T_) = read_rgb(src_b); nr_, nc_ = a_rgb.shape[:2]
    a_rgb = a_rgb.copy(); a_rgb[(a_rgb == 235).all(-1)] = 255
    col_ = lambda x: int(round((x - L_) / (R_ - L_) * nc_)); row_ = lambda y: int(round((T_ - y) / (T_ - B_) * nr_))
    c0_, c1_ = col_(EXTENT[0]) + 4, col_(EXTENT[1]) - 4; r0_, r1_ = row_(EXTENT[3]) + 4, row_(EXTENT[2]) - 4
    crop_ = a_rgb[r0_:r1_, c0_:c1_]
    h_ref, w_ref = plt.imread(IMG['landsat']).shape[:2]   # same pixel shape as the Landsat zoom so b, c, d are the same size
    cdl_zoom_png = OUT + '/cdl_zoom_from_statewide.png'
    PILImage.fromarray(crop_.astype(np.uint8)).resize((w_ref, h_ref), PILImage.NEAREST).save(cdl_zoom_png)
    ext_b = (L_ + c0_ / nc_ * (R_ - L_), L_ + c1_ / nc_ * (R_ - L_), T_ - r1_ / nr_ * (T_ - B_), T_ - r0_ / nr_ * (T_ - B_))
    zooms = [image_cell(fig, gs[1, 0], cdl_zoom_png, 'b', extent=ext_b),
             image_cell(fig, gs[1, 1], IMG['landsat'], 'c'), image_cell(fig, gs[1, 2], IMG['modis'], 'd')]
    for a_, s_ in zip(zooms, ('Cropland Data Layer, zoom', 'Landsat LST, 30 m', 'MODIS LST, 1 km')):
        a_.text(1.0, 1.02, s_, transform=a_.transAxes, ha='right', va='bottom')
    for i_, a_ in enumerate(zooms):   # same °W / °N labels as panel a; latitude labels only on the left panel
        a_.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{abs(v):.1f}°W'))
        a_.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.2f}°N'))
        a_.xaxis.set_major_locator(plt.MultipleLocator(0.1))
        a_.set_xlabel(''); a_.set_ylabel('')
        if i_ > 0: a_.tick_params(labelleft=False)
    colorbar_cell(fig, gs[2, 1:], width=0.9)   # LST colour bar under the Landsat and MODIS panels
    save(fig, 'Fig1_statewide')
    fig.savefig(f'{OUT}/Fig1_statewide.jpg', dpi=400, bbox_inches='tight', pad_inches=0.02, pil_kwargs={'quality': 90})   # small file for Overleaf
    print('Fig1_statewide size (MB): ' + ', '.join('%s %.1f' % (x, os.path.getsize(f'{OUT}/Fig1_statewide.{x}') / 1e6) for x in ('pdf', 'png', 'jpg'))); plt.show()
else:
    print(f'no export matching {VERSION} yet')

# ---- new Fig 2: Landsat (30 m, field means) vs MODIS (1 km) ----
landF = landsat_scenes(RFM)
# same width, column spacing and row proportions as the maize/soybean cooling figure (ED1: 160 mm, wspace 0.2)
fig = plt.figure(figsize=(W2, 165 * MM))   # full text width, same height and spacing as Fig 3
gs = GridSpec(2, 2, figure=fig, hspace=HS, wspace=WS)
for j, (d, s, l) in enumerate([(landF, 'Landsat', 'a'), (modis, 'MODIS', 'b')]):
    ax = fig.add_subplot(gs[0, j]); scatter_11(ax, d.mean_non, d.mean_irrig, SENSOR[s], lim=(0, 60))
    ax.set_xlabel('Non-irrigated maize LST (°C)'); ax.set_ylabel('Irrigated maize LST (°C)')
    ax.text(0.97, 0.04, f'{s} ({"30 m" if s == "Landsat" else "1 km"})', transform=ax.transAxes, ha='right')
    if j == 0: ax.legend(loc='upper left', handlelength=1.5)
    plabel(ax, l)
ax = fig.add_subplot(gs[1, 0]); bins = np.arange(-20, 8.25, 0.25)
for d, s in [(landF.dT, 'Landsat'), (modis.dT, 'MODIS')]:
    ax.hist(d, bins=bins, density=True, histtype='step', color=SENSOR[s], lw=0.9, label=f'{s} (mean {d.mean():.1f} °C)')
    ax.axvline(d.mean(), color=SENSOR[s], lw=0.8, ymax=0.75)
ax.axvline(0, color='k', ls='--', lw=0.6, ymax=0.75); ax.set_xlim(-20, 8); ax.set_ylim(0, ax.get_ylim()[1] * 1.35)
ax.set_xlabel('Irrigated − non-irrigated maize LST (°C)'); ax.set_ylabel('Density')
ax.legend(loc='upper left', handlelength=1.5); ax.minorticks_on(); plabel(ax, 'c')
ax = fig.add_subplot(gs[1, 1]); edges = np.arange(8, 56, 3)
for d, s in [(landF, 'Landsat'), (modis, 'MODIS')]:
    g = d.groupby(pd.cut(d.mean_non, edges), observed=True).dT.agg(['mean', 'sem', 'count']); g = g[g['count'] >= 50]
    xc = [iv.mid for iv in g.index]
    ax.fill_between(xc, g['mean'] - 1.96 * g['sem'], g['mean'] + 1.96 * g['sem'], color=SENSOR[s], alpha=BAND_ALPHA, lw=0)
    ax.plot(xc, g['mean'], color=SENSOR[s], marker='o', ms=2, label=s)
ax.axhline(0, color='k', ls='--', lw=0.6)
ax.set_xlabel('Non-irrigated maize LST (°C)'); ax.set_ylabel('Irrigated − non-irrigated maize LST (°C)')
ax.legend(loc='lower left', handlelength=1.5); ax.minorticks_on(); plabel(ax, 'd')
align_columns(fig, fig.axes[:2], [[fig.axes[2]], [fig.axes[3]]])   # line up c,d with the square scatter panels a,b
save(fig, 'Fig2_landsat_vs_modis'); plt.show()


# ---- Extended Data Fig. 1, data only (maize and soybean cooling; satellite images now in Fig. 1) ----
fig = plt.figure(figsize=(W2, 165 * MM))   # full text width, same height and spacing as Fig 3
gs = GridSpec(2, 2, figure=fig, hspace=HS, wspace=WS)
for j, (R, l1, l2) in enumerate([(RFM, 'a', 'c'), (RFS, 'b', 'd')]):
    ok = np.isfinite(R['ti']) & np.isfinite(R['tn']); x, y = R['tn'][ok], R['ti'][ok]
    ax = fig.add_subplot(gs[0, j]); scatter_11(ax, x, y, COL['irr'])
    ax.set_xlabel(f"Non-irrigated {CROPNAME[R['crop']].lower()} LST (°C)"); ax.set_ylabel(f"Irrigated {CROPNAME[R['crop']].lower()} LST (°C)")
    ax.text(0.97, 0.04, CROPNAME[R['crop']], transform=ax.transAxes, ha='right')
    if j == 0: ax.legend(loc='upper left', handlelength=1.5)
    plabel(ax, l1)
    d = y - x; ax = fig.add_subplot(gs[1, j])
    ax.hist(d, bins=np.arange(-20, 6.5, 0.5), histtype='step', color=COL['irr'], lw=0.9)
    ax.axvline(0, color='k', ls='--', lw=0.6)
    ax.axvline(d.mean(), color=COL['non'], lw=0.8, label=f'Mean {d.mean():.1f} °C')
    ax.axvline(np.median(d), color=COL['non'], lw=0.8, ls=':', label=f'Median {np.median(d):.1f} °C')
    ax.set_xlim(-20, 6); ax.set_xlabel('Irrigated − non-irrigated LST (°C)'); ax.set_ylabel('County-scenes')
    ax.text(0.03, 0.70, CROPNAME[R['crop']], transform=ax.transAxes, ha='left', va='top')
    ax.legend(loc='upper left', handlelength=1.5); ax.minorticks_on(); plabel(ax, l2)
align_columns(fig, fig.axes[0::2][:1] + fig.axes[2:3], [[fig.axes[1]], [fig.axes[3]]])
save(fig, 'ED1_cooling_data'); plt.show()


# %% [markdown]
# ## Days per season in temperature classes
# 
# Extended Data Fig. 2 (`ED_days_in_buckets`).

# %%
# ═════════════════════════════════════════════════════════════════
# 12. FIG 3 (main, after the yield response): DAYS PER SEASON IN FIELD-LST BUCKETS
#     Main version = ED_days_in_buckets_p95; full version kept for the SI.
#     Share of the class's July–August field-scenes (CSB fields) in the bucket
#     × 62, one dot per county-year (all data); bar = mean over county-years.
#     Saves: ED_days_in_buckets (every county-year drawn) and
#            ED_days_in_buckets_p95 (in each bucket and class, county-years above
#            that bucket's 95th percentile are not drawn; bars still use all;
#            y-axis set by the highest dot drawn)
# ═════════════════════════════════════════════════════════════════
BUCKETS = [(-np.inf, 26), (26, 30), (30, 34), (34, 38), (38, 42), (42, 46), (46, np.inf)]
BLAB = ['<26', '26–30', '30–34', '34–38', '38–42', '42–46', '≥46']

def days_in_buckets(S):
    L, T0, ncy = S['L'], S['T0'], len(S['CY'])
    out = {}
    for g in ('irr', 'non'):
        w = S['w' + g[0]]; tot = np.bincount(L.cy.values, w, ncy); ok = tot > 0
        out[g] = np.column_stack([np.bincount(L.cy.values, w * ((T0 >= a) & (T0 < b)), ncy)[ok] / tot[ok] * D
                                  for a, b in BUCKETS])
    return out

DAYS = {crop: days_in_buckets(S) for crop, S in FS.items()}
for crop, DB in DAYS.items():
    for g in ('non', 'irr'):
        print(f"{crop:5s} {g} mean: " + ', '.join(f'{l} {m:.1f}' for l, m in zip(BLAB, DB[g].mean(0))))
        print(f"{crop:5s} {g} p95 : " + ', '.join(f'{l} {m:.1f}' for l, m in zip(BLAB, np.percentile(DB[g], 95, axis=0))))

def fig_days(name, trim=None):
    rj = np.random.default_rng(0)
    fig = plt.figure(figsize=(W2 if len(FS) > 1 else W1, 70 * MM)); gs = GridSpec(1, len(FS), figure=fig, wspace=0.22)
    for j, (crop, S) in enumerate(FS.items()):
        ax = fig.add_subplot(gs[j]); x = np.arange(len(BUCKETS)); ytop = 0
        for g, dx in (('non', -0.2), ('irr', 0.2)):
            v = DAYS[crop][g]
            for b in range(len(BUCKETS)):
                vb = v[:, b] if trim is None else v[v[:, b] <= np.percentile(v[:, b], trim), b]
                ax.scatter(x[b] + dx + rj.uniform(-0.07, 0.07, len(vb)), vb, s=1.2, color=COL[g], alpha=0.12, lw=0, zorder=2)
                ytop = max(ytop, vb.max())
            ax.bar(x + dx, v.mean(0), width=0.36, facecolor='none', edgecolor=COL[g], lw=1.0, zorder=3, label=LAB[g])
        ax.set_xticks(x); ax.set_xticklabels(BLAB); ax.set_xlabel('Field land surface temperature (°C)')
        ax.set_ylim(0, D if trim is None else 1.05 * ytop); ax.minorticks_on(); ax.tick_params(axis='x', which='minor', bottom=False)
        if j == 0: ax.set_ylabel('Days per July–August season'); ax.legend(loc='upper right', handlelength=1.2, bbox_to_anchor=(1, 0.9))
        ax.text(0.97, 0.97, crop_tag(S), transform=ax.transAxes, ha='right', va='top')
        plabel(ax, 'ab'[j])
    save(fig, name); plt.show()

fig_days('ED_days_in_buckets')
fig_days('ED_days_in_buckets_p95', trim=95)


# %% [markdown]
# ## Western and eastern Nebraska
# 
# Extended Data Fig. 4 (`ED_east_west_piecewise`).

# %%
# ═════════════════════════════════════════════════════════════════
# 13. REGIONAL SPLIT: west vs east Nebraska (same style as Fig 2, cell 9)
#     The field-level regression refitted on each half of the counties, split
#     at the median county longitude (Census gazetteer centroids), with its own
#     bins, reference range and Tref; spline penalty = the statewide one so the
#     halves are smoothed alike. Panels drawn with fig2_panel: smoothing spline
#     (solid), piecewise linear (dotted),
#     shaded 2.5–97.5% range of 100 county-year bootstraps, class-mean field-LST strip.
#     Saves: SI_response_east_west
# ═════════════════════════════════════════════════════════════════
GAZ = pd.read_csv('https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_counties_national.zip',
                  sep='\t', dtype={'GEOID': str})
GAZ.columns = GAZ.columns.str.strip()
LON = GAZ[GAZ.USPS == 'NE'].set_index('GEOID').INTPTLONG

def county_table(S):
    sm = S['SM'].copy(); sm['GEOID'] = sm.scene.str.split('|').str[1].str.extract(r'(\d+)')[0].str.zfill(5)
    ct = sm.groupby('county').GEOID.first().to_frame()
    ct['lon'] = ct.GEOID.map(LON)
    L = S['L']; wi = pd.Series(S['wi']).groupby(L.county.values).sum(); wn = pd.Series(S['wn']).groupby(L.county.values).sum()
    ct['irr_share'] = (wi / (wi + wn)).reindex(ct.index)
    return ct

def fit_group(S, counties, region, n_boot=100, seed=13):
    L, SM, CY, yld = S['L'], S['SM'], S['CY'], S['yld']
    keep = L.county.isin(counties).values
    Lg = L[keep]; T0 = S['T0'][keep]; w0 = S['w0'][keep]; n = Lg.n.values; wi, wn = n * w0, n * (1 - w0)
    lo, hi = float(wq(T0, wn, 25)), float(wq(T0, wi, 75))
    des = {'range': (lo, hi)}
    for g, wt in (('irr', wi), ('non', wn)):
        e = qbins_w(T0, wt); cen, cnt = centers_w(T0, wt, e)
        ref = int(np.argmin(np.abs(np.where(cnt > 0, cen, np.inf) - (lo + hi) / 2)))
        X = exposure_table(Lg, CY, T0, wt, e, yld, g); coef = fit_bins(X, len(e) - 1, ref)
        lo99, hi99 = wq(T0, wt, [1, 99])
        des[g] = (e, ref, S['des'][g][2], cen, cnt, float(lo99), float(hi99))
    c = fit_once(Lg, CY, yld, T0, w0, des)
    smk = SM.county.isin(counties).values; ti, tn = S['ti'][smk], S['tn'][smk]; ok = np.isfinite(ti) & np.isfinite(tn)
    G = dict(crop=S['crop'], region=region, partial=S['partial'], des=des, c=c, CY=CY, yld=yld,
             Tref=float(np.nanmean(tn[ok])), lo=lo, hi=hi, n_counties=len(counties),
             n_cy={g: len(c[g]['X']) for g in ('irr', 'non')}, STRIP={'irr': (ti[ok], None), 'non': (tn[ok], None)})
    G['CEN'] = {g: raw_curve(c, g, G['Tref']) for g in ('irr', 'non')}
    G['mask'] = {}
    for g in ('irr', 'non'):
        x = spl_data(G, g, c[g]['coef'])[0]; G['mask'][g] = (GRID >= x.min()) & (GRID <= x.max())
    # other functional forms, as in cell 7
    ncy = len(CY)
    G['HIST'] = {g: np.bincount(Lg.cy.values * 60 + Lg.lst_bin.values, wt, ncy * 60).reshape(ncy, 60)
                 for g, wt in (('irr', wi), ('non', wn))}
    G['FORMS'] = {'Smoothing spline': {g: dict(curve=G['CEN'][g]) for g in ('irr', 'non')}}
    for g, wt in (('irr', wi), ('non', wn)):
        G['FORMS'].setdefault('Piecewise linear', {})[g] = fit_form(G, g, kinked(kink_search(G, g)))
    rb = np.random.default_rng(seed); G['ENS'] = {'boot': {'irr': [], 'non': []}}
    for _ in range(n_boot):
        Xo = {g: c[g]['X'].iloc[rb.integers(0, len(c[g]['X']), len(c[g]['X']))] for g in ('irr', 'non')}
        r = fit_once(Lg, CY, yld, T0, w0, des, X_override=Xo)
        for g in ('irr', 'non'): G['ENS']['boot'][g].append(raw_curve(r, g, G['Tref']))
    G['dmg'] = damage_w(Lg, T0, w0, c['irr']['f'], c['non']['f'], hi)
    G['cool'] = float(np.mean(tn[ok] - ti[ok]))
    # final response: piecewise linear with the crop's fixed kink, 0 at the kink (as cell 6), with bootstraps
    kk = PW_KINK[S['crop']]; lo99n, hi99n = des['non'][5], des['non'][6]
    pwc = {g: pw_fit(Lg, CY, yld, T0, n * (w0 if g == 'irr' else 1 - w0), g, kk) for g in ('irr', 'non')}
    rbp = np.random.default_rng(7); pb = {'irr': [], 'non': []}; pbd = []
    for _ in range(n_boot):
        bb = {g: pw_ols(pwc[g][1].iloc[rbp.integers(0, len(pwc[g][1]), len(pwc[g][1]))]) for g in ('irr', 'non')}
        for g in ('irr', 'non'): pb[g].append(pw_curve(bb[g], kk))
        pbd.append(pw_damage(Lg, T0, w0, bb['non'], kk, lo99n, hi99n))
    G['pw'] = dict(kink=kk, b={g: pwc[g][0] for g in ('irr', 'non')}, central={g: pw_curve(pwc[g][0], kk) for g in ('irr', 'non')},
                   boot={g: np.array(v) for g, v in pb.items()}, dmg=pw_damage(Lg, T0, w0, pwc['non'][0], kk, lo99n, hi99n),
                   dmg_boot=pd.DataFrame(pbd), range={g: (des[g][5], des[g][6]) for g in ('irr', 'non')})
    G['ti_reg'], G['tn_reg'] = ti[ok], tn[ok]
    return G

EW = {}
for crop, S in FS.items():
    ct = county_table(S).dropna(); lon_cut = ct.lon.median()
    west, east = ct.index[ct.lon < lon_cut], ct.index[ct.lon >= lon_cut]
    print(f"[{crop}] split at {lon_cut:.2f}° longitude; irrigated share of field-scenes (county median): "
          f"west {100*ct.irr_share[west].median():.0f}%, east {100*ct.irr_share[east].median():.0f}%")
    EW[crop] = [fit_group(S, west, 'west'), fit_group(S, east, 'east')]
for crop, pair in EW.items():
    for G in pair:
        d_ = G['dmg']
        print(f"  {crop:5s} {G['region']:4s} counties {G['n_counties']:2d} | county-years irr {G['n_cy']['irr']:4d}, non {G['n_cy']['non']:4d} | "
              f"range {G['lo']:.1f}–{G['hi']:.1f} °C | mean cooling {G['cool']:.2f} °C | base {d_['base']:.3f} | "
              f"exposure {100*d_['exposure']:.1f} | sensitivity {100*d_['sensitivity']:.1f} | combined {100*d_['combined']:.1f}")

fig = plt.figure(figsize=(W2, 85 * MM * len(EW))); gs = GridSpec(len(EW), 2, figure=fig, wspace=0.28, hspace=0.3)
k = 0
for i, (crop, pair) in enumerate(EW.items()):
    row = [fig2_panel(fig, gs[i, j], G, 'abcd'[k + j], k + j == 0) for j, G in enumerate(pair)]
    lo_, hi_ = min(a.get_ylim()[0] for a in row), max(a.get_ylim()[1] for a in row)
    for a in row: a.set_ylim(lo_, hi_)
    k += 2
save(fig, 'SI_response_east_west'); plt.show()


# ── Extended Data figure: east vs west with the final piecewise fits (same style as the new Fig 2) ──
fig = plt.figure(figsize=(W2, 165 * MM)); gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.30); axs = []   # same spacing as Fig 3
for i, crop in enumerate(('maize', 'soy')):
    for j, G in enumerate(EW[crop]):
        P = G['pw']; ax, axh = panel_axes(fig, gs[i, j])
        for g in ('non', 'irr'):
            lo99, hi99 = P['range'][g]; m = (GRID >= lo99) & (GRID <= hi99)
            lo, hi = np.percentile(P['boot'][g], [2.5, 97.5], axis=0)
            ax.fill_between(GRID[m], lo[m], hi[m], color=COL[g], alpha=BAND_ALPHA, lw=0, zorder=2)
            ax.plot(GRID[m], P['central'][g][m], color=COL[g], lw=1.3, zorder=4, label=LAB[g])
        ax.set_ylabel('Change in log yield per day')
        ax.text(1.0, 1.02, f"{CROPNAME[crop]} · {G['region']}ern Nebraska ({G['n_counties']} counties)", transform=ax.transAxes, ha='right', va='bottom')
        if i == 0 and j == 0: ax.legend(loc='lower left', handlelength=1.5)
        shaded_hist(axh, [(G['tn_reg'], None, COL['non']), (G['ti_reg'], None, COL['irr'])], BA)
        plabel(ax, 'abcd'[2 * i + j]); axs.append(ax)
for r in (0, 1):
    lo_, hi_ = min(a.get_ylim()[0] for a in axs[2*r:2*r+2]), max(a.get_ylim()[1] for a in axs[2*r:2*r+2])
    for a in axs[2*r:2*r+2]: a.set_ylim(lo_, hi_)
save(fig, 'ED_east_west_piecewise'); plt.show()
for crop, pair in EW.items():
    for G in pair:
        P = G['pw']; d = P['dmg']; b = P['b']['non']
        print(f"PW {crop:5s} {G['region']:4s}: counties {G['n_counties']} | mean cooling {G['cool']:.2f} °C | non slope above kink {b[0] + b[1]:+.5f} | "
              f"base {-d['base']:.4f} (boot {np.percentile(-P['dmg_boot'].base, [2.5, 97.5]).round(4)}) | exposure {d['exposure']:.1f}%")


# %% [markdown]
# ## Numbers for the text (data and MODIS)
# 
# Printed values only.

# %%
# ═════════════════════════════════════════════════════════════════
# 14. NUMBERS FOR THE PAPER (CSB field level, each crop) — text only
# ═════════════════════════════════════════════════════════════════
for crop, S in FS.items():
    R_ = S['RF']; d0, mcd, syd, shd = R_['dmg'], R_['dmg_mc'], R_['dmg_sys'], R_['dmg_shift']
    L, CY, T0, w0, wi, wn, lo, hi = (S[k] for k in ('L', 'CY', 'T0', 'w0', 'wi', 'wn', 'lo', 'hi'))
    print(f"\n════════ {crop.upper()}{' — PARTIAL (%d/84 files)' % NFILES[crop] if S['partial'] else ''} ════════")
    print('━━ DATA (Methods) ━━')
    print(f"years {S['SM'].year.min()}–{S['SM'].year.max()}; field-scenes {R_['n_fields']:,.0f}; county-years {len(CY):,}; "
          f"county-scenes with both classes {R_['cool']['n_pair']:,}; county-years with yield irr {R_['n_cy_yield']['irr']:,}, "
          f"non {R_['n_cy_yield']['non']:,}; N (damage) {d0['N']:,}")
    print(f"reference range {lo:.1f}–{hi:.1f} °C; Tref (figure zero) {S['Tref']:.1f} °C; spline λ {S['des']['irr'][2]:.0e}")

    print('━━ COOLING (Results §1, ED Fig 1) ━━')
    cool_summary(dict(ti=S['ti'], tn=S['tn']), f'{crop}, CSB fields')
    print(f"95th pct of individual field LST: irr {wq(T0, wi, 95):.1f}, non {wq(T0, wn, 95):.1f} °C")
    for thr in (37, 38, 40):
        out = []
        for w_ in (wi, wn):
            hot = np.bincount(L.cy.values, w_ * (T0 >= thr), len(CY)); tot = np.bincount(L.cy.values, w_, len(CY))
            out.append(np.mean(hot[tot > 0] / tot[tot > 0]) * 62)
        print(f"  days per season ≥{thr} °C: irrigated {out[0]:.1f}, non-irrigated {out[1]:.1f}")

    print('━━ RESPONSE (Results §2) ━━')
    for name in S['FORMS']:
        for g in ('non', 'irr'):
            m = S['mask'][g]; x = GRID[m]; y = S['FORMS'][name][g]['curve'][m]; pos = np.where(y >= 0)[0]
            last0 = f"{x[pos[-1]]:.1f}" if len(pos) else 'n/a'
            print(f"  {name:30s} {g}: last T with curve ≥ 0 {last0} °C; at 40/42 °C "
                  f"{np.interp(40, x, y):+.4f}/{np.interp(42, x, y):+.4f}; end {y[-1]:+.4f} at {x[-1]:.1f} °C")
    print(f"  piecewise-linear kink: irr {S['KINK']['irr']:.0f}, non {S['KINK']['non']:.0f} °C")

    print('━━ DAMAGE (Table 1, Results §3) ━━')
    print(f"central: base {d0['base']:.3f} | exposure {100*d0['exposure']:.1f} | sensitivity {100*d0['sensitivity']:.1f} | combined {100*d0['combined']:.1f}")
    for k in ('base', 'exposure', 'sensitivity', 'combined'):
        f_ = 1 if k == 'base' else 100; a, b = np.percentile(mcd[k], [2.5, 97.5]) * f_
        print(f"  {k:11s} MC 2.5–97.5% [{a:.3f}, {b:.3f}] | offset×prior range [{syd[k].min()*f_:.3f}, {syd[k].max()*f_:.3f}]")
    print(f"reference-range shifts ±1, ±2 °C: exposure {100*shd.exposure.min():.1f}–{100*shd.exposure.max():.1f}% "
          f"(max change {100*np.max(np.abs(shd.exposure - d0['exposure'])):.1f} pp)")
    cs = wq(T0, wi, 95); wt = L.n.values * (1 - w0); tot = pd.Series(wt).groupby(L.cy.values).sum()
    v = np.where((T0 > hi) & (T0 <= cs), np.minimum(0.0, S['c']['non']['f'](T0)), 0.0)
    print(f"common support (≤ irrigated 95th pct, {cs:.1f} °C): baseline "
          f"{float((pd.Series(wt * v).groupby(L.cy.values).sum() / tot * D)[tot > 0].mean()):.4f} log units")
    for name in S['FORMS']:
        dm = damage_w(L, T0, w0, pinned(S['FORMS'][name]['irr']['f'], lo, hi), pinned(S['FORMS'][name]['non']['f'], lo, hi), hi)
        print(f"  {name:30s} exposure {100*dm['exposure']:.1f} | sensitivity {100*dm['sensitivity']:.1f} | combined {100*dm['combined']:.1f}")

print('\n━━ MODIS (Fig 1, maize) ━━')
key = lambda d: d.GEOID + '_' + d.date.dt.strftime('%Y-%m-%d')   # county-scene key (redefined: a later cell reuses the name)
l_ = landsat_scenes(RFM); lk_ = l_.assign(k=key(l_)).groupby('k').dT.mean(); mk_ = modis.assign(k=key(modis)).groupby('k').dT.mean()
cm_ = lk_.index.intersection(mk_.index)
print(f"MODIS: {len(modis):,} county-scenes, mean {-modis.dT.mean():.2f} °C | days seen by both {len(cm_):,}: "
      f"Landsat {-lk_[cm_].mean():.2f} vs MODIS {-mk_[cm_].mean():.2f} °C")


# %% [markdown]
# ## Fraction of the high-temperature loss avoided
# 
# Table 1, main rows (losses, fraction avoided, bootstrap intervals, whole-county resampling).

# %%
# ═════════════════════════════════════════════════════════════════
# 9. FRACTION OF HIGH-TEMPERATURE LOSS AVOIDED (Peter's definition)
#    + paired bootstrap, optional re-estimated breakpoint
#    Needs cells 0, 1 and 7 (load_e3, load_yield, LST_C, P_C, wq,
#    pw_fit, pw_damage, PW_KINK).
#
#    Definition (Methods):
#      Δ_cy^i = s · DD_cy^i      log-yield score, s = fitted non-irrigated slope above the kink,
#                                DD = degree days above the kink per season (T clipped to the
#                                non-irrigated 1st–99th percentile, as in pw_damage)
#      L_cy^i = 100 (1 − exp Δ_cy^i)            percentage loss for each county-year
#      L̄^i   = mean over the N county-years where both classes are observed (equal weights)
#      r      = 1 − L̄^I / L̄^R                   fraction of the loss avoided
#    The old quantity (ratio of mean log scores) equals 1 − mean DD^I / mean DD^R.
#
#    Fitting uses county-years with non-irrigated yields (2003–2018);
#    losses use all county-years with both classes observed in the
#    temperature record. Bootstrap draws resample units (county-years
#    or whole counties) with replacement and keep the irrigated and
#    non-irrigated temperatures of a county-year together; each draw
#    refits the response (and, if refit_kink, the breakpoint) and
#    recomputes the losses on the drawn county-years.
#    Draws are defined by (county, year) keys, so the same draws can be
#    reused for the 1-km files (pass draws=... to loss_fraction).
# ═════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd, time

D = 62
KGRID = np.round(np.arange(20.0, 42.0 + 1e-9, 0.5), 1)   # breakpoint grid (Methods)


def lf_prep(crop, src=None):
    """Load one set of field temperatures (30 m by default, or src=... for the 1-km files)."""
    L, SM, CY = load_e3(crop) if src is None else load_e3(crop, src=src)
    yld = load_yield(crop)
    T = LST_C[L.lst_bin.values]
    w = (P_C[L.p_bin.values] >= 0.5).astype(float)
    n = L.n.values
    cy = L.cy.values
    ncy = len(CY)
    wt = {'irr': n * w, 'non': n * (1 - w)}
    tot = {g: np.bincount(cy, wt[g], ncy) for g in wt}
    lo99, hi99 = [float(x) for x in wq(T, wt['non'], [1, 99])]
    common = np.where((tot['irr'] > 0) & (tot['non'] > 0))[0]
    keys = CY[['county', 'year']].reset_index(drop=True)
    key2cy = {(c, y): i for i, (c, y) in enumerate(zip(keys.county, keys.year))}
    return dict(crop=crop, src=src, L=L, SM=SM, CY=CY, yld=yld, T=T, w=w, n=n, cy=cy, ncy=ncy,
                wt=wt, tot=tot, lo99=lo99, hi99=hi99, common=common, keys=keys, key2cy=key2cy)


def lf_dd(P, g, k):
    """Degree days above k per season for each county-year (NaN where the class is absent)."""
    T = P['T']
    x = np.where(T > k, np.maximum(np.clip(T, P['lo99'], P['hi99']) - k, 0.0), 0.0)
    s = np.bincount(P['cy'], P['wt'][g] * x, P['ncy'])
    with np.errstate(invalid='ignore', divide='ignore'):
        return s / P['tot'][g] * D


def lf_X(P, k):
    """Regression table for the non-irrigated class at kink k (same basis as pw_fit)."""
    T, cy, ncy = P['T'], P['cy'], P['ncy']
    wt, tot = P['wt']['non'], P['tot']['non']
    keep = tot > 0
    E = np.column_stack([np.bincount(cy, wt * (T - k), ncy),
                         np.bincount(cy, wt * np.maximum(T - k, 0), ncy)])[keep] / tot[keep, None] * D
    X = pd.DataFrame(E, columns=['below', 'above'])
    X['cy'] = np.where(keep)[0]
    X['county'] = P['keys'].county.values[X.cy]
    X['year'] = P['keys'].year.values[X.cy]
    X = X.merge(P['yld'][['county', 'year', 'non']], on=['county', 'year'], how='inner')
    X = X[X['non'] > 0].copy()
    X['y'] = np.log(X['non'] / X.groupby('county')['non'].transform('mean'))
    return X.set_index('cy')


def lf_ols(X):
    """County + year FE OLS. Returns (slope below kink, change above kink), RSS."""
    M = np.column_stack([X[['below', 'above']].values,
                         pd.get_dummies(X['county'], drop_first=True).values.astype(float),
                         pd.get_dummies(X['year'], drop_first=True).values.astype(float),
                         np.ones(len(X))])
    y = X['y'].values
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    return beta[:2], float(((y - M @ beta) ** 2).sum())


def lf_losses(s_above, ddR, ddI):
    """Losses for county-years given the slope above the kink (log yield per degree day)."""
    s = min(float(s_above), 0.0)
    LR, LI = 100 * (1 - np.exp(s * ddR)), 100 * (1 - np.exp(s * ddI))
    base, resid = LR.mean(), LI.mean()
    return dict(base=base, resid=resid, avoided=base - resid,
                r=100 * (1 - resid / base) if base > 0 else np.nan,
                r_old=100 * (1 - ddI.mean() / ddR.mean()),          # ratio of mean log scores
                base_old=100 * (1 - np.exp(s * ddR.mean())),        # % of the mean log score
                dd_R=ddR.mean(), dd_I=ddI.mean())


def lf_make_draws(P, n_boot=500, unit='county-year', seed=20261115):
    """Bootstrap draws as lists of (county, year) keys, reusable across resolutions."""
    rng = np.random.default_rng(seed)
    keys = P['keys']
    if unit == 'county-year':
        idx = np.arange(len(keys))
        return [keys.iloc[rng.choice(idx, len(idx))].reset_index(drop=True) for _ in range(n_boot)]
    if unit == 'county':
        groups = {c: g.index.values for c, g in keys.groupby('county')}
        cs = np.array(list(groups))
        out = []
        for _ in range(n_boot):
            pick = rng.choice(cs, len(cs))
            out.append(keys.iloc[np.concatenate([groups[c] for c in pick])].reset_index(drop=True))
        return out
    raise ValueError(unit)


def lf_evaluate(P, Xk, ddk, cys=None):
    """Fit (choosing the kink with the smallest RSS if several are given) and compute losses
    on county-years cys (with repeats); cys=None uses every county-year once."""
    best = None
    for k, X in Xk.items():
        Xb = X if cys is None else X.reindex(cys).dropna(subset=['y'])
        b, rss = lf_ols(Xb)
        if best is None or rss < best[2]:
            best = (k, b, rss)
    k, b, _ = best
    ddR, ddI = ddk[k]
    ev = P['common'] if cys is None else cys[np.isin(cys, P['common'])]
    out = lf_losses(b[0] + b[1], ddR[ev], ddI[ev])
    out.update(kink=k, slope_above=b[0] + b[1], N=len(ev), n_fit=len(Xb) if cys is not None else len(Xk[k]))
    return out


def loss_fraction(crop, src=None, n_boot=500, unit='county-year', refit_kink=None,
                  draws=None, seed=20261115, P=None, verbose=True):
    t0 = time.time()
    P = P or lf_prep(crop, src)
    refit_kink = (crop == 'maize') if refit_kink is None else refit_kink
    ks = KGRID if refit_kink else [PW_KINK[crop]]
    Xk = {float(k): lf_X(P, k) for k in ks}
    ddk = {k: (lf_dd(P, 'non', k), lf_dd(P, 'irr', k)) for k in Xk}

    central = lf_evaluate(P, Xk, ddk)

    # check against the existing implementation (same kink, old definition)
    k0 = central['kink']
    b_old, _ = pw_fit(P['L'], P['CY'], P['yld'], P['T'], P['n'] * (1 - P['w']), 'non', k0)
    old = pw_damage(P['L'], P['T'], P['w'], b_old, k0, P['lo99'], P['hi99'])
    check = dict(old_base_pct=100 * (1 - np.exp(old['base'])), old_fraction=-old['exposure'], old_N=old['N'])

    draws = draws if draws is not None else lf_make_draws(P, n_boot, unit, seed)
    rows = []
    for d in draws:
        cys = np.array([P['key2cy'][kk] for kk in zip(d.county, d.year) if kk in P['key2cy']])
        rows.append(lf_evaluate(P, Xk, ddk, cys))
    B = pd.DataFrame(rows)

    def ci(col):
        return tuple(np.nanpercentile(B[col], [2.5, 97.5]).round(1))

    if verbose:
        print(f"[{crop}{'' if src is None else ' | ' + str(src).split('/')[-1]}]  "
              f"kink {central['kink']} °C ({'re-estimated' if refit_kink else 'fixed'}), "
              f"N = {central['N']} county-years for losses, {len(Xk[central['kink']])} for the fit")
        print(f"  baseline loss (non-irrigated T)  {central['base']:.2f}%   95% CI {ci('base')}")
        print(f"  residual loss (irrigated T)      {central['resid']:.2f}%   95% CI {ci('resid')}")
        print(f"  avoided loss                     {central['avoided']:.2f} pp 95% CI {ci('avoided')}")
        print(f"  fraction avoided r               {central['r']:.1f}%   95% CI {ci('r')}")
        print(f"  old definition (ratio of mean log scores) {central['r_old']:.1f}%,"
              f" baseline as % of mean log score {central['base_old']:.2f}%")
        print(f"  existing code at the same kink: baseline {check['old_base_pct']:.2f}%,"
              f" fraction {check['old_fraction']:.1f}%, N {check['old_N']}")
        if refit_kink:
            print(f"  bootstrap kinks: median {B.kink.median()}, 95% range {tuple(np.percentile(B.kink, [2.5, 97.5]))}")
        print(f"  {len(B)} draws ({unit}), {time.time() - t0:.0f}s")
    return dict(central=central, boot=B, check=check, draws=draws, P=P, unit=unit, refit_kink=refit_kink)


# ---------------- run ----------------
LF = {}
LF['maize'] = loss_fraction('maize', n_boot=500, unit='county-year', refit_kink=True)
LF['soy'] = loss_fraction('soy', n_boot=500, unit='county-year', refit_kink=False)
# whole counties as the resampling unit (accounts for repeated years of a county)
LF['maize_cty'] = loss_fraction('maize', n_boot=500, unit='county', refit_kink=True, P=LF['maize']['P'])
LF['soy_cty'] = loss_fraction('soy', n_boot=500, unit='county', refit_kink=False, P=LF['soy']['P'])
# soybean reference-temperature sensitivity (30–35 °C)
for k in (30.0, 31.0, 32.0, 33.0, 34.0, 35.0):
    PW_KINK_SAVE = PW_KINK['soy']; PW_KINK['soy'] = k
    r = loss_fraction('soy', n_boot=200, refit_kink=False, P=LF['soy']['P'], verbose=False)
    PW_KINK['soy'] = PW_KINK_SAVE
    print(f"soy reference {k:.0f} °C: baseline {r['central']['base']:.2f}%, r {r['central']['r']:.1f}% "
          f"(95% CI {tuple(np.nanpercentile(r['boot'].r, [2.5, 97.5]).round(1))})")


# %% [markdown]
# ## Sensitivity of the fraction avoided
# 
# Table 1, sensitivity rows (Monte Carlo, thermal offset, reference temperature, west/east).

# %%
# ═════════════════════════════════════════════════════════════════
# 9b. SENSITIVITY OF THE LOSS FRACTION (Peter's definition)
#     Needs cell 9 (loss_fraction, LF) and cells 0, 1, 7.
#     - Monte Carlo classification: 50 draws, one per field and year,
#       as in run_field (fields of intermediate p split between classes)
#     - classifier grid: 5 thermal offsets x 3 prior strengths, as in run_field
#     - west vs east Nebraska, split at the median county longitude, as in cell 13
#     The breakpoints are held at 36.5 (maize) and 35 °C (soybean), and the
#     clipping limits at the central non-irrigated 1st–99th percentiles
#     (regions use their own limits, as in cell 13).
# ═════════════════════════════════════════════════════════════════
import pandas as pd, numpy as np
# county longitudes and county_table, copied from cell 13 (regional split)
GAZ = pd.read_csv('https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_counties_national.zip',
                  sep='\t', dtype={'GEOID': str})
GAZ.columns = GAZ.columns.str.strip()
LON = GAZ[GAZ.USPS == 'NE'].set_index('GEOID').INTPTLONG

def county_table(S):
    sm = S['SM'].copy(); sm['GEOID'] = sm.scene.str.split('|').str[1].str.extract(r'(\d+)')[0].str.zfill(5)
    ct = sm.groupby('county').GEOID.first().to_frame()
    ct['lon'] = ct.GEOID.map(LON)
    L = S['L']; wi = pd.Series(S['wi']).groupby(L.county.values).sum(); wn = pd.Series(S['wn']).groupby(L.county.values).sum()
    ct['irr_share'] = (wi / (wi + wn)).reindex(ct.index)
    return ct


def lf_variant(P, w=None, T=None, rows=None, fix_clip=True):
    """Copy of P with another classification, shifted temperatures, or a subset of rows."""
    Q = dict(P)
    T = P['T'] if T is None else T
    w = P['w'] if w is None else w
    n = P['n'] if rows is None else np.where(rows, P['n'], 0.0)
    Q.update(T=T, w=w, n=n)
    Q['wt'] = {'irr': n * w, 'non': n * (1 - w)}
    Q['tot'] = {g: np.bincount(P['cy'], Q['wt'][g], P['ncy']) for g in Q['wt']}
    if not fix_clip:
        Q['lo99'], Q['hi99'] = [float(x) for x in wq(T, Q['wt']['non'], [1, 99])]
    Q['common'] = np.where((Q['tot']['irr'] > 0) & (Q['tot']['non'] > 0))[0]
    return Q


def lf_point(Q, k, draws=None):
    """Central losses at a fixed kink, optionally with bootstrap draws (list of (county, year) keys)."""
    Xk = {float(k): lf_X(Q, k)}
    ddk = {float(k): (lf_dd(Q, 'non', k), lf_dd(Q, 'irr', k))}
    c = lf_evaluate(Q, Xk, ddk)
    if draws is None:
        return c, None
    rows = []
    for d in draws:
        cys = np.array([Q['key2cy'][kk] for kk in zip(d.county, d.year) if kk in Q['key2cy']])
        cys = cys[Q['tot']['non'][cys] + Q['tot']['irr'][cys] > 0]
        rows.append(lf_evaluate(Q, Xk, ddk, cys))
    return c, pd.DataFrame(rows)


pc = lambda s: tuple(np.nanpercentile(s, [2.5, 97.5]).round(1))
SENS = {}
for crop in ('maize', 'soy'):
    P = LF[crop]['P']
    k = PW_KINK[crop]
    L, SM = P['L'], P['SM']
    out = {}

    # Monte Carlo classification (same construction and seed as run_field)
    fields = L.groupby(['sid', 'p_bin']).n.sum().reset_index()
    fields['cy'] = SM.cy.values[fields.sid.values]
    N = fields.groupby(['cy', 'p_bin']).n.max()
    Ncy, Nk = N.index.get_level_values(0).values, N.index.get_level_values(1).values
    Nn = np.rint(N.values).astype(int)
    rng = np.random.default_rng(20261026)
    mc = []
    for it in range(50):
        frac = np.zeros((P['ncy'], 20))
        frac[Ncy, Nk] = rng.binomial(Nn, P_C[Nk]) / np.maximum(Nn, 1)
        w = frac[L.cy.values, L.p_bin.values]
        mc.append(lf_point(lf_variant(P, w=w), k)[0])
    out['mc'] = pd.DataFrame(mc)

    # classifier grid: thermal offset x prior strength
    off = CFG[crop]['offset']
    sy = []
    for o_ in (-off, -off / 2, 0.0, off / 2, off):
        for s_ in (0.5, 1.0, 2.0):
            w = (logit_adjust(P_C, s_)[L.p_bin.values] >= 0.5).astype(float)
            c = lf_point(lf_variant(P, w=w, T=P['T'] + o_), k)[0]
            c.update(offset=o_, strength=s_)
            sy.append(c)
    out['sys'] = pd.DataFrame(sy)

    # west vs east
    S_ = dict(SM=SM, L=L, wi=P['wt']['irr'], wn=P['wt']['non'])
    ct = county_table(S_).dropna()
    cut = ct.lon.median()
    reg = {}
    for name, cs_ in (('west', ct.index[ct.lon < cut]), ('east', ct.index[ct.lon >= cut])):
        Q = lf_variant(P, rows=L.county.isin(cs_).values, fix_clip=False)
        idx = np.where(Q['tot']['non'] + Q['tot']['irr'] > 0)[0]       # this region's county-years
        rngr = np.random.default_rng(13)
        draws = [P['keys'].iloc[rngr.choice(idx, len(idx))].reset_index(drop=True) for _ in range(200)]
        c, B = lf_point(Q, k, draws)
        c.update(n_counties=len(cs_), ci_base=pc(B.base), ci_r=pc(B.r))
        reg[name] = c
    out['region'] = reg
    SENS[crop] = out

    m, s = out['mc'], out['sys']
    s1 = s[s.strength == 1.0]
    print(f"══ {crop.upper()} (kink {k} °C) ══")
    print(f"  central: baseline {LF[crop]['central']['base']:.2f}%, fraction avoided {LF[crop]['central']['r']:.1f}%")
    print(f"  Monte Carlo (50): fraction median {m.r.median():.1f}%, 2.5–97.5% {pc(m.r)};"
          f" baseline median {m.base.median():.2f}%")
    print(f"  offsets x strengths (15): fraction {s.r.min():.1f}–{s.r.max():.1f}%;"
          f" offsets only (strength 1): {s1.r.min():.1f}–{s1.r.max():.1f}%")
    print(s[['offset', 'strength', 'base', 'resid', 'r']].round(2).to_string(index=False))
    for name, c in reg.items():
        print(f"  {name}: {c['n_counties']} counties, N {c['N']}: baseline {c['base']:.2f}% {c['ci_base']},"
              f" residual {c['resid']:.2f}%, fraction {c['r']:.1f}% {c['ci_r']}")
    print()


# %% [markdown]
# ## Yield response figure
# 
# Fig. 3 (`Fig2_field_2x2_perday`); panels c,d need NRD field records.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# FIG 2 WITH THE FIELD RECORDS ON THE SAME SCALE AS THE COUNTY PANELS
#   c,d now show the same quantity as a,b: the change in log yield from one
#   additional July–August day at field LST T, f(T) = b1 (T − k) + b2 max(T − k, 0).
#   Estimated from the field records exactly as the county model (Eq. 1):
#     for each field-year, D/n Σ_k [(T_k − k), max(T_k − k, 0)] over its July–August
#     field-scenes (D = 62) are the regressors; log yield is regressed on them with
#     slopes for each group (dryland, 2–6, 6–10, ≥10 in), group intercepts and
#     NRD and year fixed effects, so each field is compared with its NRD's multi-year
#     mean after removing year effects common to all NRDs (as county and year
#     fixed effects in the county model).
#   Curves are shown over the same temperature range as the original Fig 2c,d
#   (bins with enough field-years; irrigated groups within their 1st–99th percentile).
#   Shading: 2.5–97.5% of 200 bootstrap resamples of field-years.
#   Needs cells 0, 1, 3, 4, 7, 8 and 13 (FS, sat_panel, panel_axes, shaded_hist,
#   BP_FINAL, GT_GROUPS, GT_NAME, WCOL, WLAB, W2).
#   Saves Fig2_field_2x2_perday (the original Fig2_field_2x2 is kept).
# ═════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

D = 62


def gt_fieldyears(G, k):
    S = G['Y'][['fid', 'lst', 'grp', 'nrd_name', 'crop_year', 'yield_bu']].dropna()
    S = S[S.yield_bu > 0].copy()
    S['below'], S['above'] = S.lst - k, np.maximum(S.lst - k, 0)
    F = S.groupby('fid').agg(below=('below', 'mean'), above=('above', 'mean'), n=('lst', 'size'),
                             grp=('grp', 'first'), nrd=('nrd_name', 'first'),
                             yr=('crop_year', 'first'), yb=('yield_bu', 'first')).reset_index()
    F['below'] *= D
    F['above'] *= D
    F['y'] = np.log(F.yb)
    F['ny'] = F.nrd.astype(str) + '|' + F.yr.astype(str)
    return F, S


def fe_matrix(F):
    """NRD fixed effects (each field compared with its NRD's multi-year mean) plus
    year fixed effects common to all NRDs, as county and year fixed effects in the county model."""
    nrd = pd.get_dummies(F.nrd.astype(str)).values.astype(float)
    yr = pd.get_dummies(F.yr.astype(str), drop_first=True).values.astype(float)
    return np.column_stack([nrd, yr])


def gt_day_fit(F, groups):
    """Fit each group separately, with its own NRD and year fixed effects, as each
    irrigation class has its own county and year fixed effects in the county model."""
    out = {}
    for g in groups:
        Fg = F[F.grp == g]
        M = np.column_stack([Fg.below.values, Fg.above.values, fe_matrix(Fg)])
        beta, *_ = np.linalg.lstsq(M, Fg.y.values, rcond=None)
        out[g] = beta[:2]
    return out


def gt_day_curve(b, k, xs):
    return b[0] * (xs - k) + b[1] * np.maximum(xs - k, 0)


def gt_window(S, g):
    """Display range with the same inclusion rules as the original Fig 2c,d: 2 °C bins
    (14–52 °C); a bin counts if it holds >= GT_MIN_FY field-years (5 dryland, 25 irrigated);
    irrigated bins must also lie within the group's GT_PCT (1st–99th) percentile of
    field-scene LST. The curve spans the mean temperatures of the first and last bins kept."""
    s = S[S.grp == g]
    dry = (g == 'dryland')
    s = s.assign(_b=pd.cut(s.lst, np.arange(14, 52, 2)))
    st = s.groupby('_b', observed=True).agg(x=('lst', 'mean'), nf=('fid', 'nunique'))
    st = st[st.nf >= GT_MIN_FY['dryland' if dry else 'irr']]
    if not dry:
        lo_p, hi_p = np.percentile(s.lst, GT_PCT)
        st = st[(st.x >= lo_p) & (st.x <= hi_p)]
    return float(st.x.min()), float(st.x.max())


def gt_panel_day(fig, ss, G, label, legend, rng, nb=200):
    crop = G['crop']
    k = BP_FINAL[crop]
    F, S = gt_fieldyears(G, k)
    groups = [g for g in GT_GROUPS if (F.grp == g).any()]
    b0 = gt_day_fit(F, groups)
    boots = {g: [] for g in groups}
    for _ in range(nb):
        Fb = F.iloc[rng.integers(0, len(F), len(F))]
        bb = gt_day_fit(Fb, [g for g in groups if (Fb.grp == g).any()])
        for g in groups:
            if g in bb:
                boots[g].append(bb[g])
    ax, axh = panel_axes(fig, ss)
    out = {}
    for g in groups:
        lo99, hi99 = gt_window(S, g)
        xs = np.linspace(lo99, hi99, 200)
        cen = gt_day_curve(b0[g], k, xs)
        Bc = np.array([gt_day_curve(b, k, xs) for b in boots[g]])
        lo, hi = np.percentile(Bc, [2.5, 97.5], axis=0)
        ax.fill_between(xs, lo, hi, color=WCOL[g], alpha=0.13 if g == 'dryland' else 0.10, lw=0, zorder=2)
        ax.plot(xs, cen, color=WCOL[g], lw=1.3, zorder=4, label=WLAB[g])
        sa = np.array([b[0] + b[1] for b in boots[g]])
        out[g] = dict(n=int((F.grp == g).sum()), below=b0[g][0], above=b0[g][0] + b0[g][1],
                      above_ci=tuple(np.percentile(sa, [2.5, 97.5])),
                      day40=gt_day_curve(b0[g], k, np.array([40.0]))[0] if hi99 >= 40 else np.nan,
                      range=(lo99, hi99))
    ax.set_ylabel('Change in log yield per day')
    ax.text(1.0, 1.02, f"{CROPNAME[crop]} · {GT_NAME}, field yields", transform=ax.transAxes, ha='right', va='bottom')
    if legend:
        ax.legend(loc='lower left', handlelength=1.5)
    shaded_hist(axh, [(S[S.grp == g].lst, None, WCOL[g]) for g in groups], np.arange(10, 56, 1))
    plabel(ax, label)
    return ax, out


def fit_y(ax, pad=0.06):
    """Fit the y-axis to the curves and bands inside the visible x-range."""
    x0, x1 = ax.get_xlim()
    ys = []
    for l in ax.get_lines():
        x, y = np.asarray(l.get_xdata(), float), np.asarray(l.get_ydata(), float)
        if len(x) > 2:
            ys.append(y[(x >= x0) & (x <= x1)])
    for col in ax.collections:
        for p in col.get_paths():
            v = p.vertices
            ys.append(v[(v[:, 0] >= x0) & (v[:, 0] <= x1), 1])
    y = np.concatenate([q for q in ys if q.size])
    lo, hi = np.nanmin(y), np.nanmax(y)
    lo, hi = min(lo, 0.0), max(hi, 0.0)
    d = hi - lo
    ax.set_ylim(lo - pad * d, hi + pad * d)


def make_fig2_perday(name='Fig2_field_2x2_perday'):
    rng = np.random.default_rng(20261118)
    fig = plt.figure(figsize=(W2, 165 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.30)
    axes = [sat_panel(fig, gs[0, j], crop, 'line', 'ab'[j], j == 0) for j, crop in enumerate(('maize', 'soy'))]
    res = {}
    for j, G in enumerate((G_maize, G_soy)):
        a, res[G['crop']] = gt_panel_day(fig, gs[1, j], G, 'cd'[j], j == 0, rng)
        axes.append(a)
    for a in axes:
        fit_y(a)   # each panel scaled to its own curves
    save(fig, name)
    plt.show()
    return res


RES_DAY = make_fig2_perday()
for crop, d in RES_DAY.items():
    for g, r in d.items():
        print(f"{CROPNAME[crop]:8s} {g:8s} n {r['n']:5d} | slope below {100 * r['below']:+.3f}%/°C·day, "
              f"above {100 * r['above']:+.3f}%/°C·day (95% {tuple(np.round(100 * np.array(r['above_ci']), 3))}) | "
              f"one day at 40 °C {100 * r['day40']:+.2f}% | shown {r['range'][0]:.1f}–{r['range'][1]:.1f} °C")
# county panels for comparison (same quantity)
try:
    for crop in ('maize', 'soy'):
        b = RFD[crop]['pw']['b']
        k = RFD[crop]['pw']['kink']
        for g in ('non', 'irr'):
            print(f"county {CROPNAME[crop]:8s} {g}: above {100 * (b[g][0] + b[g][1]):+.3f}%/°C·day, "
                  f"one day at 40 °C {100 * pw_curve(b[g], k, np.array([40.0]))[0]:+.2f}%")
except Exception as e:
    print('county comparison skipped:', e)


# %% [markdown]
# ## Field records: loss avoided
# 
# Table 1, field-record rows.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# FIELD RECORDS: LOSS UNDER DRYLAND vs IRRIGATED TEMPERATURES (Peter's definition)
#   Same calculation as the county analysis, with the per-day field-record fit
#   (cell above): the dryland response above the kink is applied to the field-year
#   temperatures of every group; for each field-year
#     L = 100 (1 − exp[s · DD]),  DD = degree days above the kink per season,
#   with field-scene temperatures capped at the 99th percentile of dryland
#   field-scene temperatures (as before). Group means of L give the loss, and
#   r = 1 − mean L(group) / mean L(dryland) the fraction avoided.
#   The old quantity (reduction in mean degree days) is printed for comparison.
#   Uncertainty: 500 bootstrap resamples of field-years, refitting the response.
#   Needs the cell above (gt_fieldyears, gt_day_fit, BP_FINAL, GT_GROUPS).
# ═════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd

def fr_dd(G, k):
    F, S = gt_fieldyears(G, k)
    cap = np.percentile(S[S.grp == 'dryland'].lst, 99)
    S = S.assign(dd=np.maximum(np.minimum(S.lst, cap) - k, 0))
    dd = S.groupby('fid').dd.mean() * D
    F = F.merge(dd.rename('dd').reset_index(), on='fid')
    return F

def fr_losses(F, s):
    s = min(float(s), 0.0)
    F = F.assign(L=100 * (1 - np.exp(s * F.dd)))
    m = F.groupby('grp').agg(L=('L', 'mean'), dd=('dd', 'mean'), n=('L', 'size'))
    base = m.loc['dryland']
    m['r'] = 100 * (1 - m.L / base.L)
    m['r_dd'] = 100 * (1 - m.dd / base.dd)
    irr = F[F.grp != 'dryland']
    m.loc['all irrigated'] = [irr.L.mean(), irr.dd.mean(), len(irr),
                              100 * (1 - irr.L.mean() / base.L), 100 * (1 - irr.dd.mean() / base.dd)]
    return m

FR = {}
for G in (G_maize, G_soy):
    crop = G['crop']
    k = BP_FINAL[crop]
    F = fr_dd(G, k)
    groups = [g for g in GT_GROUPS if (F.grp == g).any()]
    b = gt_day_fit(F, groups)
    cen = fr_losses(F, b['dryland'][0] + b['dryland'][1])
    rng = np.random.default_rng(20261118)
    bs = []
    for _ in range(500):
        Fb = F.iloc[rng.integers(0, len(F), len(F))]
        bb = gt_day_fit(Fb, [g for g in groups if (Fb.grp == g).any()])
        bs.append(fr_losses(Fb, bb['dryland'][0] + bb['dryland'][1]))
    ci = lambda col: pd.concat([x[col] for x in bs], axis=1).quantile([0.025, 0.975], axis=1).T
    FR[crop] = dict(cen=cen, ci_L=ci('L'), ci_r=ci('r'))
    print(f"══ {CROPNAME[crop]} field records (kink {k} °C), dryland slope above kink "
          f"{100 * (b['dryland'][0] + b['dryland'][1]):+.3f}% per °C·day ══")
    for g in cen.index:
        c = cen.loc[g]
        lo, hi = FR[crop]['ci_L'].loc[g]
        rlo, rhi = FR[crop]['ci_r'].loc[g]
        print(f"  {g:14s} n {int(c.n):5d} | loss {c.L:5.2f}% [{lo:.2f}, {hi:.2f}] | "
              f"fraction avoided {c.r:5.1f}% [{rlo:.1f}, {rhi:.1f}] | fewer degree days {c.r_dd:5.1f}%")
    print()


# %% [markdown]
# ## Yield response with smoothing splines
# 
# Supplementary Fig. S3 (`SI_Fig2_spline_perday`); panels c,d need NRD field records.
# 
# **needs NRD field records** (in part)

# %%
# ═════════════════════════════════════════════════════════════════
# SI SPLINE FIGURE, PER DAY — field records fitted like the county spline
#   a,b: county smoothing splines (sat_panel, 'spline'), as before.
#   c,d: field records. For each group, field-scene temperatures are split into
#   20 quantile bins; each field-year's days in each bin (share of its July–August
#   scenes in the bin x 62) are regressors. Log yield is regressed on these with
#   bin coefficients for each group (reference bin = the bin nearest the kink),
#   group intercepts and NRD x year fixed effects. A cubic smoothing spline
#   (lambda by generalized cross-validation, weights sqrt(scenes per bin), as in the
#   county spline) is fitted
#   through each group's bin coefficients and shifted to zero at the kink.
#   Shading: 2.5–97.5% of 200 bootstrap resamples of field-years (same lambda).
#   Curves are drawn over the same temperature range as Fig 2c,d (gt_window).
#   Needs the per-day Fig 2 cell (gt_fieldyears, gt_window) and cell 13.
#   Saves SI_Fig2_spline_perday (the old SI_Fig2_spline is kept).
# ═════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.interpolate import make_smoothing_spline

NBIN = 20
LAM_MIN_IRR = 100.0   # minimum smoothing for the irrigated field-record groups


def gt_bin_matrix(F, S, groups, k, nb=NBIN):
    """Per group: each field-year's days in 20 quantile temperature bins, with the
    group's own NRD and year fixed effects."""
    out = {}
    for g in groups:
        Fg = F[F.grp == g].reset_index(drop=True)
        s = S[S.grp == g]
        e = np.quantile(s.lst, np.linspace(0, 1, nb + 1))
        bi = np.clip(np.searchsorted(e, s.lst.values, side='right') - 1, 0, nb - 1)
        cnt = np.bincount(bi, minlength=nb)
        cen = np.array([s.lst.values[bi == j].mean() if cnt[j] else np.nan for j in range(nb)])
        ok = np.where(cnt > 0)[0]
        ref = int(ok[np.argmin(np.abs(cen[ok] - k))])
        rows = pd.Index(Fg.fid).get_indexer(s.fid.values)
        n = np.bincount(rows, minlength=len(Fg)).astype(float)
        M = np.zeros((len(Fg), nb))
        np.add.at(M, (rows, bi), 1.0)
        M = M / np.maximum(n, 1)[:, None] * D
        keep = [j for j in ok if j != ref]
        out[g] = dict(X=np.column_stack([M[:, keep], fe_matrix(Fg)]), y=Fg.y.values,
                      cen=cen, cnt=cnt, ref=ref, keep=keep)
    return out


def gt_bin_coefs_g(beta, m, nb=NBIN):
    c = np.full(nb, np.nan)
    c[m['ref']] = 0.0
    c[m['keep']] = beta[:len(m['keep'])]
    return c


def gt_spline_curve(cen, coef, cnt, k, xs, lam=None):
    ok = np.isfinite(cen) & np.isfinite(coef) & (cnt > 0)
    o = np.argsort(cen[ok])
    x, y, w = cen[ok][o], coef[ok][o], np.sqrt(cnt[ok][o])
    sp = make_smoothing_spline(x, y, w=w, lam=lam)
    return sp(xs) - sp(k), sp


def gt_panel_spline_day(fig, ss, G, label, legend, rng, nb=200):
    crop = G['crop']
    k = BP_FINAL[crop]
    F, S = gt_fieldyears(G, k)
    groups = [g for g in GT_GROUPS if (F.grp == g).any()]
    meta = gt_bin_matrix(F, S, groups, k)
    coefs = {g: gt_bin_coefs_g(np.linalg.lstsq(meta[g]['X'], meta[g]['y'], rcond=None)[0], meta[g]) for g in groups}
    ax, axh = panel_axes(fig, ss)
    info = {}
    # one GCV lambda per group from the central fit, reused in every bootstrap draw
    lams = {}
    for g in groups:
        m = meta[g]
        ok = np.isfinite(m['cen']) & np.isfinite(coefs[g])
        o = np.argsort(m['cen'][ok])
        x_, y_, w_ = m['cen'][ok][o], coefs[g][ok][o], np.sqrt(m['cnt'][ok][o])
        from scipy.interpolate import make_smoothing_spline as _mss
        # GCV choice of lambda: scipy picks it when lam=None; recover it by refitting on a grid
        grid = 10.0 ** np.arange(-2, 7, 0.25)
        def gcv(l):
            sp = _mss(x_, y_, w=w_, lam=l)
            r = y_ - sp(x_)
            # effective degrees of freedom by perturbation of the identity
            H = np.column_stack([_mss(x_, np.eye(len(x_))[j], w=w_, lam=l)(x_) for j in range(len(x_))])
            tr = np.trace(H)
            return len(x_) * np.sum(w_ * r ** 2) / (len(x_) - tr) ** 2
        lams[g] = grid[int(np.argmin([gcv(l) for l in grid]))]
        if g != 'dryland':
            lams[g] = max(lams[g], LAM_MIN_IRR)   # a little more smoothing for irrigated groups
    boots = {g: [] for g in groups}
    windows = {g: gt_window(S, g) for g in groups}
    xs_g = {g: np.linspace(*windows[g], 200) for g in groups}
    for _ in range(nb):
        for g in groups:
            m = meta[g]
            r = rng.integers(0, len(m['y']), len(m['y']))
            bb, *_ = np.linalg.lstsq(m['X'][r], m['y'][r], rcond=None)
            try:
                boots[g].append(gt_spline_curve(m['cen'], gt_bin_coefs_g(bb, m), m['cnt'], k, xs_g[g], lams[g])[0])
            except Exception:
                pass
    for g in groups:
        xs = xs_g[g]
        cen_curve, _ = gt_spline_curve(meta[g]['cen'], coefs[g], meta[g]['cnt'], k, xs, lams[g])
        lo, hi = np.nanpercentile(np.array(boots[g]), [2.5, 97.5], axis=0)
        ax.fill_between(xs, lo, hi, color=WCOL[g], alpha=0.13 if g == 'dryland' else 0.10, lw=0, zorder=2)
        ax.plot(xs, cen_curve, color=WCOL[g], lw=1.3, zorder=4, label=WLAB[g])
        info[g] = dict(lam=lams[g], n=int((F.grp == g).sum()))
    ax.set_ylabel('Change in log yield per day')
    ax.text(1.0, 1.02, f"{CROPNAME[crop]} · {GT_NAME}, field yields", transform=ax.transAxes, ha='right', va='bottom')
    if legend:
        ax.legend(loc='lower left', handlelength=1.5)
    shaded_hist(axh, [(S[S.grp == g].lst, None, WCOL[g]) for g in groups], np.arange(10, 56, 1))
    plabel(ax, label)
    return ax, info


def make_si_spline_perday(name='SI_Fig2_spline_perday'):
    rng = np.random.default_rng(20261119)
    fig = plt.figure(figsize=(W2, 165 * MM))
    gs = GridSpec(2, 2, figure=fig, hspace=0.28, wspace=0.30)
    axes = [sat_panel(fig, gs[0, j], crop, 'spline', 'ab'[j], j == 0) for j, crop in enumerate(('maize', 'soy'))]
    res = {}
    for j, G in enumerate((G_maize, G_soy)):
        a, res[G['crop']] = gt_panel_spline_day(fig, gs[1, j], G, 'cd'[j], j == 0, rng)
        axes.append(a)
    for a in axes:
        fit_y(a)
    save(fig, name)
    plt.show()
    return res


RES_SPL = make_si_spline_perday()
for crop, d in RES_SPL.items():
    for g, r in d.items():
        print(f"{CROPNAME[crop]:8s} {g:8s} n {r['n']:5d} | GCV lambda {r['lam']:.3g}")


# %% [markdown]
# ## Sensitivity to spatial resolution: losses
# 
# 30 m against 1 km: fraction of the loss avoided (Discussion; Methods).

# %%
# functions from cell 9 (loss fraction) and 9b (lf_variant, lf_point)
# ═════════════════════════════════════════════════════════════════
# 9. FRACTION OF HIGH-TEMPERATURE LOSS AVOIDED (Peter's definition)
#    + paired bootstrap, optional re-estimated breakpoint
#    Needs cells 0, 1 and 7 (load_e3, load_yield, LST_C, P_C, wq,
#    pw_fit, pw_damage, PW_KINK).
#
#    Definition (Methods):
#      Δ_cy^i = s · DD_cy^i      log-yield score, s = fitted non-irrigated slope above the kink,
#                                DD = degree days above the kink per season (T clipped to the
#                                non-irrigated 1st–99th percentile, as in pw_damage)
#      L_cy^i = 100 (1 − exp Δ_cy^i)            percentage loss for each county-year
#      L̄^i   = mean over the N county-years where both classes are observed (equal weights)
#      r      = 1 − L̄^I / L̄^R                   fraction of the loss avoided
#    The old quantity (ratio of mean log scores) equals 1 − mean DD^I / mean DD^R.
#
#    Fitting uses county-years with non-irrigated yields (2003–2018);
#    losses use all county-years with both classes observed in the
#    temperature record. Bootstrap draws resample units (county-years
#    or whole counties) with replacement and keep the irrigated and
#    non-irrigated temperatures of a county-year together; each draw
#    refits the response (and, if refit_kink, the breakpoint) and
#    recomputes the losses on the drawn county-years.
#    Draws are defined by (county, year) keys, so the same draws can be
#    reused for the 1-km files (pass draws=... to loss_fraction).
# ═════════════════════════════════════════════════════════════════
import numpy as np, pandas as pd, time

D = 62
KGRID = np.round(np.arange(20.0, 42.0 + 1e-9, 0.5), 1)   # breakpoint grid (Methods)


def lf_prep(crop, src=None):
    """Load one set of field temperatures (30 m by default, or src=... for the 1-km files)."""
    L, SM, CY = load_e3(crop) if src is None else load_e3(crop, src=src)
    yld = load_yield(crop)
    T = LST_C[L.lst_bin.values]
    w = (P_C[L.p_bin.values] >= 0.5).astype(float)
    n = L.n.values
    cy = L.cy.values
    ncy = len(CY)
    wt = {'irr': n * w, 'non': n * (1 - w)}
    tot = {g: np.bincount(cy, wt[g], ncy) for g in wt}
    lo99, hi99 = [float(x) for x in wq(T, wt['non'], [1, 99])]
    common = np.where((tot['irr'] > 0) & (tot['non'] > 0))[0]
    keys = CY[['county', 'year']].reset_index(drop=True)
    key2cy = {(c, y): i for i, (c, y) in enumerate(zip(keys.county, keys.year))}
    return dict(crop=crop, src=src, L=L, SM=SM, CY=CY, yld=yld, T=T, w=w, n=n, cy=cy, ncy=ncy,
                wt=wt, tot=tot, lo99=lo99, hi99=hi99, common=common, keys=keys, key2cy=key2cy)


def lf_dd(P, g, k):
    """Degree days above k per season for each county-year (NaN where the class is absent)."""
    T = P['T']
    x = np.where(T > k, np.maximum(np.clip(T, P['lo99'], P['hi99']) - k, 0.0), 0.0)
    s = np.bincount(P['cy'], P['wt'][g] * x, P['ncy'])
    with np.errstate(invalid='ignore', divide='ignore'):
        return s / P['tot'][g] * D


def lf_X(P, k):
    """Regression table for the non-irrigated class at kink k (same basis as pw_fit)."""
    T, cy, ncy = P['T'], P['cy'], P['ncy']
    wt, tot = P['wt']['non'], P['tot']['non']
    keep = tot > 0
    E = np.column_stack([np.bincount(cy, wt * (T - k), ncy),
                         np.bincount(cy, wt * np.maximum(T - k, 0), ncy)])[keep] / tot[keep, None] * D
    X = pd.DataFrame(E, columns=['below', 'above'])
    X['cy'] = np.where(keep)[0]
    X['county'] = P['keys'].county.values[X.cy]
    X['year'] = P['keys'].year.values[X.cy]
    X = X.merge(P['yld'][['county', 'year', 'non']], on=['county', 'year'], how='inner')
    X = X[X['non'] > 0].copy()
    X['y'] = np.log(X['non'] / X.groupby('county')['non'].transform('mean'))
    return X.set_index('cy')


def lf_ols(X):
    """County + year FE OLS. Returns (slope below kink, change above kink), RSS."""
    M = np.column_stack([X[['below', 'above']].values,
                         pd.get_dummies(X['county'], drop_first=True).values.astype(float),
                         pd.get_dummies(X['year'], drop_first=True).values.astype(float),
                         np.ones(len(X))])
    y = X['y'].values
    beta, *_ = np.linalg.lstsq(M, y, rcond=None)
    return beta[:2], float(((y - M @ beta) ** 2).sum())


def lf_losses(s_above, ddR, ddI):
    """Losses for county-years given the slope above the kink (log yield per degree day)."""
    s = min(float(s_above), 0.0)
    LR, LI = 100 * (1 - np.exp(s * ddR)), 100 * (1 - np.exp(s * ddI))
    base, resid = LR.mean(), LI.mean()
    return dict(base=base, resid=resid, avoided=base - resid,
                r=100 * (1 - resid / base) if base > 0 else np.nan,
                r_old=100 * (1 - ddI.mean() / ddR.mean()),          # ratio of mean log scores
                base_old=100 * (1 - np.exp(s * ddR.mean())),        # % of the mean log score
                dd_R=ddR.mean(), dd_I=ddI.mean())


def lf_make_draws(P, n_boot=500, unit='county-year', seed=20261115):
    """Bootstrap draws as lists of (county, year) keys, reusable across resolutions."""
    rng = np.random.default_rng(seed)
    keys = P['keys']
    if unit == 'county-year':
        idx = np.arange(len(keys))
        return [keys.iloc[rng.choice(idx, len(idx))].reset_index(drop=True) for _ in range(n_boot)]
    if unit == 'county':
        groups = {c: g.index.values for c, g in keys.groupby('county')}
        cs = np.array(list(groups))
        out = []
        for _ in range(n_boot):
            pick = rng.choice(cs, len(cs))
            out.append(keys.iloc[np.concatenate([groups[c] for c in pick])].reset_index(drop=True))
        return out
    raise ValueError(unit)


def lf_evaluate(P, Xk, ddk, cys=None):
    """Fit (choosing the kink with the smallest RSS if several are given) and compute losses
    on county-years cys (with repeats); cys=None uses every county-year once."""
    best = None
    for k, X in Xk.items():
        Xb = X if cys is None else X.reindex(cys).dropna(subset=['y'])
        b, rss = lf_ols(Xb)
        if best is None or rss < best[2]:
            best = (k, b, rss)
    k, b, _ = best
    ddR, ddI = ddk[k]
    ev = P['common'] if cys is None else cys[np.isin(cys, P['common'])]
    out = lf_losses(b[0] + b[1], ddR[ev], ddI[ev])
    out.update(kink=k, slope_above=b[0] + b[1], N=len(ev), n_fit=len(Xb) if cys is not None else len(Xk[k]))
    return out


def loss_fraction(crop, src=None, n_boot=500, unit='county-year', refit_kink=None,
                  draws=None, seed=20261115, P=None, verbose=True):
    t0 = time.time()
    P = P or lf_prep(crop, src)
    refit_kink = (crop == 'maize') if refit_kink is None else refit_kink
    ks = KGRID if refit_kink else [PW_KINK[crop]]
    Xk = {float(k): lf_X(P, k) for k in ks}
    ddk = {k: (lf_dd(P, 'non', k), lf_dd(P, 'irr', k)) for k in Xk}

    central = lf_evaluate(P, Xk, ddk)

    # check against the existing implementation (same kink, old definition)
    k0 = central['kink']
    b_old, _ = pw_fit(P['L'], P['CY'], P['yld'], P['T'], P['n'] * (1 - P['w']), 'non', k0)
    old = pw_damage(P['L'], P['T'], P['w'], b_old, k0, P['lo99'], P['hi99'])
    check = dict(old_base_pct=100 * (1 - np.exp(old['base'])), old_fraction=-old['exposure'], old_N=old['N'])

    draws = draws if draws is not None else lf_make_draws(P, n_boot, unit, seed)
    rows = []
    for d in draws:
        cys = np.array([P['key2cy'][kk] for kk in zip(d.county, d.year) if kk in P['key2cy']])
        rows.append(lf_evaluate(P, Xk, ddk, cys))
    B = pd.DataFrame(rows)

    def ci(col):
        return tuple(np.nanpercentile(B[col], [2.5, 97.5]).round(1))

    if verbose:
        print(f"[{crop}{'' if src is None else ' | ' + str(src).split('/')[-1]}]  "
              f"kink {central['kink']} °C ({'re-estimated' if refit_kink else 'fixed'}), "
              f"N = {central['N']} county-years for losses, {len(Xk[central['kink']])} for the fit")
        print(f"  baseline loss (non-irrigated T)  {central['base']:.2f}%   95% CI {ci('base')}")
        print(f"  residual loss (irrigated T)      {central['resid']:.2f}%   95% CI {ci('resid')}")
        print(f"  avoided loss                     {central['avoided']:.2f} pp 95% CI {ci('avoided')}")
        print(f"  fraction avoided r               {central['r']:.1f}%   95% CI {ci('r')}")
        print(f"  old definition (ratio of mean log scores) {central['r_old']:.1f}%,"
              f" baseline as % of mean log score {central['base_old']:.2f}%")
        print(f"  existing code at the same kink: baseline {check['old_base_pct']:.2f}%,"
              f" fraction {check['old_fraction']:.1f}%, N {check['old_N']}")
        if refit_kink:
            print(f"  bootstrap kinks: median {B.kink.median()}, 95% range {tuple(np.percentile(B.kink, [2.5, 97.5]))}")
        print(f"  {len(B)} draws ({unit}), {time.time() - t0:.0f}s")
    return dict(central=central, boot=B, check=check, draws=draws, P=P, unit=unit, refit_kink=refit_kink)



def lf_variant(P, w=None, T=None, rows=None, fix_clip=True):
    """Copy of P with another classification, shifted temperatures, or a subset of rows."""
    Q = dict(P)
    T = P['T'] if T is None else T
    w = P['w'] if w is None else w
    n = P['n'] if rows is None else np.where(rows, P['n'], 0.0)
    Q.update(T=T, w=w, n=n)
    Q['wt'] = {'irr': n * w, 'non': n * (1 - w)}
    Q['tot'] = {g: np.bincount(P['cy'], Q['wt'][g], P['ncy']) for g in Q['wt']}
    if not fix_clip:
        Q['lo99'], Q['hi99'] = [float(x) for x in wq(T, Q['wt']['non'], [1, 99])]
    Q['common'] = np.where((Q['tot']['irr'] > 0) & (Q['tot']['non'] > 0))[0]
    return Q


def lf_point(Q, k, draws=None):
    """Central losses at a fixed kink, optionally with bootstrap draws (list of (county, year) keys)."""
    Xk = {float(k): lf_X(Q, k)}
    ddk = {float(k): (lf_dd(Q, 'non', k), lf_dd(Q, 'irr', k))}
    c = lf_evaluate(Q, Xk, ddk)
    if draws is None:
        return c, None
    rows = []
    for d in draws:
        cys = np.array([Q['key2cy'][kk] for kk in zip(d.county, d.year) if kk in Q['key2cy']])
        cys = cys[Q['tot']['non'][cys] + Q['tot']['irr'][cys] > 0]
        rows.append(lf_evaluate(Q, Xk, ddk, cys))
    return c, pd.DataFrame(rows)



# ═════════════════════════════════════════════════════════════════
# 1-KM vs 30-M: SAME LANDSAT SCENES, AGGREGATED TO 1 KM BEFORE FIELD EXTRACTION
#   (functions above are copied from cells 9 and 9b so this cell runs on its own
#    after cells 0, 1 and 7)
#   - restrict both resolutions to the same county-years (both classes observed
#     at both resolutions), same fields, labels, dates and weights
#   - at each resolution: refit the response, re-estimate the maize breakpoint,
#     compute the loss under non-irrigated and irrigated temperatures and the
#     fraction avoided (Peter's definition)
#   - paired bootstrap: the same county-year draws at both resolutions
# ═════════════════════════════════════════════════════════════════
import glob, re
SRC1 = f'{EXP}/LST_csb_hist_maize_1km'
fs = sorted(glob.glob(f'{SRC1}/*.csv'))
yrs = sorted({int(m.group(1)) for f in fs for m in [re.search(r'_(\d{4})_JJAUG', f)] if m})
print(f'1-km files: {len(fs)}; years: {yrs}')

P30 = lf_prep('maize')
P1 = lf_prep('maize', src=SRC1)
k30 = {tuple(k) for k in P30['keys'].iloc[P30['common']].values}
k1 = {tuple(k) for k in P1['keys'].iloc[P1['common']].values}
K = sorted(k30 & k1)
print(f'county-years with both classes: 30 m {len(k30)}, 1 km {len(k1)}, common {len(K)}')


def restrict(P, K):
    Ks = set(K)
    keep_cy = np.array([tuple(k) in Ks for k in P['keys'].values])
    return lf_variant(P, rows=keep_cy[P['cy']], fix_clip=False)


Q30, Q1 = restrict(P30, K), restrict(P1, K)

# temperature contrast (non-irrigated minus irrigated, county-year class means)
def contrast(Q):
    T = Q['T']
    m = {g: np.bincount(Q['cy'], Q['wt'][g] * T, Q['ncy']) / np.maximum(Q['tot'][g], 1e-9) for g in ('non', 'irr')}
    c = Q['common']
    d = m['non'][c] - m['irr'][c]
    hot = m['non'][c] >= np.quantile(m['non'][c], 0.8)
    return d.mean(), d[hot].mean()
for lab, Q in (('30 m', Q30), ('1 km', Q1)):
    a, h = contrast(Q)
    print(f'{lab}: non-irrigated minus irrigated, county-year means: all {a:.2f} °C, hottest fifth {h:.2f} °C')

rng = np.random.default_rng(20261119)
DR = [pd.DataFrame([K[i] for i in rng.integers(0, len(K), len(K))], columns=['county', 'year']) for _ in range(300)]
R30 = loss_fraction('maize', P=Q30, draws=DR, refit_kink=True)
R1 = loss_fraction('maize', P=Q1, draws=DR, refit_kink=True)
dr = R30['boot'].r.values - R1['boot'].r.values
db = R30['boot'].base.values - R1['boot'].base.values
print(f"\nFRACTION AVOIDED: 30 m {R30['central']['r']:.1f}%, 1 km {R1['central']['r']:.1f}%, "
      f"difference {R30['central']['r'] - R1['central']['r']:+.1f} points, paired 95% {tuple(np.nanpercentile(dr, [2.5, 97.5]).round(1))}")
print(f"BASELINE LOSS: 30 m {R30['central']['base']:.2f}%, 1 km {R1['central']['base']:.2f}%, "
      f"difference {R30['central']['base'] - R1['central']['base']:+.2f} points, paired 95% {tuple(np.nanpercentile(db, [2.5, 97.5]).round(2))}")
print(f"RESIDUAL LOSS: 30 m {R30['central']['resid']:.2f}%, 1 km {R1['central']['resid']:.2f}%")
print(f"KINK: 30 m {R30['central']['kink']} °C, 1 km {R1['central']['kink']} °C")


# %% [markdown]
# ## Sensitivity to spatial resolution: cooling
# 
# 30 m against 1 km: temperature differences on the same county-scenes (Results).

# %%
# ═════════════════════════════════════════════════════════════════
# COOLING AT 30 M vs 1 KM, SAME METHOD AS THE PAPER (per county-scene)
#   For each county-scene with both classes: class-mean field LST of irrigated
#   and non-irrigated fields (as in run_field). Scenes are matched across the two
#   resolutions and grouped into fifths by the 30-m non-irrigated temperature, so
#   both resolutions are compared on the same scenes in each group.
#   Needs P30 and P1 from the cell above.
# ═════════════════════════════════════════════════════════════════
def scene_means(P):
    sid, ns = P['L'].sid.values, len(P['SM'])
    out = {}
    for g in ('irr', 'non'):
        s = np.bincount(sid, P['wt'][g], ns)
        with np.errstate(invalid='ignore', divide='ignore'):
            out[g] = np.where(s > 0, np.bincount(sid, P['wt'][g] * P['T'], ns) / s, np.nan)
    df = pd.DataFrame({'scene': P['SM'].scene.values, 'ti': out['irr'], 'tn': out['non']})
    return df.dropna()

A = scene_means(P30).merge(scene_means(P1), on='scene', suffixes=('_30', '_1k'))
A['d30'], A['d1k'] = A.tn_30 - A.ti_30, A.tn_1k - A.ti_1k
A['q'] = pd.qcut(A.tn_30, 5, labels=False)
print(f'county-scenes with both classes at both resolutions: {len(A)}')
print(f"all scenes:        30 m {A.d30.mean():.2f} °C | 1 km {A.d1k.mean():.2f} °C")
for k in range(5):
    m = A.q == k
    print(f"fifth {k + 1} (by 30-m non-irrigated LST): 30 m {A.d30[m].mean():.2f} °C | 1 km {A.d1k[m].mean():.2f} °C")
h = A.tn_30 > 50
print(f"non-irrigated > 50 °C (30 m), n {int(h.sum())}: 30 m {A.d30[h].mean():.2f} °C | 1 km {A.d1k[h].mean():.2f} °C")
yrs_s = sorted(A.scene.str.extract(r'(\d{4})')[0].dropna().astype(int).unique()) if A.scene.str.contains(r'\d{4}').any() else []
print('years in sample:', sorted({int(y) for y in yrs_s if 2000 < int(y) < 2030}))

