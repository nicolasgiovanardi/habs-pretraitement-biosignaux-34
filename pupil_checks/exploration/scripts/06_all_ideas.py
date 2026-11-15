"""
ONE script that tests all our pupil-cleaning ideas against each other, fairly.

Train / test split (so nothing is tested on the data it learned from):
  - people with 2 video days: learn on day 1, test on day 2
  - people with 1 video day : learn on the first half, test on the second half

Methods compared (all end as one pupil signal = average of both eyes, unless noted):
  raw          only impossible values removed
  standard     + blink edges removed, short gaps filled, light smoothing (textbook / Kret-style)
  gaze_linear  standard + straight-line gaze correction (the usual baseline)
  ours_U       standard + U-shape angle correction (looking far left/right/up/down)
  ours_U_down  ours_U + drop moments looking far down (eyelid covers pupil)
  ours_full    ours_U_down + pick the better eye + drop flagged moments
               (body ruler, one-eye change, fast head movement)

Metrics (on the TEST part only):
  geometry_left   how much pupil still follows eye angle (U-shape R2)       lower  = better
  lr_agreement    left vs right fast changes agree                           higher = better
  noise           sample-to-sample jitter                                    lower  = better
  data_kept       % of samples still usable                                  higher = better
  onset_response  pupil reaction to video start (effect size d)              keep / higher
  arousal_r       per-video pupil change vs arousal rating (pooled)          higher = better
  gsr_r           per-video pupil change vs GSR change (pooled)              higher = better

Uses participants already in ~/data/PREPROCESSED (no download).
Run:    python all_ideas.py
Output: ~/data_checks/all_ideas.png, all_ideas.csv, printed table
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mne
from pathlib import Path

warnings.filterwarnings("ignore", category=RuntimeWarning)
mne.set_log_level("WARNING")
ROOT = Path.home() / "data"
D = ROOT / "PREPROCESSED"
OUT = Path.home() / "data_checks"
OUT.mkdir(exist_ok=True)
DS = 20
FS = 1000 / DS            # 50 Hz
HP = int(5 * FS)          # 5 s drift-removal window

L, R = "pupildiameter_le", "pupildiameter_ri"
AXL, AXR = "opticalaxisz_lef", "opticalaxisz_rig"
ECL = ["eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l"]
ECR = ["eyeballcenterx_r", "eyeballcentery_r", "eyeballcenterz_r"]
CHS = ["gaze_x", "gaze_y", L, R, AXL, AXR, "GSR"] + ECL + ECR
METHODS = ["raw", "standard", "gaze_linear", "ours_U", "ours_U_down", "ours_full"]


# ---------------- helpers ----------------
def load(path):
    raw = mne.io.read_raw_bdf(path, preload=False)
    chs = [c for c in CHS if c in raw.ch_names]
    df = pd.DataFrame(raw.get_data(picks=chs)[:, ::DS].T, columns=chs)
    df["t"] = np.arange(len(df)) / FS
    ann = []
    for t, d in zip(raw.annotations.onset, raw.annotations.description):
        try:
            ann.append((float(t), int(float(d))))
        except ValueError:
            pass
    return df, ann


def valid_only(p):
    p = np.asarray(p, float).copy()
    med = np.nanmedian(p)
    p[~np.isfinite(p) | (p < 0.6 * med) | (p > 1.6 * med)] = np.nan
    return p


def standard(p):
    p = valid_only(p)
    edge = pd.Series(np.isnan(p)).rolling(int(0.2 * FS), center=True, min_periods=1).max().astype(bool).to_numpy()
    p[edge] = np.nan                                                    # remove blink edges
    s = pd.Series(p).interpolate(limit=int(0.5 * FS), limit_area="inside")  # fill gaps < 0.5 s
    return s.rolling(5, center=True, min_periods=1).mean().where(s.notna()).to_numpy()  # 100 ms smoothing


def hp(x):
    s = pd.Series(np.asarray(x, float))
    return (s - s.rolling(HP, center=True, min_periods=HP // 4).median()).to_numpy()


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 10 else np.nan


def r2(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 100:
        return np.nan
    A = np.column_stack([X[m], np.ones(m.sum())])
    c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return 1 - (y[m] - A @ c).var() / y[m].var()


def fit(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 100:
        return None
    A = np.column_stack([X[m], np.ones(m.sum())])
    c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return c[:-1]


def remove(p, X, coef):
    if coef is None:
        return p
    pred = X @ coef
    return p - (pred - np.nanmean(pred))


def gaze_feats(df, stats):
    gx = (df["gaze_x"].to_numpy() - stats[0]) / stats[1]
    gy = (df["gaze_y"].to_numpy() - stats[2]) / stats[3]
    lin = np.column_stack([gx, gy])
    U = np.column_stack([gx, gx ** 2, gy, gy ** 2])
    return lin, U, gy


def flags(df, l, r):
    """moments we should not trust"""
    iod = np.linalg.norm(df[ECL].to_numpy() - df[ECR].to_numpy(), axis=1)
    dev = np.abs(iod - np.nanmedian(iod))
    ruler = dev > 3 * 1.4826 * np.nanmedian(dev)
    d = pd.Series(l).diff(10).to_numpy() - pd.Series(r).diff(10).to_numpy()
    dd = np.abs(d - np.nanmedian(d))
    one_eye = dd > 4 * 1.4826 * np.nanmedian(dd)
    head = np.linalg.norm(np.gradient((df[ECL].to_numpy() + df[ECR].to_numpy()) / 2, axis=0), axis=1)
    head_fast = head > np.nanpercentile(head, 95)
    return ruler, one_eye, head_fast


def trials(sig, df, ann, lab, gsr):
    out = []
    t = df["t"].to_numpy()
    for i, (t0, code) in enumerate(ann):
        if code not in lab.index:
            continue
        pre = (t >= t0 - 1) & (t < t0)
        post = (t >= t0 + 0.5) & (t < t0 + 4)
        if np.isfinite(sig[pre]).sum() < 10 or np.isfinite(sig[post]).sum() < 10:
            continue
        out.append(dict(resp=np.nanmean(sig[post]) - np.nanmean(sig[pre]),
                        gsr=np.nanmean(gsr[post]) - np.nanmean(gsr[pre]),
                        arousal=lab.loc[code, "rating_arousal"]))
    return pd.DataFrame(out)


# ---------------- run ----------------
labels = pd.read_csv(ROOT / "labels_train.csv", na_values=["TESTSUBJECT"])
labels["day"] = labels["day"].astype("Int64")
people = sorted(p.name for p in D.iterdir() if p.is_dir() and list(p.glob("*emotion-video*.bdf")))
print(f"Participants: {len(people)}  {people}")

rows, trial_rows = [], []
for pid in people:
    vids = sorted((D / pid).glob("*emotion-video*.bdf"))
    data = [(int(v.name.split("_")[1].split("-")[1]),) + load(v) for v in vids]
    if len(data) >= 2:
        (dtr, train, _), (dte, test, ann_te) = (data[0][0], data[0][1], data[0][2]), (data[1][0], data[1][1], data[1][2])
        split = "day1->day2"
    else:
        day, df, ann = data[0]
        half = len(df) // 2
        train, test = df.iloc[:half].reset_index(drop=True), df.iloc[half:].reset_index(drop=True)
        t_cut = half / FS
        test["t"] = test["t"] - t_cut
        ann_te = [(t - t_cut, c) for t, c in ann if t >= t_cut]
        dte, split = day, "1st half->2nd half"
    print(f"\n=== {pid} ({split}) ===")
    lab = labels[(labels.participant_id == pid) & (labels.day == dte)].drop_duplicates("start_marker").set_index("start_marker")

    stats = (np.nanmean(train.gaze_x), np.nanstd(train.gaze_x), np.nanmean(train.gaze_y), np.nanstd(train.gaze_y))
    lin_tr, U_tr, _ = gaze_feats(train, stats)
    lin_te, U_te, gy_te = gaze_feats(test, stats)

    # learn corrections on TRAIN, per eye
    coef = {}
    for side, col in [("l", L), ("r", R)]:
        y = hp(standard(train[col]))
        coef[("lin", side)] = fit(y, np.column_stack([hp(c) for c in lin_tr.T]))
        coef[("U", side)] = fit(y, np.column_stack([hp(c) for c in U_tr.T]))

    # build every method on TEST, per eye
    eyes = {m: {} for m in METHODS}
    for side, col in [("l", L), ("r", R)]:
        raw_ = valid_only(test[col]); st = standard(test[col])
        eyes["raw"][side] = raw_
        eyes["standard"][side] = st
        eyes["gaze_linear"][side] = remove(st, lin_te, coef[("lin", side)])
        u = remove(st, U_te, coef[("U", side)])
        eyes["ours_U"][side] = u
        ud = u.copy(); ud[gy_te > 1.0] = np.nan          # looking far down
        eyes["ours_U_down"][side] = ud
    ruler, one_eye, head_fast = flags(test, eyes["ours_U_down"]["l"], eyes["ours_U_down"]["r"])
    bad = ruler | one_eye | head_fast
    # pick the better eye: the one facing its camera more (right eye shifted onto left eye's level)
    l_, r_ = eyes["ours_U_down"]["l"].copy(), eyes["ours_U_down"]["r"].copy()
    r_adj = r_ - np.nanmedian(r_ - l_)
    pick_l = test[AXL].to_numpy() >= test[AXR].to_numpy()
    fused = np.where(np.isfinite(l_) & np.isfinite(r_adj), np.where(pick_l, l_, r_adj),
                     np.where(np.isfinite(l_), l_, r_adj))
    fused[bad] = np.nan
    lf, rf = l_.copy(), r_.copy(); lf[bad] = np.nan; rf[bad] = np.nan
    eyes["ours_full"] = {"l": lf, "r": rf, "fused": fused}

    gsr = test["GSR"].to_numpy() if "GSR" in test else np.full(len(test), np.nan)
    U_hp = np.column_stack([hp(c) for c in U_te.T])
    for m in METHODS:
        l, r = eyes[m]["l"], eyes[m]["r"]
        sig = eyes[m].get("fused", np.nanmean(np.column_stack([l, r]), axis=1))
        tr = trials(sig, test, ann_te, lab, gsr)
        row = dict(participant=pid, split=split, method=m,
                   geometry_left=r2(hp(sig), U_hp),
                   lr_agreement=corr(pd.Series(hp(l)).diff(10), pd.Series(hp(r)).diff(10)),
                   noise=np.nanstd(np.diff(hp(sig))),
                   data_kept=np.isfinite(sig).mean() * 100,
                   onset_response=(tr.resp.mean() / tr.resp.std()) if len(tr) > 5 else np.nan,
                   n_trials=len(tr))
        rows.append(row)
        if len(tr):
            tr["participant"], tr["method"] = pid, m
            trial_rows.append(tr)
    print(f"  flagged: ruler {ruler.mean():.1%}, one-eye {one_eye.mean():.1%}, fast head {head_fast.mean():.1%}")

S = pd.DataFrame(rows)
T = pd.concat(trial_rows, ignore_index=True) if trial_rows else pd.DataFrame()

# pooled per-video correlations (z-scored within person)
pooled = {}
for m in METHODS:
    tm = T[T.method == m].copy()
    for c in ["resp", "gsr", "arousal"]:
        tm[c] = tm.groupby("participant")[c].transform(lambda x: (x - x.mean()) / x.std())
    pooled[m] = (corr(tm.resp, tm.arousal), corr(tm.resp, tm.gsr), len(tm))
S["arousal_r"] = S.method.map(lambda m: pooled[m][0])
S["gsr_r"] = S.method.map(lambda m: pooled[m][1])
S.to_csv(OUT / "all_ideas.csv", index=False)

# ---------------- printed table ----------------
METRICS = [("geometry_left", "lower"), ("lr_agreement", "higher"), ("noise", "lower"),
           ("data_kept", "higher"), ("onset_response", "higher")]
n = S.participant.nunique()
print("\n" + "=" * 100)
print(f"RESULTS ON HELD-OUT DATA ({n} people). median across people, and how many people beat 'standard'")
print("=" * 100)
base = S[S.method == "standard"].set_index("participant")
head = f"{'method':13s}" + "".join(f"{k + ' (' + d + ')':>24s}" for k, d in METRICS) + f"{'arousal_r':>11s}{'gsr_r':>8s}"
print(head)
for m in METHODS:
    sm = S[S.method == m].set_index("participant")
    line = f"{m:13s}"
    for k, d in METRICS:
        v = sm[k].median()
        if m == "standard":
            line += f"{v:>17.3f}       "
        else:
            b = (sm[k] < base[k]) if d == "lower" else (sm[k] > base[k])
            line += f"{v:>12.3f} ({int(b.sum())}/{int(sm[k].notna().sum())} beat)"
    line += f"{pooled[m][0]:>+11.3f}{pooled[m][1]:>+8.3f}"
    print(line)
print("\nRead: geometry_left should drop with ours_U; lr_agreement should rise with ours_full;")
print("onset_response / arousal_r / gsr_r should NOT drop (if they drop, we cleaned away real signal).")

# ---------------- plot ----------------
fig, ax = plt.subplots(2, 3, figsize=(21, 11))
ax = ax.ravel()
colors = ["#9e9e9e", "#607d8b", "#ff9800", "#2196f3", "#3f51b5", "#4caf50"]
for a, (k, d) in zip(ax, METRICS):
    vals = [S[S.method == m][k].dropna().to_numpy() for m in METHODS]
    for i, v in enumerate(vals):
        a.scatter(np.full(len(v), i) + np.random.uniform(-0.12, 0.12, len(v)), v, color=colors[i], s=25, zorder=3)
        if len(v):
            a.hlines(np.median(v), i - 0.3, i + 0.3, color="k", lw=2.5, zorder=4)
    for p in S.participant.unique():
        sp = S[S.participant == p].set_index("method").reindex(METHODS)[k]
        a.plot(range(len(METHODS)), sp.values, color="gray", alpha=0.25, lw=0.8)
    a.set_xticks(range(len(METHODS)))
    a.set_xticklabels([m.replace("_", "\n") for m in METHODS], fontsize=9)
    a.set_title(f"{k}  ({d} = better)\nblack line = median, grey = one person")
a = ax[5]
x = np.arange(len(METHODS)); w = 0.38
a.bar(x - w / 2, [pooled[m][0] for m in METHODS], w, label="pupil vs arousal rating", color="#e91e63")
a.bar(x + w / 2, [pooled[m][1] for m in METHODS], w, label="pupil vs GSR", color="#009688")
a.axhline(0, color="k", lw=0.8)
a.set_xticks(x); a.set_xticklabels([m.replace("_", "\n") for m in METHODS], fontsize=9)
a.set_title(f"Per-video links, all people pooled ({pooled['standard'][2]} videos)\nhigher = better")
a.legend(fontsize=9)
fig.suptitle(f"All cleaning ideas compared on held-out data ({n} participants)", fontsize=16, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "all_ideas.png", dpi=110)
print(f"\nSaved {OUT/'all_ideas.png'} and {OUT/'all_ideas.csv'}")
