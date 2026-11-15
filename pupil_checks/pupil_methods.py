"""
Pupil cleaning methods and checks, one participant at a time.

analyse_participant(pid, folder, labels) returns:
  rows   : one row per method with the held-out metrics
  trials : per-video pupil / GSR / arousal changes per method (held-out part)
  extra  : per-person checks (timing of eye and head movements, body ruler, left-right, availability)

Methods (all learn on day 1 and are tested on day 2, or first half -> second half):
  raw, standard, gaze_linear, ours_U, ours_U_down, ours_full
No training day needed (correction learned from everyone else, tested on the same held-out part):
  shared_U, shared_U_down
"""
import warnings
import numpy as np
import pandas as pd
import mne

warnings.filterwarnings("ignore", category=RuntimeWarning)
mne.set_log_level("ERROR")

DS = 20
FS = 1000 / DS            # 50 Hz
HP = int(5 * FS)          # 5 s drift-removal window

L, R = "pupildiameter_le", "pupildiameter_ri"
AXL, AXR = "opticalaxisz_lef", "opticalaxisz_rig"
ECL = ["eyeballcenterx_l", "eyeballcentery_l", "eyeballcenterz_l"]
ECR = ["eyeballcenterx_r", "eyeballcentery_r", "eyeballcenterz_r"]
CHS = ["gaze_x", "gaze_y", L, R, AXL, AXR, "GSR"] + ECL + ECR
METHODS = ["raw", "standard", "gaze_linear", "ours_U", "ours_U_down", "ours_full", "shared_U", "shared_U_down"]
DOWN_Z = 2.5   # "looking far down" = gaze_y more than 2.5 robust SD below this session typical gaze


# ---------------- loading ----------------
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


# ---------------- signal helpers ----------------
def valid_only(p):
    p = np.asarray(p, float).copy()
    med = np.nanmedian(p)
    p[~np.isfinite(p) | (p < 0.6 * med) | (p > 1.6 * med)] = np.nan
    return p


def standard(p):
    p = valid_only(p)
    edge = pd.Series(np.isnan(p)).rolling(int(0.2 * FS), center=True, min_periods=1).max().astype(bool).to_numpy()
    p[edge] = np.nan
    s = pd.Series(p).interpolate(limit=int(0.5 * FS), limit_area="inside")
    return s.rolling(5, center=True, min_periods=1).mean().where(s.notna()).to_numpy()


def hp(x):
    s = pd.Series(np.asarray(x, float))
    return (s - s.rolling(HP, center=True, min_periods=HP // 4).median()).to_numpy()


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 10 else np.nan


def r2(y, X):
    m = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
    if m.sum() < 100:
        return np.nan
    A = np.column_stack([X[m], np.ones(m.sum())])
    c, *_ = np.linalg.lstsq(A, y[m], rcond=None)
    return float(1 - (y[m] - A @ c).var() / y[m].var())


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
    return np.column_stack([gx, gy]), np.column_stack([gx, gx ** 2, gy, gy ** 2]), gy


def gaze_stats(df):
    return np.nanmean(df.gaze_x), np.nanstd(df.gaze_x), np.nanmean(df.gaze_y), np.nanstd(df.gaze_y)


def fit_coefs(train):
    """Per-eye gaze corrections learned on one session: straight line ("lin") and U shape ("U")."""
    stats = gaze_stats(train)
    lin, U, _ = gaze_feats(train, stats)
    coef = {}
    for side, col in [("l", L), ("r", R)]:
        y = hp(standard(train[col]))
        coef[("lin", side)] = fit(y, np.column_stack([hp(c) for c in lin.T]))
        coef[("U", side)] = fit(y, np.column_stack([hp(c) for c in U.T]))
    return stats, coef


def personal_coefs(folder):
    """This person's own U correction {"l": [gx, gx2, gy, gy2], "r": ...}, from the training part only."""
    vids = sorted(folder.glob("*emotion-video*.bdf"))
    if not vids:
        return None
    train, _ = load(vids[0])
    if len(vids) < 2:
        train = train.iloc[:len(train) // 2]
    if L not in train or R not in train or "gaze_x" not in train:
        return None
    _, coef = fit_coefs(train)
    if coef[("U", "l")] is None or coef[("U", "r")] is None:
        return None
    return {"l": coef[("U", "l")], "r": coef[("U", "r")]}


def flags(df, l, r):
    iod = np.linalg.norm(df[ECL].to_numpy() - df[ECR].to_numpy(), axis=1)
    dev = np.abs(iod - np.nanmedian(iod))
    ruler = dev > 3 * 1.4826 * np.nanmedian(dev)
    d = pd.Series(l).diff(10).to_numpy() - pd.Series(r).diff(10).to_numpy()
    dd = np.abs(d - np.nanmedian(d))
    one_eye = dd > 4 * 1.4826 * np.nanmedian(dd)
    head = np.linalg.norm(np.gradient((df[ECL].to_numpy() + df[ECR].to_numpy()) / 2, axis=0), axis=1)
    head_fast = head > np.nanpercentile(head, 95)
    return ruler, one_eye, head_fast, iod


def video_trials(sig, df, ann, lab, gsr):
    out = []
    t = df["t"].to_numpy()
    for t0, code in ann:
        if code not in lab.index:
            continue
        pre = (t >= t0 - 1) & (t < t0)
        post = (t >= t0 + 0.5) & (t < t0 + 4)
        if np.isfinite(sig[pre]).sum() < 10 or np.isfinite(sig[post]).sum() < 10:
            continue
        out.append(dict(start_marker=code,
                        video=lab.loc[code, "video"] if "video" in lab.columns else None,
                        resp=np.nanmean(sig[post]) - np.nanmean(sig[pre]),
                        gsr=np.nanmean(gsr[post]) - np.nanmean(gsr[pre]),
                        arousal=lab.loc[code, "rating_arousal"]))
    return pd.DataFrame(out)


# ---------------- artefact timing (does the eye movement happen when the marker says?) ----------------
def timing(art_path):
    df, ann = load(art_path)
    a = dict(ann_first(ann))
    out = {}
    for name, code, col in [("eyes_LR", 10008, "gaze_x"), ("eyes_UD", 10010, "gaze_y")]:
        if code not in a or col not in df:
            continue
        s = pd.Series(df[col].to_numpy(float)).rolling(int(FS), center=True, min_periods=5).std().to_numpy()
        s = s / np.nanmedian(s)
        i0 = int(a[code] * FS)
        seg = s[i0:i0 + int(25 * FS)]
        if len(seg) < int(15 * FS):
            continue
        sm = pd.Series(seg).rolling(int(2 * FS), center=True, min_periods=1).mean().to_numpy()
        out[f"peak_s_{name}"] = float(np.nanargmax(sm) / FS)
        out[f"later_than_label_{name}"] = bool(np.nanmean(seg[int(5 * FS):int(15 * FS)]) > np.nanmean(seg[:int(5 * FS)]))
    return out


def ann_first(ann):
    seen = {}
    for t, c in ann:
        seen.setdefault(c, t)
    return seen.items()


# ---------------- artefact windows (when does each instructed movement really happen?) ----------------
# A head movement also sweeps the gaze point across the screen, so gaze shows all four actions.
ACTIONS = [("eyes_LR", 10008, "gaze_x"), ("eyes_UD", 10010, "gaze_y"),
           ("turn_head", 10012, "gaze_x"), ("tilt_head", 10014, "gaze_y")]
MARKED_S = 5              # each marked window (start to end marker) is 5 s long
SECONDS = range(-5, 20)   # profile from 5 s before the start marker to 20 s after


def action_windows(art_path):
    """Per action: share of the gaze movement in each second around the start marker, and
    where the movement sits (inside_pct = % inside the marked window, start_s/end_s = middle 80%)."""
    df, ann = load(art_path)
    first = dict(ann_first(ann))
    out, profiles = {}, []
    for name, code, col in ACTIONS:
        if code not in first or col not in df:
            continue
        g = pd.Series(df[col].to_numpy(float)).rolling(int(0.2 * FS), center=True, min_periods=1).median()
        second = np.floor(df["t"].to_numpy() - first[code]).astype(int)
        travel = g.diff().abs().groupby(second).sum()            # gaze distance covered in each second
        usual = travel.median()                                  # this person's usual amount, over the whole block
        p = (travel - usual).clip(lower=0).reindex(SECONDS)
        after = p.loc[0:]
        if after.isna().any() or after.max() < 3 * usual:        # recording too short, or no clear movement
            continue
        share = p / after.sum()
        cum = share.loc[0:].cumsum()
        out[f"inside_pct_{name}"] = float(share.loc[0:MARKED_S - 1].sum() * 100)
        out[f"start_s_{name}"] = float(cum.index[(cum >= 0.1).to_numpy().argmax()])
        out[f"end_s_{name}"] = float(cum.index[(cum >= 0.9).to_numpy().argmax()] + 1)
        profiles.append(pd.DataFrame({"action": name, "second": share.index, "share": share.to_numpy()}))
    return out, (pd.concat(profiles, ignore_index=True) if profiles else pd.DataFrame())


# ---------------- main per-participant analysis ----------------
def analyse_participant(pid, folder, labels, shared=None):
    """shared: U correction learned from OTHER people ({"l": coefs, "r": coefs}); None skips the shared methods."""
    vids = sorted(folder.glob("*emotion-video*.bdf"))
    if not vids:
        return [], pd.DataFrame(), {"participant": pid, "status": "no video"}
    data = [(int(v.name.split("_")[1].split("-")[1]),) + load(v) for v in vids]
    if len(data) >= 2:
        _, train, _ = data[0]
        dte, test, ann_te = data[1]
        split = "day1->day2"
    else:
        day, df, ann = data[0]
        half = len(df) // 2
        train, test = df.iloc[:half].reset_index(drop=True), df.iloc[half:].reset_index(drop=True)
        t_cut = half / FS
        test["t"] = test["t"] - t_cut
        ann_te = [(t - t_cut, c) for t, c in ann if t >= t_cut]
        dte, split = day, "half->half"
    if L not in test or R not in test or "gaze_x" not in test:
        return [], pd.DataFrame(), {"participant": pid, "status": "missing eye channels"}
    lab = labels[(labels.participant_id == pid) & (labels.day == dte)].drop_duplicates("start_marker").set_index("start_marker")

    stats, coef = fit_coefs(train)
    lin_te, U_te, gy_te = gaze_feats(test, stats)
    # shared methods use nothing from this person's training part: gaze is scaled by the test session itself
    U_te_own = gaze_feats(test, gaze_stats(test))[1]

    gy = test['gaze_y'].to_numpy(float); gm = np.nanmedian(gy); gs = 1.4826 * np.nanmedian(np.abs(gy - gm))
    down = (gy - gm) / gs > DOWN_Z if gs > 0 else np.zeros(len(gy), bool)
    eyes = {m: {} for m in METHODS}
    for side, col in [("l", L), ("r", R)]:
        st = standard(test[col])
        eyes["raw"][side] = valid_only(test[col])
        eyes["standard"][side] = st
        eyes["gaze_linear"][side] = remove(st, lin_te, coef[("lin", side)])
        u = remove(st, U_te, coef[("U", side)])
        eyes["ours_U"][side] = u
        ud = u.copy()
        ud[down] = np.nan
        eyes["ours_U_down"][side] = ud
        if shared is not None:
            s = remove(st, U_te_own, shared[side])
            eyes["shared_U"][side] = s
            sd = s.copy()
            sd[down] = np.nan
            eyes["shared_U_down"][side] = sd
    ruler, one_eye, head_fast, iod = flags(test, eyes["ours_U_down"]["l"], eyes["ours_U_down"]["r"])
    bad = ruler | one_eye | head_fast
    l_, r_ = eyes["ours_U_down"]["l"].copy(), eyes["ours_U_down"]["r"].copy()
    r_adj = r_ - np.nanmedian(r_ - l_)
    pick_l = test[AXL].to_numpy() >= test[AXR].to_numpy() if AXL in test and AXR in test else np.ones(len(test), bool)
    fused = np.where(np.isfinite(l_) & np.isfinite(r_adj), np.where(pick_l, l_, r_adj),
                     np.where(np.isfinite(l_), l_, r_adj))
    fused[bad] = np.nan
    lf, rf = l_.copy(), r_.copy()
    lf[bad] = np.nan
    rf[bad] = np.nan
    eyes["ours_full"] = {"l": lf, "r": rf, "fused": fused}

    gsr = test["GSR"].to_numpy() if "GSR" in test else np.full(len(test), np.nan)
    U_hp = np.column_stack([hp(c) for c in U_te.T])
    rows, trials = [], []
    for m in METHODS:
        if not eyes[m]:
            continue
        l, r = eyes[m]["l"], eyes[m]["r"]
        sig = eyes[m].get("fused", np.nanmean(np.column_stack([l, r]), axis=1))
        tr = video_trials(sig, test, ann_te, lab, gsr)
        rows.append(dict(participant=pid, split=split, method=m,
                         geometry_left=r2(hp(sig), U_hp),
                         lr_agreement=corr(pd.Series(hp(l)).diff(10), pd.Series(hp(r)).diff(10)),
                         noise=float(np.nanstd(np.diff(hp(sig)))),
                         data_kept=float(np.isfinite(sig).mean() * 100),
                         onset_response=float(tr.resp.mean() / tr.resp.std()) if len(tr) > 5 else np.nan,
                         n_trials=len(tr)))
        if len(tr):
            tr["participant"], tr["method"] = pid, m
            trials.append(tr)

    # per-person checks
    lr_gap = np.abs(eyes["standard"]["l"] - eyes["standard"]["r"])
    off = ruler
    extra = dict(participant=pid, status="ok", split=split,
                 valid_video_pct=float((np.isfinite(eyes["raw"]["l"]) & np.isfinite(eyes["raw"]["r"])).mean() * 100),
                 lr_level_r=corr(eyes["standard"]["l"], eyes["standard"]["r"]),
                 lr_gap_over_04_pct=float(np.nanmean(lr_gap > 0.4) * 100),
                 eye_distance_mm=float(np.nanmedian(iod)),
                 ruler_gap_ratio=float(np.nanmean(lr_gap[off]) / np.nanmean(lr_gap[~off])) if off.any() else np.nan,
                 looking_down_pct=float(np.mean(down) * 100),
                 flag_ruler_pct=float(ruler.mean() * 100), flag_one_eye_pct=float(one_eye.mean() * 100))
    art = sorted(folder.glob("*artefact*.bdf"))
    if art:
        try:
            extra.update(timing(art[0]))
            windows, profile = action_windows(art[0])
            extra.update(windows)
            if len(profile):
                profile.insert(0, "participant", pid)
                extra["timing_profile"] = profile   # taken out again by run.py, written to artefact_timing.csv
        except Exception as e:  # noqa: BLE001
            extra["timing_error"] = str(e)[:80]
    return rows, (pd.concat(trials, ignore_index=True) if trials else pd.DataFrame()), extra
