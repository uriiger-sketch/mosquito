#!/usr/bin/env python3
"""Part F evaluator (docs/MULTIVARIATE_PREREG.md).

Reads the table written by tools/real/mv-benchmark.js (per-clip Part C f0 and
features, every fold, the Part C comparator's held-out predictions) and runs
the registered analysis: nested grouped CV of the multivariate models, the
comparison with the comparator, cluster-bootstrap CIs, confound checks, the
within-group permutation null, calibration and sex.

Grouping. This tool never builds a fold. Outer folds (`outer`), inner folds
(`inner[k]`) and the recording-hashed folds of the sex and shortcut schemes
are read from the table, where tools/real/mv-benchmark.js built them with
tools/real/splits.js `cvFolds` (tests/mv-benchmark.test.js). The cluster
bootstrap resamples the table's recordings (in BioDCASE: domains).

    /home/user/.mn-venv/bin/python -I tools/real/mv_eval.py --table <table.json> \
        [--json tools/real/results/multivariate-summary.json] [--work <dir>] [--jobs 4]
    /home/user/.mn-venv/bin/python -I tools/real/mv_eval.py --selftest
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import hashlib
import json
import sys
import time
import warnings

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 20261206
B_BOOT = 2000
N_PERM = 40
ECE_BINS = 15
VARIANT_ORDER = ["I", "W", "R"]            # tie order: first wins
FAMILIES = ["LR", "HGB", "MLP"]
GRID = {
    "LR": [{"C": c} for c in (0.01, 0.1, 1, 10)],
    "HGB": [{"learning_rate": lr, "max_leaf_nodes": m} for lr in (0.05, 0.2) for m in (7, 31)],
    "MLP": [{"hidden": h, "alpha": a} for h in ((32,), (64, 32)) for a in (1e-3, 1e-1)],
}
SHORTCUT_HGB = {"learning_rate": 0.1, "max_leaf_nodes": 31}


# ── models ────────────────────────────────────────────────────────────────
class Constant:
    """A model fitted on one class: always that class."""
    def __init__(self, c):
        self.classes_ = np.array([c])

    def predict_proba(self, X):
        return np.ones((len(X), 1))


def make(family, p):
    if family == "LR":
        m = LogisticRegression(C=p["C"], max_iter=3000)
    elif family == "HGB":
        return HistGradientBoostingClassifier(learning_rate=p["learning_rate"], max_leaf_nodes=p["max_leaf_nodes"],
                                              max_iter=100, min_samples_leaf=20, l2_regularization=1.0,
                                              early_stopping=False, random_state=0)
    elif family == "MLP":
        m = MLPClassifier(hidden_layer_sizes=tuple(p["hidden"]), alpha=p["alpha"], solver="adam", learning_rate_init=1e-3,
                          batch_size=256, max_iter=200, early_stopping=False, random_state=0)
    else:
        raise ValueError(family)
    return Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                     ("sc", StandardScaler()), ("m", m)])


def balanced_weights(y):
    cls, inv, cnt = np.unique(y, return_inverse=True, return_counts=True)
    return (len(y) / (len(cls) * cnt))[inv]


def fit(family, p, X, y):
    if len(np.unique(y)) < 2:
        return Constant(y[0])
    m = make(family, p)
    w = balanced_weights(y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        warnings.filterwarnings("ignore", message=".*batch_size.*")
        if isinstance(m, Pipeline):
            m.fit(X, y, m__sample_weight=w)
        else:
            m.fit(X, y, sample_weight=w)
    return m


def proba(m, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return m.predict_proba(X), np.asarray(m.classes_)


def fit_predict(family, p, Xtr, ytr, Xte):
    m = fit(family, p, Xtr, ytr)
    P, cls = proba(m, Xte)
    return P, cls


class GaussianF0:
    """Python twin of tools/real/benchmark-eval.js GaussianF0 (equal priors, SD floor 0.02)."""
    def __init__(self, min_sd=0.02):
        self.min_sd = min_sd

    def fit(self, f0, y):
        l = np.log(np.asarray(f0, float))
        self.classes_ = np.array(sorted(set(y)))
        self.m, self.s = [], []
        for c in self.classes_:
            v = l[np.asarray(y) == c]
            sd = v.std(ddof=1) if len(v) > 1 else self.min_sd
            self.m.append(v.mean()); self.s.append(max(self.min_sd, sd))
        self.m, self.s = np.array(self.m), np.array(self.s)
        return self

    def loglik(self, f0):
        x = np.log(np.asarray(f0, float))[:, None]
        return -np.log(self.s)[None, :] - 0.5 * ((x - self.m[None, :]) / self.s[None, :]) ** 2

    def predict(self, f0):
        return self.classes_[np.argmax(self.loglik(f0), axis=1)]


# ── metrics ───────────────────────────────────────────────────────────────
def bacc(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if not len(y):
        return float("nan")
    return float(np.mean([np.mean(p[y == c] == c) for c in np.unique(y)]))


def boot_diff(y, p1, p2, clusters, B=B_BOOT, seed=SEED):
    """Percentile cluster bootstrap of bacc(p1), bacc(p2) and their difference."""
    y = np.asarray(y)
    _, cid = np.unique(np.asarray(clusters), return_inverse=True)
    cls, yi = np.unique(y, return_inverse=True)
    C, K = cid.max() + 1, len(cls)
    N = np.zeros((C, K)); A1 = np.zeros((C, K)); A2 = np.zeros((C, K))
    np.add.at(N, (cid, yi), 1)
    np.add.at(A1, (cid, yi), (np.asarray(p1) == y).astype(float))
    np.add.at(A2, (cid, yi), (np.asarray(p2) == y).astype(float))
    rng = np.random.default_rng(seed)
    out1, out2 = [], []
    for s in range(0, B, 250):
        b = min(250, B - s)
        draws = rng.integers(0, C, size=(b, C))
        W = np.zeros((b, C))
        np.add.at(W, (np.repeat(np.arange(b), C), draws.ravel()), 1)
        n, a1, a2 = W @ N, W @ A1, W @ A2
        with np.errstate(invalid="ignore", divide="ignore"):
            out1.append(np.nanmean(np.where(n > 0, a1 / n, np.nan), axis=1))
            out2.append(np.nanmean(np.where(n > 0, a2 / n, np.nan), axis=1))
    b1, b2 = np.concatenate(out1), np.concatenate(out2)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"ci1": q(b1), "ci2": q(b2), "ciDiff": q(b1 - b2), "clusters": int(C), "B": int(B)}


def ece(P, cls, y, bins=ECE_BINS):
    conf = P.max(axis=1); pred = cls[np.argmax(P, axis=1)]; ok = (pred == np.asarray(y)).astype(float)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= 0) & (conf <= edges[1])
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


# ── table access ──────────────────────────────────────────────────────────
class Table:
    def __init__(self, path):
        with open(path) as f:
            self.t = json.load(f)
        self.path = path
        self.rows = self.t["rows"]
        self.fnames = self.t["featureNames"]
        self.variants = self.t["variants"]
        F = np.full((len(self.rows), len(self.fnames)), np.nan)
        for i, r in enumerate(self.rows):
            if r["feats"]:
                F[i] = [np.nan if v is None else v for v in r["feats"]]
        self.F = F
        self.f0 = np.array([r["f0"] or np.nan for r in self.rows], float)

    def X(self, variant, idx):
        cols = [self.fnames.index(k) for k in self.variants[variant]]
        return self.F[np.asarray(idx)][:, cols]

    def labels(self, task, idx):
        return np.array([self.rows[i][task] for i in idx], dtype=object).astype(str)

    def col(self, name, idx):
        return np.array([str(self.rows[i][name]) for i in idx])


def candidates(variants, families=FAMILIES):
    out = []
    for v in variants:
        for fam in families:
            for p in GRID[fam]:
                out.append((v, fam, p))
    return out


def _inner_job(fam, p, Xtr, ytr, Xte):
    P, cls = fit_predict(fam, p, Xtr, ytr, Xte)
    return cls[np.argmax(P, axis=1)], set(ytr)


def _refit_job(fam, p, Xtr, ytr, Xte):
    return fit_predict(fam, p, Xtr, ytr, Xte)


def nested(T, scheme_name, task, variants, jobs, families=FAMILIES, log=print):
    """Nested grouped CV over one scheme and task. Returns per-row predictions of
    every (variant, family) pipeline with inner-tuned settings and of the
    selected pipeline, plus the per-fold choices and inner scores."""
    sc = T.t["schemes"][scheme_name]
    idx = np.array(sc["rows"]); y = T.labels(task, idx)
    outer = np.array(sc["outer"]); K = int(outer.max()) + 1
    Xs = {v: T.X(v, idx) for v in variants}
    cands = candidates(variants, families)
    jobs_list, keys = [], []
    for k in range(K):
        te = outer == k
        if not te.any():
            continue
        inner = np.array(sc["inner"][k]); nin = int(inner.max()) + 1
        for ci, (v, fam, p) in enumerate(cands):
            for j in range(nin):
                trm, tem = (inner >= 0) & (inner != j), inner == j
                if not trm.any() or not tem.any():
                    continue
                jobs_list.append(delayed(_inner_job)(fam, p, Xs[v][trm], y[trm], Xs[v][tem]))
                keys.append((k, ci, j))
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(jobs_list)
    log(f"    {scheme_name}/{task}: {len(jobs_list)} inner fits in {time.time() - t0:.0f} s")
    # Pool inner predictions per (outer fold, candidate) and score on evaluable inner rows.
    score = {}
    pooled = {}
    for (k, ci, j), (pred, seen) in zip(keys, res):
        inner = np.array(sc["inner"][k]); tem = np.where(inner == j)[0]
        ev = np.array([y[i] in seen for i in tem])
        pooled.setdefault((k, ci), ([], []))
        pooled[(k, ci)][0].extend(y[tem][ev]); pooled[(k, ci)][1].extend(pred[ev])
    for key, (yt, yp) in pooled.items():
        score[key] = bacc(yt, yp) if len(yt) else float("nan")
    folds = sorted({k for k, _ in score})
    choice, refits, rkeys = {}, [], []
    for k in folds:
        best_vf = {}
        for ci, (v, fam, p) in enumerate(cands):
            s = score.get((k, ci), float("nan"))
            s = -1.0 if not np.isfinite(s) else s
            if (v, fam) not in best_vf or s > best_vf[(v, fam)][1]:
                best_vf[(v, fam)] = (ci, s)
        overall = max(best_vf.values(), key=lambda t: t[1])            # first max in tie order
        for (v, fam), (ci, s) in best_vf.items():
            if s == overall[1] and ci < overall[0]:
                overall = (ci, s)
        choice[k] = {"selected": overall[0], "selectedInner": overall[1],
                     "perPipeline": {f"{v}/{fam}": {"ci": ci, "inner": s} for (v, fam), (ci, s) in best_vf.items()}}
        te = outer == k
        for (v, fam), (ci, s) in best_vf.items():
            _, _, p = cands[ci]
            refits.append(delayed(_refit_job)(fam, p, Xs[v][~te], y[~te], Xs[v][te]))
            rkeys.append((k, v, fam))
    t0 = time.time()
    rres = Parallel(n_jobs=jobs)(refits)
    log(f"    {scheme_name}/{task}: {len(refits)} refits in {time.time() - t0:.0f} s")
    pipe_pred = {f"{v}/{fam}": np.array([None] * len(idx), dtype=object) for v in variants for fam in families}
    sel_pred = np.array([None] * len(idx), dtype=object)
    sel_P = [None] * len(idx)
    for (k, v, fam), (P, cls) in zip(rkeys, rres):
        te = np.where(outer == k)[0]
        pr = cls[np.argmax(P, axis=1)]
        pipe_pred[f"{v}/{fam}"][te] = pr
        sv, sfam, _ = cands[choice[k]["selected"]]
        if (v, fam) == (sv, sfam):
            sel_pred[te] = pr
            for a, i in enumerate(te):
                sel_P[i] = dict(zip(cls.tolist(), P[a].tolist()))
    return {"idx": idx, "y": y, "outer": outer, "cands": cands, "choice": choice, "pipe": pipe_pred,
            "sel": sel_pred, "selP": sel_P}


# ── scoring helpers ───────────────────────────────────────────────────────
def evaluable(y, outer):
    ev = np.zeros(len(y), bool)
    for k in np.unique(outer):
        te = outer == k
        seen = set(y[~te])
        ev[te] = [c in seen for c in y[te]]
    return ev


def compare(T, scheme_name, task, y, outer, idx, pred_mv, pred_cmp, clip_boot=False):
    ev = evaluable(y, outer)
    rec = T.col("recording", idx)
    groups = np.array(T.t["schemes"][scheme_name]["groups"])
    names = T.t["schemes"][scheme_name]["names"]
    pm = np.array(["(none)" if p is None else p for p in pred_mv], dtype=object).astype(str)
    pc = np.array(["(none)" if p is None else p for p in pred_cmp], dtype=object).astype(str)
    out = {
        "nCovered": int(len(y)), "nEvaluable": int(ev.sum()), "k": int(len(np.unique(y[ev]))) if ev.any() else 0,
        "recordings": int(len(np.unique(rec[ev]))), "groups": int(len(np.unique(groups[ev]))),
        "chance": 1 / max(1, len(np.unique(y[ev]))),
        "mv": bacc(y[ev], pm[ev]), "cmp": bacc(y[ev], pc[ev]),
        "mvAll": bacc(y, pm), "cmpAll": bacc(y, pc), "chanceAll": 1 / len(np.unique(y)),
    }
    out["gain"] = out["mv"] - out["cmp"]
    if ev.any():
        out.update(boot_diff(y[ev], pm[ev], pc[ev], rec[ev]))
        if clip_boot:
            cb = boot_diff(y[ev], pm[ev], pc[ev], np.arange(ev.sum()))
            out["clipBootCiDiff"] = cb["ciDiff"]
    out["perFold"] = []
    for k, g in enumerate(names):
        m = (outer == k) & ev
        if m.any():
            out["perFold"].append({"group": g, "n": int(m.sum()), "k": int(len(np.unique(y[m]))),
                                   "mv": bacc(y[m], pm[m]), "cmp": bacc(y[m], pc[m])})
    return out


def comparator_pred(T, scheme_name, task):
    return np.array(T.t["comparator"][scheme_name][task]["pred"], dtype=object)


def comparator_proba(T, scheme_name, task):
    lls = T.t["comparator"][scheme_name][task]["ll"]
    out = []
    for ll in lls:
        cls = np.array(sorted(ll)); v = np.array([ll[c] for c in cls]); v = np.exp(v - v.max())
        out.append(dict(zip(cls.tolist(), (v / v.sum()).tolist())))
    return out


def probs_matrix(plist, y):
    cls = np.array(sorted({c for d in plist for c in d} | set(y)))
    P = np.array([[d.get(c, 0.0) for c in cls] for d in plist])
    return P, cls


def check_comparator(T, scheme_name, task):
    """The Node comparator's predictions, re-derived with the Python twin."""
    sc = T.t["schemes"][scheme_name]; idx = np.array(sc["rows"]); y = T.labels(task, idx)
    outer = np.array(sc["outer"]); node = comparator_pred(T, scheme_name, task); f0 = T.f0[idx]
    agree = 0
    for k in np.unique(outer):
        te = outer == k
        m = GaussianF0().fit(f0[~te], y[~te])
        agree += int(np.sum(m.predict(f0[te]) == node[te].astype(str)))
    return agree / len(idx)


# ── permutation null ─────────────────────────────────────────────────────
def permuted_species(T, idx, set_name, rng):
    orig = T.labels("species", idx); sp = orig.copy()
    if set_name == "A":
        # (recording, species) blocks keep their clips together; their labels
        # are permuted among the blocks of the same site.
        site = T.col("site", idx); rec = T.col("recording", idx)
        for s in np.unique(site):
            m = np.where(site == s)[0]
            blocks = sorted({(rec[i], orig[i]) for i in m})
            labs = [b[1] for b in blocks]; perm = rng.permutation(len(labs))
            new = {b: labs[perm[j]] for j, b in enumerate(blocks)}
            for i in m:
                sp[i] = new[(rec[i], orig[i])]
    else:
        dom = T.col("site", idx)
        for d in np.unique(dom):
            m = np.where(dom == d)[0]
            sp[m] = sp[m][rng.permutation(len(m))]
    return sp


def _perm_job(fam, p, Xtr, ytr, Xte, f0tr, f0te):
    P, cls = fit_predict(fam, p, Xtr, ytr, Xte)
    return cls[np.argmax(P, axis=1)], GaussianF0().fit(f0tr, ytr).predict(f0te)


def permutation_null(T, scheme_name, set_name, res_by_task, jobs, log=print):
    sc = T.t["schemes"][scheme_name]; idx = np.array(sc["rows"]); outer = np.array(sc["outer"])
    genus_of = {r["species"]: r["genus"] for r in T.rows}
    rng = np.random.default_rng(SEED)
    perms = [permuted_species(T, idx, set_name, rng) for _ in range(N_PERM)]
    f0 = T.f0[idx]
    out = {}
    for task, res in res_by_task.items():
        cands = res["cands"]; jl, keys = [], []
        for pi, sp in enumerate(perms):
            y = sp if task == "species" else np.array([genus_of[s] for s in sp])
            for k, ch in res["choice"].items():
                v, fam, p = cands[ch["selected"]]
                te = outer == k
                Xv = T.X(v, idx)
                jl.append(delayed(_perm_job)(fam, p, Xv[~te], y[~te], Xv[te], f0[~te], f0[te]))
                keys.append((pi, k))
        t0 = time.time()
        rr = Parallel(n_jobs=jobs)(jl)
        log(f"    null {scheme_name}/{task}: {len(jl)} fits in {time.time() - t0:.0f} s")
        mv = {pi: np.array([None] * len(idx), dtype=object) for pi in range(N_PERM)}
        cm = {pi: np.array([None] * len(idx), dtype=object) for pi in range(N_PERM)}
        for (pi, k), (a, b) in zip(keys, rr):
            te = outer == k; mv[pi][te] = a; cm[pi][te] = b
        nm, nc, nd = [], [], []
        for pi, sp in enumerate(perms):
            y = sp if task == "species" else np.array([genus_of[s] for s in sp])
            ev = evaluable(y, outer)
            a, b = bacc(y[ev], mv[pi][ev].astype(str)), bacc(y[ev], cm[pi][ev].astype(str))
            nm.append(a); nc.append(b); nd.append(a - b)
        y = res["y"]; ev = evaluable(y, outer)
        obs_mv = bacc(y[ev], res["sel"][ev].astype(str))
        obs_cmp = bacc(y[ev], comparator_pred(T, scheme_name, task)[ev].astype(str))
        summ = lambda v, o: {"mean": float(np.mean(v)), "q95": float(np.percentile(v, 95)), "observed": o,
                             "p": (1 + int(np.sum(np.array(v) >= o))) / (1 + len(v))}
        out[task] = {"N": N_PERM, "mv": summ(nm, obs_mv), "cmp": summ(nc, obs_cmp), "gain": summ(nd, obs_mv - obs_cmp)}
    return out


# ── shortcut check ───────────────────────────────────────────────────────
def _cv_pred(X, y, folds):
    pred = np.array([None] * len(y), dtype=object)
    for k in np.unique(folds):
        te = folds == k
        if len(np.unique(y[~te])) < 2:
            pred[te] = y[~te][0] if (~te).any() else None
            continue
        P, cls = fit_predict("HGB", SHORTCUT_HGB, X[~te], y[~te], X[te])
        pred[te] = cls[np.argmax(P, axis=1)]
    return pred.astype(str)


def shortcut(T, scheme_name, targets, jobs, log=print):
    sc = T.t["schemes"][scheme_name]; idx = np.array(sc["rows"]); folds = np.array(sc["outer"])
    sp = T.labels("species", idx)
    out = {}
    for tname, colname, keep in targets:
        tv = T.col(colname, idx); m0 = np.array([keep(v) for v in tv])
        res = {}
        jl, keys = [], []
        for v in ["R", "W", "I", "F"]:
            X = T.X(v, idx)
            jl.append(delayed(_cv_pred)(X[m0], tv[m0], folds[m0])); keys.append((v, None))
            for s in np.unique(sp[m0]):
                m = m0 & (sp == s)
                if len(np.unique(tv[m])) >= 2:
                    jl.append(delayed(_cv_pred)(X[m], tv[m], folds[m])); keys.append((v, s))
        rr = Parallel(n_jobs=jobs)(jl)
        for (v, s), pred in zip(keys, rr):
            m = m0 if s is None else (m0 & (sp == s))
            k = len(np.unique(tv[m]))
            r = res.setdefault(v, {"overall": None, "within": {}})
            val = {"bacc": bacc(tv[m], pred), "chance": 1 / k, "k": k, "n": int(m.sum())}
            if s is None:
                r["overall"] = val
            else:
                r["within"][s] = val
        for v, r in res.items():
            w = r["within"]
            r["withinMargin"] = float(np.mean([x["bacc"] - x["chance"] for x in w.values()])) if w else float("nan")
        out[tname] = res
        log(f"    shortcut {scheme_name}/{tname}: done")
    return out


# ── driver ────────────────────────────────────────────────────────────────
def cached(work, key, fn):
    if work is None:
        return fn()
    os.makedirs(work, exist_ok=True)
    path = os.path.join(work, hashlib.sha1(key.encode()).hexdigest()[:16] + ".npz.json")
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        return unjson(d)
    v = fn()
    with open(path, "w") as f:
        json.dump(tojson(v), f)
    return v


def tojson(r):
    if isinstance(r, dict) and "cands" in r:
        return {"__nested__": True, "idx": r["idx"].tolist(), "y": r["y"].tolist(), "outer": r["outer"].tolist(),
                "cands": r["cands"], "choice": {str(k): v for k, v in r["choice"].items()},
                "pipe": {k: v.tolist() for k, v in r["pipe"].items()}, "sel": r["sel"].tolist(), "selP": r["selP"]}
    return r


def unjson(d):
    if isinstance(d, dict) and d.get("__nested__"):
        return {"idx": np.array(d["idx"]), "y": np.array(d["y"]), "outer": np.array(d["outer"]),
                "cands": [tuple(c) for c in d["cands"]], "choice": {int(k): v for k, v in d["choice"].items()},
                "pipe": {k: np.array(v, dtype=object) for k, v in d["pipe"].items()},
                "sel": np.array(d["sel"], dtype=object), "selP": d["selP"]}
    return d


def describe_choice(res):
    out = []
    for k, ch in sorted(res["choice"].items()):
        v, fam, p = res["cands"][ch["selected"]]
        out.append({"fold": int(k), "variant": v, "family": fam, "params": p, "inner": ch["selectedInner"]})
    return out


def run(T, args, log=print):
    jobs = args.jobs
    work = args.work
    key = lambda *a: "|".join([T.t["version"], str(T.t.get("generated"))] + [str(x) for x in a])
    S = {"tableVersion": T.t["version"], "coverage": T.t["coverage"], "notes": T.t["notes"], "endpoints": {},
         "pipelines": {}, "selected": {}, "comparatorCheck": {}, "ablationF": {}, "calibration": {},
         "restricted": {}, "sex": {}, "shortcut": {}, "null": {}, "schemes": {}}
    for name, sc in T.t["schemes"].items():
        idx = np.array(sc["rows"])
        S["schemes"][name] = {"rows": int(len(idx)), "groups": sc["names"] if not name.startswith(("shortcut", "sex")) else len(set(sc["groups"])),
                              "recordings": int(len(set(T.col("recording", idx))))}
    main = [("a-site", "A"), ("b-domain", "B"), ("c-device", "A")]
    results = {}
    for name, set_name in main:
        if name not in T.t["schemes"]:
            continue
        for task in ("species", "genus"):
            log(f"  nested {name}/{task}")
            res = cached(work, key("nested", name, task, "IWR"), lambda: nested(T, name, task, VARIANT_ORDER, jobs, log=log))
            results[(name, task)] = res
            cmp = comparator_pred(T, name, task)
            ep = compare(T, name, task, res["y"], res["outer"], res["idx"], res["sel"], cmp, clip_boot=(set_name == "B"))
            S["endpoints"][f"{name}/{task}"] = ep
            S["selected"][f"{name}/{task}"] = describe_choice(res)
            S["comparatorCheck"][f"{name}/{task}"] = check_comparator(T, name, task)
            S["pipelines"][f"{name}/{task}"] = {
                pk: {kk: vv for kk, vv in compare(T, name, task, res["y"], res["outer"], res["idx"], pv, cmp).items() if kk != "perFold"}
                for pk, pv in res["pipe"].items()}
            if name != "c-device":
                ev = evaluable(res["y"], res["outer"])
                Pm, cm = probs_matrix([res["selP"][i] for i in np.where(ev)[0]], res["y"][ev])
                Pc, cc = probs_matrix([d for i, d in enumerate(comparator_proba(T, name, task)) if ev[i]], res["y"][ev])
                S["calibration"][f"{name}/{task}"] = {"mv": ece(Pm, cm, res["y"][ev]), "cmp": ece(Pc, cc, res["y"][ev])}
            log(f"    {name}/{task}: mv {ep['mv']:.3f} cmp {ep['cmp']:.3f} gain {ep['gain']:+.3f} CI {ep.get('ciDiff')}")
    # Ablation F.
    for name in ("a-site", "b-domain"):
        if name not in T.t["schemes"]:
            continue
        for task in ("species", "genus"):
            res = cached(work, key("nested", name, task, "F"), lambda: nested(T, name, task, ["F"], jobs, log=log))
            cmp = comparator_pred(T, name, task)
            S["ablationF"][f"{name}/{task}"] = {k: v for k, v in compare(T, name, task, res["y"], res["outer"], res["idx"], res["sel"], cmp).items() if k != "perFold"}
            S["ablationF"][f"{name}/{task}"]["selected"] = describe_choice(res)
    # Restricted to sites / devices with >= 2 species.
    for name in ("a2-site-multi", "c2-device-multi"):
        if name not in T.t["schemes"]:
            continue
        for task in ("species", "genus"):
            res = cached(work, key("nested", name, task, "IWR"), lambda: nested(T, name, task, VARIANT_ORDER, jobs, log=log))
            cmp = comparator_pred(T, name, task)
            S["restricted"][f"{name}/{task}"] = compare(T, name, task, res["y"], res["outer"], res["idx"], res["sel"], cmp)
            S["restricted"][f"{name}/{task}"]["selected"] = describe_choice(res)
    # Sex.
    for name in ("sex-ifakara", "sex-all"):
        if name not in T.t["schemes"]:
            continue
        idx = np.array(T.t["schemes"][name]["rows"]); y = T.labels("sex", idx); rec = T.col("recording", idx)
        nrec = {s: int(len(np.unique(rec[y == s]))) for s in np.unique(y)}
        if len(nrec) < 2 or min(nrec.values()) < 5:
            S["sex"][name] = {"testable": False, "recordings": nrec, "clips": {s: int((y == s).sum()) for s in np.unique(y)}}
            continue
        res = cached(work, key("nested", name, "sex", "IWR"), lambda: nested(T, name, "sex", VARIANT_ORDER, jobs, log=log))
        cmp = comparator_pred(T, name, "sex")
        S["sex"][name] = compare(T, name, "sex", res["y"], res["outer"], res["idx"], res["sel"], cmp)
        S["sex"][name].update({"testable": True, "recordingsBySex": nrec, "clipsBySex": {s: int((y == s).sum()) for s in np.unique(y)},
                               "selected": describe_choice(res)})
    # Shortcut checks.
    known = lambda v: v not in ("unknown", "", "None")
    if "shortcut-a" in T.t["schemes"]:
        S["shortcut"]["A"] = cached(work, key("shortcut", "A"), lambda: shortcut(
            T, "shortcut-a", [("site", "site", lambda v: True), ("device", "device", known)], jobs, log=log))
    if "shortcut-b" in T.t["schemes"]:
        S["shortcut"]["B"] = cached(work, key("shortcut", "B"), lambda: shortcut(
            T, "shortcut-b", [("domain", "site", lambda v: True)], jobs, log=log))
    # Permutation null.
    for name, set_name in (("a-site", "A"), ("b-domain", "B")):
        if (name, "species") not in results:
            continue
        S["null"][name] = cached(work, key("null", name, N_PERM), lambda: permutation_null(
            T, name, set_name, {t: results[(name, t)] for t in ("species", "genus")}, jobs, log=log))
    # Criterion.
    crit = {}
    for task in ("species", "genus"):
        ok = {}
        for name in ("a-site", "b-domain"):
            ep = S["endpoints"].get(f"{name}/{task}")
            ok[name] = bool(ep and ep["gain"] >= 0.05 and ep["ciDiff"][0] > 0)
        crit[task] = {"perScheme": ok, "both": all(ok.values())}
    S["criterion"] = {"levels": crit, "beatsF0Only": any(c["both"] for c in crit.values())}
    return S


# ── self-test on a synthetic table (no real data) ────────────────────────
def synthetic_table(seed=1):
    """Two settings: f0 overlaps between classes, feature `h2` separates them in
    every site, and a site-specific channel offset sits on `h3`."""
    rng = np.random.default_rng(seed)
    names = ["lf0", "h2", "h3"]; rows = []
    sites = [f"s{i}" for i in range(6)]
    for si, s in enumerate(sites):
        for r in range(8):
            sp = ["x", "y", "z"][(si + r) % 3]
            for c in range(10):
                f0 = 500 * np.exp(0.05 * rng.normal())
                h2 = {"x": -6, "y": 0, "z": 6}[sp] + rng.normal()
                rows.append({"id": f"{s}:{r}:{c}", "set": "A", "species": sp, "genus": {"x": "G1", "y": "G1", "z": "G2"}[sp],
                             "site": s, "device": s, "recording": f"{s}|{r}", "f0": f0, "sex": None,
                             "feats": [float(np.log(f0)), float(h2), float(si + rng.normal())]})
    idx = list(range(len(rows)))
    names_sorted = sorted(sites)
    outer = [names_sorted.index(rows[i]["site"]) for i in idx]
    inner = []
    for k in range(len(sites)):
        tr = sorted({rows[i]["site"] for i in idx if outer[i] != k})
        inner.append([-1 if outer[i] == k else tr.index(rows[i]["site"]) % 5 for i in idx])
    sc = {"rows": idx, "names": names_sorted, "outer": outer, "inner": inner, "groups": [rows[i]["site"] for i in idx]}
    comp = {}
    for task in ("species", "genus"):
        y = np.array([rows[i][task] for i in idx]); f0 = np.array([rows[i]["f0"] for i in idx]); o = np.array(outer)
        pred = np.array([None] * len(idx), dtype=object); ll = [None] * len(idx)
        for k in range(len(sites)):
            te = o == k; m = GaussianF0().fit(f0[~te], y[~te]); pred[te] = m.predict(f0[te])
            L = m.loglik(f0[te])
            for a, i in enumerate(np.where(te)[0]):
                ll[i] = dict(zip(m.classes_.tolist(), L[a].tolist()))
        comp[task] = {"pred": pred.tolist(), "ll": ll}
    return {"version": "synthetic", "generated": "synthetic", "featureNames": names,
            "variants": {"R": names, "W": names, "I": ["lf0", "h3"], "F": ["lf0"]}, "notes": [], "coverage": {},
            "rows": rows, "schemes": {"a-site": sc}, "comparator": {"a-site": comp}}


def selftest():
    # Balanced accuracy and the bootstrap.
    assert abs(bacc(["a", "a", "b", "b"], ["a", "b", "b", "b"]) - 0.75) < 1e-12
    y = np.array(["a"] * 50 + ["b"] * 50); p1 = y.copy(); p2 = np.where(np.arange(100) % 2 == 0, "a", "b")
    r = boot_diff(y, p1, p2, np.arange(100) // 10)
    assert r["ciDiff"][0] > 0.3, r
    same = boot_diff(y, p2, p2, np.arange(100) // 10)
    assert same["ciDiff"] == [0.0, 0.0], same
    # Calibration: perfectly calibrated two-bin case.
    P = np.array([[0.8, 0.2]] * 10); cls = np.array(["a", "b"]); yy = np.array(["a"] * 8 + ["b"] * 2)
    assert ece(P, cls, yy) < 1e-12
    # The nested procedure on a synthetic table.
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), f"mv-selftest-{os.getpid()}.json")
    with open(path, "w") as f:
        json.dump(synthetic_table(), f)
    T = Table(path); os.remove(path)
    global GRID
    saved = GRID
    GRID = {"LR": [{"C": 1}], "HGB": [{"learning_rate": 0.2, "max_leaf_nodes": 7}], "MLP": [{"hidden": [16], "alpha": 1e-2}]}
    try:
        res = nested(T, "a-site", "species", VARIANT_ORDER, 1, log=lambda *a: None)
    finally:
        GRID = saved
    assert check_comparator(T, "a-site", "species") == 1.0
    ep = compare(T, "a-site", "species", res["y"], res["outer"], res["idx"], res["sel"], comparator_pred(T, "a-site", "species"))
    assert ep["mv"] > 0.9 and ep["cmp"] < 0.6 and ep["ciDiff"][0] > 0.2, ep
    # Variant I (lf0 + a site-channel feature) cannot win: the inner CV is by site.
    assert all(res["cands"][c["selected"]][0] != "I" for c in res["choice"].values())
    # Every selected-pipeline prediction comes from a model of its own fold: test rows are never in its training.
    assert all(p is not None for p in res["sel"])
    # Within-group permutation keeps the site's species composition.
    rng = np.random.default_rng(0)
    sp = permuted_species(T, res["idx"], "A", rng)
    site = T.col("site", res["idx"])
    for s in np.unique(site):
        assert sorted(sp[site == s]) == sorted(res["y"][site == s])
    print("selftest ok")


def markdown(S):
    pct = lambda v: "—" if v is None or not np.isfinite(v) else f"{100 * v:.1f}"
    ci = lambda c: f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]" if c else "—"
    out = ["| scheme / task | evaluable clips (recordings, groups) | K | chance | f0-only (Part C) | multivariate (selected) | gain [95 % CI] | all covered: f0 / MV |",
           "|---|---|---:|---:|---:|---:|---|---|"]
    for k, e in S["endpoints"].items():
        out.append(f"| {k} | {e['nEvaluable']} ({e['recordings']}, {e['groups']}) | {e['k']} | {pct(e['chance'])} | {pct(e['cmp'])} | {pct(e['mv'])} | "
                   f"{100 * e['gain']:+.1f} {ci(e.get('ciDiff'))} | {pct(e['cmpAll'])} / {pct(e['mvAll'])} |")
    out.append("")
    out.append(f"Criterion: {json.dumps(S['criterion'])}")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table"); ap.add_argument("--json"); ap.add_argument("--work"); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    T = Table(a.table)
    t0 = time.time()
    S = run(T, a, log=lambda *m: print(*m, file=sys.stderr, flush=True))
    S["seconds"] = round(time.time() - t0)
    S["command"] = "python -I tools/real/mv_eval.py --table <table> " + (f"--json {a.json}" if a.json else "")
    if a.json:
        def clean(o):
            if isinstance(o, float):
                return None if not np.isfinite(o) else round(o, 5)
            if isinstance(o, (np.floating,)):
                return clean(float(o))
            if isinstance(o, (np.integer,)):
                return int(o)
            if isinstance(o, dict):
                return {str(k): clean(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [clean(v) for v in o]
            return o
        with open(a.json, "w") as f:
            json.dump(clean(S), f, indent=1)
            f.write("\n")
    print(markdown(S))


if __name__ == "__main__":
    main()
