"""Reproducible anomaly detection on explicitly simulated faults in public sensor data."""
from __future__ import annotations
import argparse
import hashlib
import io
import json
import platform
import time
import urllib.request
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_recall_fscore_support
from threadpoolctl import threadpool_limits

URL = "https://archive.ics.uci.edu/static/public/374/appliances%2Benergy%2Bprediction.zip"
SOURCE_SHA256 = "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"
TARGET = "T1"
PEERS = ("T2", "T3", "T4", "T5", "T7", "T8", "T9")
WINDOW = 18
FAULTS = {"spike": 1, "step": 12, "drift": 24, "stuck": 24}
SEEDS = {"validation": 31415, "test": 27182}
MODEL_OPTIONS = dict(max_iter=80, max_leaf_nodes=15, l2_regularization=1.0,
                     learning_rate=.08, min_samples_leaf=30, early_stopping=False,
                     random_state=20261226)


def load_data(archive: Path | None):
    if archive is None:
        with urllib.request.urlopen(URL, timeout=60) as f:
            data = f.read()
    else:
        data = archive.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("UCI source hash differs from pinned data")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        frame = pd.read_csv(z.open("energydata_complete.csv"),
                            usecols=["date", TARGET, *PEERS], parse_dates=["date"])
    if len(frame) != 19735:
        raise ValueError("Unexpected source row count")
    dates = frame.pop("date")
    if dates.isna().any() or not dates.diff().iloc[1:].eq(pd.Timedelta(minutes=10)).all():
        raise ValueError("Source timestamps must be strictly regular at 10 minutes")
    frame.index = pd.DatetimeIndex(dates)
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError("Unexpected nonfinite readings")
    return frame[[TARGET, *PEERS]]


def split_frame(frame):
    a, b = len(frame)*3//5, len(frame)*4//5
    return {"train": frame.iloc[:a], "validation": frame.iloc[a:b], "test": frame.iloc[b:]}


def features(frame):
    idx = frame.index
    phase = 2*np.pi*(idx.hour.to_numpy()*60+idx.minute.to_numpy())/1440
    return np.column_stack([frame.loc[:,list(PEERS)].to_numpy(float),
                            np.sin(phase), np.cos(phase)])


def inject(values, seed):
    """Inject exactly 48 non-overlapping events; never consult target magnitudes to place them."""
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("expected a finite one-dimensional series")
    rng = np.random.default_rng(seed)
    types = np.repeat(list(FAULTS), 12)
    rng.shuffle(types)
    # Each slot has at least 12 untouched points after its latest event.
    edges = np.linspace(WINDOW, len(y)-20, len(types)+1, dtype=int)
    if np.min(np.diff(edges)) < max(FAULTS.values())+16:
        raise ValueError("Series too short for the frozen injection protocol")
    out = y.copy()
    labels = np.zeros(len(y), dtype=bool)
    events = []
    for i, name in enumerate(types):
        length = FAULTS[name]
        start = int(rng.integers(edges[i]+4, edges[i+1]-length-12+1))
        stop = start+length
        sign = int(rng.choice([-1, 1]))
        if name == "spike":
            out[start] += sign*3
        elif name == "step":
            out[start:stop] += sign*2
        elif name == "drift":
            out[start:stop] += sign*np.linspace(3.5/length,3.5,length)
        else:
            out[start:stop] = out[start-1]
        labels[start:stop] = True
        events.append((start,stop,str(name)))
    return out, labels, events


def robust_score(values):
    y = np.asarray(values, dtype=float)
    if y.ndim != 1 or len(y) <= WINDOW or not np.isfinite(y).all():
        raise ValueError("Expected finite target series longer than the history window")
    previous = np.lib.stride_tricks.sliding_window_view(y, WINDOW)[:-1]
    med = np.median(previous,axis=1)
    mad = np.median(np.abs(previous-med[:,None]),axis=1)
    scores = np.full(len(y), np.nan)
    scores[WINDOW:] = np.abs(y[WINDOW:]-med)/np.maximum(1.4826*mad,.10)
    return scores


def choose_threshold(labels, scores):
    p, r, thresholds = precision_recall_curve(labels, scores)
    if not len(thresholds) or not np.any(labels) or np.all(labels):
        raise ValueError("Need both positive and negative validation points")
    f1 = np.divide(2*p[:-1]*r[:-1], p[:-1]+r[:-1],
                   out=np.zeros_like(thresholds), where=(p[:-1]+r[:-1])>0)
    # Values monotonically ordered; last exactly tied max wins.
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def metrics(labels, scores, threshold, events):
    labels = np.asarray(labels)[WINDOW:]
    scores = np.asarray(scores)[WINDOW:]
    pred = scores >= threshold
    p,r,f,_ = precision_recall_fscore_support(labels,pred,average="binary",zero_division=0)
    fp = int((pred & ~labels).sum())
    details = {}
    delays = []
    for kind in FAULTS:
        subset = [(a-WINDOW,b-WINDOW) for a,b,k in events if k == kind]
        detected = []
        tps, pts = 0, 0
        for a,b in subset:
            hits = np.flatnonzero(pred[a:b])
            if len(hits): detected.append(int(hits[0])*10)
            tps += len(hits); pts += b-a
        delays.extend(detected)
        details[kind] = dict(events=len(subset), detected=len(detected),
                             event_recall=len(detected)/len(subset), point_recall=tps/pts)
    return dict(average_precision=float(average_precision_score(labels,scores)),
                precision=float(p),recall=float(r),f1=float(f),
                false_alerts=fp, false_alerts_per_144_negative=fp*144/int((~labels).sum()),
                event_recall=len(delays)/len(events),
                median_detected_delay_minutes=(float(np.median(delays)) if delays else None),
                by_type=details)


def score_partition(frame, model, seed):
    injected, labels, events = inject(frame[TARGET].to_numpy(),seed)
    return labels, events, {
        "robust_mad": robust_score(injected),
        "cross_sensor_hgb": np.abs(injected-model.predict(features(frame)))
    }


def describe(part):
    return {"rows":len(part), "first_timestamp": str(part.index[0]),
            "last_timestamp":str(part.index[-1])}


def run(archive, out):
    out = Path(out)
    # The shipped results are historical evidence; never overwrite a prior
    # run. Check before source access, and reserve exclusively before writing.
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Output directory already exists: {out}; use a fresh path")
    started = time.perf_counter()
    frame = load_data(archive)
    parts = split_frame(frame)
    train = parts["train"]
    model = HistGradientBoostingRegressor(**MODEL_OPTIONS)
    with threadpool_limits(limits=2):
        model.fit(features(train),train[TARGET].to_numpy())
        val_labels,val_events,val_scores = score_partition(parts["validation"],model,SEEDS["validation"])
        thresholds = {key: choose_threshold(val_labels[WINDOW:],score[WINDOW:])
                      for key,score in val_scores.items()}
        val_report = {k:metrics(val_labels,s,thresholds[k],val_events) for k,s in val_scores.items()}
        # Only now consume heldout labels; immutable thresholds.
        test_labels,test_events,test_scores = score_partition(parts["test"],model,SEEDS["test"])
        test_report = {k:metrics(test_labels,s,thresholds[k],test_events) for k,s in test_scores.items()}
    out.mkdir(parents=True,exist_ok=False)
    artifact = out/"sensor_hgb.joblib"
    joblib.dump(model,artifact,compress=3)
    report = {"protocol_sha256":hashlib.sha256(Path(__file__).with_name("PROTOCOL.md").read_bytes()).hexdigest(),
              "source_archive_sha256":SOURCE_SHA256,"source_doi":"10.24432/C5VC8G",
              "data":{k:describe(p) for k,p in parts.items()},"window":WINDOW,
              "injected_events_per_split":48,
              "evaluated_rows":{"validation":len(val_labels)-WINDOW,"test":len(test_labels)-WINDOW},
              "injected_positive_rows":{"validation":int(val_labels.sum()),"test":int(test_labels.sum())},
              "model_options":MODEL_OPTIONS,"seeds":SEEDS,"thresholds":thresholds,
              "validation":val_report,"test":test_report,
              "model_sha256":hashlib.sha256(artifact.read_bytes()).hexdigest(),
              "environment":{"python":platform.python_version(),"numpy":np.__version__,
                             "pandas":pd.__version__,"sklearn":sklearn.__version__,"joblib":joblib.__version__},
              "runtime_seconds":round(time.perf_counter()-started,3),
              "disclaimer":"Synthetic fault interventions on actual building readings; not real fault labels."}
    (out/"metrics.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,help="Optional official ZIP; SHA-256 checked")
    parser.add_argument("--out",type=Path,default=Path("reproduced"), help="Fresh output directory (default: reproduced); existing directories are refused")
    args=parser.parse_args()
    print(json.dumps(run(args.archive,args.out),indent=2,allow_nan=False))
