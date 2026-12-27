"""Audit frozen SensorSentry aggregates, without data, scores, or models.

Consistency checks cannot establish authenticity, recover AP/delay observations,
or measure real-fault detection performance.
"""
import argparse
import json
import math
from datetime import datetime, timedelta
from pathlib import Path

FAULT_LENGTHS = {"spike": 1, "step": 12, "drift": 24, "stuck": 24}
METHODS = ("robust_mad", "cross_sensor_hgb")
SPLITS = ("validation", "test")
TOTAL_ROWS = 19735
WINDOW = 18
EVENTS_PER_KIND = 12
INTERVAL = timedelta(minutes=10)


def require(condition, label):
    if not condition:
        raise ValueError(label)


def number(value, label, low=0, high=1):
    require(type(value) in (int, float) and math.isfinite(value)
            and low <= value <= high, label)
    return value


def integer(value, label, low=0, high=TOTAL_ROWS):
    require(type(value) is int and low <= value <= high, label)
    return value


def same(actual, expected, label):
    number(actual, label, 0, TOTAL_ROWS)
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-10), label)


def points_from_rate(rate, count, label):
    n = number(rate, label) * count
    rounded = round(n)
    require(math.isclose(n, rounded, abs_tol=1e-8, rel_tol=0), label)
    return rounded


def reject_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate JSON key: " + key)
        result[key] = value
    return result


def check_aggregates(report):
    """Return reconstructed counts, or fail on inconsistent report fields."""
    try:
        require(type(report["window"]) is int and report["window"] == WINDOW, "window")
        events = EVENTS_PER_KIND * len(FAULT_LENGTHS)
        positive = EVENTS_PER_KIND * sum(FAULT_LENGTHS.values())
        integer(report["injected_events_per_split"], "events", events, events)
        boundaries = [0, TOTAL_ROWS * 60 // 100, TOTAL_ROWS * 80 // 100, TOTAL_ROWS]
        previous = None
        for i, split in enumerate(("train", *SPLITS)):
            data = report["data"][split]
            rows = boundaries[i + 1] - boundaries[i]
            integer(data["rows"], split + ".rows", rows, rows)
            first = datetime.strptime(data["first_timestamp"], "%Y-%m-%d %H:%M:%S")
            last = datetime.strptime(data["last_timestamp"], "%Y-%m-%d %H:%M:%S")
            require(last - first == INTERVAL * (rows - 1), split + ".duration")
            require(previous is None or first - previous == INTERVAL, split + ".continuity")
            previous = last
        result = {}
        for split in SPLITS:
            n = report["data"][split]["rows"] - WINDOW
            integer(report["evaluated_rows"][split], split + ".evaluated", n, n)
            integer(report["injected_positive_rows"][split], split + ".positives", positive, positive)
            negative = n - positive
            require(set(report[split]) == set(METHODS), split + ".methods")
            result[split] = {}
            for method in METHODS:
                label = split + "." + method
                m = report[split][method]
                require(set(m["by_type"]) == set(FAULT_LENGTHS), label + ".fault_types")
                tp = detected = 0
                for kind, length in FAULT_LENGTHS.items():
                    t = m["by_type"][kind]
                    path = label + "." + kind
                    integer(t["events"], path + ".events", EVENTS_PER_KIND, EVENTS_PER_KIND)
                    d = integer(t["detected"], path + ".detected", 0, EVENTS_PER_KIND)
                    same(t["event_recall"], d / EVENTS_PER_KIND, path + ".event_recall")
                    hits = points_from_rate(t["point_recall"], EVENTS_PER_KIND * length, path + ".point_recall")
                    require(d <= hits <= d * length, path + ".detected_points")
                    tp += hits
                    detected += d
                fp = integer(m["false_alerts"], label + ".false_alerts", 0, negative)
                fn, tn = positive - tp, negative - fp
                same(m["precision"], tp / (tp + fp) if tp + fp else 0, label + ".precision")
                same(m["recall"], tp / positive, label + ".recall")
                same(m["f1"], 2 * tp / (2 * tp + fp + fn), label + ".f1")
                same(m["false_alerts_per_144_negative"], 144 * fp / negative, label + ".normalized_false_alerts")
                same(m["event_recall"], detected / events, label + ".event_recall")
                number(m["average_precision"], label + ".average_precision")
                delay = m["median_detected_delay_minutes"]
                if detected == 0:
                    require(delay is None, label + ".delay_without_detection")
                else:
                    number(delay, label + ".delay", high=230)
                    # Median of integral 10-minute delays is a multiple of 5 minutes.
                    require(delay % 5 == 0 and (detected % 2 == 0 or delay % 10 == 0), label + ".delay_grid")
                result[split][method] = dict(tp=tp, fp=fp, fn=fn, tn=tn, detected_events=detected)
        return result
    except (TypeError, KeyError, AttributeError) as exc:
        raise ValueError("Malformed aggregate report: " + str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "results/metrics.json")
    args = parser.parse_args(argv)
    try:
        report = json.loads(args.report.read_text(), object_pairs_hook=reject_duplicate_keys)
        counts = check_aggregates(report)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Aggregate audit failed: {exc}\n")
    print(json.dumps(counts, indent=2))
    print("Aggregate consistency passed; no raw data, model, AP ranking, or delay observations verified.")


if __name__ == "__main__":
    main()
