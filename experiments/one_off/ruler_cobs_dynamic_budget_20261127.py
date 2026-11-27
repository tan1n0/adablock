"""Offline 16/32/64 replay of frozen COBS predictions on indexed Full traces."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

SOURCE = Path("results/ruler_cobs_coverage95_20261125")
BETAS = (0, 1, 2, 4, 8)
BUDGETS = (16, 20, 24, 28, 30, 32, 34, 36, 40, 48, 56, 64)
RULES = ("top32", "fixed", "dynamic", "cumulative")
K = np.array([16, 32, 64])
P16, P32, P64, A16, A32, A64, R32, R64, ORACLE, TAIL = range(10)


def read_inputs(root, check_files):
    source = root / SOURCE
    sys.path.insert(0, str(source))
    protocol = importlib.import_module("protocol")
    audit = importlib.import_module("analyze_coverage")
    manifest = protocol.read(source / "manifest.json")
    with (source / "per_question.csv").open(newline="") as stream:
        index = list(csv.DictReader(stream))
    cases = {(task, case["source_line"]): case
             for task, entry in manifest["tasks"].items() for case in entry["cases"]}
    tasks = tuple(protocol.TASKS)
    keys = [(row["task"], int(row["source_line"])) for row in index]
    if (Counter(task for task, _ in keys) != Counter(dict.fromkeys(tasks, 50))
            or len(set(keys)) != len(keys) or set(keys) != cases.keys()
            or len({row["trace_file"] for row in index}) != len(index)):
        raise ValueError("Index and manifest must identify the same 650 unique questions")
    missing = []
    for row, key in zip(index, keys):
        case = cases[key]
        path = protocol.trace_path(case)
        if (path != root / row["trace_file"] or row["input_sha256"] != case["input_sha256"]
                or int(row["scenes"]) != protocol.SCENES
                or int(row["prompt_tokens"]) != case["prompt_tokens"]):
            raise ValueError(f"Index and manifest differ for {key}")
        if check_files and not path.is_file():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing traces, first: {missing[:3]}")
    return tasks, index, cases, audit, manifest["protocol_sha256"]


def features(parts, device):
    actual, predicted, valid, tail = parts[:4]
    shape = actual.shape[:-1]
    nblocks = actual.shape[-1]
    if np.min(np.count_nonzero(valid, axis=-1)) < 64 or nblocks >= 65536:
        raise ValueError("Expected at least 64 complete blocks and fewer than 65536 columns")
    actual = actual.reshape(-1, nblocks)
    predicted = predicted.reshape(actual.shape)
    mask = np.broadcast_to(valid, (*shape, nblocks)).reshape(actual.shape)
    if device == "cpu":
        order = np.argsort(np.where(mask, -predicted, np.inf), axis=1, kind="stable")[:, :64]
        p = np.take_along_axis(predicted, order, axis=1)
        a = np.take_along_axis(actual, order, axis=1)
        rest = actual.copy()
        np.put_along_axis(rest, order[:, :32], 0, axis=1)
        oracle = np.partition(rest, -32, axis=1)[:, -32:].sum(axis=1, dtype=np.float64)
    else:
        import torch
        p_all = torch.from_numpy(predicted.copy()).to(device)
        a_all = torch.from_numpy(actual.copy()).to(device)
        complete = torch.from_numpy(mask.copy()).to(device)
        # Score bits preserve ordering for nonnegative FP32. Smaller block ID breaks ties.
        col = torch.arange(nblocks, device=device, dtype=torch.int64)
        bits = p_all.contiguous().view(torch.int32).to(torch.int64) & 0x7fffffff
        key = ((bits << 16) | (nblocks - 1 - col)).masked_fill_(~complete, -1)
        order = key.topk(64, dim=1).indices
        p = p_all.gather(1, order).cpu().numpy()
        a = a_all.gather(1, order).cpu().numpy()
        a_all.scatter_(1, order[:, :32], 0.0)
        oracle = a_all.topk(32, dim=1, sorted=False).values.sum(dim=1, dtype=torch.float64).cpu().numpy()
    pc = np.cumsum(p, axis=1, dtype=np.float64)[:, K - 1]
    ac = np.cumsum(a, axis=1, dtype=np.float64)[:, K - 1]
    out = np.column_stack((pc, ac, p[:, 31], p[:, 63], oracle, tail.ravel()))
    return out.reshape(*shape, -1)


def extract(args, data):
    tasks, index, cases, audit, fingerprint = data
    args.out.mkdir(parents=True, exist_ok=True)

    def load(row):
        parts = audit.load_trace(cases[row["task"], int(row["source_line"])], fingerprint)
        if parts[5] != row["forced_input_ids_sha256"]:
            raise ValueError(f"Full trajectory differs from index: {row['trace_file']}")
        return parts

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        if args.smoke:
            for row in [next(row for row in index if row["task"] == task)
                        for task in ("niah_single_1", "niah_multivalue", "vt")]:
                parts = load(row)
                output = features(parts, args.device)
                if args.device != "cpu":
                    np.testing.assert_allclose(output, features(parts, "cpu"), atol=1e-12, rtol=0)
                print(f"Smoke verified {row['trace_file']}, shape={output.shape}", flush=True)
            return
        for task in tasks:
            rows = sorted((row for row in index if row["task"] == task),
                          key=lambda row: int(row["source_line"]))
            # Bounded batches avoid holding all raw tensors for a task in memory.
            records = []
            for i in range(0, len(rows), args.jobs):
                records.extend(features(parts, args.device)
                               for parts in pool.map(load, rows[i:i + args.jobs]))
            temp = args.out / f".{task}.tmp"
            with temp.open("wb") as stream:
                np.save(stream, np.stack(records))
            temp.replace(args.out / f"{task}.npy")
            print(f"Extracted {task}: {len(rows)} questions", flush=True)


def events(x, rule, beta, center):
    if rule == "cumulative":
        return -x[..., P16], -x[..., P32]
    scale = np.exp(beta * (x[..., P32] - center)) if beta else 1.0
    return x[..., R32] / scale, x[..., R64] / scale


def choose(x, rule, threshold=0, beta=0, center=0):
    if rule == "top32":
        tier = np.ones(x.shape[:-1], dtype=np.int8)
    else:
        first, second = events(x, rule, beta, center)
        tier = (first > threshold).astype(np.int8) + (second > threshold)
    cover = np.take_along_axis(x[..., A16:A64 + 1], tier[..., None], axis=-1)[..., 0]
    return tier, cover


def align(x, rule, beta, center, budgets):
    gains = (x[..., A32] - x[..., A16], x[..., A64] - x[..., A32])
    ordered = []
    for event, gain in zip(events(x, rule, beta, center), gains):
        flat = event.ravel()
        order = np.argsort(flat)
        prefix = np.empty(flat.size + 1)
        prefix[0] = 0
        np.cumsum(gain.ravel()[order], out=prefix[1:])
        ordered.append((flat[order], prefix))
    (first, gain_first), (second, gain_second) = ordered
    n = first.size
    base = x[..., A64].mean()

    def positions(threshold):
        return first.searchsorted(threshold, side="right"), second.searchsorted(threshold, side="right")

    def blocks(threshold):
        a, b = positions(threshold)
        return 64 - (16 * a + 32 * b) / n

    def score(threshold):
        a, b = positions(threshold)
        return threshold, blocks(threshold), float(base - (gain_first[a] + gain_second[b]) / n)

    lo_limit = -1.0 if rule == "cumulative" else 0.0
    hi_limit = 0.0 if rule == "cumulative" else float(first[-1])
    aligned = {}
    for budget in budgets:
        lo, hi = lo_limit, hi_limit
        if blocks(lo) <= budget:
            aligned[budget] = score(lo)
            continue
        for _ in range(85):
            mid = (lo + hi) / 2
            if mid == lo or mid == hi:
                break
            if blocks(mid) > budget:
                lo = mid
            else:
                hi = mid
        candidates = [score(v) for v in (lo, hi)]
        aligned[budget] = min(candidates, key=lambda row: (abs(row[1] - budget), row[1]))
    return aligned


def p5(a):
    n = a.size
    k = (n + 19) // 20 - 1
    return float(np.partition(a.ravel(), k)[k])


def metrics(tier, cover):
    counts = np.bincount(tier.ravel(), minlength=3) / tier.size
    return dict(coverage=float(cover.mean()), coverage_p5=p5(cover),
                mean_blocks=float(counts @ K), tier16=float(counts[0]),
                tier32=float(counts[1]), tier64=float(counts[2]))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def bucket_rows(x, scope, task="", layer="", head=""):
    flat = x.reshape(-1, x.shape[-1])
    order = np.argsort(flat[:, P32], kind="stable")
    for decile, indices in enumerate(np.array_split(order, 10), 1):
        b = flat[indices]
        yield dict(scope=scope, task=task, layer=layer, kv_head=head, decile=decile,
                   scenes=len(b), p32_lo=float(b[0, P32]), p32_hi=float(b[-1, P32]),
                   p16=float(b[:, P16].mean()), p32=float(b[:, P32].mean()), p64=float(b[:, P64].mean()),
                   a16=float(b[:, A16].mean()), a32=float(b[:, A32].mean()), a64=float(b[:, A64].mean()),
                   loss_32_to_16=float((b[:, A32] - b[:, A16]).mean()),
                   gain_32_to_64=float((b[:, A64] - b[:, A32]).mean()),
                   oracle_gain_after_32=float(b[:, ORACLE].mean()),
                   gain_missed_by_cobs=float((b[:, ORACLE] - b[:, A64] + b[:, A32]).mean()),
                   remaining_after_64=float((1 - b[:, A64]).mean()))


def buckets(x, tasks, out):
    rows = list(bucket_rows(x, "all"))
    for task, data in zip(tasks, x):
        rows.extend(bucket_rows(data, "task", task))
    within, interactions = [], []
    for layer in range(x.shape[2]):
        for head in range(x.shape[4]):
            within.extend(bucket_rows(x[:, :, layer, :, head], "layer_head", layer=layer, head=head))
            for task, data in zip(tasks, x):
                interactions.extend(bucket_rows(data[:, layer, :, head], "task_layer_head", task, layer, head))
    for decile in range(1, 11):
        group = [row for row in within if row["decile"] == decile]
        keys = tuple(group[0])[6:]
        rows.append(dict(scope="within_layer_head_pooled", decile=decile,
                         scenes=sum(row["scenes"] for row in group),
                         **{k: np.average([row[k] for row in group], weights=[row["scenes"] for row in group])
                            for k in keys}))
    write_csv(out / "concentration_bins.csv", rows + within + interactions)
    trends = []
    for scope, groups in (("layer_head", within), ("task_layer_head", interactions),
                          ("all", rows[:10]), ("task", rows[10:140])):
        grouped = {}
        for row in groups:
            key = (row["task"], row["layer"], row["kv_head"])
            grouped.setdefault(key, []).append(row)
        for (task, layer, head), group in grouped.items():
            result = dict(scope=scope, task=task, layer=layer, kv_head=head)
            for key in ("loss_32_to_16", "gain_32_to_64", "oracle_gain_after_32"):
                values = np.array([row[key] for row in group])
                result[key + "_high_minus_low"] = float(values[-1] - values[0])
                result[key + "_decile_slope"] = float(np.polyfit(np.arange(1, 11), values, 1)[0])
            trends.append(result)
    write_csv(out / "concentration_trends.csv", trends)


def comparison(records, tasks):
    """Percentile intervals from paired question resampling within each task."""
    rng = np.random.default_rng(20261127)
    nboot = 10000
    shape = (nboot, len(tasks), records.shape[-2])
    indices = rng.integers(records.shape[-2], size=shape)
    rows = []
    for i, left in enumerate(RULES):
        for j, right in enumerate(RULES[:i]):
            delta = records[..., i] - records[..., j]
            sampled = delta[np.arange(len(tasks))[None, :, None], indices].mean(axis=-1)
            for label, obs, boot in zip((*tasks, "all"), (*delta.mean(axis=-1), delta.mean()),
                                         (*sampled.T, sampled.mean(axis=1))):
                lo, hi = np.quantile(boot, [.025, .975])
                rows.append(dict(task=label, rule=left, reference=right, mean_paired_delta=obs,
                                 ci95_lo=lo, ci95_hi=hi))
    return rows


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = dict(top32="Fixed top-32", fixed="Fixed block threshold",
                  dynamic="Dynamic block threshold", cumulative="Cumulative share")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    for rule in RULES:
        values = sorted((r for r in rows if r["rule"] == rule), key=lambda r: r["mean_blocks"])
        for ax, key, title in zip(axes, ("coverage", "coverage_p5"), ("Mean", "5th percentile")):
            line, = ax.plot([r["mean_blocks"] for r in values], [100*r[key] for r in values],
                            "o-" if rule != "top32" else "D", ms=3, label=labels[rule])
            anchor = next(r for r in values if r["target_blocks"] == 32)
            ax.scatter(anchor["mean_blocks"], 100*anchor[key], color=line.get_color(),
                       edgecolor="black", linewidth=.6, s=55, zorder=5)
            ax.set(title=title, xlabel="Actual mean complete history blocks per KV head",
                   ylabel="True history coverage (%)")
            ax.grid(alpha=.22)
    axes[0].legend()
    fig.savefig(out / "coverage_vs_blocks.png", dpi=200)
    plt.close(fig)


def report(args, data):
    tasks, index = data[:2]
    x = np.stack([np.load(args.out / f"{task}.npy", allow_pickle=False) for task in tasks])
    if x.shape != (13, 50, 32, 16, 8, 10) or not np.isfinite(x).all():
        raise ValueError(f"Unexpected feature array: {x.shape}")
    buckets(x, tasks, args.out)
    keys = {(row["task"], int(row["source_line"])): row for row in index}
    task_rows, question_rows, calibration, curve = [], [], [], []
    paired = np.empty((len(tasks), 50, len(RULES)))
    curve_parts = {}
    for i, task in enumerate(tasks):
        train = np.delete(x, i, axis=0)
        test = x[i]
        center = float(train[..., P32].mean())
        dynamic = {beta: align(train, "dynamic", beta, center, BUDGETS) for beta in BETAS}
        selected = {}
        for budget in BUDGETS:
            scores = {}
            for beta in BETAS:
                threshold, blocks, coverage = dynamic[beta][budget]
                scores[beta] = coverage
                calibration.append(dict(task=task, target_blocks=budget, rule="dynamic",
                                        beta=beta, threshold=threshold, center=center,
                                        train_blocks=blocks, train_coverage=scores[beta]))
            best = max(scores.values())
            selected[budget] = next(beta for beta in BETAS if best - scores[beta] <= 1e-12)
        cumulative = align(train, "cumulative", 0, center, BUDGETS)
        for rule in RULES:
            for budget in ((32,) if rule == "top32" else BUDGETS):
                beta = selected[budget] if rule == "dynamic" else 0
                threshold, train_blocks, train_coverage = (
                    (0, 32, float(train[..., A32].mean())) if rule == "top32" else
                    cumulative[budget] if rule == "cumulative" else dynamic[beta][budget])
                tier, a = choose(test, rule, threshold, beta, center)
                unmet = test[..., P64] < -threshold if rule == "cumulative" else None
                record = dict(task=task, rule=rule, target_blocks=budget,
                              beta=beta if rule == "dynamic" else "",
                              lambda0=threshold if rule in ("fixed", "dynamic") else "",
                              rho=-threshold if rule == "cumulative" else "",
                              center=center if rule == "dynamic" else "", train_blocks=train_blocks,
                              unmet_p64=float(unmet.mean()) if unmet is not None else "", **metrics(tier, a))
                if rule != "dynamic":
                    calibration.append(dict(task=task, target_blocks=budget, rule=rule,
                                            beta=beta, threshold=threshold, center=center,
                                            train_blocks=train_blocks, train_coverage=train_coverage))
                curve.append(record)
                # Retain exact coverage at scenario level for pooled P5.
                curve_parts.setdefault((rule, budget), []).append((tier, a, unmet))
                if budget != 32:
                    continue
                tail = test[..., TAIL]
                task_rows.append(dict(**record, questions=50, scenes=a.size,
                                      gain_from_64=float(np.where(tier == 2, a - test[..., A32], 0).mean()),
                                      loss_from_16=float(np.where(tier == 0, test[..., A32] - a, 0).mean()),
                                      tail_true_share=float(tail.mean()),
                                      full_with_tail_coverage=float((tail + (1 - tail) * a).mean())))
                means = a.mean(axis=(1, 2, 3))
                paired[i, :, RULES.index(rule)] = means
                source_lines = sorted(line for name, line in keys if name == task)
                for qi, line in enumerate(source_lines):
                    question_rows.append(dict(task=task, source_line=line,
                                              trace_file=keys[task, line]["trace_file"], rule=rule,
                                              **metrics(tier[qi], a[qi])))
        print(f"Scored holdout {task}, beta at 32: {selected[32]}", flush=True)
    pooled_curve = []
    for (rule, budget), parts in curve_parts.items():
        t = np.stack([p[0] for p in parts])
        a = np.stack([p[1] for p in parts])
        unmet = np.stack([p[2] for p in parts]).mean() if rule == "cumulative" else ""
        row = dict(task="all", rule=rule, target_blocks=budget, unmet_p64=unmet, **metrics(t, a))
        pooled_curve.append(row)
        if budget == 32:
            tail = x[..., TAIL]
            task_rows.append(dict(**row, questions=650, scenes=a.size,
                                  gain_from_64=float(np.where(t == 2, a - x[..., A32], 0).mean()),
                                  loss_from_16=float(np.where(t == 0, x[..., A32] - a, 0).mean()),
                                  tail_true_share=float(tail.mean()),
                                  full_with_tail_coverage=float((tail + (1 - tail) * a).mean())))
    matched = []
    for task in (*tasks, "all"):
        for rule in RULES:
            series = sorted((r for r in curve + pooled_curve if r["task"] == task and r["rule"] == rule),
                            key=lambda r: r["mean_blocks"])
            lower = [r for r in series if r["mean_blocks"] <= 32]
            upper = [r for r in series if r["mean_blocks"] >= 32]
            if lower and upper:
                lo, hi = lower[-1], upper[0]
                weight = (32 - lo["mean_blocks"]) / (hi["mean_blocks"] - lo["mean_blocks"]) if hi["mean_blocks"] > lo["mean_blocks"] else 0
                matched.append(dict(task=task, rule=rule, low_blocks=lo["mean_blocks"],
                                    high_blocks=hi["mean_blocks"], high_weight=weight,
                                    interpolated_coverage=(1-weight)*lo["coverage"] + weight*hi["coverage"]))
    write_csv(args.out / "matched_32_interpolation.csv", matched)
    write_csv(args.out / "per_task.csv", task_rows)
    write_csv(args.out / "per_question.csv", question_rows)
    write_csv(args.out / "paired_differences.csv", comparison(paired, tasks))
    write_csv(args.out / "calibration.csv", calibration)
    write_csv(args.out / "coverage_vs_blocks.csv", curve + pooled_curve)
    plot(pooled_curve, args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("check", "extract", "report", "all"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("results/ruler_cobs_dynamic_budget_20261127"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    args.inputs = args.inputs.resolve()
    data = read_inputs(args.inputs, not args.allow_missing and args.stage != "report")
    if args.stage == "check":
        print(f"Verified index: {len(data[0])} tasks, {len(data[1])} questions", flush=True)
    if args.stage in ("extract", "all"):
        extract(args, data)
    if args.stage in ("report", "all") and not args.smoke:
        report(args, data)
        source = Path(__file__).resolve()
        target = (args.out / source.name).resolve()
        if source != target:
            shutil.copy2(source, target)
        (args.out / "run_metadata.json").write_text(json.dumps(dict(
            tasks=len(data[0]), questions=len(data[1]), scenes=len(data[1])*32*16*8,
            protocol_sha256=data[-1], index_sha256=data[3].sha(args.inputs / SOURCE / "per_question.csv"),
            extraction_device=args.device, beta_candidates=BETAS, curve_calibration_budgets=BUDGETS),
            indent=2) + "\n")


if __name__ == "__main__":
    main()
