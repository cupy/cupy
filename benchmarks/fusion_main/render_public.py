"""Render comparable public fusion measurements as Markdown and CSV."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import statistics


ROOT = Path(__file__).resolve().parent
STATUS = {
    "error": "error",
    "incorrect": "mismatch",
    "probe only": "probe only",
    "harness-error": "harness error",
}
SHORT_ROUTES = {
    "main legacy": "legacy",
    "main trace": "trace",
    "bytecode regions": "bytecode",
    "bytecode native ops": "native ops",
    "eager fallback": "eager fallback",
    "device loop": "device loop",
}


def read_pairs(path):
    cases = defaultdict(dict)
    environments = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        side = row["label"]
        if row.get("type") == "environment":
            environments[side] = row
            continue
        key = row["workload"], row["profile"]
        if side in cases[key]:
            raise ValueError(f"Duplicate warm row {key} / {side}")
        cases[key][side] = row
    assert set(environments) == {"main", "branch"}
    assert environments["main"]["device"] == environments["branch"]["device"]
    assert environments["main"]["gpu"] == environments["branch"]["gpu"]
    assert environments["main"]["accelerators"] == [1]
    assert environments["branch"]["accelerators"] == [1]
    for key, case in cases.items():
        assert set(case) == {"main", "branch"}, key
        main, branch = case["main"], case["branch"]
        assert main["status"] != "harness-error" != branch["status"], key
        for param in (
            "shape",
            "dtype",
            "layout",
            "variant_count",
            "input_bytes",
            "classification",
        ):
            assert main[param] == branch[param], (key, param)
    return cases, environments


def routes(row):
    if row["status"] != "ok":
        return STATUS[row["status"]]
    paths = (detail["route"] for detail in row["routes"])
    return " + ".join(dict.fromkeys(SHORT_ROUTES[path] for path in paths))


def get(row, group, metric):
    return row.get(group, {}).get(metric)


def fmt(number):
    return "—" if number is None else f"{number:,.2f}"


def metrics(row, report_latency):
    names = (
        ("submit_us", "event_us", "sync_us")
        if report_latency
        else ("event_us",)
    )
    if row["status"] != "ok":
        return "—"
    return " / ".join(fmt(get(row, "fused", metric)) for metric in names)


def ratio(main, branch, metric="event_us"):
    a, b = (get(row, "fused", metric) for row in (main, branch))
    return a / b if a is not None and b else None


def gbps(row):
    latency = get(row, "fused", "event_us")
    return row["input_bytes"] / (latency * 1000) if latency else None


def section(key, case):
    row = case["main"]
    if row["classification"] == "latency":
        return "latency"
    if row["input_bytes"] < 8 * 1024**2:
        return "cutovers"
    return "throughput"


def case_label(key, main):
    name, profile = key
    shape = " × ".join(f"{dim:,}" for dim in main["shape"])
    if name == "shape_alternating":
        count = main["shape"][0] * main["shape"][1]
        shape = f"{count // 64:,} × 64 ↔ {count // 512:,} × 512"
    suffix = f", {main['layout']}" if main["layout"] != "C" else ""
    variant_count = main["variant_count"]
    if variant_count > 1:
        suffix += f", {variant_count} variants"
    return [f"`{name}`", profile, f"{shape}, {main['dtype']}{suffix}"]


def mdrow(values):
    return "| " + " | ".join(values) + " |"


def warm_tables(cases):
    header = [
        "Workload",
        "Profile",
        "Primary input",
        "Main µs",
        "Branch µs",
        "Main / branch",
        "Main path",
        "Branch path",
    ]
    for group in ("latency", "throughput", "cutovers"):
        latency = group == "latency"
        rate_fields = (
            []
            if latency
            else [
                "Branch eager µs",
                "Branch input GB/s",
                "Graph main / branch µs",
            ]
        )
        titles = {
            "latency": "Small-input latency",
            "throughput": "Large-input throughput",
            "cutovers": "Intermediate sizes and scheduling cutovers",
        }
        yield f"## {titles[group]}"
        yield ""
        if latency:
            yield (
                "Timing cells show host submission / CUDA-event batch / "
                "synchronized single call. Speedup uses CUDA-event batch time."
            )
        else:
            yield (
                "CUDA-event time per call and logical input rate. Branch "
                "eager uses the same operations. Counting uses a vectorized "
                "reference."
            )
        yield ""
        yield mdrow(header + rate_fields)
        yield mdrow(["---"] * (len(header) + len(rate_fields)))
        for key, case in cases.items():
            if section(key, case) != group:
                continue
            a, b = case["main"], case["branch"]
            r = ratio(a, b)
            values = [
                *case_label(key, a),
                metrics(a, latency),
                metrics(b, latency),
                fmt(r) + "×" if r else "—",
                routes(a),
                routes(b),
            ]
            if not latency:
                values += [
                    fmt(get(b, "eager", "event_us")),
                    fmt(gbps(b)),
                    " / ".join(
                        fmt(get(row, "graph", "event_us")) for row in (a, b)
                    ),
                ]
            yield mdrow(values)
        yield ""


def read_cold(path):
    grouped = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row.get("type") != "environment":
            key = row["workload"], row["profile"], row["label"], row["phase"]
            grouped[key].append(row)
    return grouped


def cold_table(grouped):
    yield "## First-call latency"
    yield ""
    yield (
        "Median wall milliseconds of three fresh processes per cell. "
        "Empty and seeded refer to the CuPy disk cache; input setup already "
        "initialized CUDA. The seeded process uses the cache from its paired "
        "empty run. These are separate from the warm table."
    )
    yield ""
    yield mdrow(
        [
            "Workload",
            "Profile",
            "Main empty / seeded ms",
            "Branch empty / seeded ms",
            "Branch path",
        ]
    )
    yield mdrow(["---"] * 5)
    keys = dict.fromkeys(key[:2] for key in grouped)
    for key in keys:
        values = []
        for side in ("main", "branch"):
            result = []
            for phase in ("empty", "seeded"):
                rows = grouped[key + (side, phase)]
                assert len(rows) == 3, (key, side, phase, len(rows))
                samples = [
                    row["first_us"] / 1000
                    for row in rows
                    if row["status"] == "ok"
                ]
                result.append(
                    fmt(statistics.median(samples))
                    if samples
                    else STATUS[rows[0]["status"]]
                )
            values.append(" / ".join(result))
        yield mdrow(
            [
                f"`{key[0]}`",
                key[1],
                *values,
                routes(grouped[key + ("branch", "empty")][0]),
            ]
        )
    yield ""


def slim_reason(row):
    reason = row.get("reason", "")
    if not reason and row.get("routes"):
        reason = " | ".join(
            dict.fromkeys(
                v["reason"] for v in row["routes"] if v.get("reason")
            )
        )
    return reason


def outcomes(cases):
    yield "## Execution errors and eager fallbacks"
    yield ""
    seen = defaultdict(list)
    for key, pair in cases.items():
        for label, row in pair.items():
            reason = slim_reason(row)
            if reason:
                group = label, routes(row), key[0], reason.splitlines()[0]
                seen[group].append(key[1])
    for (side, path, name, reason), profiles in seen.items():
        sizes = ", ".join(profiles)
        yield f"- {side.capitalize()}, {path}, `{name}` ({sizes})"
        yield f"  {reason.replace(chr(96), chr(39))}"
    yield ""


def write_csv(path, cases):
    fields = [
        "workload",
        "profile",
        "classification",
        "shape",
        "dtype",
        "layout",
        "variant_count",
        "input_bytes",
        "batch_speedup",
        "sync_speedup",
    ]
    value_groups = {
        "fused": ("submit_us", "event_us", "sync_us"),
        "eager": ("submit_us", "event_us", "sync_us"),
        "graph": ("event_us", "kernels"),
    }
    extras = (
        "status",
        "route",
        "reason",
        "first_us",
        "input_gbps",
        "graph_error",
    )
    for side in ("main", "branch"):
        fields += [f"{side}_{name}" for name in extras]
        fields += [
            f"{side}_{group}_{field}"
            for group, members in value_groups.items()
            for field in members
        ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for (name, profile), pair in cases.items():
            a, b = pair["main"], pair["branch"]
            row = {
                key: a[key]
                for key in (
                    "classification",
                    "dtype",
                    "layout",
                    "variant_count",
                    "input_bytes",
                )
            }
            row.update(
                workload=name,
                profile=profile,
                shape="x".join(map(str, a["shape"])),
                batch_speedup=ratio(a, b),
                sync_speedup=ratio(a, b, "sync_us"),
            )
            for side, side_row in pair.items():
                row.update(
                    {f"{side}_{key}": side_row.get(key) for key in extras}
                )
                row[f"{side}_route"] = routes(side_row)
                row[f"{side}_reason"] = slim_reason(side_row)
                row[f"{side}_input_gbps"] = gbps(side_row)
                for group, members in value_groups.items():
                    row.update(
                        {
                            f"{side}_{group}_{field}": get(
                                side_row, group, field
                            )
                            for field in members
                        }
                    )
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--warm", type=Path, default=ROOT / "public_samples.jsonl"
    )
    parser.add_argument(
        "--cold", type=Path, default=ROOT / "public_cold.jsonl"
    )
    parser.add_argument(
        "--csv", type=Path, default=ROOT / "public_comparison.csv"
    )
    parser.add_argument("--report", type=Path)
    options = parser.parse_args()
    cases, env = read_pairs(options.warm)
    write_csv(options.csv, cases)
    counts = {
        side: Counter(routes(pair[side]) for pair in cases.values())
        for side in ("main", "branch")
    }
    lines = [
        "<!-- generated public fusion tables -->",
        f"The warm matrix contains {len(cases)} matched cases on "
        f"one {env['branch']['gpu']}.",
        "",
        *[
            f"**{side.capitalize()} routes.** "
            + ", ".join(
                f"{name} {number}" for name, number in count.most_common()
            )
            + "."
            for side, count in counts.items()
        ],
        "",
        *warm_tables(cases),
    ]
    if options.cold.exists():
        lines.extend(cold_table(read_cold(options.cold)))
    lines.extend(outcomes(cases))
    text = "\n".join(lines) + "\n"
    if options.report:
        options.report.write_text(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
