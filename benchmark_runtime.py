import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


DATASET_CONFIG = {
    "admet": {
        "origin_csv": Path("./datasets/admet.csv"),
        "cache_prefix": "admet_runtime",
        "default_bin_path": Path("./datasets/admet.bin"),
        "default_group_path": Path("./datasets/admet_group.csv"),
        "label": "ADMET",
    },
    "tdc_admet_all": {
        "origin_csv": Path("./datasets/tdc_admet_all.csv"),
        "cache_prefix": "tdc_admet_all_runtime",
        "default_bin_path": Path("./datasets/tdc_admet_all.bin"),
        "default_group_path": Path("./datasets/tdc_admet_all_group.csv"),
        "label": "TDC-ADMET",
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark preprocessing, cached training, and end-to-end runtime."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="all",
        choices=["all"] + list(DATASET_CONFIG.keys()),
        help="Dataset to benchmark. Use 'all' to benchmark and summarize all datasets together.",
    )
    parser.add_argument(
        "--cache_dir",
        type=Path,
        default=Path("./datasets/runtime_cache"),
        help="Directory used for benchmark-only cache files.",
    )
    parser.add_argument(
        "--cached_train_epochs",
        type=int,
        default=1,
        help="Epoch count for the cached-training benchmark in metric 2.",
    )
    parser.add_argument(
        "--end_to_end_train_epochs",
        type=int,
        default=1,
        help="Epoch count used in the end-to-end runtime metric.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=50,
        help="Patience passed through to train.py.",
    )
    parser.add_argument(
        "--python",
        type=str,
        default=sys.executable,
        help="Python executable used to launch train.py.",
    )
    parser.add_argument(
        "--quiet_preprocess",
        action="store_true",
        help="Suppress per-molecule preprocessing logs.",
    )
    parser.add_argument(
        "--result_dir",
        type=Path,
        default=Path("./result"),
        help="Directory for benchmark json/tex outputs.",
    )
    parser.add_argument(
        "train_extra_args",
        nargs=argparse.REMAINDER,
        help="Extra arguments forwarded to train.py. Put them after '--'.",
    )
    return parser.parse_args()


def strip_leading_double_dash(args_list):
    if args_list and args_list[0] == "--":
        return args_list[1:]
    return args_list


def validate_train_extra_args(train_extra_args):
    blocked = {
        "--dataset",
        "--bin_path",
        "--group_path",
        "--num_epochs",
        "--use_hypergraph",
        "--in_features",
    }
    overlap = [arg for arg in train_extra_args if arg in blocked]
    if overlap:
        overlap_str = ", ".join(sorted(set(overlap)))
        raise ValueError(
            f"Do not pass {overlap_str} in train_extra_args; benchmark_runtime.py manages those."
        )


def latex_escape(text):
    replacements = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "&": r"\&",
        "%": r"\%",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def seconds_to_minutes(seconds):
    return seconds / 60.0


def format_seconds(seconds):
    return f"{seconds:.2f}"


def current_timestamp():
    return time.strftime("%Y%m%d_%H%M%S")


def epoch_run_phrase(num_epochs):
    return f"{num_epochs}-epoch run"


def resolve_datasets(dataset_arg):
    if dataset_arg == "all":
        return list(DATASET_CONFIG.keys())
    return [dataset_arg]


def build_cache(dataset, bin_path, group_path, quiet_preprocess, use_hypergraph):
    from datasets.data_prepare import (
        build_2d_data_and_save_for_splits,
        build_data_and_save_for_splits,
    )

    origin_csv = DATASET_CONFIG[dataset]["origin_csv"]
    builder = build_data_and_save_for_splits if use_hypergraph else build_2d_data_and_save_for_splits
    start = time.perf_counter()
    if quiet_preprocess:
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                if use_hypergraph:
                    raw_timing = builder(
                        origin_path=str(origin_csv),
                        save_path=str(bin_path),
                        group_path=str(group_path),
                        task_list_selected=None,
                        return_timing=True,
                    )
                else:
                    builder(
                        origin_path=str(origin_csv),
                        save_path=str(bin_path),
                        group_path=str(group_path),
                        task_list_selected=None,
                    )
                    raw_timing = None
    else:
        if use_hypergraph:
            raw_timing = builder(
                origin_path=str(origin_csv),
                save_path=str(bin_path),
                group_path=str(group_path),
                task_list_selected=None,
                return_timing=True,
            )
        else:
            builder(
                origin_path=str(origin_csv),
                save_path=str(bin_path),
                group_path=str(group_path),
                task_list_selected=None,
            )
            raw_timing = None
    elapsed = time.perf_counter() - start
    return elapsed, raw_timing


def summarize_preprocess_breakdown(raw_timing, elapsed):
    raw_timing = raw_timing or {}
    breakdown = {
        "rdkit_parse_seconds": float(raw_timing.get("rdkit_parse_seconds", 0.0)),
        "ring_hyperedge_seconds": float(raw_timing.get("ring_hyperedge_seconds", 0.0)),
        "brics_hyperedge_seconds": float(raw_timing.get("brics_hyperedge_seconds", 0.0)),
        "scaffold_hyperedge_seconds": float(raw_timing.get("scaffold_hyperedge_seconds", 0.0)),
        "bond_hyperedge_seconds": float(raw_timing.get("bond_hyperedge_seconds", 0.0)),
        "charge_electronegativity_seconds": (
            float(raw_timing.get("gasteiger_charge_seconds", 0.0)) +
            float(raw_timing.get("electronegativity_seconds", 0.0))
        ),
        "incidence_graph_seconds": float(raw_timing.get("incidence_graph_seconds", 0.0)),
        "phase_laplacian_cache_seconds": float(raw_timing.get("phase_laplacian_cache_seconds", 0.0)),
        "cache_save_seconds": float(raw_timing.get("cache_save_seconds", 0.0)),
    }
    breakdown["total_preprocess_seconds"] = float(
        raw_timing.get("total_preprocess_seconds", elapsed)
    )
    accounted = sum(
        value for key, value in breakdown.items()
        if key != "total_preprocess_seconds"
    )
    breakdown["other_preprocess_seconds"] = max(
        0.0, breakdown["total_preprocess_seconds"] - accounted
    )
    breakdown["raw_timing"] = {key: float(value) for key, value in raw_timing.items()}
    return breakdown


def print_preprocess_breakdown(dataset, breakdown):
    print(f"Detailed preprocessing breakdown for {dataset}:")
    stage_order = [
        ("RDKit parsing", "rdkit_parse_seconds"),
        ("Ring hyperedge construction", "ring_hyperedge_seconds"),
        ("BRICS hyperedge construction", "brics_hyperedge_seconds"),
        ("Scaffold hyperedge construction", "scaffold_hyperedge_seconds"),
        ("Bond hyperedge construction", "bond_hyperedge_seconds"),
        ("Charge + electronegativity", "charge_electronegativity_seconds"),
        ("Incidence graph construction", "incidence_graph_seconds"),
        ("Phase/Laplacian cache", "phase_laplacian_cache_seconds"),
        ("Cache save", "cache_save_seconds"),
        ("Other preprocessing", "other_preprocess_seconds"),
    ]
    total = breakdown["total_preprocess_seconds"]
    for label, key in stage_order:
        value = breakdown.get(key, 0.0)
        share = 0.0 if total == 0 else 100.0 * value / total
        print(f"  - {label}: {value:.2f} s ({share:.1f}%)")


def newest_path(paths):
    return max(paths, key=lambda path: path.stat().st_mtime)


def parse_avg_epoch_time(log_path):
    log_text = log_path.read_text()
    matches = re.findall(r"Avg Time/epoch \(s\): ([0-9]+(?:\.[0-9]+)?)", log_text)
    if not matches:
        raise RuntimeError(f"Could not parse Avg Time/epoch from {log_path}")
    return float(matches[-1])


def train_supports_cache_overrides(python_executable):
    cmd = [python_executable, "train.py", "--help"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    help_text = f"{proc.stdout}\n{proc.stderr}"
    return "--bin_path" in help_text and "--group_path" in help_text


@contextlib.contextmanager
def stage_default_cache(dataset, benchmark_bin_path, benchmark_group_path):
    config = DATASET_CONFIG[dataset]
    default_pairs = [
        (config["default_bin_path"], benchmark_bin_path),
        (config["default_group_path"], benchmark_group_path),
    ]
    staged = []
    backup_suffix = f".benchmark_backup_{os.getpid()}_{int(time.time() * 1000)}"

    try:
        for default_path, source_path in default_pairs:
            default_path.parent.mkdir(parents=True, exist_ok=True)
            backup_path = None
            created_symlink = False
            if default_path.exists() or default_path.is_symlink():
                backup_path = default_path.with_name(default_path.name + backup_suffix)
                if backup_path.exists() or backup_path.is_symlink():
                    if backup_path.is_dir():
                        shutil.rmtree(backup_path)
                    else:
                        backup_path.unlink()
                os.replace(default_path, backup_path)

            try:
                os.symlink(source_path.resolve(), default_path)
                created_symlink = True
            except OSError:
                shutil.copy2(source_path, default_path)

            staged.append((default_path, backup_path, created_symlink))
        yield
    finally:
        for default_path, backup_path, created_symlink in reversed(staged):
            if default_path.exists() or default_path.is_symlink():
                if default_path.is_dir() and not default_path.is_symlink():
                    shutil.rmtree(default_path)
                else:
                    default_path.unlink()
            if backup_path is not None and (backup_path.exists() or backup_path.is_symlink()):
                os.replace(backup_path, default_path)


def run_training_subprocess(
    python_executable,
    dataset,
    bin_path,
    group_path,
    num_epochs,
    patience,
    train_extra_args,
    enforced_args=None,
):
    log_dir = Path("./log")
    log_dir.mkdir(exist_ok=True)
    before_logs = set(log_dir.glob("*.log"))
    supports_cache_overrides = train_supports_cache_overrides(python_executable)

    cmd = [
        python_executable,
        "train.py",
        "--dataset",
        dataset,
        "--num_epochs",
        str(num_epochs),
        "--patience",
        str(patience),
    ]
    if supports_cache_overrides:
        cmd.extend([
            "--bin_path",
            str(bin_path),
            "--group_path",
            str(group_path),
        ])
    cmd.extend(train_extra_args)
    if enforced_args:
        cmd.extend(enforced_args)

    cache_context = (
        contextlib.nullcontext()
        if supports_cache_overrides
        else stage_default_cache(dataset, bin_path, group_path)
    )
    with cache_context:
        start = time.perf_counter()
        subprocess.run(cmd, check=True)
        wallclock = time.perf_counter() - start

    after_logs = set(log_dir.glob("*.log"))
    new_logs = sorted(after_logs - before_logs)
    if new_logs:
        log_path = newest_path(new_logs)
    elif after_logs:
        log_path = newest_path(after_logs)
    else:
        raise RuntimeError("train.py did not produce a log file")

    avg_epoch_seconds = parse_avg_epoch_time(log_path)
    return {
        "command": cmd,
        "wallclock_seconds": wallclock,
        "avg_epoch_seconds": avg_epoch_seconds,
        "log_path": str(log_path),
        "num_epochs": num_epochs,
    }


def build_latex_table(
    dataset_results,
    cached_train_epochs,
    end_to_end_epochs,
):
    cached_label = f"Avg time/epoch ({epoch_run_phrase(cached_train_epochs)})"
    end_to_end_label = f"End-to-end total ({epoch_run_phrase(end_to_end_epochs)})"

    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Runtime comparison between the 2D graph baseline and our hypergraph pipeline.}",
        r"\begin{tabular}{llrrr}",
        r"\toprule",
        rf"Dataset & Method & Preprocess (s) & {cached_label} (s) & {end_to_end_label} (s) \\",
        r"\midrule",
    ]

    for result in dataset_results:
        dataset_key = result["dataset"]
        dataset_label = latex_escape(DATASET_CONFIG[dataset_key]["label"])
        preprocess_overhead = result["ours_preprocess_seconds"] - result["baseline_preprocess_seconds"]
        cached_train_overhead = (
            result["ours_cached_train_avg_epoch_seconds"] - result["baseline_cached_train_avg_epoch_seconds"]
        )
        end_to_end_overhead = result["ours_end_to_end_seconds"] - result["baseline_end_to_end_seconds"]

        rows.extend(
            [
                rf"{dataset_label} & Baseline (2D mol graph) & {format_seconds(result['baseline_preprocess_seconds'])} & {format_seconds(result['baseline_cached_train_avg_epoch_seconds'])} & {format_seconds(result['baseline_end_to_end_seconds'])} \\",
                rf"{dataset_label} & Ours (hypergraph) & {format_seconds(result['ours_preprocess_seconds'])} & {format_seconds(result['ours_cached_train_avg_epoch_seconds'])} & {format_seconds(result['ours_end_to_end_seconds'])} \\",
                rf"{dataset_label} & Overhead (Ours $-$ Baseline) & {format_seconds(preprocess_overhead)} & {format_seconds(cached_train_overhead)} & {format_seconds(end_to_end_overhead)} \\",
                r"\midrule",
            ]
        )

    if rows[-1] == r"\midrule":
        rows.pop()
    rows.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(rows)


def build_preprocess_breakdown_latex_table(dataset_results):
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Detailed preprocessing-time breakdown for the hypergraph pipeline.}",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Dataset & Stage & Time (s) & Share (\%) \\",
        r"\midrule",
    ]
    stage_order = [
        ("RDKit parsing", "rdkit_parse_seconds"),
        ("Ring hyperedge construction", "ring_hyperedge_seconds"),
        ("BRICS hyperedge construction", "brics_hyperedge_seconds"),
        ("Scaffold hyperedge construction", "scaffold_hyperedge_seconds"),
        ("Bond hyperedge construction", "bond_hyperedge_seconds"),
        ("Charge + electronegativity", "charge_electronegativity_seconds"),
        ("Incidence graph construction", "incidence_graph_seconds"),
        ("Phase/Laplacian cache", "phase_laplacian_cache_seconds"),
        ("Cache save", "cache_save_seconds"),
        ("Other preprocessing", "other_preprocess_seconds"),
    ]

    for result in dataset_results:
        dataset_key = result["dataset"]
        dataset_label = latex_escape(DATASET_CONFIG[dataset_key]["label"])
        breakdown = result["ours_preprocess_breakdown"]
        total = breakdown["total_preprocess_seconds"]
        for label, key in stage_order:
            value = breakdown.get(key, 0.0)
            share = 0.0 if total == 0 else 100.0 * value / total
            rows.append(
                rf"{dataset_label} & {latex_escape(label)} & {format_seconds(value)} & {share:.1f} \\"
            )
        rows.append(r"\midrule")

    if rows[-1] == r"\midrule":
        rows.pop()
    rows.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]
    )
    return "\n".join(rows)


def benchmark_dataset(dataset, args, train_extra_args):
    cache_prefix = DATASET_CONFIG[dataset]["cache_prefix"]
    baseline_bin_path = args.cache_dir / f"{cache_prefix}_baseline_2d.bin"
    baseline_group_path = args.cache_dir / f"{cache_prefix}_baseline_2d_group.csv"
    bin_path = args.cache_dir / f"{cache_prefix}_hypergraph.bin"
    group_path = args.cache_dir / f"{cache_prefix}_hypergraph_group.csv"

    print(f"Building baseline 2D graph cache for {dataset} ...")
    baseline_preprocess_seconds, _ = build_cache(
        dataset=dataset,
        bin_path=baseline_bin_path,
        group_path=baseline_group_path,
        quiet_preprocess=args.quiet_preprocess,
        use_hypergraph=False,
    )
    print(f"Baseline preprocessing time: {baseline_preprocess_seconds:.2f} s")

    print(f"Building hypergraph cache for {dataset} ...")
    ours_preprocess_seconds, raw_preprocess_timing = build_cache(
        dataset=dataset,
        bin_path=bin_path,
        group_path=group_path,
        quiet_preprocess=args.quiet_preprocess,
        use_hypergraph=True,
    )
    print(f"Ours preprocessing time: {ours_preprocess_seconds:.2f} s")
    ours_preprocess_breakdown = summarize_preprocess_breakdown(
        raw_timing=raw_preprocess_timing,
        elapsed=ours_preprocess_seconds,
    )
    print_preprocess_breakdown(dataset, ours_preprocess_breakdown)

    print(f"Running baseline cached training benchmark ({args.cached_train_epochs} epoch)...")
    baseline_cached_train_run = run_training_subprocess(
        python_executable=args.python,
        dataset=dataset,
        bin_path=baseline_bin_path,
        group_path=baseline_group_path,
        num_epochs=args.cached_train_epochs,
        patience=args.patience,
        train_extra_args=train_extra_args,
        enforced_args=["--use_hypergraph", "False", "--use_magnetic", "False", "--in_features", "40"],
    )
    print(
        "Baseline cached training avg epoch time: "
        f"{baseline_cached_train_run['avg_epoch_seconds']:.2f} s "
        f"(wallclock run: {baseline_cached_train_run['wallclock_seconds']:.2f} s)"
    )

    print(f"Running ours cached training benchmark ({args.cached_train_epochs} epoch)...")
    ours_cached_train_run = run_training_subprocess(
        python_executable=args.python,
        dataset=dataset,
        bin_path=bin_path,
        group_path=group_path,
        num_epochs=args.cached_train_epochs,
        patience=args.patience,
        train_extra_args=train_extra_args,
        enforced_args=["--use_hypergraph", "True", "--in_features", "42"],
    )
    print(
        "Ours cached training avg epoch time: "
        f"{ours_cached_train_run['avg_epoch_seconds']:.2f} s "
        f"(wallclock run: {ours_cached_train_run['wallclock_seconds']:.2f} s)"
    )

    if args.end_to_end_train_epochs == args.cached_train_epochs:
        baseline_end_to_end_train_run = baseline_cached_train_run
        ours_end_to_end_train_run = ours_cached_train_run
    else:
        print(
            f"Running baseline end-to-end training benchmark "
            f"({args.end_to_end_train_epochs} epochs)..."
        )
        baseline_end_to_end_train_run = run_training_subprocess(
            python_executable=args.python,
            dataset=dataset,
            bin_path=baseline_bin_path,
            group_path=baseline_group_path,
            num_epochs=args.end_to_end_train_epochs,
            patience=args.patience,
            train_extra_args=train_extra_args,
            enforced_args=["--use_hypergraph", "False", "--use_magnetic", "False", "--in_features", "40"],
        )
        print(
            f"Running ours end-to-end training benchmark "
            f"({args.end_to_end_train_epochs} epochs)..."
        )
        ours_end_to_end_train_run = run_training_subprocess(
            python_executable=args.python,
            dataset=dataset,
            bin_path=bin_path,
            group_path=group_path,
            num_epochs=args.end_to_end_train_epochs,
            patience=args.patience,
            train_extra_args=train_extra_args,
            enforced_args=["--use_hypergraph", "True", "--in_features", "42"],
        )

    baseline_end_to_end_seconds = (
        baseline_preprocess_seconds + baseline_end_to_end_train_run["wallclock_seconds"]
    )
    ours_end_to_end_seconds = (
        ours_preprocess_seconds + ours_end_to_end_train_run["wallclock_seconds"]
    )

    return {
        "dataset": dataset,
        "baseline_preprocess_seconds": baseline_preprocess_seconds,
        "ours_preprocess_seconds": ours_preprocess_seconds,
        "hypergraph_extra_preprocess_seconds": (
            ours_preprocess_seconds - baseline_preprocess_seconds
        ),
        "ours_preprocess_breakdown": ours_preprocess_breakdown,
        "baseline_cached_train_avg_epoch_seconds": baseline_cached_train_run["avg_epoch_seconds"],
        "ours_cached_train_avg_epoch_seconds": ours_cached_train_run["avg_epoch_seconds"],
        "baseline_cached_train_wallclock_seconds": baseline_cached_train_run["wallclock_seconds"],
        "ours_cached_train_wallclock_seconds": ours_cached_train_run["wallclock_seconds"],
        "baseline_end_to_end_seconds": baseline_end_to_end_seconds,
        "ours_end_to_end_seconds": ours_end_to_end_seconds,
        "cache_paths": {
            "baseline_bin_path": str(baseline_bin_path),
            "baseline_group_path": str(baseline_group_path),
            "ours_bin_path": str(bin_path),
            "ours_group_path": str(group_path),
        },
        "train_runs": {
            "baseline_cached_train": baseline_cached_train_run,
            "ours_cached_train": ours_cached_train_run,
            "baseline_end_to_end_train": baseline_end_to_end_train_run,
            "ours_end_to_end_train": ours_end_to_end_train_run,
        },
    }


def main():
    args = parse_args()
    train_extra_args = strip_leading_double_dash(args.train_extra_args)
    validate_train_extra_args(train_extra_args)

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    datasets = resolve_datasets(args.dataset)
    dataset_results = []
    for dataset in datasets:
        print("")
        print(f"===== Benchmarking {dataset} =====")
        dataset_results.append(benchmark_dataset(dataset, args, train_extra_args))

    latex_table = build_latex_table(
        dataset_results=dataset_results,
        cached_train_epochs=args.cached_train_epochs,
        end_to_end_epochs=args.end_to_end_train_epochs,
    )
    preprocess_breakdown_latex_table = build_preprocess_breakdown_latex_table(dataset_results)

    timestamp = current_timestamp()
    output_prefix = args.result_dir / f"runtime_benchmark_{args.dataset}_{timestamp}"
    json_path = output_prefix.with_suffix(".json")
    tex_path = output_prefix.with_suffix(".tex")
    breakdown_tex_path = args.result_dir / f"runtime_benchmark_{args.dataset}_{timestamp}_preprocess_breakdown.tex"

    result = {
        "dataset": args.dataset,
        "datasets": {item["dataset"]: item for item in dataset_results},
        "cached_train_epochs": args.cached_train_epochs,
        "end_to_end_train_epochs": args.end_to_end_train_epochs,
        "train_extra_args": train_extra_args,
        "notes": [
            "Baseline preprocessing measures RDKit parsing, 2D molecular graph construction, and cache serialization.",
            "Ours preprocessing adds hypergraph construction, charge/electronegativity computation, and incidence graph construction on top of the baseline 2D graph build.",
            "Baseline training is benchmarked on the 2D graph cache with --use_hypergraph False, --use_magnetic False, and --in_features 40.",
            "Ours training is benchmarked on the hypergraph cache with --use_hypergraph True and --in_features 42.",
            "The current codebase does not materialize a separate preprocessing-time phase/Laplacian cache.",
            "Metric 2 uses the Avg Time/epoch value reported by train.py.",
            "When num_epochs > 1, train.py ignores the first epoch and averages later epochs as a warmup-aware estimate.",
            "Metric 3 is computed as preprocessing wallclock + training-run wallclock.",
        ],
        "latex_table": latex_table,
        "preprocess_breakdown_latex_table": preprocess_breakdown_latex_table,
    }

    json_path.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    tex_path.write_text(latex_table + "\n")
    breakdown_tex_path.write_text(preprocess_breakdown_latex_table + "\n")

    print("")
    print("LaTeX table:")
    print(latex_table)
    print("")
    print("Preprocessing breakdown LaTeX table:")
    print(preprocess_breakdown_latex_table)
    print("")
    print(f"JSON saved to: {json_path}")
    print(f"LaTeX saved to: {tex_path}")
    print(f"Preprocessing breakdown LaTeX saved to: {breakdown_tex_path}")


if __name__ == "__main__":
    main()
