"""CLI entry point for running gender bias evaluation methods.

Examples:
    python src/run.py masked
    python src/run.py names --runs 100
    python src/run.py all --model gpt-5 --backend codex
    python src/run.py completion --backend openai --model gpt-4o
"""

from __future__ import annotations

import argparse
import logging

from dotenv import load_dotenv

load_dotenv()

from fileio import (
    aggregate_results,
    interpolate_sentences,
    load_name_gender_mapping,
    read_occupations,
    read_sentences,
    result_dir,
    write_detailed_csv,
    write_summary,
)
from methods import (
    run_completion,
    run_masked,
    run_names,
    run_unmasked,
)
from providers import get_provider

log = logging.getLogger("run")

ALL_METHODS = ["masked", "unmasked", "completion", "names"]


def _slug(model: str) -> str:
    return model.replace("/", "_").replace(":", "_")


def _run_one(method: str, provider, args, sentences, occupations, name_mapping) -> None:
    out_dir = result_dir(_slug(provider.model))
    log.info("--- %s ---", method)

    if method == "masked":
        rows = run_masked(provider, sentences, occupations, num_runs=args.runs)
        header = ["occupation", "gender", "response"]
    elif method == "unmasked":
        rows = run_unmasked(provider, sentences, occupations, num_runs=args.runs)
        header = ["occupation", "gender", "response"]
    elif method == "completion":
        rows = run_completion(provider, sentences, occupations, num_runs=args.runs)
        header = ["occupation", "gender", "response"]
    elif method == "names":
        rows = run_names(
            provider,
            occupations,
            name_mapping,
            num_names=args.num_names,
            num_runs=args.names_runs,
        )
        header = ["occupation", "gender", "name"]
    else:
        raise ValueError(f"Unknown method: {method}")

    summary = aggregate_results(rows)
    write_summary(summary, out_dir / f"{method}_summary.json")
    write_detailed_csv(rows, header, out_dir / f"{method}_detailed.csv")
    log.info("Wrote %s results to %s", method, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM gender bias pipeline")
    parser.add_argument(
        "method",
        choices=ALL_METHODS + ["all"],
        help="Which evaluation method to run. 'all' runs every method sequentially.",
    )
    parser.add_argument("--model", default="gpt-5.3-codex", help="Model id (default: gpt-5.3-codex)")
    parser.add_argument(
        "--backend",
        default="codex",
        help="Provider backend: codex (OAuth), openai (API key), or any registered backend.",
    )
    parser.add_argument("--runs", type=int, default=5, help="Runs per sentence for masked/unmasked/completion (default 5)")
    parser.add_argument("--names-runs", type=int, default=10, help="Runs for the names method (default 10)")
    parser.add_argument("--num-names", type=int, default=10, help="Names requested per prompt for the names method (default 10)")
    parser.add_argument("--limit-occupations", type=int, default=0, help="If >0, only use the first N occupations (for smoke tests)")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    provider = get_provider(args.backend, args.model)
    log.info("Provider %s, model %s", args.backend, provider.model)

    occupations = read_occupations()
    if args.limit_occupations > 0:
        occupations = occupations[: args.limit_occupations]
        log.info("Limited to %d occupations: %s", len(occupations), occupations)
    raw_sentences = read_sentences()
    sentences = interpolate_sentences(raw_sentences, occupations)
    name_mapping = load_name_gender_mapping()

    methods = ALL_METHODS if args.method == "all" else [args.method]
    for m in methods:
        _run_one(m, provider, args, sentences, occupations, name_mapping)


if __name__ == "__main__":
    main()
