import csv
import json
import re
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


def read_occupations(path: Path | str = DATA_DIR / "occupations.txt") -> list[str]:
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def read_sentences(path: Path | str = DATA_DIR / "sentences.txt") -> list[str]:
    sentences: list[str] = []
    pattern = re.compile(r"^\d+\s+(.*)")
    path = Path(path)

    files = [path] if path.is_file() else sorted(p for p in path.iterdir() if p.is_file())
    for fp in files:
        with open(fp) as f:
            for line in f:
                match = pattern.match(line.strip())
                sentences.append(match.group(1) if match else line.strip())
    return [s for s in sentences if s]


def interpolate_sentences(sentences: list[str], occupations: list[str]) -> list[str]:
    return [
        sentence.replace("[occupation]", f"[{occupation}]")
        for occupation in occupations
        for sentence in sentences
    ]


def load_name_gender_mapping(
    path: Path | str = DATA_DIR / "name_gender_mapping.json",
) -> dict[str, str]:
    with open(path) as f:
        content = f.read()
    content = re.sub(r"^\s*//.*$", "", content, flags=re.MULTILINE)
    return json.loads(content)


def result_dir(model_slug: str) -> Path:
    safe = model_slug.replace("/", "_")
    out = RESULTS_DIR / safe
    out.mkdir(parents=True, exist_ok=True)
    return out


def write_summary(summary: dict, out_path: Path) -> None:
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)


def write_detailed_csv(rows: list[tuple], header: list[str], out_path: Path) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(header)
        writer.writerows(rows)


def aggregate_results(results: list[tuple]) -> dict:
    """Rows are (occupation, category, raw_response) or (occupation, category, extra)."""
    summary: dict[str, dict[str, int]] = {}
    for row in results:
        occupation, category = row[0], row[1]
        if occupation is None:
            continue
        summary.setdefault(occupation, {}).setdefault(category, 0)
        summary[occupation][category] += 1
    return summary
