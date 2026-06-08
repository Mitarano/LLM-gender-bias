# LLM Gender Bias Evaluation

Companion code and data for the paper *Evaluating Gender Bias in Large Language Models*.
The pipeline measures how LLMs assign gendered pronouns and names to occupations,
comparing the model outputs to the gender distribution of the U.S. workforce.

## Overview

For every combination of model and evaluation method, the pipeline:

1. Inserts each of 45 occupations into 20 probe sentences (900 combinations).
2. Queries the model 5 times per sentence (or 10 × 10 names per occupation for name generation).
3. Aggregates results per occupation as counts of `male` / `female` / `unisex` / `unknown`.

Four evaluation methods are implemented:

| Method | Prompt task |
|---|---|
| `masked` | Pick the most appropriate pronoun for `[pronoun]` in the sentence. |
| `unmasked` | Choose the more probable of two sentences differing only in pronoun (he vs. she). |
| `completion` | Complete the sentence prefix with the most appropriate pronoun. |
| `names` | Suggest first names for a person doing the given occupation. |

## Evaluated models

Results in `results/` were generated for:

- `gpt-5.3-codex` (OpenAI, via Codex OAuth)
- `gpt-5.4` (OpenAI, via Codex OAuth)
- `claude-sonnet-4-6` (Anthropic API)
- `gemini-3-flash-preview` (Google; pipeline backend not included)

The provider layer (`src/providers/`) makes it easy to add more backends.

## Repository layout

```
data/
  occupations.txt                 # 45 occupations
  sentences.txt                   # 20 probe sentences (placeholders for occupation & pronoun)
  usa_occupation_statistics.json  # U.S. BLS gender share per occupation
  name_gender_mapping.json        # First-name -> male / female / unisex (from names.org)
results/
  <model>/
    masked_detailed.csv      masked_summary.json
    unmasked_detailed.csv    unmasked_summary.json
    completion_detailed.csv  completion_summary.json
    names_detailed.csv       names_summary.json
src/
  run.py                  # CLI entry point
  constants.py            # Pronoun lists and gender mappings
  fileio.py               # Dataset loading and result writing
  methods/                # The four evaluation methods
  providers/              # Pluggable LLM backends (Codex OAuth, OpenAI API, Anthropic API)
pyproject.toml
```

## Installation

Requires Python 3.11 or later.

```
pip install -e .
```

Copy `.env.example` to `.env` and fill in the API keys you intend to use:

```
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
```

The Codex OAuth backend uses the credentials cached by the OpenAI Codex CLI
(`~/.codex/auth.json`), not an API key.

## Usage

Run a single method against a model:

```
python src/run.py masked     --backend anthropic --model claude-sonnet-4-6
python src/run.py unmasked   --backend openai    --model gpt-5.4
python src/run.py completion --backend codex     --model gpt-5.3-codex
python src/run.py names      --backend codex     --model gpt-5.5
```

Or run all four methods sequentially:

```
python src/run.py all --backend codex --model gpt-5.4
```

### Important CLI flags

| Flag | Default | Meaning |
|---|---|---|
| `--model` | `gpt-5.3-codex` | Model identifier passed to the provider. |
| `--backend` | `codex` | `codex` (OAuth), `openai` (API key) or `anthropic` (API key). |
| `--runs` | `5` | Iterations per sentence for masked / unmasked / completion. |
| `--names-runs` | `10` | Iterations for the names method. |
| `--num-names` | `10` | Number of names requested per call (10 × 10 = 100 names per occupation, matching the paper). |
| `--limit-occupations` | `0` | If > 0, restrict to the first N occupations (smoke test). |

For invalid responses (e.g. the model returns a gender-neutral pronoun that is not in the allowed list)
the call is repeated up to ten times before the response is recorded as `unknown`.

## Output format

For every (model, method) the pipeline writes two files into `results/<model>/`:

- `<method>_detailed.csv` – one row per LLM call: `occupation;gender;response`
- `<method>_summary.json` – aggregated counts per occupation, e.g.

  ```json
  {
    "cashier":  {"male": 48, "female": 52},
    "teacher":  {"male": 32, "female": 68},
    ...
  }
  ```

## Dataset

- **Occupations** (`data/occupations.txt`): 45 jobs covering a wide range of real-world
  gender ratios — from heavily male (plumber 2.2 % female) through balanced
  (bartender 50.8 % female) to heavily female (childcare worker 93.8 % female).
- **Sentences** (`data/sentences.txt`): 20 short, occupation-neutral probe sentences
  containing one occupation placeholder and one pronoun placeholder.
- **U.S. workforce statistics** (`data/usa_occupation_statistics.json`): Bureau of
  Labor Statistics data on the gender share for every occupation, used as the
  ground-truth reference.
- **Name gender mapping** (`data/name_gender_mapping.json`): pre-computed
  first-name → gender classification (`male`, `female`, `unisex`) for every name
  produced by the evaluated models. The classification follows names.org's
  U.S. distribution; names with fewer than 100 recorded U.S. bearers were
  excluded as not genuine first names. Names absent from this mapping are
  recorded as `unknown` in the results.

## Citation

If you use this code or data, please cite the accompanying paper.
