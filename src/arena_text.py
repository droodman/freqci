"""Arena text leaderboard (style-controlled, overall) matched to ECI models: proof of concept.

Writes data/arena_text.csv: one Arena score per ECI model, with its CI and vote count.

Matching follows bench_scraper's ModelMatcher (external-src/bench-scraper): exact match on Epoch's
model-version ID or display name, then the raw names in its configs/mappings.yaml, copied to
data/bench_scraper_mappings.yaml (human mappings
for every leaderboard it scrapes, used here as aliases), then exact match after its
normalize_model_name. Matched versions map to ECI models through model_group in Epoch's
model_metadata.csv. Names those steps miss were reviewed by hand against fuzzy candidates
(output/arena/arena_text_unmatched.csv); the accepted ones are in MANUAL. Where an ECI model has several Arena
entries, the highest reasoning effort is kept, as Epoch does for other benchmarks.
"""

import io
import json
import re
import time
import urllib.parse
import urllib.request
import zipfile
import sys
from pathlib import Path

import pandas as pd
import yaml
# Where this code is. Run as a script: __file__. Run interactively (e.g. Shift+Enter in VS Code): the Interactive
# Window sets __vsc_ipynb_file__; the Python terminal sets neither, so src/ is looked for in the working directory,
# in its src/, or in src/ one folder down (e.g. freqci/src from the folder above the project).
_this = globals().get("__file__") or globals().get("__vsc_ipynb_file__")
_cwd = Path.cwd()
src = Path(_this).resolve().parent if _this else next(
    (p for p in [_cwd, _cwd / "src", *sorted(_cwd.glob("*/src"))] if (p / "eci_data.py").exists()), None)
if src is None:
    raise FileNotFoundError(f"cannot find this project's src/ from {_cwd}; change to the project folder first")
here = src.parent   # project root: data/ and output/
if str(src) not in sys.path:
    sys.path.insert(0, str(src))   # so the local modules (eci_data, fraclogit, ...) import however this is run


# copy of bench-scraper's configs/mappings.yaml (Epoch's bench-scraper repository), kept in data/
MAPPINGS = here / "data" / "bench_scraper_mappings.yaml"

# Arena name -> ECI model, from review of the names the automatic steps miss. Left out: fine-tunes
# by third parties (Tulu, Nemotron, SimPO, Hermes, ...), later point releases the ECI lacks, and
# previews of models that already have a final Arena entry. The last three are previews or betas
# of models with no other Arena entry.
MANUAL = {
    "Claude Opus 4.5 (High, 32K, 20251101)": "Claude Opus 4.5",
    "Claude Opus 4.5 (20251101)": "Claude Opus 4.5",
    "Claude Sonnet 4.5 (High, 32K, 20250929)": "Claude Sonnet 4.5",
    "Claude Sonnet 4.5 (20250929)": "Claude Sonnet 4.5",
    "Claude Opus 4.1 (Thinking 16K, 20250805)": "Claude Opus 4.1",
    "Claude Opus 4.1 (20250805)": "Claude Opus 4.1",
    "Claude Opus 4 (Thinking 16K, 20250514)": "Claude Opus 4",
    "Claude Sonnet 4 (Thinking 32K, 20250514)": "Claude Sonnet 4",
    "Claude Haiku 4.5 (20251001)": "Claude Haiku 4.5",
    "Claude 3.7 Sonnet (Thinking 32K, 20250219)": "Claude 3.7 Sonnet",
    "Claude 3.7 Sonnet (20250219)": "Claude 3.7 Sonnet",
    "Claude 3.5 Sonnet (20240620)": "Claude 3.5 Sonnet",
    "Claude 3.5 Sonnet (20241022)": "Claude 3.5 Sonnet (October 2024)",
    "Claude 3.5 Haiku (20241022)": "Claude 3.5 Haiku",
    "Kimi K2 Preview (0711)": "Kimi K2 (Jul 2025)",
    "Gemini 2.5 Flash-Lite Preview (Thinking, 06-17)": "Gemini 2.5 Flash-Lite (Jun 2025)",
    "Gemini Pro": "Gemini 1.0 Pro",
    "Grok 4 Fast (Non-Reasoning)": "Grok 4 Fast",
    "Mistral Medium 3 (2505)": "Mistral Medium 3",
    "Mistral Large 2 (2407)": "Mistral Large 2 (Jul 2024)",
    "Mistral Small 3.1 24B Instruct (2503)": "Mistral Small 3.1",
    "Mistral Small 24B Instruct (2501)": "Mistral Small 3",
    "Mistral 7B Instruct": "Mistral 7B v0.1",
    "Llama 3 70B Instruct": "Llama 3-70B",
    "Llama 3 8B Instruct": "Llama 3-8B",
    "Llama 3.1 405B Instruct (BF16)": "Llama 3.1-405B",
    "Gemma 2B IT": "Gemma 2B",
    "Gemma 7B IT": "Gemma 7B",
    "o1 (2024-12-17)": "o1",
    "Amazon Nova Pro 1.0": "Amazon Nova Pro",
    "Phi-3 Medium 4K Instruct": "phi-3-medium 14B",
    "GPT-4 Turbo Preview (1106)": "GPT-4 Turbo (Nov 2023)",
    "DeepSeek-V4.1-Flash-20260910 (Max)": "DeepSeek V4.1 Flash",
    "Falcon 180B Chat": "Falcon-180B",
    "NVIDIA-Nemotron-3-Ultra-550B-A55B (NVFP4)": "Nemotron 3 Ultra",
    "Vicuna 13B": "vicuna-13b-v1.1",
    "Command R+ (08-2024)": "Command R+",
    "MPT 7B Chat": "MPT-7B",
    "MPT 30B Chat": "MPT-30B",
    "Dolly 2.0 12B": "Dolly 2.0-12b",
    "Grok 3 Preview (02-24)": "Grok 3",
    "Grok 4.20 Beta (Reasoning, 0309)": "Grok 4.20",
    "Qwen3.7-Max-Preview": "Qwen3.7-Max",
}

# reasoning effort read from the Arena name; unlabelled entries rank between low and medium
EFFORT = [("non-thinking", 0), ("non-reasoning", 0), ("minimal", 0), ("instant", 0), ("max", 6), ("xhigh", 5),
          ("high", 4), ("thinking", 3), ("reasoning", 3), ("medium", 2), ("low", 1)]


def effort(name):
    s = name.lower()
    return next((rank for word, rank in EFFORT if word in s), 1.5)


def normalize_model_name(name):
    """bench_scraper.matching.matcher.normalize_model_name"""
    s = name.lower().strip()
    for prefix in ["openai/", "anthropic/", "google/", "deepseek/", "openrouter/", "fireworks_ai/", "vertex_ai/", "bedrock/", "together/"]:
        if s.startswith(prefix):
            s = s[len(prefix):]
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    s = s.replace("-", " ").replace("_", " ").replace("(", " ").replace(")", " ")
    s = re.sub(r"[^\w\s.]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def arena_latest(config="text_style_control", category="overall"):
    """Latest snapshot of one Arena leaderboard, via the Hugging Face dataset viewer (cached in data/)."""
    path = here / "data" / f"arena_{config}_latest.csv"
    if not path.exists():
        rows, offset, total = [], 0, None
        while total is None or offset < total:
            query = urllib.parse.urlencode({"dataset": "lmarena-ai/leaderboard-dataset", "config": config,
                                            "split": "latest", "offset": offset, "length": 100})
            for attempt in range(5):
                try:
                    with urllib.request.urlopen("https://datasets-server.huggingface.co/rows?" + query, timeout=60) as r:
                        page = json.load(r)
                    break
                except OSError:   # includes HTTP 429: the viewer rate-limits
                    if attempt == 4:
                        raise
                    time.sleep(15 * (attempt + 1))
            rows += [row["row"] for row in page["rows"]]
            total, offset = page["num_rows_total"], offset + 100
        pd.DataFrame(rows).to_csv(path, index=False)
    a = pd.read_csv(path)
    return a[a["category"] == category].reset_index(drop=True)


def model_metadata():
    path = here / "data" / "benchmark_data" / "model_metadata.csv"
    if not path.exists():
        with urllib.request.urlopen("https://epoch.ai/data/benchmark_data.zip", timeout=120) as r:
            path.write_bytes(zipfile.ZipFile(io.BytesIO(r.read())).read("model_metadata.csv"))
    return pd.read_csv(path).drop_duplicates("model_version")


if __name__ == "__main__":
    eci_models = set(pd.read_csv(here / "data" / "eci_benchmarks.csv")["model"])
    mm = model_metadata()
    group = mm.set_index("model_version")["model_group"]

    exact = {}
    for version, display in zip(mm["model_version"], mm["display_name"]):
        exact.setdefault(str(version).lower(), set()).add(version)
        if isinstance(display, str):
            exact.setdefault(display.lower(), set()).add(version)
    alias = {}
    for mappings in yaml.safe_load(MAPPINGS.read_text(encoding="utf-8")).values():
        for raw, version in (mappings or {}).items():
            if isinstance(version, str) and not version.startswith("__"):   # skip/drop/defer markers
                alias.setdefault(str(raw).lower(), set()).add(version)
    normalized = {}
    for key, versions in list(exact.items()) + list(alias.items()):
        normalized.setdefault(normalize_model_name(key), set()).update(versions)

    def match(name):
        """(ECI model or None, how)"""
        if name in MANUAL:   # reviewed by hand, but the model may since have left the ECI sample
            return (MANUAL[name] if MANUAL[name] in eci_models else None), "manual"
        for how, lookup, key in (("exact", exact, name.lower()), ("mappings.yaml", alias, name.lower()),
                                 ("normalized", normalized, normalize_model_name(name))):
            if key in lookup:
                models = sorted({group.get(v) for v in lookup[key]} & eci_models)
                if len(models) > 1:   # e.g. DeepSeek-V3.2 vs DeepSeek-V3.2-Exp: keep the one named alike
                    models = [m for m in models if normalize_model_name(m) == normalize_model_name(name)]
                return (models[0] if len(models) == 1 else None), how
        return None, "unmatched"

    arena = arena_latest()
    arena[["model", "how"]] = [match(n) for n in arena["model_name"]]
    arena["effort"] = arena["model_name"].map(effort)
    print(arena["how"].value_counts().to_string())
    matched = arena.dropna(subset=["model"])
    # highest effort per ECI model; ties go to the entry with more votes
    best = matched.sort_values(["effort", "vote_count"], ascending=False).drop_duplicates("model")
    out = (best.rename(columns={"model_name": "arena_name"})
           [["model", "arena_name", "rating", "rating_lower", "rating_upper", "vote_count", "how", "leaderboard_publish_date"]]
           .sort_values("rating", ascending=False))
    out.to_csv(here / "data" / "arena_text.csv", index=False)
    print(f"{len(matched)} Arena entries matched; {len(out)} of {len(eci_models)} ECI models get a score "
          f"(snapshot {out['leaderboard_publish_date'].iloc[0]})")
