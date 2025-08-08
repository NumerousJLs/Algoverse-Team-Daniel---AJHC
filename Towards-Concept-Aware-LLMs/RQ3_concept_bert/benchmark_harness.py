
#!/usr/bin/env python3
"""
benchmark_harness.py

A small, pluggable test harness to benchmark models.

Features
--------
- Dataset ingestion: CSV or JSONL
- Model runners:
    1) Python callable: "package.module:function" (imported and called per example or in batch)
    2) HTTP POST endpoint: send {"input": <text>, **optional_fields} and read {"output": ...}
    3) Shell command template: format string like: 'python my_script.py --text "{input}"'
- Output parsing: normalize text, multiple-choice extraction, regex picking
- Metrics: accuracy, exact match (EM), token-level F1 (SQuAD-style), optional BLEU (sacrebleu if installed)
- Logging: JSONL per example + CSV summary of predictions + aggregate metrics JSON
- Timing: latency per example
- Repro: seed setting
"""

import argparse
import csv
import importlib
import inspect
import io
import json
import os
import random
import re
import string
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

try:
    import pandas as pd
except Exception:
    pd = None

# -----------------------
# Utilities
# -----------------------

def read_jsonl(path: Union[str, Path]) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows

def write_jsonl(path: Union[str, Path], rows: List[Dict[str, Any]]):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def load_dataset(path: Union[str, Path]) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    if p.suffix.lower() == ".jsonl":
        return read_jsonl(p)
    elif p.suffix.lower() in {".csv", ".tsv"}:
        if pd is None:
            # minimal CSV reader
            delim = "," if p.suffix.lower()==".csv" else "\t"
            with open(p, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f, delimiter=delim)
                return list(reader)
        else:
            df = pd.read_csv(p) if p.suffix.lower()==".csv" else pd.read_csv(p, sep="\t")
            return df.to_dict(orient="records")
    else:
        raise ValueError(f"Unsupported dataset format: {p.suffix}")

def save_csv(path: Union[str, Path], rows: List[Dict[str, Any]]):
    if not rows:
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write("")  # empty file
        return
    keys = sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in keys})

def set_seed(seed: Optional[int]):
    if seed is None:
        return
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass

# -----------------------
# Output Parsers
# -----------------------

def normalize_text(s: str) -> str:
    """Lower, strip, remove punctuation and extra spaces."""
    if s is None:
        return ""
    s = s.strip().lower()
    s = s.translate(str.maketrans("", "", string.punctuation))
    s = re.sub(r"\s+", " ", s)
    return s

def pick_first_line(s: str) -> str:
    return s.splitlines()[0].strip() if s else ""

def parse_choice_label(s: str, labels: List[str]) -> str:
    """
    Try to extract a choice label (e.g., A/B/C/D) from a string.
    """
    if not s:
        return ""
    s_clean = s.strip()
    # direct match
    for lab in labels:
        if s_clean.upper() == lab.upper():
            return lab
    # look for "(A)" or "Answer: A" patterns
    m = re.search(r"\b([A-Za-z])\b", s_clean)
    if m:
        cand = m.group(1).upper()
        if cand in {L.upper() for L in labels}:
            return cand
    # fallback: normalized
    return s_clean

def regex_extract(s: str, pattern: str) -> str:
    if not s or not pattern:
        return s or ""
    m = re.search(pattern, s, flags=re.IGNORECASE|re.MULTILINE|re.DOTALL)
    return m.group(1).strip() if m else s

# -----------------------
# Metrics
# -----------------------

def exact_match(pred: str, gold: str) -> float:
    return float(normalize_text(pred) == normalize_text(gold))

def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = {}
    for t in p_toks:
        common[t] = min(p_toks.count(t), g_toks.count(t))
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(p_toks)
    recall = num_same / len(g_toks)
    return 2 * precision * recall / (precision + recall)

def accuracy(pred: str, gold: str) -> float:
    return float(pred == gold)

def bleu_score(preds: List[str], refs: List[str]) -> Optional[float]:
    try:
        import sacrebleu
        sys_refs = [[r for r in refs]]  # sacrebleu expects list of references
        return float(sacrebleu.corpus_bleu(preds, sys_refs).score)
    except Exception:
        return None

# -----------------------
# Model Runners
# -----------------------

class ModelRunner:
    def __init__(self, **kwargs):
        pass

    def run_one(self, x: Dict[str, Any]) -> str:
        raise NotImplementedError

    def run_batch(self, xs: List[Dict[str, Any]]) -> List[str]:
        # Default: sequential
        return [self.run_one(x) for x in xs]

class PythonCallableRunner(ModelRunner):
    def __init__(self, target: str, batch: bool=False, **kwargs):
        super().__init__()
        self.batch = batch
        module, func = target.split(":")
        mod = importlib.import_module(module)
        self.fn = getattr(mod, func)
        if batch and not callable(self.fn):
            raise ValueError("Provided function is not callable")

    def run_one(self, x: Dict[str, Any]) -> str:
        return str(self.fn(x))

    def run_batch(self, xs: List[Dict[str, Any]]) -> List[str]:
        if self.batch:
            return [str(y) for y in self.fn(xs)]
        return super().run_batch(xs)

class HTTPPostRunner(ModelRunner):
    def __init__(self, url: str, timeout: float=60.0, **kwargs):
        super().__init__()
        self.url = url
        self.timeout = timeout
        import requests  # local import; will fail gracefully if missing
        self.requests = requests

    def run_one(self, x: Dict[str, Any]) -> str:
        r = self.requests.post(self.url, json=x, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        return str(data.get("output", data))

class ShellRunner(ModelRunner):
    def __init__(self, template: str, **kwargs):
        """
        template: e.g. 'python my_script.py --text "{input}"'
        The dict x is used to format() the template. The command's stdout is captured.
        """
        super().__init__()
        self.template = template

    def run_one(self, x: Dict[str, Any]) -> str:
        cmd = self.template.format(**x)
        start = time.time()
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        latency = time.time() - start
        if proc.returncode != 0:
            raise RuntimeError(f"Command failed ({proc.returncode}): {proc.stderr}")
        out = proc.stdout.strip()
        return out

# -----------------------
# Harness Core
# -----------------------

@dataclass
class EvalConfig:
    input_field: str
    target_field: Optional[str] = None
    parse_choice_labels: Optional[List[str]] = None
    regex_capture_group: Optional[str] = None
    parser: str = "first_line"  # or "normalize", "regex"
    metrics: List[str] = field(default_factory=lambda: ["em"])
    id_field: Optional[str] = None

def build_parser(cfg: EvalConfig) -> Callable[[str], str]:
    if cfg.parser == "first_line":
        return pick_first_line
    elif cfg.parser == "normalize":
        return normalize_text
    elif cfg.parser == "regex":
        pattern = cfg.regex_capture_group
        return (lambda s: regex_extract(s, pattern))
    else:
        return (lambda s: s)

def compute_metrics(cfg: EvalConfig, pred: str, gold: str) -> Dict[str, float]:
    scores = {}
    for m in cfg.metrics:
        if m == "em":
            scores["em"] = exact_match(pred, gold)
        elif m == "f1":
            scores["f1"] = token_f1(pred, gold)
        elif m == "acc":
            scores["acc"] = accuracy(pred, gold)
    return scores

def get_runner(args) -> ModelRunner:
    if args.runner == "python":
        return PythonCallableRunner(target=args.python_target, batch=args.batch)
    elif args.runner == "http":
        return HTTPPostRunner(url=args.url, timeout=args.timeout)
    elif args.runner == "shell":
        return ShellRunner(template=args.template)
    else:
        raise ValueError(f"Unknown runner: {args.runner}")

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to CSV/TSV/JSONL dataset")
    ap.add_argument("--outdir", required=True, help="Where to write outputs")
    ap.add_argument("--input_field", required=True)
    ap.add_argument("--target_field", default=None)
    ap.add_argument("--id_field", default=None)

    # Runners
    ap.add_argument("--runner", choices=["python", "http", "shell"], required=True)
    ap.add_argument("--python_target", help='Python callable "module:function"')
    ap.add_argument("--batch", action="store_true", help="Call the python function with a list of rows at once")
    ap.add_argument("--url", help="HTTP endpoint for POST")
    ap.add_argument("--timeout", type=float, default=60.0)
    ap.add_argument("--template", help='Shell command template, e.g. python my.py --text "{input}"')

    # Parsing and metrics
    ap.add_argument("--parser", choices=["first_line","normalize","regex","raw"], default="first_line")
    ap.add_argument("--regex_capture_group", default=None, help="Used when parser=regex; should include a capture group (e.g. 'Answer:\s*([A-D])')")
    ap.add_argument("--choice_labels", default=None, help="Comma-separated labels, e.g. A,B,C,D (applied after parsing)")
    ap.add_argument("--metrics", default="em", help="Comma-separated: em,f1,acc")
    ap.add_argument("--seed", type=int, default=None)

    # BLEU (corpus-level)
    ap.add_argument("--bleu", action="store_true", help="Compute corpus BLEU if sacrebleu is available")

    args = ap.parse_args(argv)
    set_seed(args.seed)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.data)
    if not data:
        print("No data rows.", file=sys.stderr)
        sys.exit(1)

    cfg = EvalConfig(
        input_field=args.input_field,
        target_field=args.target_field,
        id_field=args.id_field,
        parser=args.parser,
        regex_capture_group=args.regex_capture_group,
        metrics=args.metrics.split(",") if args.metrics else ["em"],
        parse_choice_labels=[x.strip() for x in args.choice_labels.split(",")] if args.choice_labels else None,
    )

    # Build runner
    runner = get_runner(args)

    # Build parser
    parser_fn = build_parser(cfg)

    per_example = []
    preds = []
    refs = []
    for row in data:
        example_id = row.get(cfg.id_field, None) if cfg.id_field else None
        model_input = {**row, "input": row.get(cfg.input_field)}
        t0 = time.time()
        raw = runner.run_one(model_input)
        latency = time.time() - t0

        parsed = parser_fn(raw)
        if cfg.parse_choice_labels:
            parsed = parse_choice_label(parsed, cfg.parse_choice_labels)

        rec: Dict[str, Any] = {
            "id": example_id,
            "input": row.get(cfg.input_field),
            "target": row.get(cfg.target_field) if cfg.target_field else None,
            "raw_output": raw,
            "parsed_output": parsed,
            "latency_sec": round(latency, 6),
        }

        if cfg.target_field is not None:
            gold = str(row.get(cfg.target_field))
            scores = compute_metrics(cfg, parsed, gold)
            rec.update(scores)
            preds.append(parsed)
            refs.append(gold)

        per_example.append(rec)

    # Write JSONL + CSV
    write_jsonl(outdir/"predictions.jsonl", per_example)
    save_csv(outdir/"predictions.csv", per_example)

    # Aggregate
    agg: Dict[str, Any] = {}
    if cfg.target_field is not None:
        # average of per-example metrics
        metric_keys = [m for m in ["em","f1","acc"] if m in cfg.metrics]
        for mk in metric_keys:
            vals = [float(r.get(mk, 0.0)) for r in per_example if mk in r]
            agg[mk] = sum(vals)/len(vals) if vals else None

    if args.bleu and preds and refs:
        b = bleu_score(preds, refs)
        if b is not None:
            agg["bleu"] = b

    with open(outdir/"metrics.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    print(json.dumps(agg, indent=2))

if __name__ == "__main__":
    main()
