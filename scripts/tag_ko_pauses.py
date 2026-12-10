"""Tag Korean hold pauses by the word just before them (for eot_harness.extras --tags).

    python scripts/tag_ko_pauses.py --dataset ko.parquet \
        --span-set output/livekit__eot-bench-data__validation__min_silence_100ms/ko/span_set.parquet \
        --out output/livekit__eot-bench-data__validation__min_silence_100ms/ko/tags.parquet \
        --sample-csv tags_sample.csv --sample-per-tag 15

--dataset is the eot-bench data for one language, as parquet or JSONL, with
`id` (or `turn_id`), `words` and `silence_spans`. Spans are matched to the span
set by id and start time.

Rule (automatic, so a random sample should be checked by a person):
  * previous word = last word whose midpoint is before the pause start
    (Whisper word times often stretch into the pause);
  * filler            음, 어, 으음, 아, 에, 그, 저, 뭐 ...
  * number_spelling   digits or Latin letters (phone numbers, IDs, spelled e-mails)
  * connective_ending ...는데, ...고, ...서, ...면, ...지만, ...니까, ...면서 ...
  * final_ending      ...다, ...요, ...죠, ...까, ...니다, ...네
  * other             anything else (nouns, particles, numbers ...)
Checked in this order (so "575122요" is number_spelling and 니까 is connective even though it ends in 까).
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

FILLER_RE = re.compile(r"^(음+|으+음*|어+|아+|에+|그+|저+|뭐+|음음|어어)$")
CONNECTIVE_ENDINGS = ("는데", "은데", "근데", "지만", "니까", "면서", "다가", "려고", "도록", "거나", "든지", "고", "서", "면")
FINAL_ENDINGS = ("니다", "다", "요", "죠", "까", "네")
NUMBER_SPELLING_RE = re.compile(r"[0-9A-Za-z]")
PUNCT_RE = re.compile(r"[\s\.,\?!~…·\"'“”‘’\-]+")
START_TOL = 0.051


def normalize(word: str) -> str:
    return PUNCT_RE.sub("", word or "")


def tag_word(word: str | None) -> str:
    w = normalize(word or "")
    if not w:
        return "other"
    if FILLER_RE.match(w):
        return "filler"
    if NUMBER_SPELLING_RE.search(w):
        return "number_spelling"
    if w.endswith(CONNECTIVE_ENDINGS):
        return "connective_ending"
    if w.endswith(FINAL_ENDINGS):
        return "final_ending"
    return "other"


def previous_word(words: list[dict], start: float) -> dict | None:
    before = [w for w in words if (float(w["start"]) + float(w["end"])) / 2 < start]
    return before[-1] if before else None


def load_rows(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df = pd.read_parquet(path, columns=None)
    keep = [c for c in ("id", "turn_id", "words", "silence_spans") if c in df.columns]
    return df[keep].to_dict("records")


def _as_list(value) -> list[dict]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    return [dict(v) for v in value]


def build_tags(rows: list[dict], span_set: pd.DataFrame) -> pd.DataFrame:
    by_id = {}
    for r in rows:
        rid = r.get("id") or r.get("turn_id")
        by_id[rid] = (_as_list(r.get("words")), _as_list(r.get("silence_spans")))

    holds = span_set[span_set["label"] == "hold"]
    out = []
    missing = 0
    for s in holds.itertuples():
        words, _ = by_id.get(s.id, ([], []))
        if s.id not in by_id:
            missing += 1
        w = previous_word(words, float(s.start))
        straddles = any(float(x["start"]) < s.start - START_TOL and float(x["end"]) > s.end + START_TOL for x in words)
        out.append(
            {
                "id": s.id,
                "span_index": int(s.span_index),
                "start": float(s.start),
                "end": float(s.end),
                "duration": float(s.end - s.start),
                "prev_word": None if w is None else normalize(w["word"]),
                "prev_word_start": None if w is None else float(w["start"]),
                "prev_word_end": None if w is None else float(w["end"]),
                "word_straddles_pause": bool(straddles),
                "tag": tag_word(None if w is None else w["word"]),
            },
        )
    if missing:
        raise ValueError(f"{missing} hold spans have ids missing from the dataset file")
    return pd.DataFrame(out)


def check_alignment(rows: list[dict], span_set: pd.DataFrame) -> int:
    """Number of span-set spans whose start does not match the dataset's silence_spans."""
    starts = {}
    for r in rows:
        rid = r.get("id") or r.get("turn_id")
        starts[rid] = sorted(float(x["start"]) for x in _as_list(r.get("silence_spans")))
    bad = 0
    for s in span_set.itertuples():
        cand = starts.get(s.id, [])
        if not any(abs(c - s.start) <= START_TOL for c in cand):
            bad += 1
    return bad


def context(words: list[dict], start: float, end: float, n: int = 4) -> str:
    before = [normalize(w["word"]) for w in words if (float(w["start"]) + float(w["end"])) / 2 < start][-n:]
    after = [normalize(w["word"]) for w in words if (float(w["start"]) + float(w["end"])) / 2 >= start][:n]
    return " ".join(before) + f" [쉼 {end - start:.1f}s] " + " ".join(after)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--span-set", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-hold", type=float, default=0.2)
    ap.add_argument("--max-hold", type=float, default=5.0)
    ap.add_argument("--sample-csv", type=Path, help="stratified sample for a person to check")
    ap.add_argument("--sample-per-tag", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = load_rows(args.dataset)
    span_set = pd.read_parquet(args.span_set)
    bad = check_alignment(rows, span_set)
    if bad:
        raise SystemExit(f"{bad} spans in the span set do not match the dataset's silence_spans; wrong dataset revision?")
    tags = build_tags(rows, span_set)
    scored = tags[(tags["duration"] >= args.min_hold - 1e-9) & (tags["duration"] <= args.max_hold + 1e-9)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tags.to_parquet(args.out, index=False)
    print(f"wrote {args.out}: {len(tags)} hold spans ({len(scored)} scored)")
    print(scored["tag"].value_counts().to_string())
    print(f"previous word stretches across the pause: {int(scored['word_straddles_pause'].sum())} scored spans")

    if args.sample_csv:
        words_by_id = {(r.get("id") or r.get("turn_id")): _as_list(r.get("words")) for r in rows}
        parts = [g.sample(min(len(g), args.sample_per_tag), random_state=args.seed) for _, g in scored.groupby("tag")]
        sample = pd.concat(parts).sample(frac=1.0, random_state=args.seed)
        sample = sample.assign(
            context=[context(words_by_id[r.id], r.start, r.end) for r in sample.itertuples()],
            human_tag="",
            note="",
        )
        cols = ["id", "span_index", "start", "end", "prev_word", "context", "word_straddles_pause", "tag", "human_tag", "note"]
        sample[cols].to_csv(args.sample_csv, index=False, encoding="utf-8-sig")
        print(f"wrote {args.sample_csv}: {len(sample)} rows; fill human_tag, then compare with tag")


if __name__ == "__main__":
    main()
