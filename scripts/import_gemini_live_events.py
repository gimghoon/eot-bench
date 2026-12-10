"""Import Gemini Live runs recorded with speechend's tools/gemini_live_eot.py as a harness model run.

Those runs streamed each eot-bench turn into Gemini Live in real time, with the
same settings as `eot_harness.gemini_live_adapter` (16 kHz, 40 ms chunks, 5 s of
trailing silence, Korean agent prompt), and logged every server event. This
script turns the log into predictions.parquet / events.parquet / manifest.json
in the same layout `predict-streaming` writes, so no API call is repeated.

    python scripts/import_gemini_live_events.py \
        --events ext_dev.events.jsonl ext_test.events.jsonl \
        --dataset annotations.jsonl \
        --span-set-dir output/livekit__eot-bench-data__validation__min_silence_100ms/ko \
        --variant default --measured-on 2026-12-09
    python -m eot_harness compute-metrics --predictions <run_dir>/predictions.parquet --output-dir <run_dir>/metrics

--dataset: the eot-bench rows for the language (JSONL or parquet) with `id`
(or `turn_id`) and the full `silence_spans` list, so span indices match.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eot_harness import __version__  # noqa: E402
from eot_harness.gemini_live_adapter import (  # noqa: E402
    DEFAULT_CHUNK_MS,
    DEFAULT_GEMINI_LIVE_MODEL,
    DEFAULT_POST_AUDIO_WAIT_S,
    GeminiLiveAdapter,
    GeminiLiveSilence300Adapter,
    GeminiLiveSilence500Adapter,
    parse_audio_offset,
    scored_events,
)
from eot_harness.streaming_stt import build_event_prediction_rows  # noqa: E402

VARIANTS = {
    "default": ("eot_harness.gemini_live_adapter:GeminiLiveAdapter", GeminiLiveAdapter),
    "sil300": ("eot_harness.gemini_live_adapter:GeminiLiveSilence300Adapter", GeminiLiveSilence300Adapter),
    "sil500": ("eot_harness.gemini_live_adapter:GeminiLiveSilence500Adapter", GeminiLiveSilence500Adapter),
}


def convert_events(raw: list[dict]) -> list[dict]:
    """Old log format -> adapter event format."""
    out = []
    for e in raw:
        ev = e.get("ev", "")
        if ev.endswith("ACTIVITY_END"):
            out.append({"event": "ActivityEnd", "stream_time_s": e["t"], "audio_offset_s": parse_audio_offset(e.get("audio_offset"))})
        elif ev.endswith("ACTIVITY_START"):
            out.append({"event": "ActivityStart", "stream_time_s": e["t"], "audio_offset_s": parse_audio_offset(e.get("audio_offset"))})
        elif ev == "onset":
            out.append({"event": "ResponseOnset", "stream_time_s": e["t"]})
        elif ev in ("interrupted", "turn_complete"):
            out.append({"event": "Interrupted" if ev == "interrupted" else "TurnComplete", "stream_time_s": e["t"]})
    return out


def load_dataset_rows(path: Path) -> dict[str, dict]:
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = pd.read_parquet(path).to_dict("records")
    out = {}
    for r in rows:
        rid = str(r.get("id") or r.get("turn_id"))
        spans = [dict(s) for s in r["silence_spans"]]
        out[rid] = {"id": rid, "silence_spans": sorted(spans, key=lambda s: float(s["start"]))}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", type=Path, nargs="+", required=True)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--span-set-dir", type=Path, required=True)
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="default")
    ap.add_argument("--model", default=DEFAULT_GEMINI_LIVE_MODEL)
    ap.add_argument("--score-event", choices=["activity_end", "response_onset"], default="activity_end")
    ap.add_argument("--measured-on", required=True, help="date of the API run, e.g. 2026-12-09")
    ap.add_argument("--inference-interval", type=float, default=0.1)
    args = ap.parse_args()

    adapter_ref, cls = VARIANTS[args.variant]
    adapter = cls(model=args.model, score_event=args.score_event)
    span_set = pd.read_parquet(args.span_set_dir / "span_set.parquet")
    span_manifest = json.loads((args.span_set_dir / "span_set_manifest.json").read_text())
    language = str(span_set["language"].iloc[0])
    dataset = load_dataset_rows(args.dataset)

    logs = {}
    for path in args.events:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                logs[str(r["turn_id"])] = r
    ids = list(dict.fromkeys(span_set["id"].astype(str)))
    missing = [i for i in ids if i not in logs]
    if missing:
        raise SystemExit(f"{len(missing)} turns in the span set have no Gemini log, e.g. {missing[:5]}")

    prediction_rows, event_rows = [], []
    for rid in ids:
        raw = convert_events(logs[rid]["events"])
        rows = build_event_prediction_rows(dataset[rid], scored_events(raw, score_event=args.score_event),
                                           inference_interval=args.inference_interval)
        for row in rows:
            row["language"] = language
        prediction_rows.extend(rows)
        event_rows.extend({"id": rid, **e} for e in raw)

    preds = pd.DataFrame(prediction_rows)[["id", "language", "span_index", "timestamp", "silence_dur", "p_eot", "label"]]
    got = set(zip(preds["id"], preds["span_index"]))
    want = set(zip(span_set["id"].astype(str), span_set["span_index"]))
    if got != want:
        raise SystemExit(f"span keys differ from span_set.parquet: {len(got ^ want)} mismatches")

    slug = adapter_ref.rsplit(":", 1)[-1]
    import re

    slug = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", slug)).lower()
    suffix = adapter.adapter_id.rsplit("/", 1)[-1].replace("-", "_")
    run_id = f"{slug}__{suffix}"
    out = args.span_set_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    preds.to_parquet(out / "predictions.parquet", index=False)
    pd.DataFrame(event_rows).to_parquet(out / "events.parquet", index=False)
    manifest = {
        "harness_version": __version__,
        "span_set_id": span_manifest["span_set_id"],
        "model_run_id": run_id,
        "dataset": span_manifest["dataset"],
        "language": language,
        "adapter_id": adapter.adapter_id,
        "adapter": adapter_ref,
        "streaming": True,
        "inference_interval": args.inference_interval,
        "model": args.model,
        "chunk_ms": DEFAULT_CHUNK_MS,
        "post_audio_wait_s": DEFAULT_POST_AUDIO_WAIT_S,
        "silence_duration_ms": adapter.silence_duration_ms,
        "score_event": args.score_event,
        "display_name": adapter.display_name,
        "n_rows": len(preds),
        "n_spans": len(want),
        "n_scored_turns": len(ids),
        "n_event_rows": len(event_rows),
        "measured_on": args.measured_on,
        "imported_from": [p.name for p in args.events],
        "note": "Imported from a real-time run logged by speechend tools/gemini_live_eot.py; no API call was repeated.",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}: {len(preds)} prediction rows, {len(event_rows)} events, {len(ids)} turns")


if __name__ == "__main__":
    main()
