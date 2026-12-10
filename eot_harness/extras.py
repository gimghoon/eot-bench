"""Extra reporting for a span set: uncertainty, failure breakdowns, binary-model behavior.

This module does not change any scoring definition. It rebuilds, per span, the
same fire times that ``metrics.compute_joint_policy_sweep`` uses, evaluates the
same policy grid, and then adds:

1. Turn-level bootstrap confidence intervals for the headline operating points,
   plus paired comparisons ("P(A better than B)") under shared resamples.
2. p90 EoT latency and turn-level cutoff rate at the representative operating
   point (the latency @ 5% cutoff policy).
3. For models whose scores are only 0/1, the model's own behavior without any
   policy sweep: hold cutoff rate, EoT latency, and EoT no-response rate.
4. Pause-length survival and, when a tag file is given, cutoff rate per pause tag.

Usage:

    python -m eot_harness.extras <span_set_dir> [--tags tags.parquet] [--n-boot 1000] [--pairs]

Writes ``<span_set_dir>/extras/extras.json`` and ``extras_report.md``.
"""

from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import (
    DEFAULT_ACTION_DELAYS,
    DEFAULT_MAX_HOLD_SPAN_DURATION,
    DEFAULT_MIN_HOLD_SPAN_DURATION,
    DEFAULT_THRESHOLDS,
    DEFAULT_TIMEOUTS,
    EPS,
    _prediction_rows_for_spans,
    official_score_table,
    span_table_from_predictions,
)

CUTOFF_BUDGETS = (0.02, 0.05, 0.10)
LATENCY_BUDGETS = (0.3, 0.6)
REPRESENTATIVE_KEY = "latency_at_5pct_cutoff"
PAUSE_BINS = ((0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 5.0))
VAD_RUN_ID = "vad_baseline"
VAD_DISPLAY_NAME = "VAD baseline"


def headline_keys() -> list[str]:
    keys = [f"latency_at_{_pct(b)}_cutoff" for b in CUTOFF_BUDGETS]
    keys += [f"cutoff_at_{int(round(b * 1000))}ms_latency" for b in LATENCY_BUDGETS]
    return keys


def _pct(budget: float) -> str:
    return f"{int(round(budget * 100))}pct"


# --------------------------------------------------------------------------- span outcomes
@dataclass
class ModelOutcomes:
    """Per-policy, per-span outcomes for one model (or the VAD baseline)."""

    run_id: str
    display_name: str
    score_mode: str  # "score_point" | "max" | "vad"
    score_point_s: float | None
    binary: bool
    # policy grid, one entry per policy row
    pol_threshold: np.ndarray
    pol_action_delay: np.ndarray
    pol_timeout: np.ndarray
    # outcomes
    cut: np.ndarray  # [P, H] bool, hold span cut off
    lat: np.ndarray  # [P, E] float, EoT latency
    detect: np.ndarray  # [P, E] bool, model fired before timeout
    # span metadata
    hold_id: np.ndarray  # [H] turn id
    hold_span_index: np.ndarray  # [H]
    hold_dur: np.ndarray  # [H]
    eot_id: np.ndarray  # [E]
    # raw fire time at p > 0.5 (binary behavior), inf if never
    hold_fire_half: np.ndarray = field(default_factory=lambda: np.zeros(0))
    eot_fire_half: np.ndarray = field(default_factory=lambda: np.zeros(0))
    eot_dur: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def cutoff_rate(self) -> np.ndarray:
        return self.cut.mean(axis=1)

    @property
    def mean_latency(self) -> np.ndarray:
        return self.lat.mean(axis=1)

    def policy(self, i: int) -> dict:
        th = self.pol_threshold[i]
        return {
            "threshold": None if math.isnan(th) else float(th),
            "action_delay": float(self.pol_action_delay[i]),
            "timeout": float(self.pol_timeout[i]),
            "cutoff_rate": float(self.cutoff_rate[i]),
            "mean_latency": float(self.mean_latency[i]),
            "timeout_rate": float(1.0 - self.detect[i].mean()),
        }


def _fire_times_score_point(scored: pd.DataFrame, thresholds: np.ndarray) -> np.ndarray:
    """[T, N] fire time per threshold, as metrics._score_point_fire_times."""
    p = scored["p_eot"].to_numpy(dtype=float)
    score_time = scored["score_time"].fillna(np.inf).to_numpy(dtype=float)
    has_p = ~np.isnan(p)
    p_filled = np.where(has_p, p, -np.inf)
    fire = p_filled[None, :] > thresholds[:, None]
    return np.where(fire, score_time[None, :], np.inf)


def _fire_times_max(spans: pd.DataFrame, rows: pd.DataFrame, thresholds: np.ndarray) -> np.ndarray:
    """[T, N] first silence_dur with p > threshold, as metrics._first_crossing_times."""
    ordered = rows.sort_values(["id", "span_index", "silence_dur", "timestamp"], kind="stable")
    out = np.full((len(thresholds), len(spans)), np.inf)
    position = {key: i for i, key in enumerate(zip(spans["id"], spans["span_index"]))}
    for key, group in ordered.groupby(["id", "span_index"], sort=False):
        j = position.get(key)
        if j is None:
            continue
        p = group["p_eot"].to_numpy(dtype=float)
        p = np.where(np.isnan(p), -np.inf, p)
        running = np.maximum.accumulate(p)
        times = np.append(group["silence_dur"].to_numpy(dtype=float), np.inf)
        idx = np.searchsorted(running, thresholds, side="right")
        out[:, j] = times[idx]
    return out


def _policy_grid(thresholds: np.ndarray, action_delays: np.ndarray, timeouts: np.ndarray):
    rows = []
    for ti, th in enumerate(thresholds):
        for ad in action_delays:
            for to in timeouts:
                if to + EPS < ad:
                    continue
                rows.append((ti, th, ad, to))
    arr = np.asarray(rows, dtype=float)
    return arr[:, 0].astype(int), arr[:, 1], arr[:, 2], arr[:, 3]


def model_outcomes(
    predictions_df: pd.DataFrame,
    *,
    run_id: str,
    display_name: str,
    score_point_s: float | None,
    thresholds=None,
    action_delays=None,
    timeouts=None,
    min_hold_span_duration: float = DEFAULT_MIN_HOLD_SPAN_DURATION,
    max_hold_span_duration: float = DEFAULT_MAX_HOLD_SPAN_DURATION,
) -> ModelOutcomes:
    thresholds = np.sort(np.unique(np.asarray(DEFAULT_THRESHOLDS if thresholds is None else thresholds, float)))
    action_delays = np.sort(np.unique(np.asarray(DEFAULT_ACTION_DELAYS if action_delays is None else action_delays, float)))
    timeouts = np.sort(np.unique(np.asarray(DEFAULT_TIMEOUTS if timeouts is None else timeouts, float)))

    spans = span_table_from_predictions(
        predictions_df,
        min_hold_span_duration=min_hold_span_duration,
        max_hold_span_duration=max_hold_span_duration,
    )
    rows = _prediction_rows_for_spans(predictions_df, spans)
    if score_point_s is None:
        fire = _fire_times_max(spans, rows, thresholds)
        score_mode = "max"
        model_action_delays = action_delays
    else:
        scored = official_score_table(predictions_df, spans, score_point_s=score_point_s)
        fire = _fire_times_score_point(scored, thresholds)
        score_mode = "score_point"
        model_action_delays = action_delays[action_delays >= score_point_s - EPS]

    half = _fire_times_max(spans, rows, np.array([0.5]))[0]
    is_hold = (spans["label"] == "hold").to_numpy()
    th_idx, pol_th, pol_ad, pol_to = _policy_grid(thresholds, model_action_delays, timeouts)
    hold_dur = spans.loc[is_hold, "span_dur"].to_numpy(dtype=float)
    hold_fire = fire[:, is_hold][th_idx]  # [P, H]
    eot_fire = fire[:, ~is_hold][th_idx]  # [P, E]
    ad = pol_ad[:, None]
    to = pol_to[:, None]
    cut = (hold_dur[None, :] > to + EPS) | (np.isfinite(hold_fire) & (hold_dur[None, :] > np.maximum(ad, hold_fire) + EPS))
    eot_fire_time = np.maximum(ad, eot_fire)
    detect = np.isfinite(eot_fire) & (eot_fire_time <= to + EPS)
    lat = np.where(detect, eot_fire_time, to)

    p = predictions_df["p_eot"].dropna().to_numpy(dtype=float)
    binary = bool(p.size) and bool(np.isin(np.unique(p), [0.0, 1.0]).all())
    return ModelOutcomes(
        run_id=run_id,
        display_name=display_name,
        score_mode=score_mode,
        score_point_s=score_point_s,
        binary=binary,
        pol_threshold=pol_th,
        pol_action_delay=pol_ad,
        pol_timeout=pol_to,
        cut=cut,
        lat=lat,
        detect=detect,
        hold_id=spans.loc[is_hold, "id"].to_numpy(),
        hold_span_index=spans.loc[is_hold, "span_index"].to_numpy(),
        hold_dur=hold_dur,
        eot_id=spans.loc[~is_hold, "id"].to_numpy(),
        hold_fire_half=half[is_hold],
        eot_fire_half=half[~is_hold],
        eot_dur=spans.loc[~is_hold, "span_dur"].to_numpy(dtype=float),
    )


def vad_outcomes(reference: ModelOutcomes, *, action_delays=None, timeouts=None) -> ModelOutcomes:
    """VAD baseline on the same spans: fire at delay d in every span (metrics._vad_baseline_rows...)."""
    action_delays = np.asarray(DEFAULT_ACTION_DELAYS if action_delays is None else action_delays, float)
    timeouts = np.asarray(DEFAULT_TIMEOUTS if timeouts is None else timeouts, float)
    delays = np.sort(np.unique(np.concatenate([action_delays, timeouts])))
    d = delays[:, None]
    cut = reference.hold_dur[None, :] > d + EPS
    lat = np.broadcast_to(d, (len(delays), len(reference.eot_id))).astype(float)
    detect = np.ones_like(lat, dtype=bool)
    return ModelOutcomes(
        run_id=VAD_RUN_ID,
        display_name=VAD_DISPLAY_NAME,
        score_mode="vad",
        score_point_s=None,
        binary=False,
        pol_threshold=np.full(len(delays), np.nan),
        pol_action_delay=delays,
        pol_timeout=delays,
        cut=cut,
        lat=lat,
        detect=detect,
        hold_id=reference.hold_id,
        hold_span_index=reference.hold_span_index,
        hold_dur=reference.hold_dur,
        eot_id=reference.eot_id,
    )


# --------------------------------------------------------------------------- operating points
def select_policy(mo: ModelOutcomes, key: str) -> int | None:
    """Pick a policy index with the tie-breaks of metrics.get_pareto_operating_points."""
    cr, ml = mo.cutoff_rate, mo.mean_latency
    th = np.nan_to_num(mo.pol_threshold, nan=0.0)
    if key.startswith("latency_at_"):
        budget = float(key.split("_")[2].replace("pct", "")) / 100
        feas = np.flatnonzero(cr <= budget + EPS)
        sort_keys = (mo.pol_timeout[feas], mo.pol_action_delay[feas], -th[feas], cr[feas], ml[feas])
    else:
        budget = float(key.split("_")[2].replace("ms", "")) / 1000
        feas = np.flatnonzero(ml <= budget + EPS)
        sort_keys = (mo.pol_timeout[feas], mo.pol_action_delay[feas], -th[feas], ml[feas], cr[feas])
    if feas.size == 0:
        return None
    return int(feas[np.lexsort(sort_keys)[0]])


def headline_values(cr: np.ndarray, ml: np.ndarray) -> dict[str, np.ndarray]:
    """Headline metric values; cr/ml are [P] or [P, B]. NaN when no policy is feasible."""
    out = {}
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN slice = no feasible policy
        for b in CUTOFF_BUDGETS:
            out[f"latency_at_{_pct(b)}_cutoff"] = np.nanmin(np.where(cr <= b + EPS, ml, np.nan), axis=0)
        for b in LATENCY_BUDGETS:
            out[f"cutoff_at_{int(round(b * 1000))}ms_latency"] = np.nanmin(np.where(ml <= b + EPS, cr, np.nan), axis=0)
    return out


# --------------------------------------------------------------------------- bootstrap
class TurnResampler:
    """Multinomial turn weights shared by every model, so comparisons are paired."""

    def __init__(self, turn_ids: list[str], n_boot: int, seed: int):
        self.turn_ids = list(turn_ids)
        self.index = {t: i for i, t in enumerate(self.turn_ids)}
        rng = np.random.default_rng(seed)
        g = len(self.turn_ids)
        self.weights = rng.multinomial(g, np.full(g, 1.0 / g), size=n_boot).T.astype(np.float64)  # [G, B]

    def span_weights(self, ids: np.ndarray) -> np.ndarray:
        return self.weights[np.array([self.index[i] for i in ids], dtype=int)]  # [N, B]


def bootstrap_curves(mo: ModelOutcomes, rs: TurnResampler) -> tuple[np.ndarray, np.ndarray]:
    wh, we = rs.span_weights(mo.hold_id), rs.span_weights(mo.eot_id)
    with np.errstate(all="ignore"):
        cr = (mo.cut.astype(np.float64) @ wh) / wh.sum(axis=0)
        ml = (mo.lat.astype(np.float64) @ we) / we.sum(axis=0)
    return cr, ml  # [P, B]


def _ci(values: np.ndarray) -> dict:
    ok = values[np.isfinite(values)]
    return {
        "ci95": [float(np.percentile(ok, 2.5)), float(np.percentile(ok, 97.5))] if ok.size else None,
        "infeasible_frac": float(1.0 - ok.size / values.size) if values.size else None,
    }


def paired_probability(a: np.ndarray, b: np.ndarray) -> float:
    """P(a better than b) over shared resamples; lower is better, infeasible counts as worst, ties split."""
    a = np.where(np.isfinite(a), a, np.inf)
    b = np.where(np.isfinite(b), b, np.inf)
    return float(np.mean(a < b) + 0.5 * np.mean(a == b))


def _weighted_p90(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    out = np.empty(weights.shape[1])
    for k in range(weights.shape[1]):
        rep = np.repeat(values, weights[:, k].astype(int))
        out[k] = np.percentile(rep, 90) if rep.size else np.nan
    return out


# --------------------------------------------------------------------------- breakdowns
def operating_point_breakdown(mo: ModelOutcomes, i: int, rs: TurnResampler | None, tags: pd.DataFrame | None) -> dict:
    cut, lat = mo.cut[i], mo.lat[i]
    out: dict = {"policy": mo.policy(i)}

    p90 = float(np.percentile(lat, 90))
    turns = sorted(set(mo.hold_id) | set(mo.eot_id))
    cut_turns = {t for t, c in zip(mo.hold_id, cut) if c}
    turn_cut = np.array([t in cut_turns for t in turns], dtype=float)
    out["p90_latency"] = {"value": p90}
    out["turn_cutoff_rate"] = {"value": float(turn_cut.mean()), "n_turns": len(turns)}
    if rs is not None:
        out["p90_latency"].update(_ci(_weighted_p90(lat, rs.span_weights(mo.eot_id))))
        wt = rs.span_weights(np.array(turns))
        with np.errstate(all="ignore"):
            out["turn_cutoff_rate"].update(_ci((turn_cut @ wt) / wt.sum(axis=0)))

    survival = []
    for lo, hi in PAUSE_BINS:
        m = (mo.hold_dur >= lo - EPS) & (mo.hold_dur < hi - EPS if hi < DEFAULT_MAX_HOLD_SPAN_DURATION else mo.hold_dur <= hi + EPS)
        survival.append({"bin": f"{lo:g}-{hi:g}s", "n": int(m.sum()), "survival": float(1 - cut[m].mean()) if m.any() else None})
    out["pause_survival"] = survival

    if tags is not None:
        key = pd.DataFrame({"id": mo.hold_id, "span_index": mo.hold_span_index, "cut": cut})
        merged = key.merge(tags[["id", "span_index", "tag"]], on=["id", "span_index"], how="left")
        merged["tag"] = merged["tag"].fillna("untagged")
        out["by_tag"] = [
            {"tag": tag, "n": int(len(g)), "cutoff_rate": float(g["cut"].mean())}
            for tag, g in merged.groupby("tag", sort=True)
        ]
    return out


def binary_behavior(mo: ModelOutcomes) -> dict:
    """The model's own decision (first p > 0.5), with no action delay or timeout."""
    hold_cut = np.isfinite(mo.hold_fire_half) & (mo.hold_dur > mo.hold_fire_half + EPS)
    responded = np.isfinite(mo.eot_fire_half)
    lat = mo.eot_fire_half[responded]
    return {
        "hold_cutoff_rate": float(hold_cut.mean()),
        "eot_response_rate": float(responded.mean()),
        "eot_no_response_rate": float(1 - responded.mean()),
        "eot_mean_latency_responded": float(lat.mean()) if lat.size else None,
        "eot_p90_latency_responded": float(np.percentile(lat, 90)) if lat.size else None,
        "eot_tail_median_s": float(np.median(mo.eot_dur)),
        "n_hold": int(len(mo.hold_dur)),
        "n_eot": int(len(mo.eot_id)),
    }


# --------------------------------------------------------------------------- span-set driver
def discover_models(span_set_dir: Path) -> list[dict]:
    models = []
    for pred in sorted(span_set_dir.glob("*/predictions.parquet")):
        manifest_path = pred.parent / "manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        sp = manifest.get("score_point")
        models.append(
            {
                "run_id": pred.parent.name,
                "display_name": manifest.get("display_name") or pred.parent.name,
                "score_point_s": None if sp is None else float(sp),
                "predictions": pred,
            },
        )
    return models


def run_extras(
    span_set_dir: Path,
    *,
    tags_path: Path | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    pairs: bool = True,
) -> dict:
    span_set_dir = Path(span_set_dir)
    models = discover_models(span_set_dir)
    if not models:
        raise ValueError(f"no */predictions.parquet under {span_set_dir}")
    tags = pd.read_parquet(tags_path) if tags_path else None

    outcomes = []
    for m in models:
        df = pd.read_parquet(m["predictions"])
        outcomes.append(
            model_outcomes(df, run_id=m["run_id"], display_name=m["display_name"], score_point_s=m["score_point_s"]),
        )
    outcomes.append(vad_outcomes(outcomes[0]))

    turn_ids = sorted(set(outcomes[0].hold_id) | set(outcomes[0].eot_id))
    for mo in outcomes[1:]:
        if sorted(set(mo.hold_id) | set(mo.eot_id)) != turn_ids or len(mo.hold_dur) != len(outcomes[0].hold_dur):
            raise ValueError(f"{mo.run_id}: scored spans differ from {outcomes[0].run_id}; paired comparison needs one span set")
    rs = TurnResampler(turn_ids, n_boot, seed) if n_boot else None

    report: dict = {
        "span_set_dir": str(span_set_dir),
        "n_turns": len(turn_ids),
        "n_hold_spans": int(len(outcomes[0].hold_dur)),
        "n_eot_spans": int(len(outcomes[0].eot_id)),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "bootstrap_unit": "turn (id)",
        "selection_tie_breaks": "metrics.get_pareto_operating_points",
        "models": {},
    }
    boot_headline: dict[str, dict[str, np.ndarray]] = {}
    for mo in outcomes:
        point = headline_values(mo.cutoff_rate, mo.mean_latency)
        entry: dict = {
            "display_name": mo.display_name,
            "score_mode": mo.score_mode,
            "score_point_s": mo.score_point_s,
            "binary_scores": mo.binary,
            "headline": {},
        }
        if rs is not None:
            cr_b, ml_b = bootstrap_curves(mo, rs)
            boot_headline[mo.run_id] = headline_values(cr_b, ml_b)
        for key in headline_keys():
            i = select_policy(mo, key)
            item = {"value": None if i is None else float(point[key]), "policy": None if i is None else mo.policy(i)}
            if rs is not None:
                item.update(_ci(boot_headline[mo.run_id][key]))
            entry["headline"][key] = item
        rep_i = select_policy(mo, REPRESENTATIVE_KEY)
        if rep_i is not None:
            entry["representative"] = {"key": REPRESENTATIVE_KEY, **operating_point_breakdown(mo, rep_i, rs, tags)}
        if mo.binary:
            entry["binary_behavior"] = binary_behavior(mo)
        report["models"][mo.run_id] = entry

    if pairs and rs is not None:
        report["pairs"] = {
            key: {
                a: {b: paired_probability(boot_headline[a][key], boot_headline[b][key]) for b in boot_headline if b != a}
                for a in boot_headline
            }
            for key in headline_keys()
        }
    return report


# --------------------------------------------------------------------------- markdown
def _ms(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 1000:.0f}"


def _pc(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v * 100:.1f}%"


def _with_ci(item: dict, fmt) -> str:
    if item.get("value") is None:
        return "-"
    ci = item.get("ci95")
    text = fmt(item["value"])
    if ci:
        text += f" [{fmt(ci[0])}, {fmt(ci[1])}]"
    if item.get("infeasible_frac"):
        text += f" (불가 {item['infeasible_frac'] * 100:.0f}%)"
    return text


def render_markdown(report: dict) -> str:
    models = report["models"]
    order = sorted(
        models,
        key=lambda r: (models[r]["headline"][REPRESENTATIVE_KEY]["value"] is None, models[r]["headline"][REPRESENTATIVE_KEY]["value"] or 0),
    )
    lines = [
        "# eot-bench 추가 보고 (extras)",
        "",
        f"말차례 {report['n_turns']}개, 채점 hold {report['n_hold_spans']}개, eot {report['n_eot_spans']}개. "
        f"신뢰구간은 말차례 단위 bootstrap {report['n_boot']}회 (seed {report['seed']}). 점수 정의와 운영점 선택은 eot-bench와 같다.",
        "",
        "## 대표 지표와 95% 신뢰구간",
        "",
        "| 모델 | Lat@2% (ms) | Lat@5% (ms) | Lat@10% (ms) | FCR@300ms | FCR@600ms |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in order:
        h = models[r]["headline"]
        lines.append(
            f"| {models[r]['display_name']} | "
            + " | ".join(
                [
                    _with_ci(h["latency_at_2pct_cutoff"], _ms),
                    _with_ci(h["latency_at_5pct_cutoff"], _ms),
                    _with_ci(h["latency_at_10pct_cutoff"], _ms),
                    _with_ci(h["cutoff_at_300ms_latency"], _pc),
                    _with_ci(h["cutoff_at_600ms_latency"], _pc),
                ],
            )
            + " |",
        )

    lines += [
        "",
        "## 대표 운영점(Lat@5% 규칙)에서의 p90 지연과 말차례 단위 끊음",
        "",
        "| 모델 | 기준값 | 최소 대기 | 최대 대기 | p90 지연 (ms) | 말차례 단위 끊음 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for r in order:
        rep = models[r].get("representative")
        if not rep:
            continue
        pol = rep["policy"]
        th = "-" if pol["threshold"] is None else f"{pol['threshold']:.2f}"
        lines.append(
            f"| {models[r]['display_name']} | {th} | {pol['action_delay']:.1f}s | {pol['timeout']:.1f}s | "
            f"{_with_ci(rep['p90_latency'], _ms)} | {_with_ci(rep['turn_cutoff_rate'], _pc)} |",
        )

    first_rep = next((models[r]["representative"] for r in order if models[r].get("representative")), None)
    if first_rep:
        bins = [b["bin"] for b in first_rep["pause_survival"]]
        ns = [str(b["n"]) for b in first_rep["pause_survival"]]
        lines += [
            "",
            "## 쉼 길이별 생존율 (대표 운영점, 끊지 않고 기다린 비율)",
            "",
            "| 모델 | " + " | ".join(f"{b} (n={n})" for b, n in zip(bins, ns)) + " |",
            "| --- |" + " --- |" * len(bins),
        ]
        for r in order:
            rep = models[r].get("representative")
            if rep:
                lines.append(f"| {models[r]['display_name']} | " + " | ".join(_pc(b["survival"]) for b in rep["pause_survival"]) + " |")

    if first_rep and "by_tag" in first_rep:
        tag_names = [t["tag"] for t in first_rep["by_tag"]]
        tag_ns = [str(t["n"]) for t in first_rep["by_tag"]]
        lines += [
            "",
            "## 쉼 유형별 끊음 비율 (대표 운영점)",
            "",
            "| 모델 | " + " | ".join(f"{t} (n={n})" for t, n in zip(tag_names, tag_ns)) + " |",
            "| --- |" + " --- |" * len(tag_names),
        ]
        for r in order:
            rep = models[r].get("representative")
            if rep and "by_tag" in rep:
                by = {t["tag"]: t["cutoff_rate"] for t in rep["by_tag"]}
                lines.append(f"| {models[r]['display_name']} | " + " | ".join(_pc(by.get(t)) for t in tag_names) + " |")

    binary = [r for r in order if "binary_behavior" in models[r]]
    if binary:
        lines += [
            "",
            "## 0/1 판단 모델의 실제 행동 (판단 규칙 탐색 없음)",
            "",
            "모델이 처음 1을 낸 시각을 그대로 응답 시점으로 본다. 음성이 끝날 때까지 1이 없으면 응답 없음으로 센다.",
            "",
            "| 모델 | hold 끊음 | eot 응답 없음 | 응답한 eot 평균 지연 (ms) | 응답한 eot p90 지연 (ms) |",
            "| --- | --- | --- | --- | --- |",
        ]
        for r in binary:
            b = models[r]["binary_behavior"]
            lines.append(
                f"| {models[r]['display_name']} | {_pc(b['hold_cutoff_rate'])} | {_pc(b['eot_no_response_rate'])} | "
                f"{_ms(b['eot_mean_latency_responded'])} | {_ms(b['eot_p90_latency_responded'])} |",
            )
        tail = models[binary[0]]["binary_behavior"]["eot_tail_median_s"]
        lines += ["", f"주의: eot 뒤 음성 길이의 중앙값은 {tail:.2f}초다. 그보다 늦게 응답하는 모델은 응답 없음으로 잡힌다."]

    if "pairs" in report:
        key = REPRESENTATIVE_KEY
        names = [models[r]["display_name"] for r in order]
        lines += [
            "",
            "## 짝지은 비교: 행 모델이 열 모델보다 Lat@5%가 짧을 확률",
            "",
            "95% 이상 또는 5% 이하가 아니면 차이가 불확실하다.",
            "",
            "| | " + " | ".join(names) + " |",
            "| --- |" + " --- |" * len(names),
        ]
        for a in order:
            cells = []
            for b in order:
                cells.append("" if a == b else f"{report['pairs'][key][a][b] * 100:.0f}%")
            lines.append(f"| {models[a]['display_name']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_extras(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "extras.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "extras_report.md").write_text(render_markdown(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("span_set_dir", type=Path)
    ap.add_argument("--tags", type=Path, help="parquet with id, span_index, tag")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pairs", action="store_true", help="add paired comparisons")
    ap.add_argument("--out", type=Path, help="output dir (default: <span_set_dir>/extras)")
    args = ap.parse_args(argv)
    report = run_extras(args.span_set_dir, tags_path=args.tags, n_boot=args.n_boot, seed=args.seed, pairs=args.pairs)
    out = args.out or args.span_set_dir / "extras"
    write_extras(report, out)
    print(f"wrote {out / 'extras.json'} and {out / 'extras_report.md'}")


if __name__ == "__main__":
    main()
