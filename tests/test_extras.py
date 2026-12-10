from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eot_harness.extras import (
    TurnResampler,
    binary_behavior,
    bootstrap_curves,
    discover_models,
    headline_keys,
    headline_values,
    model_outcomes,
    paired_probability,
    run_extras,
    select_policy,
    vad_outcomes,
)
from eot_harness.metrics import compute_tradeoff, get_pareto_operating_points

ROOT = Path(__file__).resolve().parents[1]
KO_DIR = ROOT / "output" / "livekit__eot-bench-data__validation__min_silence_100ms" / "ko"


def _synthetic_predictions(seed: int = 0, n_turns: int = 40, binary: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_turns):
        tid = f"turn-{t}"
        n_hold = int(rng.integers(0, 3))
        durs = [float(np.round(rng.uniform(0.1, 2.5), 1)) for _ in range(n_hold)] + [float(np.round(rng.uniform(0.4, 3.0), 1))]
        start = 1.0
        for span_index, dur in enumerate(durs):
            label = "eot" if span_index == len(durs) - 1 else "hold"
            for k in range(int(round(dur / 0.1)) + 1):
                sd = round(k * 0.1, 1)
                base = 0.6 if label == "eot" else 0.3
                p = float(np.clip(base + 0.15 * sd + rng.normal(0, 0.2), 0, 1))
                if binary:
                    p = float(p > 0.7)
                rows.append(
                    {"id": tid, "span_index": span_index, "timestamp": round(start + sd, 3), "silence_dur": sd,
                     "p_eot": p, "label": label, "language": "xx"},
                )
            start += dur + 1.0
    return pd.DataFrame(rows)


def _compare_to_harness(df: pd.DataFrame, score_point_s):
    mo = model_outcomes(df, run_id="m", display_name="m", score_point_s=score_point_s)
    ref = compute_tradeoff(df, score_point_s=score_point_s)
    ref = ref[ref["policy_type"] == "model"]
    mine = pd.DataFrame(
        {"threshold": np.round(mo.pol_threshold, 2), "action_delay": np.round(mo.pol_action_delay, 2),
         "timeout": np.round(mo.pol_timeout, 2), "cr": mo.cutoff_rate, "ml": mo.mean_latency,
         "tr": 1 - mo.detect.mean(axis=1)},
    )
    ref = ref.assign(threshold=ref.threshold.round(2), action_delay=ref.action_delay.round(2), timeout=ref.timeout.round(2))
    joined = mine.merge(ref, on=["threshold", "action_delay", "timeout"], how="outer", indicator=True)
    assert (joined["_merge"] == "both").all()
    np.testing.assert_allclose(joined["cr"], joined["cutoff_rate"], atol=1e-12)
    np.testing.assert_allclose(joined["ml"], joined["mean_latency"], atol=1e-12)
    np.testing.assert_allclose(joined["tr"], joined["timeout_rate"], atol=1e-12)

    ref_m = ref.assign(model="m")
    ops = pd.concat(
        [get_pareto_operating_points(ref_m, "cutoff_rate", [0.02, 0.05, 0.10]),
         get_pareto_operating_points(ref_m, "mean_latency", [0.3, 0.6])],
        ignore_index=True,
    )
    values = headline_values(mo.cutoff_rate, mo.mean_latency)
    for key, (_, row) in zip(headline_keys(), ops.iterrows()):
        i = select_policy(mo, key)
        if not row["feasible"]:
            assert i is None and np.isnan(values[key])
            continue
        assert np.isclose(values[key], row["value"])
        assert np.isclose(mo.pol_threshold[i], row["threshold"])
        assert np.isclose(mo.pol_action_delay[i], row["action_delay"])
        assert np.isclose(mo.pol_timeout[i], row["timeout"])
    return mo


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_max_mode_matches_harness(seed):
    _compare_to_harness(_synthetic_predictions(seed), score_point_s=None)


@pytest.mark.parametrize("seed", [0, 1])
def test_score_point_mode_matches_harness(seed):
    _compare_to_harness(_synthetic_predictions(seed), score_point_s=0.2)


def test_vad_matches_harness():
    df = _synthetic_predictions(3)
    mo = model_outcomes(df, run_id="m", display_name="m", score_point_s=None)
    vad = vad_outcomes(mo)
    ref = compute_tradeoff(df)
    ref = ref[ref["policy_type"] == "vad"].sort_values("action_delay")
    np.testing.assert_allclose(vad.pol_action_delay, ref["action_delay"])
    np.testing.assert_allclose(vad.cutoff_rate, ref["cutoff_rate"], atol=1e-12)
    np.testing.assert_allclose(vad.mean_latency, ref["mean_latency"], atol=1e-12)


def test_bootstrap_ci_and_pairs():
    df = _synthetic_predictions(4, n_turns=60)
    mo = model_outcomes(df, run_id="a", display_name="a", score_point_s=None)
    turns = sorted(set(mo.hold_id) | set(mo.eot_id))
    rs = TurnResampler(turns, n_boot=200, seed=0)
    cr, ml = bootstrap_curves(mo, rs)
    assert cr.shape == (len(mo.pol_threshold), 200)
    boot = headline_values(cr, ml)
    point = headline_values(mo.cutoff_rate, mo.mean_latency)
    key = "latency_at_10pct_cutoff"
    ok = boot[key][np.isfinite(boot[key])]
    assert np.percentile(ok, 2.5) - 1e-9 <= point[key] <= np.percentile(ok, 97.5) + 1e-9
    # a model compared with itself is a coin flip; infeasible counts as worst
    assert paired_probability(boot[key], boot[key]) == pytest.approx(0.5)
    assert paired_probability(np.array([0.3, np.nan]), np.array([0.4, 0.4])) == pytest.approx(0.5)
    # same weights for every model: weights depend only on the turn list and seed
    rs2 = TurnResampler(turns, n_boot=200, seed=0)
    np.testing.assert_array_equal(rs.weights, rs2.weights)


def test_binary_behavior():
    rows = []
    # hold of 1.0 s: fires at 0.5 -> cut. hold of 0.3 s: never fires -> kept.
    for sd in np.round(np.arange(0, 1.01, 0.1), 1):
        rows.append({"id": "a", "span_index": 0, "timestamp": 1 + sd, "silence_dur": sd, "p_eot": float(sd >= 0.5), "label": "hold"})
    for sd in np.round(np.arange(0, 0.31, 0.1), 1):
        rows.append({"id": "a", "span_index": 1, "timestamp": 3 + sd, "silence_dur": sd, "p_eot": 0.0, "label": "hold"})
    # eot fires at 0.4; second eot never fires before audio ends
    for sd in np.round(np.arange(0, 1.01, 0.1), 1):
        rows.append({"id": "a", "span_index": 2, "timestamp": 5 + sd, "silence_dur": sd, "p_eot": float(sd >= 0.4), "label": "eot"})
    for sd in np.round(np.arange(0, 0.81, 0.1), 1):
        rows.append({"id": "b", "span_index": 0, "timestamp": 1 + sd, "silence_dur": sd, "p_eot": 0.0, "label": "eot"})
    mo = model_outcomes(pd.DataFrame(rows), run_id="bin", display_name="bin", score_point_s=None)
    assert mo.binary
    b = binary_behavior(mo)
    assert b["hold_cutoff_rate"] == pytest.approx(0.5)
    assert b["eot_no_response_rate"] == pytest.approx(0.5)
    assert b["eot_mean_latency_responded"] == pytest.approx(0.4)


def _load_tagger():
    spec = importlib.util.spec_from_file_location("tag_ko_pauses", ROOT / "scripts" / "tag_ko_pauses.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("word", "tag"),
    [
        (" 음", "filler"),
        ("어...", "filler"),
        (" 했는데", "connective_ending"),
        ("그러니까", "connective_ending"),
        ("있고", "connective_ending"),
        (" 감사합니다.", "final_ending"),
        ("했었는데요", "final_ending"),
        ("맞죠?", "final_ending"),
        ("575122요.", "number_spelling"),
        (" kt", "number_spelling"),
        ("광진구", "other"),
        (None, "other"),
    ],
)
def test_tag_rules(word, tag):
    assert _load_tagger().tag_word(word) == tag


def test_previous_word_uses_midpoint():
    tagger = _load_tagger()
    words = [{"start": 0.0, "end": 1.6, "word": " 아"}, {"start": 1.6, "end": 1.9, "word": " 근데"}]
    assert tagger.previous_word(words, 0.9)["word"] == " 아"
    assert tagger.previous_word(words, 0.5) is None


@pytest.mark.skipif(not KO_DIR.exists(), reason="Korean outputs not present")
def test_korean_outputs_match_saved_tradeoffs():
    for m in discover_models(KO_DIR):
        mo = model_outcomes(pd.read_parquet(m["predictions"]), run_id=m["run_id"], display_name=m["display_name"],
                            score_point_s=m["score_point_s"])
        saved = pd.read_parquet(KO_DIR / m["run_id"] / "metrics" / "tradeoff.parquet")
        saved = saved[saved["policy_type"] == "model"]
        mine = pd.DataFrame(
            {"threshold": np.round(mo.pol_threshold, 2), "action_delay": np.round(mo.pol_action_delay, 2),
             "timeout": np.round(mo.pol_timeout, 2), "cr": mo.cutoff_rate, "ml": mo.mean_latency},
        )
        saved = saved.assign(threshold=saved.threshold.round(2), action_delay=saved.action_delay.round(2),
                             timeout=saved.timeout.round(2))
        joined = mine.merge(saved, on=["threshold", "action_delay", "timeout"], how="outer", indicator=True)
        assert (joined["_merge"] == "both").all(), m["run_id"]
        np.testing.assert_allclose(joined["cr"], joined["cutoff_rate"], atol=1e-12, err_msg=m["run_id"])
        np.testing.assert_allclose(joined["ml"], joined["mean_latency"], atol=1e-12, err_msg=m["run_id"])


def test_run_extras_end_to_end(tmp_path):
    span_set = tmp_path / "span_set"
    for name, seed, sp, binary in [("model_a", 0, None, False), ("model_b", 0, 0.2, False), ("model_c", 0, None, True)]:
        d = span_set / name
        d.mkdir(parents=True)
        _synthetic_predictions(seed, binary=binary).to_parquet(d / "predictions.parquet", index=False)
        manifest = {"display_name": name.upper()}
        if sp is not None:
            manifest["score_point"] = sp
        (d / "manifest.json").write_text(json.dumps(manifest))
    report = run_extras(span_set, n_boot=50, pairs=True)
    assert set(report["models"]) == {"model_a", "model_b", "model_c", "vad_baseline"}
    assert report["models"]["model_c"]["binary_scores"] is True
    assert "binary_behavior" in report["models"]["model_c"]
    assert set(report["pairs"]) == set(headline_keys())
    for a, row in report["pairs"]["latency_at_5pct_cutoff"].items():
        for b, p in row.items():
            assert p + report["pairs"]["latency_at_5pct_cutoff"][b][a] == pytest.approx(1.0)
