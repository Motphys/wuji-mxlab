"""Manifest/controller/accounting tests: no simulator initialization or imports."""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/evaluation/pen_robustness.py"
spec = importlib.util.spec_from_file_location("pen_robustness", SCRIPT)
robust = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = robust
spec.loader.exec_module(robust)


def case(events=(), slide=0.0):
    return robust.PerturbationCase("case", "group/clip", "a" * 64, 101, slide, 0.0, events)


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    clip = SimpleNamespace(clip_id="group/clip", sha256="a" * 64, group_id="group")
    monkeypatch.setattr(robust, "discover_clips", lambda _: [clip])
    path = tmp_path / "manifest.json"
    raw = {
        "case_id": "case",
        "clip_id": "group/clip",
        "npz_sha256": "a" * 64,
        "seed": 101,
        "axial_slide_m": 0.0,
        "roll_deg": 0.0,
        "freeze_schedule": [],
    }

    def save(**updates):
        path.write_text(json.dumps({"schema": robust.SCHEMA, "cases": [{**raw, **updates}]}))
        return path

    return save


def test_manifest_valid_and_hash(manifest):
    assert robust.load_manifest(manifest())[0].group == "nominal"
    with pytest.raises(ValueError, match="hash"):
        robust.load_manifest(manifest(npz_sha256="b" * 64))


@pytest.mark.parametrize(
    "updates",
    [{"seed": True}, {"seed": -1}, {"axial_slide_m": float("nan")}, {"roll_deg": "10"}, {"freeze_schedule": None}],
)
def test_invalid_fields(manifest, updates):
    with pytest.raises(ValueError):
        robust.load_manifest(manifest(**updates))


def test_invalid_freeze_and_same_joint_overlap(manifest):
    event = {"start_step": 1, "duration_steps": 5, "joint_names": [robust.FREEZE_JOINTS[0]]}
    for bad in (
        {**event, "start_step": 0},
        {**event, "duration_steps": 0},
        {**event, "joint_names": ["unknown"]},
        {**event, "joint_names": [robust.FREEZE_JOINTS[0]] * 2},
    ):
        with pytest.raises(ValueError):
            robust.load_manifest(manifest(freeze_schedule=[bad]))
    with pytest.raises(ValueError, match="overlapping"):
        robust.load_manifest(manifest(freeze_schedule=[event, {**event, "start_step": 5}]))
    accepted = robust.load_manifest(manifest(freeze_schedule=[event, {**event, "start_step": 6}]))
    assert len(accepted[0].freeze_schedule) == 2


def test_generate_nominal_and_combined(manifest, tmp_path):
    payload = robust.generate_manifest(tmp_path / "generated.json", group="group")
    assert len(payload["cases"]) == 2
    cases = robust.load_manifest(tmp_path / "generated.json")
    assert [c.group for c in cases] == ["nominal", "combined"]
    nominal, combined = cases
    assert nominal.clip_id == combined.clip_id and nominal.seed == combined.seed
    assert (combined.axial_slide_m, combined.roll_deg) == (0.01, 10.0)
    assert combined.freeze_schedule == (robust.FreezeEvent(100, 5, robust.FREEZE_JOINTS),)


@pytest.mark.parametrize("slide", [0.0, 0.01])
def test_fixed_reset_bounds_preserve_rng_path(slide: float, tmp_path: Path) -> None:
    from test_pen_terms import reset_writes, setup

    from wuji_mxlab.tasks.pen_spin.mdp.events import reset_to_reference_state
    from wuji_mxlab.tasks.pen_spin.pen_spin_env_cfg import make_pen_cfg

    build, ctx = setup()
    cfg = make_pen_cfg().for_play()
    robust.configure_case(cfg, case(slide=slide), tmp_path / "recipe.json", None)
    writes = reset_writes()
    ctx.shared["disturbance_schedule"] = cfg.shared["disturbance_schedule"](replace(build, cfg=cfg))
    with torch.random.fork_rng(devices=[]):
        before = torch.random.get_rng_state()
        torch.rand(1, 2)
        after_pair = torch.random.get_rng_state()
        torch.random.set_rng_state(before)
        reset_to_reference_state(ctx, torch.tensor([1]), writes, cfg.events["reference"].params["offsets"])
        assert torch.equal(torch.random.get_rng_state(), after_pair)
    assert writes["position"][0, 0, 0].item() == pytest.approx(slide)


def test_freeze_duration_previous_targets_and_release():
    from test_pen_state import bind_action, build, runtime

    from wuji_mxlab.tasks.pen_spin.mdp.actions import SingleHandResidualEMAActionCfg
    from wuji_mxlab.tasks.pen_spin.mdp.commands import SingleHandTrackingCommandCfg
    from wuji_mxlab.tasks.pen_spin.tooling.clip_store import DATA_ROOT

    motion = SingleHandTrackingCommandCfg(recipe_path=str(DATA_ROOT / "recipe/01_single_axis.json"))(build(1))
    manager, term = bind_action(SingleHandResidualEMAActionCfg(mask_prob=0.0), build(1, {"motion": motion}))
    event = robust.FreezeEvent(1, 5, robust.FREEZE_JOINTS)
    controller = robust.FreezeController((event,))
    ctx = runtime(motion, n=1)
    rng_before = torch.random.get_rng_state()
    manager.process_actions(ctx, torch.zeros(1, 20))
    old = term.targets.clone()
    indices = [robust.JOINT_NAMES.index(n) for n in robust.FREEZE_JOINTS]
    for step in range(1, 6):
        controller.before_step(term, step)
        if step == 1:
            assert int(term.mask_remaining[0]) == 6
        manager.process_actions(ctx, torch.ones(1, 20))
        torch.testing.assert_close(term.targets[:, indices], old[:, indices])
    controller.before_step(term, 6)
    manager.process_actions(ctx, torch.ones(1, 20))
    assert not term.mask_active.any()
    assert not torch.equal(term.targets[:, indices], old[:, indices])
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    assert controller.applied_steps == 5
    assert controller.applied_joint_steps == 15
    assert controller.attempted_events == controller.applied_events == 1
    controller.clear(term)
    assert not term.mask_dofs.any()


def test_freeze_requires_valid_targets():
    state = SimpleNamespace(
        mask_active=torch.zeros(1, dtype=torch.bool),
        mask_remaining=torch.zeros(1, dtype=torch.long),
        mask_dofs=torch.zeros(1, 20, dtype=torch.bool),
        targets_valid=torch.zeros(1, dtype=torch.bool),
    )
    controller = robust.FreezeController((robust.FreezeEvent(1, 5, robust.FREEZE_JOINTS),))
    with pytest.raises(RuntimeError, match="valid"):
        controller.before_step(state, 1)


def test_failure_final_frame_precedence_and_fixed_partial_denominator():
    first, second = case(), robust.PerturbationCase("other", "group/clip", "a" * 64, 101, 0.0, 0.0, ())
    stats = robust.CaseStatistics(first)
    stats.record(0.01, 0.1, terminated=True, truncated=True, reference_end=True, frame=9)
    row = stats.result(robust.FreezeController(()), False)
    assert row["outcome"] == "failed"
    assert row["terminal_frame"] == 9 and row["steps"] == 1
    summary = robust.suite_summary((first, second), [row])
    assert not summary["run_complete"]
    assert summary["groups"]["nominal"]["planned"] == 2
    assert summary["groups"]["nominal"]["completion_rate"] == 0.0
    pending = robust.CaseStatistics(second).result(robust.FreezeController(()), False)
    assert not robust.suite_summary((first, second), [row, pending])["run_complete"]


def test_final_frame_success_and_timeout():
    stats = robust.CaseStatistics(case())
    stats.record(0.01, 0.1, terminated=False, truncated=True, reference_end=True, frame=9)
    assert stats.outcome == "completed"
    assert robust.suite_summary((stats.case,), [stats.result(robust.FreezeController(()), False)])["run_complete"]
    timeout = robust.CaseStatistics(case())
    timeout.record(0.01, 0.1, terminated=False, truncated=True, reference_end=False, frame=3)
    assert timeout.outcome == "timeout"


def test_errors_p95_and_nonfinite():
    summary = robust.error_summary([0.0, 10.0, float("nan")])
    assert summary["p95"] == 9.5
    assert summary["mean"] == 5.0
    assert summary["nonfinite_samples"] == 1
    assert robust.error_summary([])["mean"] is None


def test_recovery_accounting_is_not_survival():
    c = case((robust.FreezeEvent(1, 2, robust.FREEZE_JOINTS),))
    assert robust.recovery_summary(c, [0.01], [0.1])["status"] == "not_reached"
    assert robust.recovery_summary(c, [0.01] * 9, [0.1] * 9)["status"] == "not_disrupted"
    disrupted = [0.01, 0.1, 0.1] + [0.01] * 5
    assert robust.recovery_summary(c, disrupted, [0.1] * 8)["status"] == "recovered"
    partial = robust.recovery_summary(c, disrupted[:5], [0.1] * 5)
    assert partial["status"] == "censored" and partial["eligible"]
