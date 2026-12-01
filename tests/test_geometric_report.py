import csv
import shutil

import pytest

from rechunk.artifacts import file_hash, write_json
from rechunk.geometric import report


def test_rebuild_is_portable_and_interruption_preserves_published_report(tmp_path, monkeypatch):
    stage = tmp_path / "run"
    ev = stage / "seeds/17/evaluate"
    write_json(
        stage / "plan.json",
        {
            "config": {
                "task": "pendulum_recovery",
                "scope": "development",
                "study": "test_fixture",
                "seeds": [17],
                "edit_radius": 16,
            }
        },
    )
    write_json(stage / "selection.json", {"B": 4, "status": "fixed_pendulum_horizon"})
    poses = [[0.4], [0.35], [0.25]]
    branch = dict(
        steps=[4, 5, 6],
        poses=poses,
        velocities=[[-0.1], [-0.5], [-1.0]],
        intended=[[1.0], [2.0]],
        applied=[[1.0], [2.0]],
    )
    trace = dict(
        start_step=4,
        target_step=6,
        expert=poses,
        branches={"unchanged": branch, "teacher": branch},
        predicted={"unchanged": poses, "teacher": poses},
        replan_steps=[4],
    )
    write_json(ev / "trace.json", trace)
    result = dict(endpoint_rms=0.1, follow_rms=0.2, predicted_endpoint_rms=0.09)
    audit = dict(
        seed=17,
        source_window_id="fixture",
        family="fm",
        method="continuation",
        model_kind="oracle",
        B=2,
        episode_id=1,
        physical_available=True,
        showcase=True,
        accepted=True,
        reasons=[],
        branches={"teacher": result, "unchanged": result},
        trace="trace.json",
    )
    rows = [
        dict(
            case_id=str(i),
            mode="closed_loop",
            bias=0,
            nominal_primary=i == 0,
            nominal_success=False,
            success=True,
            score=1.0,
            nominal_score=0.2,
            nominal_hold={"success": False, "recovery_steps": None},
            family="fm",
            condition="demo",
            model_kind="none",
            physical_available=True,
            exposure="nominal",
        )
        for i in range(3)
    ]
    write_json(ev / "evaluation.json", {"rollouts": rows, "audits": [audit]})
    index = report.build_report(stage)
    before = file_hash(index)
    copy = tmp_path / "copied"
    shutil.copytree(index.parent, copy)
    outcome = report.validate_report(copy)
    assert outcome["movies"] == 2 and outcome["figures"] >= 8
    edition = copy / "editions" / outcome["edition"]
    summaries = list(csv.DictReader((edition / "numbers/success-by-training-seed.csv").open()))
    assert (
        summaries[0]["cases"] == "1"
        and float(summaries[0]["success_rate"]) == 0
        and float(summaries[0]["mean_task_score"]) == 0.2
    )
    assert "report_source_sha256" in (edition / "manifest.json").read_text()

    def terminate(*args, **kwargs):
        raise RuntimeError("interrupted report renderer fixture")

    monkeypatch.setattr(report.fig, "teacher_figures", terminate)
    with pytest.raises(RuntimeError, match="interrupted report"):
        report.build_report(stage)
    assert file_hash(index) == before
    (edition / "figures/world-models.png").unlink()
    with pytest.raises(ValueError, match="nonportable gallery link"):
        report.validate_report(copy)


def test_between_seed_uncertainty_and_paired_differences():
    # Each trained policy is an inferential unit even if it supplies many repeated
    # matched physical trials. Seed 89's unavailable augmentation stays planned.
    conditions = [
        dict(
            seed=s,
            family="fm",
            model_kind=kind,
            condition=c,
            status="unavailable_no_labels" if s == 89 and c == "continuation" else "completed",
        )
        for s in (17, 43, 89)
        for kind, c in (("none", "demo"), ("neural", "continuation"))
    ]

    def estimates(repeats):
        rows = []
        for s in (17, 43, 89):
            for i in range(repeats if s == 17 else 1):
                for kind, c in (("none", "demo"), ("neural", "continuation")):
                    if s == 89 and c == "continuation":
                        continue
                    rows.append(
                        dict(
                            seed=s,
                            case_id=f"shared-{i}",
                            mode="matched",
                            bias=0.5,
                            exposure="full",
                            scheduled_phase=4,
                            group_id=i % 2,
                            family="fm",
                            condition=c,
                            model_kind=kind,
                            success=c == "continuation" and s == 43,
                            physical_available=True,
                        )
                    )
        per_seed, _ = report._rollout_tables(rows)
        return report._seed_uncertainty(per_seed, conditions, [17, 43, 89])

    for n in (1, 100):
        estimates_ = estimates(n)
        for metric in ("success_rate", "paired_success_delta", "paired_full_exposure_delta"):
            result = next(
                r
                for r in estimates_
                if r["condition"] == "continuation"
                and r["mode"] == "matched"
                and r["metric"] == metric
            )
            assert result["n_planned"] == 3 and result["n_trained"] == result["n_observed"] == 2
            assert result["observed_seeds"] == [17, 43] and result["mean"] == 0.5
            assert result["se"] == pytest.approx(0.5)
            assert result["ci95_low"] == pytest.approx(0.5 - 12.7062047364321 * 0.5)
        empty = next(r for r in estimates_ if r["mode"] == "nominal")
        assert empty["n_observed"] == 0 and empty["mean"] is empty["se"] is None
    original, _ = report._rollout_tables(
        [
            dict(
                seed=17,
                case_id="s",
                mode="matched",
                bias=0,
                exposure="nominal",
                family="fm",
                model_kind="none",
                condition="demo",
                success=True,
                physical_available=True,
            )
        ]
    )
    one = next(
        r
        for r in report._seed_uncertainty(original, [], [17])
        if r["mode"] == "matched" and r["metric"] == "success_rate"
    )
    assert (
        one["n_observed"] == 1
        and one["mean"] == 1
        and one["se"] is one["ci95_low"] is one["ci95_high"] is None
    )
