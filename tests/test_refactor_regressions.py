import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from test_experiment_storage import make_record
from test_research import synthetic_choice_rows

from src.calibration import target_groups
from src.protocol import RULES
from src.research_cli import analyze_dataset, dataset, main
from src.statistics import analyze_choices


def _assert_same_statistics(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            _assert_same_statistics(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected, strict=True):
            _assert_same_statistics(left, right)
    elif isinstance(expected, float):
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    else:
        assert actual == expected


@pytest.mark.parametrize("case_index", [0, 1])
def test_original_participant_models_and_bootstrap(case_index):
    reference = Path(__file__).resolve().parents[1] / "reports/refactor/statistical-reference.json"
    case = json.loads(reference.read_text())["cases"][case_index]
    result = analyze_choices(
        synthetic_choice_rows(case["participants"], case["trials_per_person"]),
        bootstrap=case["bootstrap"],
    )
    _assert_same_statistics(result, case["result"])


def test_target_groups_ignore_point_ids_and_preserve_lexicographic_order(calibration):
    sample = calibration.train_samples[0]
    targets = [(0.9, 0.8), (0.1, 0.2), (0.9, 0.8), (0.1, 0.2)]
    samples = [
        replace(sample, target_x=x, target_y=y, point_index=i) for i, (x, y) in enumerate(targets)
    ]
    np.testing.assert_array_equal(target_groups(samples), [1, 0, 1, 0])


def test_analysis_reuses_trials_for_sensitivity_policies(storage, session):
    storage.save_trial(make_record(session))
    storage.create_session("OTHER-COHORT", is_synthetic=False, screen_width=1440, screen_height=900)
    expected = analyze_choices(dataset(storage, True)[0], bootstrap=1)
    sensitivity = {
        str(threshold): analyze_choices(
            dataset(storage, True, replace(RULES, min_temporal_coverage=threshold))[0], bootstrap=1
        )
        for threshold in (0.50, 0.85)
    }
    queries = []
    storage._connection.set_trace_callback(queries.append)
    try:
        actual = analyze_dataset(storage, True, bootstrap=1)
    finally:
        storage._connection.set_trace_callback(None)
    for key, value in expected.items():
        assert actual[key] == value
    assert actual["sensitivity"] == sensitivity
    assert sum(query.lstrip().upper().startswith("SELECT") for query in queries) == 3


def test_export_keeps_provenance_order_without_loading_trials_twice(
    storage, session, tmp_path, monkeypatch
):
    from src.storage import Storage

    records = [make_record(session, index=i) for i in (2, 1)]
    for record in records:
        record.research_metadata = {"nested": ["ç", 1.25], "order": record.trial.index}
        storage.save_trial(record)
    loads = []
    load_trials = Storage.load_trials

    def counted(database, session_id):
        loads.append(session_id)
        return load_trials(database, session_id)

    monkeypatch.setattr(Storage, "load_trials", counted)
    output = tmp_path / "export"
    main(["export", "--db", str(storage.db_path), "--output", str(output), "--synthetic"])
    assert loads == [session.session_id]
    assert json.loads((output / "trial_provenance.json").read_text()) == [
        {"trial_id": record.trial_id, "metadata": record.research_metadata}
        for record in reversed(records)
    ]
