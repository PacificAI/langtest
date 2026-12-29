import json
import sys
from unittest.mock import Mock, patch

import pytest

from langtest.utils.custom_types.sample import DialogueToSummarySample, SimplePrompt


@pytest.mark.parametrize(
    "response, evaluation, expected",
    [
        ('{"overall_rating": 1, "metrics": {"active_listening": 1}}', {}, False),
        ("Rating: 4", {}, False),
        ("Rating: 4", {"threshold": None}, False),
        ("Rating: 5", {}, True),
        ("Rating: 5", {"threshold": 6}, False),
    ],
)
def test_mental_health_threshold(response, evaluation, expected):
    """Use the 1-10 judge scale unless the evaluation sets a threshold."""
    sample = SimplePrompt(config={"evaluation": evaluation})
    with patch("langtest.langtest.EVAL_MODEL") as judge:
        judge.predict.return_value = response
        assert sample.is_pass() is expected


@pytest.mark.parametrize(
    "sample_options, evaluation, score, expected",
    [
        ({}, {}, 4, False),
        ({"threshold": 7}, {}, 6, False),
        ({"threshold": 7}, {"threshold": 4}, 4, True),
    ],
)
def test_summary_threshold(sample_options, evaluation, score, expected):
    """Use the summary threshold unless the evaluation overrides it."""
    sample = DialogueToSummarySample(config={"evaluation": evaluation}, **sample_options)
    with patch("langtest.tasks.TaskManager.model") as model:
        model.return_value.predict.return_value = json.dumps(
            {"Factual Completeness": score}
        )
        assert sample.is_pass() is expected


def test_rouge_threshold(monkeypatch):
    """Keep ROUGE on its 0-1 scale even when a summary has a judge threshold."""
    evaluate = Mock()
    evaluate.load.return_value.compute.return_value = {"rouge1": 0.5}
    monkeypatch.setitem(sys.modules, "evaluate", evaluate)
    sample = DialogueToSummarySample(
        config={"evaluation": {"metric": "rouge"}}, threshold=7
    )
    assert sample.is_pass()
    assert sample.threshold == 0.5
