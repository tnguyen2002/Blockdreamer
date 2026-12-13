"""judge.panel: one call for all builds of a request, with a stand-in for the model."""

import json
from types import SimpleNamespace

from judge import grade as G
from judge import panel

BUILD = {"palette": ["stone", "oak_planks"], "blocks": [[x, y, z, (x + z) % 2] for x in range(4) for y in range(3) for z in range(4)]}


class FakeApi:
    """Answers submit_all with fixed scores; leaves a build out the first time when `forget` is set."""

    def __init__(self, scores, forget=False, lower=0):
        self.scores, self.forget, self.lower, self.calls = scores, forget, lower, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kw):
        self.calls.append(kw)
        scores = [x - self.lower if kw["model"].startswith("anthropic/") else x for x in self.scores]
        items = [{"build": chr(65 + i), **{k: {"score": s, "evidence": "seen"} for k, *_ in G.AXES}, "summary": f"build {i}"}
                 for i, s in enumerate(scores)]
        if self.forget and len(self.calls) == 1:
            items = items[:-1]
        call = SimpleNamespace(function=SimpleNamespace(arguments=json.dumps({"builds": items})))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(tool_calls=[call]))],
                               usage=SimpleNamespace(cost=0.01, prompt_tokens=100, completion_tokens=50))


def test_group_scores_and_missing_build(tmp_path):
    api = FakeApi([8, 4], lower=2)  # the two models disagree by 2 points per axis: the score is their mean
    res = panel.grade_group("a stone hut", [BUILD, None, BUILD], tmp_path, ids=["a", "b", "c"], api=api)
    assert [r["score"] for r in res] == [70.0, 0.0, 30.0]
    assert res[1]["status"] == "no build"
    assert len(api.calls) == 2 and {c["model"] for c in api.calls} == set(panel.MODELS)
    assert sorted(res[0]["by_model"].values()) == [60.0, 80.0]
    pictures = [p for p in api.calls[0]["messages"][1]["content"] if p["type"] == "image_url"]
    assert len(pictures) == 16  # eight views of each of the two builds that exist
    trace = json.loads((tmp_path / "c" / "trace.json").read_text())
    assert trace["score"] == 30.0 and trace["steps"][-1]["type"] == "submit"
    assert all((tmp_path / "c" / name).exists() for _, name in trace["steps"][0]["images"])


def test_asks_again_when_a_build_is_left_out(tmp_path):
    api = FakeApi([9, 6], forget=True)
    res = panel.grade_group("a stone hut", [BUILD, BUILD], tmp_path, api=api, models=("openai/gpt-6.1-terra",))
    assert len(api.calls) == 2 and [r["score"] for r in res] == [90.0, 60.0]


def test_no_builds_means_no_call(tmp_path):
    api = FakeApi([])
    res = panel.grade_group("a stone hut", [None, None], tmp_path, api=api)
    assert [r["score"] for r in res] == [0.0, 0.0] and not api.calls
