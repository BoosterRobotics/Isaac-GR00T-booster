from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from threading import Thread
from urllib.request import Request, urlopen

import pytest


SCRIPT = Path(__file__).parents[3] / "scripts" / "deployment" / "subtask_annotation.py"
SPEC = spec_from_file_location("subtask_annotation", SCRIPT)
MODULE = module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


@pytest.fixture
def dataset(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()
    (meta / "episodes.jsonl").write_text(
        json.dumps({"episode_index": 0, "length": 100, "outcome": "success"})
        + "\n"
        + json.dumps({"episode_index": 1, "length": 50, "outcome": "failure"})
        + "\n"
    )
    (meta / "info.json").write_text(json.dumps({"fps": 20.0}))
    taxonomy_path = tmp_path / "taxonomy.json"
    taxonomy_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "subtasks": [
                    {"id": "reach", "label": "Reach"},
                    {"id": "grasp", "label": "Grasp"},
                ],
            }
        )
    )
    return tmp_path, MODULE.AnnotationStore(tmp_path, MODULE.load_taxonomy(taxonomy_path))


def test_review_and_qwen_proposal_use_separate_jsonl_files(dataset):
    dataset_path, store = dataset

    proposal = store.save_proposal(
        0,
        [{"subtask": "reach", "start_seconds": 0, "end_seconds": 1, "confidence": 0.75}],
        model="Qwen2.5-VL-7B-Instruct",
        sample_count=12,
    )
    review = store.save_review(
        0,
        {"segments": [{"subtask": "reach", "start_seconds": 0.1, "end_seconds": 0.9}]},
    )

    assert proposal["review_status"] == "pending"
    assert review["source"] == "human_review"
    assert proposal["segments"] != review["segments"]
    assert (dataset_path / "meta" / MODULE.PROPOSAL_FILE).is_file()
    assert (dataset_path / "meta" / MODULE.REVIEW_FILE).is_file()
    assert store.episode(0)["proposal"]["model"] == "Qwen2.5-VL-7B-Instruct"


def test_rejects_overlapping_out_of_range_and_unknown_subtasks(dataset):
    _, store = dataset

    with pytest.raises(ValueError, match="overlap"):
        store.save_review(
            0,
            {
                "segments": [
                    {"subtask": "reach", "start_seconds": 0, "end_seconds": 2},
                    {"subtask": "grasp", "start_seconds": 1.5, "end_seconds": 3},
                ]
            },
        )
    with pytest.raises(ValueError, match="exceeds"):
        store.save_review(
            0, {"segments": [{"subtask": "reach", "start_seconds": 0, "end_seconds": 6}]}
        )
    with pytest.raises(ValueError, match="Unknown subtask"):
        store.save_review(
            0, {"segments": [{"subtask": "move", "start_seconds": 0, "end_seconds": 1}]}
        )


def test_list_episodes_tracks_proposals_and_review_status(dataset):
    _, store = dataset
    store.save_proposal(
        1,
        [{"subtask": "grasp", "start_seconds": 0, "end_seconds": 1, "confidence": 0.5}],
        model="qwen-test",
        sample_count=2,
    )
    store.save_review(0, {"segments": [], "review_status": "needs_attention"})

    rows = store.list_episodes()
    assert rows == [
        {
            "episode_index": 0,
            "length": 100,
            "duration_seconds": 5.0,
            "outcome": "success",
            "review_status": "needs_attention",
            "proposal_count": 0,
        },
        {
            "episode_index": 1,
            "length": 50,
            "duration_seconds": 2.5,
            "outcome": "failure",
            "review_status": "unreviewed",
            "proposal_count": 1,
        },
    ]


def test_qwen_content_parser_requires_json_object():
    assert MODULE._json_from_model_content('```json\n{"segments": []}\n```') == {"segments": []}
    with pytest.raises(ValueError, match="did not return JSON"):
        MODULE._json_from_model_content("a natural language answer")


def test_http_review_api_persists_only_reviewed_labels(dataset):
    _, store = dataset
    server = MODULE.AnnotationServer(("127.0.0.1", 0), store)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urlopen(f"{base_url}/api/episodes") as response:
            episodes = json.loads(response.read())
        assert episodes["episodes"][0]["review_status"] == "unreviewed"

        request = Request(
            f"{base_url}/api/episodes/0/review",
            data=json.dumps(
                {"segments": [{"subtask": "grasp", "start_seconds": 1, "end_seconds": 2}]}
            ).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        with urlopen(request) as response:
            saved = json.loads(response.read())
        assert saved["source"] == "human_review"
        assert store.episode(0)["proposal"] is None
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
