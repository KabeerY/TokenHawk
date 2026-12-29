import json
import socket

from scripts import demo


def test_preview_is_offline_even_with_credentials(monkeypatch, capsys):
    def fail(*args, **kwargs):
        raise AssertionError("Unexpected network access")

    monkeypatch.setenv("FIREWORKS_API_KEY", "unused-key")
    monkeypatch.setenv("FIREWORKS_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("ALLOWED_MODELS", "example")
    monkeypatch.setenv("TOKENHAWK_MODE", "remote")
    monkeypatch.setattr(socket, "socket", fail)
    assert demo.main([]) == 0
    output = capsys.readouterr().out
    assert "3 local | 2 deferred | 0 network calls" in output
    assert "Indexed batch 1 (unsent): review, explain" in output
    assert "unused-key" not in output


def test_json_preview_preserves_order_and_exposes_fallback(capsys):
    assert demo.main(["--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["indexed_batches"] == [["review", "explain"]]
    rows = report["results"]
    assert [row["task_id"] for row in rows] == ["stock", "review", "pets", "explain", "debug"]
    assert "665" in rows[0]["answer"]
    assert rows[1]["answer"] == rows[3]["answer"] == "Unable to determine the answer."
    assert "Mira" in rows[2]["answer"]
    assert "max(values)" in rows[4]["answer"]


def test_custom_batch_uses_real_solver_without_overwriting_input(tmp_path):
    stock = json.loads(demo.EXAMPLE.read_text())[0]
    stock["prompt"] = stock["prompt"].replace("800", "400")
    path = tmp_path / "tasks.json"
    payload = json.dumps([stock])
    path.write_text(payload)
    report = demo.preview(path)
    assert "365" in report["results"][0]["answer"]
    assert not report["indexed_batches"]
    assert path.read_text() == payload


def test_duplicate_ids_fail_before_preview(tmp_path, capsys):
    path = tmp_path / "duplicate.json"
    path.write_text(json.dumps([{"task_id": "x", "prompt": "What is time?"}] * 2))
    assert demo.main(["--tasks", str(path)]) == 2
    assert "duplicate task_id" in capsys.readouterr().err
