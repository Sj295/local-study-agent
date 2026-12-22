"""Integrity tests for benchmark suites and corpus manifests."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FROZEN_TEST_60_SHA256 = "9b7ce7385eb8ca51e2f3104f25ecd97acccb13fe9f5ad5b6a325126140832f03"


def test_corpus_and_sample_manifests_match_files() -> None:
    corpus_manifest = json.loads(
        (PROJECT_ROOT / "data" / "manifests" / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    sample_manifest = json.loads(
        (PROJECT_ROOT / "data" / "manifests" / "sample_manifest.json").read_text(encoding="utf-8")
    )
    assert corpus_manifest["total_documents"] == len(corpus_manifest["documents"]) >= 25
    assert sample_manifest["total_documents"] == len(sample_manifest["documents"]) == 6

    formats = {d["format"] for d in sample_manifest["documents"]}
    assert formats == {"pdf", "md", "txt"}

    for d in corpus_manifest["documents"]:
        local_file = PROJECT_ROOT / d["local_path"]
        assert local_file.exists(), f"Missing corpus file: {local_file}"
        assert d["license"], f"Missing license for {d['doc_key']}"
        assert len(d["sha256"]) == 64


def test_model_probe_20_integrity() -> None:
    probe = json.loads((PROJECT_ROOT / "benchmarks" / "model_probe_20.json").read_text(encoding="utf-8"))
    tasks = probe["tasks"]
    assert len(tasks) == 20
    assert len({t["id"] for t in tasks}) == 20
    kinds = Counter(t["kind"] for t in tasks)
    assert kinds["short_qa"] == 8
    assert kinds["structured_plan"] == 6
    assert kinds["tool_selection"] == 6


def test_dev_tasks_30_integrity() -> None:
    corpus_manifest = json.loads(
        (PROJECT_ROOT / "data" / "manifests" / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    valid_doc_keys = {d["doc_key"] for d in corpus_manifest["documents"]}

    dev = json.loads((PROJECT_ROOT / "benchmarks" / "dev_tasks_30.json").read_text(encoding="utf-8"))
    tasks = dev["tasks"]
    assert len(tasks) == 30
    assert len({t["id"] for t in tasks}) == 30

    cats = Counter(t["category"] for t in tasks)
    expected_cats = {
        "factual_qa": 5,
        "cross_doc_compare": 5,
        "review_outline": 5,
        "quiz_generation": 5,
        "constrained_plan": 5,
        "refusal_or_recovery": 5,
    }
    assert dict(cats) == expected_cats

    for t in tasks:
        for ref in t["reference_doc_ids"]:
            assert ref in valid_doc_keys, f"Unknown reference_doc_id {ref} in {t['id']}"
        for scope in t["doc_scope"]:
            assert scope in valid_doc_keys, f"Unknown doc_scope {scope} in {t['id']}"


def test_frozen_test_tasks_60_integrity_and_sha256() -> None:
    corpus_manifest = json.loads(
        (PROJECT_ROOT / "data" / "manifests" / "corpus_manifest.json").read_text(encoding="utf-8")
    )
    valid_doc_keys = {d["doc_key"] for d in corpus_manifest["documents"]}

    dev = json.loads((PROJECT_ROOT / "benchmarks" / "dev_tasks_30.json").read_text(encoding="utf-8"))
    dev_ids = {t["id"] for t in dev["tasks"]}
    dev_queries = {t["query"].strip() for t in dev["tasks"]}

    test_bytes = (PROJECT_ROOT / "benchmarks" / "test_tasks_60.json").read_bytes()
    actual_sha = hashlib.sha256(test_bytes).hexdigest()
    assert actual_sha == FROZEN_TEST_60_SHA256, (
        f"Frozen test_tasks_60.json SHA-256 mismatch: {actual_sha} != {FROZEN_TEST_60_SHA256}"
    )

    test_data = json.loads(test_bytes.decode("utf-8"))
    tasks = test_data["tasks"]
    assert len(tasks) == 60
    assert len({t["id"] for t in tasks}) == 60
    assert len({t["query"].strip() for t in tasks}) == 60
    assert not (dev_ids & {t["id"] for t in tasks})
    assert not (dev_queries & {t["query"].strip() for t in tasks})

    cats = Counter(t["category"] for t in tasks)
    expected_cats = {
        "factual_qa": 10,
        "cross_doc_compare": 10,
        "review_outline": 10,
        "quiz_generation": 10,
        "constrained_plan": 10,
        "refusal_or_recovery": 10,
    }
    assert dict(cats) == expected_cats

    ror = [t for t in tasks if t["category"] == "refusal_or_recovery"]
    refusals = [t for t in ror if t["expect_refusal"] is True]
    recoveries = [t for t in ror if t["expect_refusal"] is False]
    assert len(refusals) == 5
    assert len(recoveries) == 5
    for r in refusals:
        assert r["fault_injection"] is None
    for rec in recoveries:
        fi = rec["fault_injection"]
        assert isinstance(fi, dict)
        assert fi["tool"] in {"search_documents", "read_chunks"}
        assert fi["fail_times"] == 1
        assert fi["error_type"] in {"transient_timeout", "transient_io_error"}

    for t in tasks:
        for ref in t["reference_doc_ids"]:
            assert ref in valid_doc_keys, f"Unknown reference_doc_id {ref} in {t['id']}"
        for scope in t["doc_scope"]:
            assert scope in valid_doc_keys, f"Unknown doc_scope {scope} in {t['id']}"


def test_frozen_pr5_experiment_manifest_matches_live_config_and_prompts() -> None:
    from local_study_agent.freeze import verify_frozen_manifest

    ok, mismatches, live = verify_frozen_manifest(PROJECT_ROOT)
    assert ok, f"Frozen PR5 manifest verification failed: {mismatches}"
    assert live["dataset_hashes"]["benchmarks/test_tasks_60.json"] == FROZEN_TEST_60_SHA256
    assert len(live["frozen_config_sha256"]) == 64
    assert len(live["prompt_templates_sha256"]) == 64
    assert "check_support" in live["tool_allowlist"]


def test_frozen_pr5_manifest_is_independent_of_api_key_and_env_overrides(monkeypatch) -> None:
    from local_study_agent.freeze import verify_frozen_manifest

    monkeypatch.delenv("CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setenv("CLOUD_API_ENABLED", "true")
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:19999")
    monkeypatch.setenv("CLOUD_MODEL_ID", "override-test-model")

    ok_no_key, mismatches_no_key, live_no_key = verify_frozen_manifest(PROJECT_ROOT)
    assert ok_no_key, f"Clean-env (no key) verification failed: {mismatches_no_key}"

    monkeypatch.setenv("CLOUD_API_KEY", "dummy-key-for-portability-test")
    ok_with_key, mismatches_with_key, live_with_key = verify_frozen_manifest(PROJECT_ROOT)
    assert ok_with_key, f"Env-with-key verification failed: {mismatches_with_key}"
    assert live_no_key["portable_config_sha256"] == live_with_key["portable_config_sha256"]
    assert live_no_key["frozen_config_sha256"] == live_with_key["frozen_config_sha256"]
