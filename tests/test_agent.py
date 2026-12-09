"""Pytest suite for BharatGrant AI (offline, mocked Granite & Demo Mode tests)."""

import io
import json
from pathlib import Path

import pytest

import agent_engine
import app as flask_app


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "indian_startup_grants.json"


@pytest.fixture
def client(monkeypatch):
    """Flask test client with deterministic live-mode env keys for mocked Granite tests."""
    monkeypatch.setenv("IBM_CLOUD_API_KEY", "test-key")
    monkeypatch.setenv("WATSONX_PROJECT_ID", "test-project")
    monkeypatch.setenv("WATSONX_MODEL_ID", "ibm/granite-4-h-small")
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


def test_grants_dataset_schema_integrity():
    """Verify indian_startup_grants.json has 12 valid schemes with all required keys."""
    with DATA_PATH.open("r", encoding="utf-8") as fh:
        grants = json.load(fh)

    assert isinstance(grants, list)
    assert len(grants) == 12

    required_keys = {
        "scheme_id",
        "scheme_name",
        "ministry_or_agency",
        "max_grant_inr",
        "stage_eligible",
        "dpiit_required",
        "target_sectors",
        "summary",
        "eligibility_criteria",
        "documents_required",
        "portal_url",
    }
    valid_stages = set(agent_engine.VALID_STAGES)

    for scheme in grants:
        assert required_keys.issubset(scheme.keys())
        assert isinstance(scheme["max_grant_inr"], int) and scheme["max_grant_inr"] > 0
        assert isinstance(scheme["dpiit_required"], bool)
        assert isinstance(scheme["stage_eligible"], list) and len(scheme["stage_eligible"]) >= 1
        assert set(scheme["stage_eligible"]).issubset(valid_stages)
        assert isinstance(scheme["documents_required"], list) and len(scheme["documents_required"]) >= 1
        assert scheme["portal_url"].startswith("https://")


def test_student_pre_dpiit_prioritizes_nidhi_prayas():
    """Pre-DPIIT student hardware prototype should rank NIDHI-PRAYAS above DPIIT-mandatory schemes."""
    profile = {
        "stage": "Prototype",
        "sector": "AgriTech",
        "dpiit_registered": False,
        "funding_needed_inr": 900_000,
        "state": "Karnataka",
        "entity_type": "Student / Individual",
    }
    matches = agent_engine.match_and_score_grants(
        profile, "Student team building hardware IoT AgriTech prototype in Karnataka"
    )
    assert len(matches) == 4
    top_ids = [m["scheme_id"] for m in matches]
    assert top_ids[0] == "NIDHI-PRAYAS"
    assert "SISFS" not in top_ids[:2]


def test_defense_drone_prioritizes_idex_disc():
    """DPIIT-registered defense drone startup should rank IDEX-DISC #1."""
    profile = {
        "stage": "Prototype",
        "sector": "Defence",
        "dpiit_registered": True,
        "funding_needed_inr": 12_000_000,
        "state": "Delhi",
        "entity_type": "Private Limited",
    }
    matches = agent_engine.match_and_score_grants(
        profile, "DPIIT-registered startup building autonomous defense drones"
    )
    assert len(matches) == 4
    assert matches[0]["scheme_id"] == "IDEX-DISC"


def test_compare_schemes_matrix():
    """compare_schemes should return structured comparison rows for requested scheme IDs."""
    profile = {
        "stage": "MVP",
        "sector": "HealthTech",
        "dpiit_registered": True,
        "funding_needed_inr": 3_000_000,
        "state": "Maharashtra",
        "entity_type": "Private Limited",
    }
    rows = agent_engine.compare_schemes(profile, ["SISFS", "BIRAC-BIG", "MEITY-SAMRIDH"])
    assert len(rows) == 3
    for row in rows:
        assert {
            "scheme_id",
            "scheme_name",
            "max_grant_formatted",
            "funding_type",
            "dpiit_required",
            "match_score",
            "best_fit_reason",
        }.issubset(row.keys())


def test_readiness_rating_factors_and_grade():
    """compute_readiness_rating returns 0-100 score, A-D grade, 5 factors, and next action."""
    profile = {
        "stage": "Prototype",
        "sector": "AgriTech",
        "dpiit_registered": False,
        "funding_needed_inr": 900_000,
        "state": "Karnataka",
        "entity_type": "Student / Individual",
    }
    matches = agent_engine.match_and_score_grants(profile)
    no_pdf = agent_engine.compute_readiness_rating(profile, matches, pdf_provided=False)
    with_pdf = agent_engine.compute_readiness_rating(profile, matches, pdf_provided=True)

    assert 0 <= no_pdf["score"] <= 100
    assert no_pdf["grade"] in {"A", "B", "C", "D"}
    assert set(no_pdf["factors"].keys()) == {
        "stage_alignment",
        "compliance_dpiit",
        "evidence_pdf_provided",
        "funding_fit",
        "scheme_coverage",
    }
    assert "DPIIT" in no_pdf["next_best_action"]
    assert with_pdf["score"] > no_pdf["score"]
    assert with_pdf["factors"]["evidence_pdf_provided"] == 100


def test_what_if_unlock_radar():
    """compute_what_if_unlocks simulates DPIIT/MVP/Incorporation upgrades accurately."""
    profile = {
        "stage": "Prototype",
        "sector": "AgriTech",
        "dpiit_registered": False,
        "funding_needed_inr": 1_000_000,
        "state": "Maharashtra",
        "entity_type": "Student / Individual",
    }
    unlocks = agent_engine.compute_what_if_unlocks(profile)
    assert len(unlocks) == 3
    dpiit_sim = next(u for u in unlocks if u["id"] == "dpiit")
    assert dpiit_sim["newly_unlocked_count"] >= 3
    assert dpiit_sim["additional_funding_inr"] > 0
    assert any(s["scheme_id"] == "SISFS" for s in dpiit_sim["unlocked_schemes"])


def test_citation_gate_verified_and_flagged():
    """verify_proposal_citations verifies grounded claims and flags over-cap/false claims."""
    grants = agent_engine.load_grants_dataset()
    nidhi = next(g for g in grants if g["scheme_id"] == "NIDHI-PRAYAS")

    clean_text = (
        "Tailored for NIDHI-PRAYAS under Department of Science & Technology (DST). "
        "Milestone 1 budget: ₹4,00,000; Milestone 2: ₹6,00,000. "
        "Checklist: Aadhaar Card & PAN, Prototype Concept Note, Bill of Materials, TBI Endorsement."
    )
    ok_res = agent_engine.verify_proposal_citations(clean_text, nidhi)
    assert ok_res["status"] == "Grounded & Verified"
    assert ok_res["flagged_claims"] == []
    assert ok_res["grounded_confidence"] == 100

    bad_text = (
        "Under NIDHI-PRAYAS, DPIIT is mandatory and we request ₹50 Lakhs from DST."
    )
    warn_res = agent_engine.verify_proposal_citations(bad_text, nidhi)
    assert warn_res["status"] == "Review Flagged Claim"
    assert len(warn_res["flagged_claims"]) >= 2
    assert warn_res["grounded_confidence"] < 100


def test_sha256_decision_receipt_deterministic():
    """generate_decision_receipt produces deterministic 64-char SHA-256 checksums."""
    profile = {"stage": "MVP", "sector": "HealthTech", "dpiit_registered": True}
    r1 = agent_engine.generate_decision_receipt(
        profile, ["SISFS", "MEITY-SAMRIDH"], model_id="ibm/granite-4-h-small", timestamp_utc="2026-12-08T12:00:00Z"
    )
    r2 = agent_engine.generate_decision_receipt(
        profile, ["SISFS", "MEITY-SAMRIDH"], model_id="ibm/granite-4-h-small", timestamp_utc="2026-12-08T12:00:00Z"
    )
    assert r1 == r2
    assert r1["receipt_id"].startswith("BG-")
    assert len(r1["sha256_checksum"]) == 64
    assert r1["model_id"] == "ibm/granite-4-h-small"


def test_index_route(client):
    """GET / should render the BharatGrant AI dashboard."""
    res = client.get("/")
    assert res.status_code == 200
    assert b"BharatGrant AI" in res.data


def test_analyze_validation_and_json_flow(client, monkeypatch):
    """POST /api/analyze validates empty input and runs 3-step pipeline with mocked Granite."""
    bad_res = client.post("/api/analyze", json={"startup_description": "   "})
    assert bad_res.status_code == 400

    def fake_chat(messages, max_tokens=600, temperature=0.2):
        content = messages[-1]["content"]
        if "Extract the following fields" in content:
            return json.dumps(
                {
                    "stage": "Prototype",
                    "sector": "AgriTech",
                    "dpiit_registered": False,
                    "funding_needed_inr": 1000000,
                    "state": "Karnataka",
                    "entity_type": "Student / Individual",
                }
            )
        return (
            "### 1. Executive Problem-Solution Pitch\n"
            "Tailored for NIDHI-PRAYAS under Department of Science & Technology (DST).\n\n"
            "### 2. Milestone-Based Budget Utilization Plan\n- M1: ₹4,00,000\n\n"
            "### 3. Application Readiness & Document Checklist\n"
            "- Aadhaar Card & PAN\n- Prototype Concept Note\n- Bill of Materials\n- TBI Endorsement"
        )

    monkeypatch.setattr(agent_engine, "_chat_completion", fake_chat)

    res = client.post(
        "/api/analyze",
        json={
            "startup_description": "Student team in Karnataka building AgriTech IoT sensor prototype.",
            "target_amount": "10 Lakhs",
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["execution_mode"] == "live"
    assert data["extracted_profile"]["sector"] == "AgriTech"
    assert len(data["agent_trace"]) == 3
    assert len(data["top_schemes"]) == 4
    assert len(data["comparison_matrix"]) == 4
    assert "readiness_rating" in data
    assert "what_if_unlocks" in data
    assert data["citation_gate"]["status"] == "Grounded & Verified"
    assert len(data["decision_receipt"]["sha256_checksum"]) == 64


def test_analyze_pdf_upload(client, monkeypatch):
    """POST /api/analyze should reject non-PDFs and parse uploaded PDFs via pypdf."""
    bad_file = client.post(
        "/api/analyze",
        data={"startup_description": "", "pitch_deck": (io.BytesIO(b"hello"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert bad_file.status_code == 400

    class FakePage:
        def extract_text(self):
            return "DPIIT-registered Defence Drone startup seeking iDEX DISC grant."

    class FakeReader:
        def __init__(self, _stream):
            self.pages = [FakePage()]

    monkeypatch.setattr(flask_app, "PdfReader", FakeReader)
    monkeypatch.setattr(
        agent_engine,
        "_chat_completion",
        lambda messages, max_tokens=600, temperature=0.2: (
            json.dumps(
                {
                    "stage": "Prototype",
                    "sector": "Defence",
                    "dpiit_registered": True,
                    "funding_needed_inr": 10000000,
                    "state": "Pan-India",
                    "entity_type": "Private Limited",
                }
            )
            if "Extract the following fields" in messages[-1]["content"]
            else "### 1. Executive Problem-Solution Pitch\nDefence pitch for IDEX-DISC."
        ),
    )

    res = client.post(
        "/api/analyze",
        data={
            "startup_description": "",
            "pitch_deck": (io.BytesIO(b"%PDF-1.4 dummy"), "deck.pdf"),
        },
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["pdf_ingested"] is True
    assert data["top_scheme_id"] == "IDEX-DISC"
    assert data["readiness_rating"]["factors"]["evidence_pdf_provided"] == 100


def test_draft_endpoint_and_refinement(client, monkeypatch):
    """POST /api/draft should validate inputs and draft/refine for any chosen scheme."""
    missing_profile = client.post("/api/draft", json={"scheme_id": "BIRAC-BIG"})
    assert missing_profile.status_code == 400

    captured_prompts = []

    def fake_chat(messages, max_tokens=600, temperature=0.2):
        captured_prompts.append(messages[-1]["content"])
        return "### 1. Executive Problem-Solution Pitch\nRefined BIRAC-BIG pitch for BIRAC."

    monkeypatch.setattr(agent_engine, "_chat_completion", fake_chat)

    profile = {
        "stage": "MVP",
        "sector": "HealthTech",
        "dpiit_registered": False,
        "funding_needed_inr": 4_000_000,
        "state": "Telangana",
        "entity_type": "Private Limited",
    }

    unknown_res = client.post(
        "/api/draft",
        json={"profile": profile, "scheme_id": "NON-EXISTENT"},
    )
    assert unknown_res.status_code == 400

    res = client.post(
        "/api/draft",
        json={
            "profile": profile,
            "scheme_id": "BIRAC-BIG",
            "refinement": "Focus budget on hardware R&D",
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["scheme_id"] == "BIRAC-BIG"
    assert "Refined BIRAC-BIG pitch" in data["proposal_draft"]
    assert "Focus budget on hardware R&D" in captured_prompts[-1]
    assert "citation_gate" in data
    assert "decision_receipt" in data


def test_offline_demo_mode_without_credentials(monkeypatch):
    """Missing credentials should trigger Offline Demo Mode cleanly without 500 errors."""
    monkeypatch.delenv("IBM_CLOUD_API_KEY", raising=False)
    monkeypatch.delenv("WATSONX_PROJECT_ID", raising=False)
    flask_app.app.config["TESTING"] = True

    with flask_app.app.test_client() as demo_client:
        home = demo_client.get("/")
        assert home.status_code == 200
        assert b"Demo Mode (Offline)" in home.data

        analyze_res = demo_client.post(
            "/api/analyze",
            json={
                "startup_description": "Student team in Bengaluru building an AgriTech soil sensor prototype, not yet DPIIT registered.",
                "target_amount": "10 Lakhs",
            },
        )
        assert analyze_res.status_code == 200
        analyze_data = analyze_res.get_json()
        assert analyze_data["execution_mode"] == "demo"
        assert analyze_data["extracted_profile"]["sector"] == "AgriTech"
        assert analyze_data["top_scheme_id"] == "NIDHI-PRAYAS"
        assert analyze_data["citation_gate"]["status"] == "Grounded & Verified"
        assert len(analyze_data["decision_receipt"]["sha256_checksum"]) == 64

        draft_res = demo_client.post(
            "/api/draft",
            json={
                "profile": analyze_data["extracted_profile"],
                "scheme_id": "BIRAC-BIG",
                "refinement": "Add Risk Mitigation Section",
            },
        )
        assert draft_res.status_code == 200
        draft_data = draft_res.get_json()
        assert draft_data["execution_mode"] == "demo"
        assert "Risk Mitigation" in draft_data["proposal_draft"]


def test_watsonx_rate_limit_falls_back_to_demo(client, monkeypatch):
    """When _chat_completion raises a 429/503 service error with valid credentials,
    /api/analyze should return 200 OK in 'demo' execution_mode via offline fallback."""

    def raise_rate_limit(messages, max_tokens=600, temperature=0.2):
        raise agent_engine.WatsonxServiceError(
            "HTTP 429 Too Many Requests: rate limit exceeded"
        )

    monkeypatch.setattr(agent_engine, "_chat_completion", raise_rate_limit)

    res = client.post(
        "/api/analyze",
        json={
            "startup_description": (
                "DPIIT-registered defence drone startup in Delhi seeking iDEX funding."
            ),
            "target_amount": "1 Crore",
        },
    )
    assert res.status_code == 200
    data = res.get_json()
    # Pipeline must degrade to offline demo, not propagate a 500
    assert data["execution_mode"] == "demo"
    # Offline extractor should correctly detect sector and stage from description
    assert data["extracted_profile"]["sector"] == "Defence"
    assert data["extracted_profile"]["stage"] == "Prototype"
    # Full pipeline outputs must still be present
    assert len(data["top_schemes"]) == 4
    assert "readiness_rating" in data
    assert "what_if_unlocks" in data
    assert len(data["decision_receipt"]["sha256_checksum"]) == 64
