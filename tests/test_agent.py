"""Pytest suite for BharatGrant AI (offline, mocked Granite calls)."""

import io
import json
from pathlib import Path

import pytest

import agent_engine
import app as flask_app


DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "indian_startup_grants.json"


@pytest.fixture
def client(monkeypatch):
    """Flask test client with mocked watsonx config validation."""
    monkeypatch.setattr(
        agent_engine,
        "validate_watsonx_config",
        lambda: {
            "api_key": "test-key",
            "project_id": "test-project",
            "url": "https://us-south.ml.cloud.ibm.com",
            "model_id": "ibm/granite-3-8b-instruct",
        },
    )
    monkeypatch.setattr(
        flask_app,
        "validate_watsonx_config",
        lambda: {
            "api_key": "test-key",
            "project_id": "test-project",
            "url": "https://us-south.ml.cloud.ibm.com",
            "model_id": "ibm/granite-3-8b-instruct",
        },
    )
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
    assert "SISFS" not in top_ids[:2]  # DPIIT-required schemes should rank lower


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
            "### 1. Executive Problem-Solution Pitch\nMocked pitch.\n\n"
            "### 2. Milestone-Based Budget Utilization Plan\n- M1: ₹4,00,000\n\n"
            "### 3. Application Readiness & Document Checklist\n- Aadhaar & PAN"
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
    assert data["extracted_profile"]["sector"] == "AgriTech"
    assert len(data["agent_trace"]) == 3
    assert len(data["top_schemes"]) == 4
    assert len(data["comparison_matrix"]) == 4
    assert "Executive Problem-Solution Pitch" in data["proposal_draft"]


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
            else "### 1. Executive Problem-Solution Pitch\nDefence pitch."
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


def test_draft_endpoint_and_refinement(client, monkeypatch):
    """POST /api/draft should validate inputs and draft/refine for any chosen scheme."""
    missing_profile = client.post("/api/draft", json={"scheme_id": "BIRAC-BIG"})
    assert missing_profile.status_code == 400

    captured_prompts = []

    def fake_chat(messages, max_tokens=600, temperature=0.2):
        captured_prompts.append(messages[-1]["content"])
        return "### 1. Executive Problem-Solution Pitch\nRefined BIRAC BIG pitch."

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
    assert "Refined BIRAC BIG pitch" in data["proposal_draft"]
    assert "Focus budget on hardware R&D" in captured_prompts[-1]
