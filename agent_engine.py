"""3-Step Agentic RAG Pipeline for BharatGrant AI using IBM watsonx.ai & Granite."""

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference


DATA_PATH = Path(__file__).resolve().parent / "data" / "indian_startup_grants.json"

VALID_STAGES = ["Ideation", "Prototype", "MVP", "Early Traction", "Scaling"]

PLACEHOLDER_VALUES = {
    "",
    "your_ibm_cloud_api_key_here",
    "your_watsonx_project_id_here",
}

FUNDING_TYPE_MAP = {
    "SISFS": "Grant + Convertible/Debt",
    "MEITY-SAMRIDH": "Matching Co-Investment",
    "STAND-UP-INDIA": "Credit-Guaranteed Bank Loan",
    "NIDHI-EIR": "Monthly Fellowship Grant",
}

DEFAULT_MODEL_ID = "ibm/granite-4-h-small"


class ConfigurationError(Exception):
    """Raised when required IBM watsonx.ai credentials are missing or invalid."""


class WatsonxServiceError(Exception):
    """Raised when watsonx.ai returns a rate-limit, quota, or transient service error."""


def is_demo_mode(force_demo: bool = False) -> bool:
    """Return True if forced or if IBM watsonx.ai credentials are missing/placeholder."""
    if force_demo:
        return True
    api_key = os.getenv("IBM_CLOUD_API_KEY", "").strip()
    project_id = os.getenv("WATSONX_PROJECT_ID", "").strip()
    return api_key in PLACEHOLDER_VALUES or project_id in PLACEHOLDER_VALUES


def get_active_model_id() -> str:
    """Return configured watsonx model ID or default Granite 4.0 model."""
    return os.getenv("WATSONX_MODEL_ID", DEFAULT_MODEL_ID).strip() or DEFAULT_MODEL_ID


def validate_watsonx_config() -> dict[str, str]:
    """Validate and return IBM watsonx.ai configuration from environment variables."""
    api_key = os.getenv("IBM_CLOUD_API_KEY", "").strip()
    project_id = os.getenv("WATSONX_PROJECT_ID", "").strip()
    url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com").strip()
    model_id = get_active_model_id()

    if api_key in PLACEHOLDER_VALUES:
        raise ConfigurationError(
            "IBM_CLOUD_API_KEY is missing or still set to a placeholder in .env. "
            "Please copy .env.example to .env and add your IBM Cloud API key."
        )
    if project_id in PLACEHOLDER_VALUES:
        raise ConfigurationError(
            "WATSONX_PROJECT_ID is missing or still set to a placeholder in .env. "
            "Please add your watsonx.ai Project ID to .env."
        )

    return {
        "api_key": api_key,
        "project_id": project_id,
        "url": url,
        "model_id": model_id,
    }


def _create_granite_model() -> ModelInference:
    """Initialize an IBM Granite ModelInference client."""
    cfg = validate_watsonx_config()
    credentials = Credentials(url=cfg["url"], api_key=cfg["api_key"])
    return ModelInference(
        model_id=cfg["model_id"],
        credentials=credentials,
        project_id=cfg["project_id"],
    )


def _chat_completion(
    messages: list[dict[str, str]],
    max_tokens: int = 600,
    temperature: float = 0.2,
) -> str:
    """Call IBM Granite via ModelInference.chat() to avoid deprecation warnings.

    Raises WatsonxServiceError on rate-limit (429), quota exhaustion, or
    transient service errors (5xx) so callers can fall back to offline mode.
    """
    try:
        model = _create_granite_model()
        response = model.chat(
            messages=messages,
            params={
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
    except Exception as exc:
        exc_str = str(exc).lower()
        # Catch 429, 503, quota, rate-limit, and generic HTTP/service errors
        if any(
            keyword in exc_str
            for keyword in (
                "429",
                "503",
                "rate limit",
                "rate_limit",
                "quota",
                "too many requests",
                "service unavailable",
                "timeout",
                "connection",
            )
        ):
            raise WatsonxServiceError(str(exc)) from exc
        raise

    choices = response.get("choices", []) if isinstance(response, dict) else []
    if not choices:
        return ""
    message = choices[0].get("message", {})
    return str(message.get("content", "")).strip()


def _parse_target_amount_inr(raw_amount: Any) -> int | None:
    """Parse user-provided target amount (e.g., '1500000', '15 Lakhs', '1.5 Cr') into INR."""
    if raw_amount is None:
        return None
    if isinstance(raw_amount, (int, float)) and raw_amount > 0:
        return int(raw_amount)

    text = (
        str(raw_amount)
        .strip()
        .lower()
        .replace(",", "")
        .replace("₹", "")
        .replace("rs.", "")
        .replace("rs", "")
    )
    if not text:
        return None

    match = re.search(r"(\d+(?:\.\d+)?)\s*(crore|cr|lakh|lakhs|lac|l|k)?", text)
    if not match:
        return None

    value = float(match.group(1))
    unit = match.group(2) or ""
    if unit in {"crore", "cr"}:
        return int(value * 10_000_000)
    if unit in {"lakh", "lakhs", "lac", "l"}:
        return int(value * 100_000)
    if unit == "k":
        return int(value * 1_000)
    return int(value)


def _safe_parse_json(raw_text: str, target_amount_inr: int | None = None) -> dict[str, Any]:
    """Safely extract JSON from LLM output with normalized fallback defaults."""
    defaults: dict[str, Any] = {
        "stage": "Prototype",
        "sector": "DeepTech",
        "dpiit_registered": False,
        "funding_needed_inr": target_amount_inr or 1_000_000,
        "state": "Pan-India",
        "entity_type": "Early-Stage Startup",
    }

    cleaned = raw_text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    parsed: dict[str, Any] = {}
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            candidate = json.loads(cleaned[start : end + 1])
            if isinstance(candidate, dict):
                parsed = candidate
        except json.JSONDecodeError:
            parsed = {}

    stage = str(parsed.get("stage", defaults["stage"])).strip()
    if stage not in VALID_STAGES:
        stage_lower = stage.lower()
        if "idea" in stage_lower:
            stage = "Ideation"
        elif "proto" in stage_lower or "poc" in stage_lower:
            stage = "Prototype"
        elif "mvp" in stage_lower:
            stage = "MVP"
        elif "traction" in stage_lower or "revenue" in stage_lower or "early" in stage_lower:
            stage = "Early Traction"
        elif "scal" in stage_lower or "growth" in stage_lower:
            stage = "Scaling"
        else:
            stage = defaults["stage"]

    sector = str(parsed.get("sector") or defaults["sector"]).strip()

    dpiit_raw = parsed.get("dpiit_registered", defaults["dpiit_registered"])
    if isinstance(dpiit_raw, bool):
        dpiit_registered = dpiit_raw
    else:
        dpiit_registered = str(dpiit_raw).strip().lower() in {"true", "yes", "1"}

    parsed_funding = _parse_target_amount_inr(parsed.get("funding_needed_inr"))
    funding_needed_inr = target_amount_inr or parsed_funding or defaults["funding_needed_inr"]

    state = str(parsed.get("state") or defaults["state"]).strip()
    entity_type = str(parsed.get("entity_type") or defaults["entity_type"]).strip()

    return {
        "stage": stage,
        "sector": sector,
        "dpiit_registered": dpiit_registered,
        "funding_needed_inr": funding_needed_inr,
        "state": state,
        "entity_type": entity_type,
    }


def _offline_extract_profile(startup_description: str, target_amount: str = "") -> dict[str, Any]:
    """Deterministic offline profile extractor for Demo Mode."""
    desc = startup_description.lower()

    if "scaling" in desc or "series" in desc or "pan-india expansion" in desc:
        stage = "Scaling"
    elif "traction" in desc or "paying customers" in desc or "revenue" in desc or "pilots" in desc:
        stage = "Early Traction"
    elif "mvp" in desc or "validated" in desc or "clinical" in desc:
        stage = "MVP"
    elif "prototype" in desc or "poc" in desc or "sensor" in desc or "hardware" in desc or "drone" in desc:
        stage = "Prototype"
    else:
        stage = "Ideation"

    sector_rules = [
        ("Defence", ("defence", "defense", "drone", "aerospace", "surveillance", "military")),
        ("AgriTech", ("agritech", "agri", "farm", "soil", "crop", "irrigation")),
        ("HealthTech", ("healthtech", "health", "medical", "medtech", "diabetic", "clinic", "hospital")),
        ("BioTech", ("biotech", "biotechnology", "genomic", "pharma")),
        ("CleanTech", ("cleantech", "solar", "renewable", "water", "carbon", "ev", "battery")),
        ("FinTech", ("fintech", "payments", "lending", "upi", "credit")),
        ("EdTech", ("edtech", "learning", "education", "student")),
        ("AI/ML", ("ai", "machine learning", "llm", "computer vision")),
        ("SaaS", ("saas", "b2b software", "cloud platform")),
    ]
    sector = "DeepTech"
    for candidate_sector, keywords in sector_rules:
        if any(kw in desc for kw in keywords):
            sector = candidate_sector
            break

    negative_dpiit = any(
        phrase in desc
        for phrase in ("not yet dpiit", "not dpiit", "non-dpiit", "without dpiit", "pre-dpiit")
    )
    dpiit_registered = ("dpiit" in desc or "startup india" in desc) and not negative_dpiit

    state_rules = [
        ("Karnataka", ("karnataka", "bengaluru", "bangalore", "mysuru")),
        ("Maharashtra", ("maharashtra", "pune", "mumbai", "nagpur")),
        ("Telangana", ("telangana", "hyderabad")),
        ("Tamil Nadu", ("tamil nadu", "chennai", "coimbatore")),
        ("Delhi", ("delhi", "new delhi", "ncr")),
        ("Gujarat", ("gujarat", "ahmedabad", "surat")),
    ]
    state = "Pan-India"
    for candidate_state, keywords in state_rules:
        if any(kw in desc for kw in keywords):
            state = candidate_state
            break

    if "student" in desc or "college" in desc or "university" in desc:
        entity_type = "Student / Individual"
    elif "private limited" in desc or "pvt ltd" in desc:
        entity_type = "Private Limited"
    elif "llp" in desc:
        entity_type = "LLP"
    elif "msme" in desc or "udyam" in desc:
        entity_type = "MSME"
    else:
        entity_type = "Early-Stage Startup"

    funding_inr = _parse_target_amount_inr(target_amount) or _parse_target_amount_inr(startup_description) or 1_000_000

    return {
        "stage": stage,
        "sector": sector,
        "dpiit_registered": dpiit_registered,
        "funding_needed_inr": funding_inr,
        "state": state,
        "entity_type": entity_type,
    }


def extract_founder_profile(
    startup_description: str, target_amount: str = "", demo_mode: bool = False
) -> dict[str, Any]:
    """Step 1: Extract structured founder profile JSON via Granite chat() or Offline Demo Mode."""
    if is_demo_mode(demo_mode):
        return _offline_extract_profile(startup_description, target_amount)

    target_inr = _parse_target_amount_inr(target_amount)
    system_msg = (
        "You are a precise startup profile extraction agent for Indian government grants. "
        "Return ONLY a valid JSON object with no markdown fences or extra text."
    )
    user_msg = f"""Extract the following fields from the founder's description:
- "stage": MUST be exactly one of ["Ideation", "Prototype", "MVP", "Early Traction", "Scaling"]
- "sector": Primary sector (e.g., "AgriTech", "HealthTech", "Defence", "Drones", "AI/ML", "CleanTech", "FinTech", "SaaS", "Hardware", "BioTech", "Manufacturing", "EdTech")
- "dpiit_registered": boolean (true if DPIIT recognized / Startup India registered, else false)
- "funding_needed_inr": integer in Indian Rupees (e.g., 1500000 for 15 Lakhs; default 1000000 if unspecified)
- "state": Indian state mentioned (e.g., "Karnataka", "Maharashtra", "Delhi", or "Pan-India" if unspecified)
- "entity_type": e.g., "Student / Individual", "Private Limited", "LLP", "MSME", or "Unregistered"

Founder Description:
\"\"\"{startup_description}\"\"\"
Optional Target Amount Hint: "{target_amount}"

JSON Output:"""

    try:
        raw_response = _chat_completion(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=300,
            temperature=0.0,
        )
    except WatsonxServiceError:
        result = _offline_extract_profile(startup_description, target_amount)
        result["_service_degraded"] = True
        return result
    return _safe_parse_json(raw_response, target_amount_inr=target_inr)


def load_grants_dataset() -> list[dict[str, Any]]:
    """Load the verified Indian startup grants JSON dataset."""
    with DATA_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _format_inr(amount: int) -> str:
    """Format an integer INR amount into readable Lakhs/Crores."""
    if amount >= 10_000_000:
        crores = amount / 10_000_000
        return f"₹{crores:.2f} Cr".replace(".00", "")
    if amount >= 100_000:
        lakhs = amount / 100_000
        return f"₹{lakhs:.1f} Lakhs".replace(".0", "")
    return f"₹{amount:,}"


def _score_single_scheme(
    scheme: dict[str, Any],
    profile: dict[str, Any],
    startup_description: str = "",
) -> dict[str, Any]:
    """Score one grant scheme against a founder profile."""
    desc_lower = startup_description.lower()
    stage = profile.get("stage", "Prototype")
    sector = str(profile.get("sector", "DeepTech")).lower()
    dpiit_registered = bool(profile.get("dpiit_registered", False))
    funding_needed = int(profile.get("funding_needed_inr", 1_000_000))
    state = str(profile.get("state", "Pan-India")).lower()

    stage_index = VALID_STAGES.index(stage) if stage in VALID_STAGES else 1
    score = 0
    reasons: list[str] = []
    warnings: list[str] = []

    # 1. Stage alignment (max 35 pts)
    eligible_stages = scheme.get("stage_eligible", [])
    if stage in eligible_stages:
        score += 35
        reasons.append(f"Directly supports {stage}-stage startups.")
    else:
        eligible_indices = [VALID_STAGES.index(s) for s in eligible_stages if s in VALID_STAGES]
        if any(abs(idx - stage_index) == 1 for idx in eligible_indices):
            score += 15
            warnings.append(
                f"Targets {', '.join(eligible_stages)} stages; your startup is at {stage}."
            )
        else:
            warnings.append(f"Stage mismatch: scheme targets {', '.join(eligible_stages)}.")

    # 2. Sector alignment (max 30 pts)
    target_sectors = [s.lower() for s in scheme.get("target_sectors", [])]
    sector_tokens = [tok for tok in re.split(r"[\s/,&-]+", sector) if len(tok) > 2]
    direct_sector_match = any(
        sector in ts or ts in sector or any(tok in ts for tok in sector_tokens)
        for ts in target_sectors
    )
    desc_sector_match = any(
        ts in desc_lower for ts in target_sectors if ts != "sector agnostic"
    )

    if direct_sector_match or desc_sector_match:
        score += 30
        reasons.append(f"Strong sector alignment with {profile.get('sector', 'your domain')}.")
    elif "sector agnostic" in target_sectors:
        score += 20
        reasons.append("Sector-agnostic scheme open to your domain.")
    else:
        warnings.append(
            f"Primary focus is {', '.join(scheme.get('target_sectors', [])[:4])}."
        )

    # 3. DPIIT requirement (max 15 pts)
    if not scheme.get("dpiit_required", False):
        score += 15
        reasons.append("No prior DPIIT recognition mandatory to apply.")
    elif dpiit_registered:
        score += 15
        reasons.append("Meets mandatory DPIIT Startup India recognition criteria.")
    else:
        warnings.append(
            "Missing prerequisite: DPIIT Startup India recognition is required before applying."
        )

    # 4. Funding cap fit (max 15 pts)
    max_grant = int(scheme.get("max_grant_inr", 0))
    if funding_needed <= max_grant:
        score += 15
        reasons.append(
            f"Funding cap ({_format_inr(max_grant)}) covers your target ask ({_format_inr(funding_needed)})."
        )
    elif funding_needed <= max_grant * 1.5:
        score += 8
        warnings.append(
            f"Scheme cap ({_format_inr(max_grant)}) is slightly below your {_format_inr(funding_needed)} target."
        )
    else:
        score += 2
        warnings.append(
            f"Funding cap ({_format_inr(max_grant)}) covers only part of your {_format_inr(funding_needed)} ask."
        )

    # 5. State & special eligibility bonuses / prerequisites
    scheme_id = scheme.get("scheme_id", "")
    if scheme_id == "KARNATAKA-ELEVATE":
        if (
            "karnataka" in state
            or "bengaluru" in desc_lower
            or "bangalore" in desc_lower
            or "karnataka" in desc_lower
        ):
            score += 10
            reasons.append("Karnataka-based startup matches regional Elevate eligibility.")
        else:
            score -= 15
            warnings.append("Requires startup registration in Karnataka.")
    elif scheme_id in {"WEP-DST-SEED", "STAND-UP-INDIA"}:
        if any(k in desc_lower for k in ("woman", "women", "female", "sc/st")):
            score += 10
            reasons.append("Matches women/underrepresented founder priority criteria.")
        else:
            warnings.append("Requires 51%+ women (or SC/ST for Stand-Up India) promoter stake.")
    else:
        score += 5

    final_score = max(0, min(99, score))
    enriched = dict(scheme)
    enriched["match_score"] = final_score
    enriched["max_grant_formatted"] = _format_inr(max_grant)
    enriched["funding_type"] = FUNDING_TYPE_MAP.get(scheme_id, "Pure Grant (Non-Dilutive)")
    enriched["match_reasons"] = reasons
    enriched["missing_prerequisites"] = warnings
    return enriched


def match_and_score_grants(
    profile: dict[str, Any], startup_description: str = ""
) -> list[dict[str, Any]]:
    """Step 2: RAG Eligibility Matcher & Scorer returning top 4 ranked schemes."""
    grants = load_grants_dataset()
    scored_schemes = [
        _score_single_scheme(scheme, profile, startup_description) for scheme in grants
    ]
    scored_schemes.sort(key=lambda item: item["match_score"], reverse=True)
    return scored_schemes[:4]


def compare_schemes(
    profile: dict[str, Any], scheme_ids: list[str] | None = None
) -> list[dict[str, Any]]:
    """Build a structured side-by-side comparison matrix across matched schemes."""
    grants = load_grants_dataset()
    by_id = {g["scheme_id"]: g for g in grants}

    if scheme_ids:
        selected = [by_id[sid] for sid in scheme_ids if sid in by_id]
    else:
        selected = match_and_score_grants(profile)

    matrix: list[dict[str, Any]] = []
    for scheme in selected:
        scored = (
            scheme
            if "match_score" in scheme
            else _score_single_scheme(scheme, profile)
        )
        reasons = scored.get("match_reasons") or []
        best_fit = (
            reasons[0]
            if reasons
            else f"Supports {', '.join(scored.get('stage_eligible', []))} stage."
        )
        matrix.append(
            {
                "scheme_id": scored["scheme_id"],
                "scheme_name": scored["scheme_name"],
                "ministry_or_agency": scored["ministry_or_agency"],
                "max_grant_inr": scored["max_grant_inr"],
                "max_grant_formatted": scored["max_grant_formatted"],
                "funding_type": scored["funding_type"],
                "dpiit_required": "Mandatory" if scored.get("dpiit_required") else "Optional",
                "match_score": scored["match_score"],
                "best_fit_reason": best_fit,
            }
        )
    return matrix


def compute_readiness_rating(
    profile: dict[str, Any],
    matched_schemes: list[dict[str, Any]],
    pdf_provided: bool = False,
) -> dict[str, Any]:
    """Compute a 0-100 Grant Readiness Rating, A-D grade, 5-factor breakdown, and next action."""
    top = matched_schemes[0] if matched_schemes else {}
    stage = profile.get("stage", "Prototype")
    dpiit_ok = bool(profile.get("dpiit_registered", False))
    has_pdf = bool(pdf_provided or profile.get("pdf_provided", False))
    funding_needed = int(profile.get("funding_needed_inr", 1_000_000))

    # 1. Stage alignment
    top_stages = top.get("stage_eligible", [])
    if stage in top_stages:
        stage_alignment = 100
    elif top_stages:
        stage_alignment = 60
    else:
        stage_alignment = 40

    # 2. Compliance / DPIIT
    compliance_dpiit = 100 if dpiit_ok else 50

    # 3. Evidence / PDF provided
    evidence_pdf_provided = 100 if has_pdf else 40

    # 4. Funding fit
    top_cap = int(top.get("max_grant_inr", 1_000_000))
    if funding_needed <= top_cap:
        funding_fit = 100
    elif funding_needed <= top_cap * 1.5:
        funding_fit = 70
    else:
        funding_fit = 40

    # 5. Scheme coverage
    if matched_schemes:
        avg_match = sum(int(s.get("match_score", 0)) for s in matched_schemes) / len(matched_schemes)
        scheme_coverage = max(30, min(100, round(avg_match)))
    else:
        scheme_coverage = 30

    weighted_score = round(
        0.25 * stage_alignment
        + 0.25 * compliance_dpiit
        + 0.15 * evidence_pdf_provided
        + 0.20 * funding_fit
        + 0.15 * scheme_coverage
    )
    score = max(0, min(100, weighted_score))

    if score >= 85:
        grade = "A"
    elif score >= 70:
        grade = "B"
    elif score >= 55:
        grade = "C"
    else:
        grade = "D"

    if not dpiit_ok:
        next_best_action = (
            "Obtain DPIIT Startup India recognition via NSWS to unlock high-cap central grants like SISFS & iDEX."
        )
    elif not has_pdf:
        next_best_action = (
            "Upload a concise PDF pitch deck or concept note to boost technical evidence readiness."
        )
    elif funding_needed > top_cap:
        next_best_action = (
            f"Align your initial milestone budget to {_format_inr(top_cap)} for {top.get('scheme_id', 'your top scheme')}."
        )
    else:
        next_best_action = (
            f"Secure incubator endorsement and submit your {top.get('scheme_id', 'grant')} application pack."
        )

    return {
        "score": score,
        "grade": grade,
        "factors": {
            "stage_alignment": stage_alignment,
            "compliance_dpiit": compliance_dpiit,
            "evidence_pdf_provided": evidence_pdf_provided,
            "funding_fit": funding_fit,
            "scheme_coverage": scheme_coverage,
        },
        "next_best_action": next_best_action,
    }


def _is_scheme_unlocked(scheme: dict[str, Any], profile: dict[str, Any]) -> bool:
    """Determine if a scheme's core hard gates (stage, DPIIT, state) are satisfied."""
    stage = profile.get("stage", "Prototype")
    if stage not in scheme.get("stage_eligible", []):
        return False
    if scheme.get("dpiit_required", False) and not profile.get("dpiit_registered", False):
        return False
    if scheme.get("scheme_id") == "KARNATAKA-ELEVATE":
        if "karnataka" not in str(profile.get("state", "")).lower():
            return False
    return True


def compute_what_if_unlocks(profile: dict[str, Any]) -> list[dict[str, Any]]:
    """Simulate counterfactual founder upgrades and compute newly unlocked schemes & INR caps."""
    grants = load_grants_dataset()
    baseline_ids = {g["scheme_id"] for g in grants if _is_scheme_unlocked(g, profile)}

    scenarios: list[tuple[str, str, dict[str, Any]]] = []

    dpiit_profile = dict(profile)
    dpiit_profile["dpiit_registered"] = True
    scenarios.append(("dpiit", "Obtain DPIIT Recognition via NSWS", dpiit_profile))

    mvp_profile = dict(profile)
    if mvp_profile.get("stage") in {"Ideation", "Prototype"}:
        mvp_profile["stage"] = "MVP"
    elif mvp_profile.get("stage") == "MVP":
        mvp_profile["stage"] = "Early Traction"
    scenarios.append(("mvp", "Advance from Ideation/Prototype to Working MVP", mvp_profile))

    corp_profile = dict(profile)
    corp_profile["entity_type"] = "Private Limited"
    corp_profile["dpiit_registered"] = True
    scenarios.append(("incorporate", "Incorporate as Pvt Ltd / LLP", corp_profile))

    results: list[dict[str, Any]] = []
    for scenario_id, label, sim_profile in scenarios:
        sim_unlocked = [g for g in grants if _is_scheme_unlocked(g, sim_profile)]
        newly_unlocked = [g for g in sim_unlocked if g["scheme_id"] not in baseline_ids]
        additional_inr = sum(int(g.get("max_grant_inr", 0)) for g in newly_unlocked)
        additional_fmt = _format_inr(additional_inr) if additional_inr > 0 else "₹0"

        if newly_unlocked:
            summary = f"{label} → unlocks {len(newly_unlocked)} more scheme{'s' if len(newly_unlocked) > 1 else ''} (+{additional_fmt})"
        else:
            summary = f"{label} → all matching schemes already unlocked"

        results.append(
            {
                "id": scenario_id,
                "label": label,
                "newly_unlocked_count": len(newly_unlocked),
                "additional_funding_inr": additional_inr,
                "additional_funding_formatted": additional_fmt,
                "summary": summary,
                "unlocked_schemes": [
                    {
                        "scheme_id": g["scheme_id"],
                        "scheme_name": g["scheme_name"],
                        "ministry_or_agency": g["ministry_or_agency"],
                        "max_grant_formatted": _format_inr(int(g["max_grant_inr"])),
                    }
                    for g in newly_unlocked
                ],
            }
        )
    return results


def verify_proposal_citations(
    proposal_text: str, scheme_record: dict[str, Any]
) -> dict[str, Any]:
    """Audit generated proposal claims against the selected scheme's JSON record."""
    text_lower = proposal_text.lower()
    verified_claims: list[str] = []
    flagged_claims: list[str] = []

    scheme_id = str(scheme_record.get("scheme_id", ""))
    scheme_name = str(scheme_record.get("scheme_name", ""))
    agency = str(scheme_record.get("ministry_or_agency", ""))
    max_grant_inr = int(scheme_record.get("max_grant_inr", 0))
    dpiit_required = bool(scheme_record.get("dpiit_required", False))

    # 1. Scheme identity check
    name_tokens = [tok.lower() for tok in re.split(r"[\s()-]+", scheme_name) if len(tok) > 3]
    if scheme_id.lower() in text_lower or any(tok in text_lower for tok in name_tokens[:2]):
        verified_claims.append(f"References target scheme ({scheme_id}).")
    else:
        flagged_claims.append(f"Proposal does not explicitly name {scheme_id}.")

    # 2. Agency / Ministry check
    agency_tokens = [tok.lower() for tok in re.split(r"[\s(),&-]+", agency) if len(tok) >= 3]
    if any(tok in text_lower for tok in agency_tokens):
        verified_claims.append(f"Aligned with {agency}.")
    else:
        flagged_claims.append(f"Missing explicit reference to administering agency ({agency}).")

    # 3. Funding cap audit
    over_cap_amounts: list[str] = []
    for match in re.finditer(
        r"₹\s*(\d+(?:\.\d+)?)\s*(crore|cr|lakh|lakhs|lac|l)?",
        proposal_text,
        flags=re.IGNORECASE,
    ):
        val = float(match.group(1))
        unit = (match.group(2) or "").lower()
        if unit in {"crore", "cr"}:
            amt = int(val * 10_000_000)
        elif unit in {"lakh", "lakhs", "lac", "l"}:
            amt = int(val * 100_000)
        else:
            amt = int(val)
        if max_grant_inr > 0 and amt > int(max_grant_inr * 1.05):
            over_cap_amounts.append(match.group(0))

    if over_cap_amounts:
        flagged_claims.append(
            f"Cited amount ({over_cap_amounts[0]}) exceeds scheme max cap ({_format_inr(max_grant_inr)})."
        )
    else:
        verified_claims.append(
            f"All INR budget figures stay within the {_format_inr(max_grant_inr)} scheme cap."
        )

    # 4. DPIIT rule consistency
    if not dpiit_required and "dpiit is mandatory" in text_lower:
        flagged_claims.append(
            f"False claim: DPIIT registration is optional for {scheme_id}."
        )
    elif dpiit_required:
        if "dpiit" in text_lower:
            verified_claims.append("Correctly reflects mandatory DPIIT recognition requirement.")
        else:
            flagged_claims.append(
                f"Checklist omits mandatory DPIIT recognition requirement for {scheme_id}."
            )
    else:
        verified_claims.append("DPIIT eligibility rules accurately represented.")

    # 5. Document checklist grounding
    docs = scheme_record.get("documents_required", [])
    matched_docs = sum(
        1
        for doc in docs
        if any(tok.lower() in text_lower for tok in re.split(r"[\s/&()-]+", doc) if len(tok) > 3)
    )
    if docs and matched_docs >= max(1, len(docs) // 2):
        verified_claims.append(
            f"Checklist grounded in {matched_docs}/{len(docs)} required scheme documents."
        )
    elif docs:
        flagged_claims.append(
            f"Only {matched_docs}/{len(docs)} required documents referenced in checklist."
        )

    total_checks = len(verified_claims) + len(flagged_claims)
    confidence = round((len(verified_claims) / total_checks) * 100) if total_checks else 100

    return {
        "status": "Grounded & Verified" if not flagged_claims else "Review Flagged Claim",
        "verified_claims": verified_claims,
        "flagged_claims": flagged_claims,
        "grounded_confidence": confidence,
    }


def generate_decision_receipt(
    profile: dict[str, Any],
    ranked_scheme_ids: list[str],
    model_id: str | None = None,
    timestamp_utc: str | None = None,
) -> dict[str, str]:
    """Generate a deterministic SHA-256 Decision Receipt over profile, schemes, and timestamp."""
    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    active_model = model_id or get_active_model_id()
    canonical_payload = json.dumps(
        {
            "profile": profile,
            "ranked_scheme_ids": ranked_scheme_ids,
            "timestamp_utc": ts,
            "model_id": active_model,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()
    return {
        "receipt_id": f"BG-{digest[:12].upper()}",
        "timestamp_utc": ts,
        "model_id": active_model,
        "sha256_checksum": digest,
    }


def _offline_draft_proposal(
    startup_description: str,
    profile: dict[str, Any],
    scheme_record: dict[str, Any],
    refinement_instruction: str = "",
) -> str:
    """Deterministic, scheme-grounded proposal generator for Offline Demo Mode."""
    scheme_name = scheme_record["scheme_name"]
    agency = scheme_record["ministry_or_agency"]
    max_grant = int(scheme_record["max_grant_inr"])
    max_fmt = scheme_record.get("max_grant_formatted") or _format_inr(max_grant)
    sector = profile.get("sector", "DeepTech")
    stage = profile.get("stage", "Prototype")
    state = profile.get("state", "India")
    refine_lower = refinement_instruction.lower()

    if "100-word" in refine_lower or "shorten" in refine_lower:
        pitch = (
            f"Our {stage}-stage {sector} venture in {state} addresses a critical operational gap "
            f"with an indigenous, scalable solution aligned to {agency}'s mandate under {scheme_name}. "
            f"By leveraging validated engineering and localized deployment, we reduce costs for Indian "
            f"adopters while creating measurable socio-economic impact. Funding up to {max_fmt} will "
            f"accelerate field validation, regulatory readiness, and commercial pilot deployment."
        )
    else:
        pitch = (
            f"Our {stage}-stage {sector} startup based in {state} is solving a high-priority national "
            f"challenge through indigenous technology development and field-ready engineering. "
            f"Building on our core innovation ({startup_description[:160].strip()}), our solution "
            f"delivers measurable efficiency gains, affordability, and reliability for Indian end-users "
            f"who currently rely on fragmented or imported alternatives. Under {scheme_name} "
            f"administered by {agency}, support up to {max_fmt} directly bridges the critical "
            f"valley between {stage.lower()} validation and commercial deployment. This grant will "
            f"enable rigorous testing, IP protection, and pilot partnerships across target Indian "
            f"districts while positioning the venture for follow-on institutional investment."
        )

    m1 = int(max_grant * 0.35)
    m2 = int(max_grant * 0.30)
    m3 = int(max_grant * 0.20)
    m4 = max_grant - (m1 + m2 + m3)

    if "r&d" in refine_lower or "hardware" in refine_lower or "prototyping" in refine_lower:
        m1 = int(max_grant * 0.45)
        m2 = int(max_grant * 0.30)
        m3 = int(max_grant * 0.15)
        m4 = max_grant - (m1 + m2 + m3)

    budget_lines = [
        f"- **Milestone 1 (Months 1–4) — Core R&D, Architecture & Prototyping ({_format_inr(m1)}):** Component procurement, fabrication, and lab/bench validation.",
        f"- **Milestone 2 (Months 5–8) — Field Trials & Iteration ({_format_inr(m2)}):** Deployment of test units, user feedback, and reliability engineering.",
        f"- **Milestone 3 (Months 9–12) — Compliance, IP & Certification ({_format_inr(m3)}):** Patent filing, standards testing, and quality assurance.",
        f"- **Milestone 4 (Months 13–15) — Pilot Commercialization ({_format_inr(m4)}):** Go-to-market readiness and early adopter onboarding (Total: {max_fmt}).",
    ]

    docs_lines = [f"- [ ] {doc}" for doc in scheme_record.get("documents_required", [])]
    if scheme_record.get("dpiit_required") and not profile.get("dpiit_registered"):
        docs_lines.insert(
            0,
            "- [ ] **Prerequisite Action:** Complete DPIIT Startup India recognition via NSWS before submission.",
        )

    sections = [
        f"### 1. Executive Problem-Solution Pitch\n{pitch}",
        "### 2. Milestone-Based Budget Utilization Plan\n" + "\n".join(budget_lines),
        "### 3. Application Readiness & Document Checklist\n" + "\n".join(docs_lines),
    ]

    if "risk" in refine_lower:
        sections.append(
            "### 4. Technical & Commercial Risk Mitigation\n"
            "- **Supply Chain & Component Lead Times:** Maintain dual-vendor sourcing for critical hardware/cloud modules.\n"
            "- **Field Reliability Risk:** Conduct phased pilot testing across 2–3 controlled sites prior to scale-up.\n"
            "- **Regulatory & Adoption Risk:** Engage incubator mentors and domain advisors early for compliance sign-off."
        )

    return "\n\n".join(sections)


def draft_grant_proposal(
    startup_description: str,
    profile: dict[str, Any],
    top_scheme: dict[str, Any],
    refinement_instruction: str = "",
    demo_mode: bool = False,
) -> str:
    """Step 3: Draft proposal grounded strictly on the selected scheme's JSON record."""
    if is_demo_mode(demo_mode):
        return _offline_draft_proposal(
            startup_description=startup_description,
            profile=profile,
            scheme_record=top_scheme,
            refinement_instruction=refinement_instruction,
        )

    max_grant_formatted = top_scheme.get("max_grant_formatted") or _format_inr(
        int(top_scheme.get("max_grant_inr", 0))
    )
    scheme_context = json.dumps(
        {
            "scheme_id": top_scheme["scheme_id"],
            "scheme_name": top_scheme["scheme_name"],
            "ministry_or_agency": top_scheme["ministry_or_agency"],
            "max_grant_inr": top_scheme["max_grant_inr"],
            "max_grant_formatted": max_grant_formatted,
            "stage_eligible": top_scheme["stage_eligible"],
            "dpiit_required": top_scheme["dpiit_required"],
            "summary": top_scheme["summary"],
            "eligibility_criteria": top_scheme["eligibility_criteria"],
            "documents_required": top_scheme["documents_required"],
            "portal_url": top_scheme["portal_url"],
        },
        indent=2,
    )

    refinement_block = (
        f"\nAdditional Founder Refinement Instruction (MUST APPLY):\n{refinement_instruction.strip()}\n"
        if refinement_instruction.strip()
        else ""
    )

    system_msg = (
        "You are an expert Indian startup grant proposal writer. "
        "Draft a tailored, submission-ready grant application package grounded STRICTLY in the "
        "provided scheme record and founder profile. Never invent scheme rules or funding limits."
    )
    user_msg = f"""Founder Startup Description:
\"\"\"{startup_description or 'Early-stage Indian startup matching the profile below.'}\"\"\"

Extracted Founder Profile:
{json.dumps(profile, indent=2)}

Selected Scheme Record (Ground Truth):
{scheme_context}
{refinement_block}
Generate the response with these exact three sections in clean Markdown:

### 1. Executive Problem-Solution Pitch
(Write ~150 words tailored to {top_scheme['scheme_name']} highlighting the problem, innovation, Indian market impact, and why the startup fits {top_scheme['ministry_or_agency']}'s mandate.)

### 2. Milestone-Based Budget Utilization Plan
(Break down a realistic 3-to-4 milestone budget totaling up to {max_grant_formatted} ({top_scheme['max_grant_inr']} INR), specifying deliverables and INR allocations per milestone.)

### 3. Application Readiness & Document Checklist
(List each required document from the scheme record as a checklist item, and explicitly call out any missing prerequisites such as DPIIT registration, incubator endorsement, or state registration.)
"""

    try:
        return _chat_completion(
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg},
            ],
            max_tokens=950,
            temperature=0.3,
        )
    except WatsonxServiceError:
        # Callers that need to detect degradation should catch WatsonxServiceError
        # themselves; for direct callers (e.g. /api/draft) we re-raise so the
        # pipeline-level handler can set service_degraded.
        raise


def draft_for_specific_scheme(
    profile: dict[str, Any],
    scheme_id: str,
    refinement_instruction: str = "",
    startup_description: str = "",
    demo_mode: bool = False,
) -> dict[str, Any]:
    """Generate or refine a tailored proposal for any matched scheme by scheme_id."""
    grants = load_grants_dataset()
    scheme = next((g for g in grants if g["scheme_id"] == scheme_id), None)
    if scheme is None:
        raise ValueError(f"Unknown scheme_id: '{scheme_id}'.")

    scored_scheme = _score_single_scheme(scheme, profile, startup_description)
    effective_desc = startup_description.strip() or (
        f"{profile.get('stage', 'Prototype')}-stage {profile.get('sector', 'Tech')} "
        f"startup ({profile.get('entity_type', 'Startup')}) based in "
        f"{profile.get('state', 'India')} seeking {_format_inr(int(profile.get('funding_needed_inr', 1000000)))}."
    )
    proposal_draft = draft_grant_proposal(
        startup_description=effective_desc,
        profile=profile,
        top_scheme=scored_scheme,
        refinement_instruction=refinement_instruction,
        demo_mode=demo_mode,
    )
    citation_gate = verify_proposal_citations(proposal_draft, scored_scheme)
    receipt = generate_decision_receipt(
        profile=profile,
        ranked_scheme_ids=[scored_scheme["scheme_id"]],
    )
    return {
        "scheme_id": scored_scheme["scheme_id"],
        "scheme_name": scored_scheme["scheme_name"],
        "proposal_draft": proposal_draft,
        "citation_gate": citation_gate,
        "decision_receipt": receipt,
        "execution_mode": "demo" if is_demo_mode(demo_mode) else "live",
    }


def run_grant_finder_pipeline(
    startup_description: str,
    target_amount: str = "",
    pdf_provided: bool = False,
    demo_mode: bool = False,
) -> dict[str, Any]:
    """Execute the full 3-step Agentic RAG pipeline and return trace, ratings, unlocks, and receipts."""
    use_demo = is_demo_mode(demo_mode)
    service_degraded = False  # set to True if watsonx.ai rate-limits mid-pipeline
    trace: list[dict[str, Any]] = []

    # Step 1: Profile Extraction
    t0 = time.perf_counter()
    profile = extract_founder_profile(startup_description, target_amount, demo_mode=use_demo)
    # _service_degraded is set when extract_founder_profile catches a WatsonxServiceError
    if profile.pop("_service_degraded", False):
        service_degraded = True
    t1 = time.perf_counter()
    trace.append(
        {
            "step": 1,
            "name": "Profile Extractor Agent",
            "status": "completed",
            "duration_ms": round((t1 - t0) * 1000),
            "summary": (
                f"Extracted {profile['stage']} stage | {profile['sector']} | "
                f"DPIIT: {'Yes' if profile['dpiit_registered'] else 'No'} | "
                f"Target: {_format_inr(profile['funding_needed_inr'])} | "
                f"State: {profile['state']}"
            ),
        }
    )

    # Step 2: RAG Eligibility Matcher, Scorer, Readiness & What-If Radar
    t2 = time.perf_counter()
    top_schemes = match_and_score_grants(profile, startup_description)
    comparison_matrix = compare_schemes(profile, [s["scheme_id"] for s in top_schemes])
    readiness_rating = compute_readiness_rating(profile, top_schemes, pdf_provided=pdf_provided)
    what_if_unlocks = compute_what_if_unlocks(profile)
    t3 = time.perf_counter()
    top_scheme = top_schemes[0]
    trace.append(
        {
            "step": 2,
            "name": "RAG Eligibility Matcher & Scorer",
            "status": "completed",
            "duration_ms": round((t3 - t2) * 1000),
            "summary": (
                f"Evaluated 12 schemes; Readiness {readiness_rating['score']}/100 ({readiness_rating['grade']}). "
                f"#1 Match: {top_scheme['scheme_name']} ({top_scheme['match_score']}% fit)"
            ),
        }
    )

    # Step 3: Proposal Synthesis & Citation Gate
    t4 = time.perf_counter()
    try:
        proposal_draft = draft_grant_proposal(
            startup_description, profile, top_scheme, demo_mode=use_demo
        )
    except WatsonxServiceError:
        service_degraded = True
        proposal_draft = _offline_draft_proposal(
            startup_description=startup_description,
            profile=profile,
            scheme_record=top_scheme,
        )
    citation_gate = verify_proposal_citations(proposal_draft, top_scheme)
    receipt = generate_decision_receipt(
        profile=profile,
        ranked_scheme_ids=[s["scheme_id"] for s in top_schemes],
    )
    t5 = time.perf_counter()
    trace.append(
        {
            "step": 3,
            "name": "Granite Proposal & Citation Gate",
            "status": "completed",
            "duration_ms": round((t5 - t4) * 1000),
            "summary": (
                f"Drafted proposal for {top_scheme['scheme_id']}; "
                f"Citation Gate: {citation_gate['status']} ({citation_gate['grounded_confidence']}%)."
            ),
        }
    )

    return {
        "execution_mode": "demo" if (use_demo or service_degraded) else "live",
        "extracted_profile": profile,
        "agent_trace": trace,
        "readiness_rating": readiness_rating,
        "what_if_unlocks": what_if_unlocks,
        "top_schemes": top_schemes,
        "comparison_matrix": comparison_matrix,
        "top_scheme_id": top_scheme["scheme_id"],
        "top_scheme_name": top_scheme["scheme_name"],
        "proposal_draft": proposal_draft,
        "citation_gate": citation_gate,
        "decision_receipt": receipt,
    }
