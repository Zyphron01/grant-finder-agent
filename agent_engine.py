"""3-Step Agentic RAG Pipeline for BharatGrant AI using IBM watsonx.ai & Granite."""

import json
import os
import re
import time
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


class ConfigurationError(Exception):
    """Raised when required IBM watsonx.ai credentials are missing or invalid."""


def validate_watsonx_config() -> dict[str, str]:
    """Validate and return IBM watsonx.ai configuration from environment variables."""
    api_key = os.getenv("IBM_CLOUD_API_KEY", "").strip()
    project_id = os.getenv("WATSONX_PROJECT_ID", "").strip()
    url = os.getenv("WATSONX_URL", "https://us-south.ml.cloud.ibm.com").strip()
    model_id = os.getenv("WATSONX_MODEL_ID", "ibm/granite-3-8b-instruct").strip()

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
    """Call IBM Granite via ModelInference.chat() to avoid deprecation warnings."""
    model = _create_granite_model()
    response = model.chat(
        messages=messages,
        params={
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
    )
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


def extract_founder_profile(startup_description: str, target_amount: str = "") -> dict[str, Any]:
    """Step 1: Call IBM Granite via chat() to extract structured founder profile JSON."""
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

    raw_response = _chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=300,
        temperature=0.0,
    )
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


def draft_grant_proposal(
    startup_description: str,
    profile: dict[str, Any],
    top_scheme: dict[str, Any],
    refinement_instruction: str = "",
) -> str:
    """Step 3: Call IBM Granite via chat() grounded strictly on the selected scheme's JSON."""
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

    return _chat_completion(
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=950,
        temperature=0.3,
    )


def draft_for_specific_scheme(
    profile: dict[str, Any],
    scheme_id: str,
    refinement_instruction: str = "",
    startup_description: str = "",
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
    )
    return {
        "scheme_id": scored_scheme["scheme_id"],
        "scheme_name": scored_scheme["scheme_name"],
        "proposal_draft": proposal_draft,
    }


def run_grant_finder_pipeline(
    startup_description: str, target_amount: str = ""
) -> dict[str, Any]:
    """Execute the full 3-step Agentic RAG pipeline and return trace + results."""
    trace: list[dict[str, Any]] = []

    # Step 1: Profile Extraction
    t0 = time.perf_counter()
    profile = extract_founder_profile(startup_description, target_amount)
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

    # Step 2: RAG Eligibility Matcher & Scorer
    t2 = time.perf_counter()
    top_schemes = match_and_score_grants(profile, startup_description)
    comparison_matrix = compare_schemes(
        profile, [s["scheme_id"] for s in top_schemes]
    )
    t3 = time.perf_counter()
    top_scheme = top_schemes[0]
    trace.append(
        {
            "step": 2,
            "name": "RAG Eligibility Matcher & Scorer",
            "status": "completed",
            "duration_ms": round((t3 - t2) * 1000),
            "summary": (
                f"Evaluated 12 Indian government schemes; ranked top 4. "
                f"#1 Match: {top_scheme['scheme_name']} ({top_scheme['match_score']}% fit)"
            ),
        }
    )

    # Step 3: Proposal & Checklist Synthesis
    t4 = time.perf_counter()
    proposal_draft = draft_grant_proposal(startup_description, profile, top_scheme)
    t5 = time.perf_counter()
    trace.append(
        {
            "step": 3,
            "name": "Granite Proposal & Checklist Drafter",
            "status": "completed",
            "duration_ms": round((t5 - t4) * 1000),
            "summary": (
                f"Synthesized 150-word pitch, milestone budget up to "
                f"{top_scheme['max_grant_formatted']}, and readiness checklist for {top_scheme['scheme_id']}."
            ),
        }
    )

    return {
        "extracted_profile": profile,
        "agent_trace": trace,
        "top_schemes": top_schemes,
        "comparison_matrix": comparison_matrix,
        "top_scheme_id": top_scheme["scheme_id"],
        "top_scheme_name": top_scheme["scheme_name"],
        "proposal_draft": proposal_draft,
    }
