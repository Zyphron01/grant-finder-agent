"""Flask web application for BharatGrant AI — Startup Funding & Proposal Agent."""

import io
import os
from dotenv import load_dotenv
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

from agent_engine import (
    ConfigurationError,
    draft_for_specific_scheme,
    is_demo_mode,
    run_grant_finder_pipeline,
)

load_dotenv()

app = Flask(__name__)

MAX_PDF_CHARS = 6000


def _extract_pdf_text(file_storage) -> str:
    """Extract text from an uploaded PDF file using pypdf."""
    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("Uploaded PDF file is empty.")
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    combined = "\n".join(part.strip() for part in pages_text if part.strip()).strip()
    if not combined:
        raise ValueError(
            "Could not extract readable text from the uploaded PDF. Please paste a summary in the description box."
        )
    return combined[:MAX_PDF_CHARS]


def _parse_bool(value) -> bool:
    """Parse boolean flag from JSON or form-data."""
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"true", "1", "yes", "on"}


@app.route("/", methods=["GET"])
def index():
    """Render the main BharatGrant AI dashboard."""
    return render_template("index.html", initial_demo_mode=is_demo_mode())


@app.route("/api/analyze", methods=["POST"])
def analyze_startup():
    """Run the 3-step Agentic RAG grant finder pipeline (JSON or multipart PDF)."""
    pdf_text = ""
    if request.content_type and "multipart/form-data" in request.content_type:
        startup_description = str(request.form.get("startup_description", "")).strip()
        target_amount = str(request.form.get("target_amount", "")).strip()
        force_demo = _parse_bool(request.form.get("demo_mode"))
        uploaded_file = request.files.get("pitch_deck") or request.files.get("file")
        if uploaded_file and uploaded_file.filename:
            if not uploaded_file.filename.lower().endswith(".pdf"):
                return (
                    jsonify({"error": "Only PDF files (.pdf) are supported for pitch deck upload."}),
                    400,
                )
            try:
                pdf_text = _extract_pdf_text(uploaded_file)
            except Exception as exc:
                return jsonify({"error": f"PDF parsing failed: {exc}"}), 400
    else:
        payload = request.get_json(silent=True) or {}
        startup_description = str(payload.get("startup_description", "")).strip()
        target_amount = str(payload.get("target_amount", "")).strip()
        force_demo = _parse_bool(payload.get("demo_mode"))

    combined_description = startup_description
    if pdf_text:
        combined_description = (
            f"{startup_description}\n\n[Extracted Pitch Deck Content]\n{pdf_text}".strip()
        )

    if not combined_description:
        return (
            jsonify(
                {
                    "error": "Please provide a startup description or upload a readable PDF pitch deck."
                }
            ),
            400,
        )

    try:
        result = run_grant_finder_pipeline(
            startup_description=combined_description,
            target_amount=target_amount,
            pdf_provided=bool(pdf_text),
            demo_mode=force_demo,
        )
        result["pdf_ingested"] = bool(pdf_text)
        return jsonify(result), 200
    except ConfigurationError as exc:
        return jsonify({"error": str(exc), "error_type": "configuration"}), 400
    except Exception as exc:
        return (
            jsonify(
                {
                    "error": f"Failed to run watsonx.ai pipeline: {exc}",
                    "error_type": "execution",
                }
            ),
            500,
        )


@app.route("/api/draft", methods=["POST"])
def draft_proposal_endpoint():
    """Generate or refine a grant proposal for any selected scheme."""
    payload = request.get_json(silent=True) or {}
    profile = payload.get("profile")
    scheme_id = str(payload.get("scheme_id", "")).strip()
    refinement = str(payload.get("refinement", "")).strip()
    startup_description = str(payload.get("startup_description", "")).strip()
    force_demo = _parse_bool(payload.get("demo_mode"))

    if not isinstance(profile, dict) or not profile:
        return jsonify({"error": "A valid extracted 'profile' object is required."}), 400
    if not scheme_id:
        return jsonify({"error": "A target 'scheme_id' is required."}), 400

    try:
        result = draft_for_specific_scheme(
            profile=profile,
            scheme_id=scheme_id,
            refinement_instruction=refinement,
            startup_description=startup_description,
            demo_mode=force_demo,
        )
        return jsonify(result), 200
    except ConfigurationError as exc:
        return jsonify({"error": str(exc), "error_type": "configuration"}), 400
    except ValueError as exc:
        return jsonify({"error": str(exc), "error_type": "validation"}), 400
    except Exception as exc:
        return (
            jsonify(
                {
                    "error": f"Failed to draft proposal: {exc}",
                    "error_type": "execution",
                }
            ),
            500,
        )


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=True)
