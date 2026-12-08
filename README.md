# 🚀 BharatGrant AI — Startup Funding & Proposal Agent

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?style=flat-square&logo=flask&logoColor=white)
![IBM watsonx.ai](https://img.shields.io/badge/IBM-watsonx.ai-054ADA?style=flat-square)
![IBM Granite 4.0](https://img.shields.io/badge/IBM%20Granite-4.0-1F70C1?style=flat-square)
![Pytest](https://img.shields.io/badge/Pytest-13%20Passing-16A34A?style=flat-square&logo=pytest&logoColor=white)

**BharatGrant AI** is an Agentic RAG web application built for **Problem Statement No. 18 (AI Grant and Funding Finder for Startups)** under the **IBM SkillsBuild & AICTE University Engagement Internship (2026)**. It analyzes founder descriptions or uploaded PDF pitch decks, ranks eligible Indian government funding schemes, and synthesizes tailored, submission-ready grant proposals with milestone budgets.

---

## ✨ Core Capabilities

- **3-Step Agentic RAG Pipeline:** Powered by IBM watsonx.ai `ModelInference.chat()` (supporting `ibm/granite-4-h-small` and Granite instruct models) for structured profile extraction, deterministic eligibility scoring, and grounded proposal drafting.
- **12-Scheme Indian Startup Knowledge Base:** Verified dataset in `data/indian_startup_grants.json` covering **NIDHI-PRAYAS**, **SISFS**, **MeitY TIDE 2.0**, **MeitY SAMRIDH**, **BIRAC BIG**, **iDEX DISC**, **AIM ANIC**, **MSME Idea Hackathon**, **Karnataka Elevate**, **NIDHI-EIR**, **Stand-Up India**, and **WEP / DST-SEED**.
- **PDF Pitch Deck Ingestion:** Optional drag-and-drop `.pdf` upload parsed via `pypdf` and merged with founder text prior to profile extraction.
- **Side-by-Side Scheme Comparison Matrix:** Structured comparison across max grant cap, funding type (pure grant, convertible/debt, co-investment, or loan), DPIIT requirement, fit score, and best-fit rationale.
- **Per-Scheme Proposal Drafting & Iterative Refinement:** Generate a 150-word executive pitch, milestone-based INR budget plan, and document readiness checklist for any matched card, then refine iteratively with quick chips or custom instructions.
- **Grant Readiness Scorecard (`compute_readiness_rating`):** Computes a `0–100` score, `A–D` grade, 5-factor breakdown (`stage_alignment`, `compliance_dpiit`, `evidence_pdf_provided`, `funding_fit`, `scheme_coverage`), and highest-leverage next action.
- **What-If Unlock Radar (`compute_what_if_unlocks`):** Interactive counterfactual simulation toggles (e.g., DPIIT recognition, MVP milestone, Pvt Ltd/LLP incorporation) showing newly unlocked schemes and INR funding ceilings.
- **Citation Gate & SHA-256 Decision Receipts (`verify_proposal_citations`, `generate_decision_receipt`):** Audits generated proposals against the selected scheme's JSON record and embeds a verifiable SHA-256 receipt in the UI and `.md` export.
- **Automatic Offline Demo Mode (`is_demo_mode`):** Automatically runs deterministic extraction and scheme-grounded templates when watsonx.ai credentials are missing or `demo_mode: true` is passed, indicated by a live/demo header pill.
- **One-Click Export:** Copy formatted proposals to the clipboard or download a complete `.md` application pack with the embedded SHA-256 Decision Receipt.

---

## 🧠 Agentic RAG Pipeline

```mermaid
flowchart LR
    A["User Input / PDF Pitch Deck"] --> B["Step 1: Granite Profile Extractor"]
    B --> C["Step 2: RAG Eligibility Matcher & Scorer"]
    C --> D["Step 3: Grounded Proposal & Budget Synthesizer"]
    D --> E["Interactive Dashboard & .md Export"]
```

1. **Profile Extractor Agent (`extract_founder_profile`):** Extracts `stage`, `sector`, `dpiit_registered`, `funding_needed_inr`, `state`, and `entity_type` into validated JSON with safe fallback defaults.
2. **RAG Eligibility Matcher & Scorer (`match_and_score_grants` & `compare_schemes`):** Scores all 12 schemes on stage alignment, sector fit, DPIIT status, funding cap, and regional/special criteria, surfacing match reasons and missing prerequisite warnings.
3. **Proposal & Checklist Synthesizer (`draft_grant_proposal` & `draft_for_specific_scheme`):** Grounds IBM Granite strictly on the selected scheme's JSON record to draft the pitch, INR milestone budget, and document checklist—with support for multi-turn refinement instructions.

---

## 📁 Repository Structure

```text
grant-finder-agent/
├── app.py                          # Flask server (GET /, POST /api/analyze, POST /api/draft)
├── agent_engine.py                 # 3-step Agentic RAG pipeline & Granite chat() integration
├── requirements.txt                # Python dependencies (flask, ibm-watsonx-ai, pypdf, pytest, etc.)
├── .env.example                    # Environment variable template for IBM watsonx.ai
├── .gitignore                      # Ignores .env, .venv/, __pycache__/, and *.pyc
├── data/
│   └── indian_startup_grants.json  # 12 verified Indian government startup funding schemes
├── templates/
│   └── index.html                  # Responsive dashboard UI, PDF dropzone, comparison & refinement
├── static/
│   └── style.css                   # Dashboard styling
└── tests/
    └── test_agent.py               # Offline pytest suite (13 tests with mocked Granite & Demo Mode)
```

---

## ⚙️ Quick Start & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/Zyphron01/grant-finder-agent.git
cd grant-finder-agent
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and add your IBM Cloud / watsonx.ai credentials:
```bash
cp .env.example .env
```

```env
IBM_CLOUD_API_KEY=your_ibm_cloud_api_key_here
WATSONX_PROJECT_ID=your_watsonx_project_id_here
WATSONX_URL=https://us-south.ml.cloud.ibm.com
WATSONX_MODEL_ID=ibm/granite-4-h-small
```

### 4. Launch the Application
```bash
python app.py
```
Open **`http://127.0.0.1:5000`** in your browser.

---

## 🔌 API Endpoints

| Method | Endpoint | Input Payload | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Renders the BharatGrant AI dashboard (`templates/index.html`). |
| `POST` | `/api/analyze` | `application/json` (`startup_description`, `target_amount`) or `multipart/form-data` (optional `pitch_deck` PDF) | Executes the 3-step pipeline and returns extracted profile, trace, top 4 schemes, comparison matrix, and initial proposal. |
| `POST` | `/api/draft` | `application/json` (`profile`, `scheme_id`, optional `refinement`, `startup_description`) | Generates or refines a tailored proposal grounded on any selected `scheme_id`. |

---

## 🧪 Testing

Run the offline `pytest` suite:
```bash
pytest -v
```
`tests/test_agent.py` verifies `indian_startup_grants.json` schema integrity across all 12 schemes, eligibility ranking logic (`NIDHI-PRAYAS` for pre-DPIIT student prototypes; `IDEX-DISC` for defense drone startups), Grant Readiness Rating, What-If Unlock Radar, Citation Gate auditing, SHA-256 Decision Receipts, Offline Demo Mode, and Flask routes (`GET /`, `POST /api/analyze`, and `POST /api/draft`).

---

## 📦 Submission Artifacts & Author

- **Internship Artifacts:** `problemstatement.pdf` (Problem Statement No. 18 brief) and `projectpresentation.pptx` (final evaluation deck).
- **Author:** **Kiran K Hooli** — [github.com/Zyphron01](https://github.com/Zyphron01)
