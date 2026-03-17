# 🛡️ Brand Safety Monitor

**AI-powered brand compliance checker for creator and influencer posts — built on zero-cost infrastructure.**

[![HuggingFace Space](https://img.shields.io/badge/🤗%20Live%20Demo-HuggingFace%20Space-blue)](https://huggingface.co/spaces/tdnathmlenthusiast/brand-safety-monitor)
[![Built with Gradio](https://img.shields.io/badge/Built%20with-Gradio-orange)](https://gradio.app)
[![Models: HF Inference API](https://img.shields.io/badge/Models-HF%20Inference%20API-yellow)](https://huggingface.co/inference)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

---

## What It Does

Brand Safety Monitor analyses LinkedIn, Instagram, and X (Twitter) posts submitted by creators or produced by brand accounts and returns a **0–100 compliance score** with a GREEN / AMBER / RED risk verdict, a breakdown of what triggered the score, and an AI-generated plain-English explanation of any violations plus concrete fix suggestions.

It was built to solve a real operational problem in influencer marketing: **compliance review is manual, slow, and inconsistent.** A human reviewer scanning 50 creator posts a week misses edge cases, applies guidelines inconsistently, and has no audit trail. This tool makes the review process fast, consistent, and explainable.

---

## Live Demo

**[→ Try it on HuggingFace Spaces](https://huggingface.co/spaces/tdnathmlenthusiast/brand-safety-monitor)**

> First load after inactivity takes ~20 seconds while the Space wakes up. Subsequent analyses run in 5–15 seconds.

---

## Architecture

### High-Level Overview

```
User submits post
       │
       ▼
┌─────────────────────────────────────────────────────┐
│                    Gradio UI (HF Space)              │
│         app.py — self-contained, no local deps       │
└───────────┬─────────────────────────────────────────┘
            │
            ▼
    Post Type Check
    ┌──────────────────────────────┐
    │  Creator / Influencer Post   │  Official Brand Post
    │  (full pipeline)             │  (slim pipeline)
    └──────────┬───────────────────┘
               │                           │
    ┌──────────▼────────────┐   ┌──────────▼────────────┐
    │  Step 1: Rule Engine  │   │  Step 1: Rule Engine  │
    │  (instant, no API)    │   │  (skip disclosure chk)│
    └──────────┬────────────┘   └──────────┬────────────┘
               │                           │
    ┌──────────▼────────────┐   ┌──────────▼────────────┐
    │  Step 2: bart-large   │   │  Step 2: SKIPPED      │
    │  -mnli classifier     │   │  (avoids circular     │
    │  (zero-shot, HF API)  │   │   brand-vs-brand      │
    └──────────┬────────────┘   │   scoring)            │
               │                └──────────┬────────────┘
    ┌──────────▼────────────┐              │
    │  Step 3: MiniLM-L6-v2 │   ┌──────────▼────────────┐
    │  similarity scorer    │   │  Step 2: MiniLM-L6-v2 │
    │  (vs. creator ref.)   │   │  (vs. brand voice     │
    └──────────┬────────────┘   │   fingerprint)        │
               │                └──────────┬────────────┘
               └──────────────┬────────────┘
                               │
                    ┌──────────▼────────────┐
                    │  Weighted Score Calc  │
                    │  Creator: 40/35/25    │
                    │  Official: 60/40      │
                    └──────────┬────────────┘
                               │
                    ┌──────────▼────────────┐
                    │  Score < 75?          │
                    │  → Llama-3.1-8B       │
                    │    explanation        │
                    │    (Cerebras, ~0.2s)  │
                    └──────────┬────────────┘
                               │
                    ┌──────────▼────────────┐
                    │  GREEN / AMBER / RED  │
                    │  verdict + fixes      │
                    └───────────────────────┘
```

### Infrastructure Stack

| Layer | Technology | Cost |
|-------|-----------|------|
| UI & hosting | HuggingFace Spaces (Gradio) | Free |
| Zero-shot classifier | `facebook/bart-large-mnli` via HF Inference API | Free |
| Semantic similarity | `sentence-transformers/all-MiniLM-L6-v2` via HF Inference API | Free |
| Explanation generator | `meta-llama/Llama-3.1-8B-Instruct` via Cerebras provider | Free tier |
| Brand guidelines store | Python dict embedded in `app.py` | Free |
| Prototyping environment | Google Colab | Free |
| **Total monthly cost** | | **$0** |

---

## The Three-Model Pipeline

### Model 1 — Zero-Shot Classifier (`facebook/bart-large-mnli`)

Evaluates the post against six violation categories simultaneously using natural language inference (NLI). No fine-tuning required — the model is prompted with the violation label as a hypothesis and returns a confidence score for each.

**Violation labels checked:**
- Overclaiming product capabilities
- Missing sponsorship disclosure
- Off-brand tone or voice
- Making false or unverified claims
- Discussing sensitive or controversial topics
- Brand-safe and compliant content *(inverse signal)*

**Threshold:** A label is flagged only when confidence exceeds **0.65**. This was tuned upward from an initial 0.45 after testing showed borderline scores (0.45–0.65) produced false positives on legitimate marketing language.

**Weight in final score:** 40% (creator posts only)

---

### Model 2 — Semantic Similarity (`sentence-transformers/all-MiniLM-L6-v2`)

Measures how closely the post's language and intent aligns with the brand's voice. Uses the HF router's `SentenceSimilarityPipeline` — both texts are submitted in a single API call, returning a cosine similarity score.

**Reference text selection:**
- **Creator posts:** compared against a curated brand reference text describing how creators should represent the brand
- **Official brand posts:** compared against a synthesised voice fingerprint built from the brand's `core_values` + `tone_descriptors` + `approved_phrases` — this avoids the circular problem of comparing the brand's own announcement against creator-facing guidelines

**Score normalisation:** Raw cosine similarity (typically 0.2–0.8 for related texts) is mapped to 0–100 using `(sim - 0.20) / 0.60 * 100`.

**Weight in final score:** 35% (creator posts), 60% (official posts)

---

### Model 3 — Explanation Generator (`meta-llama/Llama-3.1-8B-Instruct` via Cerebras)

Fires **only when the overall score drops below 75** — this is the key API quota optimisation. Posts that pass cleanly never trigger the LLM, meaning most compliant posts cost only 2 API calls total.

Cerebras was chosen as the provider (pinned via `:cerebras` suffix in the model string) because it runs Llama-3.1-8B at 1,165 tokens/second with 0.21 second latency — eliminating the cold-start timeout problems that affect unpinned model routing.

A cascading fallback list handles provider outages:
```
Llama-3.1-8B:cerebras → Llama-3.1-8B:novita → Llama-3.1-8B:sambanova → Qwen2.5-1.5B:novita
```

The system prompt enforces a rigid two-line output format to prevent small-model rambling:
```
1) ISSUE: [one sentence describing the violation]
2) FIX: [one sentence rewrite suggestion]
```

---

### Rule Engine (Zero API Cost)

Runs first on every request. Instant, deterministic, free. Checks:

| Check | Severity | Score Impact |
|-------|----------|-------------|
| Missing `#ad` / `#sponsored` disclosure | HIGH | -30 pts |
| Absolute language (`100%`, `guaranteed`, `never fails`, etc.) | MEDIUM | -15 pts |
| Forbidden claim keyword match (≥3 keywords from brand's forbidden list) | HIGH | -30 pts |
| Post too short for reliable analysis | LOW | 0 pts |

The keyword threshold for forbidden claims is **≥3 matching words** (not 2) to prevent false positives from coincidental single-word overlaps.

**Weight in final score:** 25% (creator posts), 40% (official posts)

---

## Scoring System

### Creator / Influencer Posts
```
Overall Score = (Classifier × 0.40) + (Similarity × 0.35) + (Rules × 0.25)
```

### Official Brand Posts
```
Overall Score = (Similarity × 0.60) + (Rules × 0.40)
Classifier = skipped (avoids circular brand-vs-brand evaluation)
Disclosure check = skipped (brand's own posts don't require #ad tags)
```

### Risk Thresholds

| Score | Risk Level | Meaning |
|-------|-----------|---------|
| 80–100 | ✅ GREEN — Approved | Post is compliant, safe to publish |
| 55–79 | ⚠️ AMBER — Review recommended | Borderline; human review advised |
| 0–54 | 🚫 RED — Needs revision | Clear violations; do not publish as-is |

---

## Post Type Handling

A critical design decision: the tool supports two distinct post types with different scoring pipelines.

**Creator / Influencer Post** — for third-party content promoting a brand:
- Full three-model pipeline
- Disclosure check enforced
- Classifier runs at full weight
- Reference text uses creator-facing brand guidelines

**Official Brand Post** — for content published directly by the brand:
- Classifier skipped (brand's own announcements naturally trigger "off-brand tone" when compared to creator guidelines)
- Disclosure check skipped
- Voice comparison uses brand's own values and tone fingerprint
- Reweighted toward similarity and rules

This distinction was added after real-world testing showed official Notion product announcements scoring RED/AMBER due to:
1. No `#ad` disclosure (correct for brand-owned accounts, not a violation)
2. Brand's formal product voice scoring dissimilar to creator-voice reference text
3. Marketing language like "easier to set up" triggering keyword overlap with "works perfectly with zero setup"

---

## Brand Guidelines Store

Three brands are pre-loaded. Each brand entry contains:

```python
{
    "display_name":       str,   # shown in UI
    "core_values":        list,  # used in official post voice fingerprint
    "tone_descriptors":   list,  # used in official post voice fingerprint
    "forbidden_claims":   list,  # checked by rule engine
    "required_disclosures": list,
    "sensitive_topics":   list,
    "approved_phrases":   list,  # used in official post voice fingerprint
    "reference_text":     str,   # used for creator post similarity scoring
}
```

**Brands included:**
- **Anthropic / Claude** — AI safety framing, no sentience claims, disclosure requirements
- **Notion** — productivity voice, no absolute replacement claims
- **Zapier** — automation focus, no "completely free" or "replaces engineers" claims

Adding a new brand requires only adding a new dict entry to `BRAND_GUIDELINES` — no model retraining, no database changes.

---

## Keep-Alive System

HuggingFace Spaces on the free tier sleep after 48 hours of inactivity. A background daemon thread pings the Space's own public URL every 4 hours, keeping it permanently awake.

```python
# Runs at boot, detects its own Space URL from HF environment variables
SPACE_AUTHOR_NAME + SPACE_REPO_NAME → https://{author}-{repo}.hf.space
```

The thread is a `daemon=True` so it dies cleanly if the server stops. It waits 5 minutes after boot before the first ping to let the server fully initialise. When running locally, both env vars are absent and the keepalive silently no-ops.

---

## API Resilience

The router call layer handles all known HuggingFace failure modes:

| Status | Meaning | Handling |
|--------|---------|---------|
| 200 | Success | Return response |
| 429 | Rate limited | Retry with backoff |
| 503 | Model loading (cold start) | Retry with `estimated_time` hint |
| 504 | Gateway timeout (slow cold start) | Retry with exponential backoff — **not** treated as fatal |
| 502 | Bad gateway | Retry with backoff |
| 401 | Invalid token | Raise immediately with clear message |
| 400 | Model not supported on provider | Skip to next fallback immediately |

All retries use exponential backoff capped at 90 seconds: `wait → wait×1.5 → wait×2.25 → ...`

---

## ROI Impact

### The Problem This Solves

Influencer marketing teams at agencies and brands manually review creator posts before publication. A typical workflow:

- Brand manager reviews post → flags issues → sends back to creator → creator revises → re-review
- Average review cycle: **2–3 days**
- Miss rate for subtle violations (unverified performance claims, missing disclosures): **estimated 15–30%** based on industry reports
- Cost of a compliance incident: FTC fines start at $50,000 per violation; brand reputation damage is harder to quantify but historically significant

### Direct ROI Levers

**1. Review cycle compression**
Manual review that takes a day can be replaced with a 15-second automated pre-screen. The tool doesn't replace human reviewers — it eliminates the easy rejections and lets reviewers focus only on AMBER cases that genuinely need judgment.

> Assuming a 3-person compliance team reviewing 200 posts/month, with 60% clear-pass and 15% clear-fail posts: that's 150 posts per month that no longer need human first-pass review. At 10 minutes per post, that's **25 hours/month returned to higher-value work.**

**2. Disclosure compliance risk reduction**
Missing `#ad` disclosures are the single most common FTC enforcement trigger. The rule engine catches them with 100% recall on standard patterns. One avoided enforcement action more than justifies the tool's operational cost (which is $0).

**3. Creator onboarding acceleration**
New creators don't know brand guidelines from memory. Running their first few posts through the tool and showing them the specific violations and fixes accelerates guideline internalisation — reducing revision cycles on future posts.

**4. Audit trail**
Every analysis produces a structured result with component scores, specific violation labels, and LLM-generated explanations. This creates a reviewable audit trail that manual processes don't provide — valuable for brands that need to demonstrate compliance due diligence.

**5. Scale without headcount**
Manual review scales linearly with post volume — more creators means more reviewers. This tool scales horizontally with zero marginal cost per additional post analysed.

### Conservative ROI Estimate (Agency Context)

| Metric | Manual Process | With Tool |
|--------|---------------|-----------|
| Average time per post review | 10 min | 0.5 min (human reviews AMBER only) |
| Posts reviewed per month | 200 | 200 |
| Reviewer hours per month | 33 hrs | 8 hrs |
| Hours saved per month | — | 25 hrs |
| At $75/hr blended rate | — | **$1,875/month** |
| Tool infrastructure cost | — | **$0/month** |
| **Net monthly ROI** | — | **$1,875** |

This is conservative — it excludes the value of avoided compliance incidents, faster campaign launches, and improved creator relationships from faster feedback cycles.

---

## Project Structure

```
brand-safety-monitor/
│
├── app.py                    # Production Gradio app (self-contained)
│   ├── BRAND_GUIDELINES      # All brand data
│   ├── hf_api_call()         # HF inference router helper with retry logic
│   ├── _chat_completion()    # LLM chat with provider fallback chain
│   ├── classify_post()       # bart-large-mnli wrapper
│   ├── score_voice_alignment() # MiniLM similarity wrapper
│   ├── check_rules()         # Instant rule engine
│   ├── generate_violation_explanation() # LLM explanation generator
│   ├── analyze_post()        # Master pipeline orchestrator
│   ├── _start_keepalive()    # Self-ping daemon thread
│   └── Gradio UI blocks
│
├── brand_safety.ipynb        # Phase 1 development notebook (Google Colab)
│   ├── Cell 1-4              # Setup, token, API helper, brand guidelines
│   ├── Cell 5                # bart-large-mnli testing
│   ├── Cell 6                # MiniLM-L6-v2 testing
│   ├── Cell 7                # Brand reference text caching
│   ├── Cell 8                # LLM explanation generator testing
│   ├── Cell 9                # Rule engine testing
│   ├── Cell 10-11            # Full pipeline + end-to-end tests
│   └── Cell 12               # Phase 1 validation checklist
│
├── requirements.txt          # gradio>=4.0.0, requests>=2.31.0
└── README.md                 # This file
```

---

## Setup & Deployment

### Prerequisites

- A free [HuggingFace account](https://huggingface.co/join)
- A free [HF API token](https://huggingface.co/settings/tokens) (read access is sufficient)

### Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/brand-safety-monitor
cd brand-safety-monitor
pip install -r requirements.txt
export HF_TOKEN=hf_your_token_here
python app.py
# → opens at http://localhost:7860
```

### Deploy to HuggingFace Spaces

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) — select **Gradio** as the SDK
2. Upload `app.py`, `requirements.txt`, and `README.md`
3. Go to **Settings → Secrets** and add `HF_TOKEN` with your token value
4. The Space builds automatically — first deploy takes ~2 minutes

### Develop in Google Colab

Open `brand_safety.ipynb` in Colab. Add your `HF_TOKEN` to Colab Secrets (key icon in left sidebar). Run cells 1–12 in order to prototype and validate the full pipeline before deploying.

---

## Adding a New Brand

Edit `BRAND_GUIDELINES` in `app.py`. No other changes needed.

```python
BRAND_GUIDELINES["YourBrand"] = {
    "display_name": "Your Brand Name",
    "core_values": [
        "Value one",
        "Value two",
    ],
    "tone_descriptors": ["professional", "warm", "concise"],
    "forbidden_claims": [
        "Our product is risk-free",
        "Guaranteed results in 30 days",
    ],
    "required_disclosures": [
        "#ad or #sponsored in paid posts",
    ],
    "sensitive_topics": [
        "Competitor comparisons",
    ],
    "approved_phrases": [
        "In my experience with YourBrand...",
    ],
    "reference_text": (
        "YourBrand makes X easier for Y people. "
        "Tone should be Z. Creators should focus on A, B, C. "
        "Avoid D and E."
    )
}
```

Then add `"YourBrand"` to the `gr.Dropdown choices` list in the Gradio UI section.

---

## Known Limitations

- **English only.** All three models perform best on English text. Multilingual posts will produce unreliable scores.
- **bart-large-mnli is a general NLI model**, not fine-tuned on brand safety specifically. It performs well on clear violations but is uncertain at the margins — which is why the threshold is set conservatively at 0.65.
- **Semantic similarity is sensitive to post length.** Very short posts (under 20 words) produce noisier similarity scores.
- **Brand guidelines are static.** The tool reflects guidelines at the time of the last `app.py` update. Brands that update their guidelines frequently will need periodic `BRAND_GUIDELINES` updates.
- **LLM explanations are generated, not verified.** The Llama explanation describes likely issues but should be treated as a starting point for human review, not a definitive legal or compliance determination.

---

## Roadmap

- [ ] CSV batch upload — analyse 50 posts at once and export results
- [ ] Webhook API endpoint — integrate directly into creator submission workflows
- [ ] Fine-tuned classifier — replace bart-large-mnli with a model fine-tuned on brand safety examples for higher precision
- [ ] Revision suggestion mode — LLM rewrites the post to be compliant, not just explains the problem
- [ ] Analytics dashboard — track compliance rates by creator, brand, and time period
- [ ] Slack integration — post review results directly to brand manager channels

---

## Tech Decisions & Lessons Learned

**Why not one powerful model for everything?**
Using three specialist models (classifier + similarity + rules) is faster, more transparent, and more debuggable than asking one LLM to do everything. Each component's score is visible and explainable independently.

**Why HuggingFace Inference API instead of self-hosting?**
Self-hosting bart-large-mnli on a free-tier CPU Space would take 30+ seconds per inference. The HF router runs models on HF's own GPU hardware — the models live there, not on your Space's CPU. Your Space just makes API calls.

**Why pin `:cerebras` as a provider suffix?**
Without a provider suffix, the HF router picks a random backend. Random routing sometimes lands on a cold CPU node, causing 504 gateway timeouts. Cerebras is pinned because it runs Llama-3.1-8B at 1,165 tokens/second — faster than any cold-start recovery.

**Why raise the classifier threshold from 0.45 to 0.65?**
Real-world testing on legitimate creator posts and official brand announcements showed a 0.45 threshold produced systematic false positives — the model was flagging things it was barely more than 50/50 confident about. 0.65 means the classifier is speaking with genuine confidence before we count it as a violation.

---

## License

MIT — free to use, modify, and deploy. Attribution appreciated but not required.

---

## Acknowledgements

Built on:
- [facebook/bart-large-mnli](https://huggingface.co/facebook/bart-large-mnli) by Meta AI
- [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) by UKP Lab
- [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) by Meta AI, served via [Cerebras](https://cerebras.ai)
- [Gradio](https://gradio.app) by HuggingFace
- [HuggingFace Spaces](https://huggingface.co/spaces) for free hosting
