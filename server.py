from __future__ import annotations

import logging
import os
import re
import threading
from collections import deque
from pathlib import Path
from difflib import SequenceMatcher
from time import monotonic
from urllib.parse import quote, urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
import requests
from starlette.middleware.base import RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

ROOT = Path(__file__).resolve().parent
GDELT_API_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
FACT_CHECK_API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
WIKIPEDIA_API_URL = "https://en.wikipedia.org/w/api.php"
WIKIPEDIA_USER_AGENT = (
    "SignalSourceLab/0.1 (https://github.com/arshiagupta01/Deepfake-News-Detector)"
)
NLI_MODEL_ID = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
NLI_MODEL_REVISION = "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"

app = FastAPI(title="Signal / Fake News Detector", docs_url=None, redoc_url=None)
logger = logging.getLogger(__name__)


class NewsSearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=200)


class FactCheckRequest(BaseModel):
    text: str = Field(min_length=8, max_length=240)


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=8, max_length=240)


_nli_lock = threading.Lock()
_nli_tokenizer = None
_nli_model = None
_nli_device = None
_nli_error = False
_PUBLIC_API_REQUEST_LIMIT = 30
_PUBLIC_API_WINDOW_SECONDS = 60
_public_api_request_times: deque[float] = deque()
_public_api_request_lock = threading.Lock()


def _allow_public_api_request(now: float | None = None) -> bool:
    current_time = monotonic() if now is None else now
    window_start = current_time - _PUBLIC_API_WINDOW_SECONDS
    with _public_api_request_lock:
        while _public_api_request_times and _public_api_request_times[0] <= window_start:
            _public_api_request_times.popleft()
        if len(_public_api_request_times) >= _PUBLIC_API_REQUEST_LIMIT:
            return False
        _public_api_request_times.append(current_time)
    return True


@app.middleware("http")
async def limit_public_api_requests(
    request: Request,
    call_next: RequestResponseEndpoint,
) -> Response:
    if request.url.path.startswith("/api/") and request.method == "POST":
        if not _allow_public_api_request():
            return JSONResponse(
                status_code=429,
                content={"detail": "The shared demo is busy. Please wait a minute and try again."},
            )
    return await call_next(request)


@app.get("/")
def home():
    return FileResponse(ROOT / "index.html")


@app.get("/styles.css")
def styles():
    return FileResponse(ROOT / "styles.css", media_type="text/css")


@app.get("/app.js")
def frontend_script():
    return FileResponse(ROOT / "app.js", media_type="text/javascript")


@app.get("/api/status")
def status():
    return {
        "news_search": {"provider": "GDELT DOC API"},
        "ml_verification": {
            "model": NLI_MODEL_ID,
            "loaded": _nli_model is not None,
            "error": _nli_error,
        },
        "fact_check_search": {
            "provider": "Google Fact Check Explorer",
            "configured": bool(os.getenv("GOOGLE_FACT_CHECK_API_KEY")),
        },
    }


def _load_nli_model():
    global _nli_tokenizer, _nli_model, _nli_device, _nli_error
    if _nli_model is not None:
        return _nli_tokenizer, _nli_model, _nli_device

    with _nli_lock:
        if _nli_model is not None:
            return _nli_tokenizer, _nli_model, _nli_device
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            tokenizer = AutoTokenizer.from_pretrained(
                NLI_MODEL_ID,
                revision=NLI_MODEL_REVISION,
                use_fast=True,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                NLI_MODEL_ID,
                revision=NLI_MODEL_REVISION,
                use_safetensors=True,
            )
            model.to(device)
            model.eval()
            _nli_tokenizer = tokenizer
            _nli_model = model
            _nli_device = device
            _nli_error = False
        except Exception:
            _nli_error = True
            logger.exception("Failed to load the claim-evidence NLI model")
            raise HTTPException(
                status_code=503,
                detail="The ML evidence model could not be loaded. Check model dependencies, internet access, and available memory.",
            ) from None

    return _nli_tokenizer, _nli_model, _nli_device


def _retrieve_wikipedia_evidence(claim: str) -> list[dict[str, str]]:
    try:
        response = requests.get(
            WIKIPEDIA_API_URL,
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": claim,
                "gsrnamespace": 0,
                "gsrlimit": 5,
                "prop": "extracts|info",
                "explaintext": 1,
                "exchars": 1200,
                "exlimit": 5,
                "inprop": "url",
                "format": "json",
                "formatversion": 2,
            },
            headers={"User-Agent": WIKIPEDIA_USER_AGENT},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="Wikipedia rejected the evidence search. Try again later.",
        ) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail="Wikipedia could not be reached for evidence. Try again later.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="Wikipedia returned an unreadable evidence response.",
        ) from exc

    if not isinstance(payload, dict) or payload.get("error"):
        raise HTTPException(status_code=502, detail="Wikipedia returned an unreadable evidence response.")

    query = payload.get("query") or {}
    pages = query.get("pages", []) if isinstance(query, dict) else []
    if isinstance(pages, dict):
        pages = list(pages.values())
    if not isinstance(pages, list):
        raise HTTPException(status_code=502, detail="Wikipedia returned an unreadable evidence response.")

    evidence = []
    for page in pages:
        if not isinstance(page, dict):
            continue
        excerpt = str(page.get("extract", "")).strip()
        title = str(page.get("title", "")).strip()
        page_id = page.get("pageid")
        if not excerpt or not title or page_id is None:
            continue
        evidence.append(
            {
                "source": "Wikipedia",
                "title": title,
                "url": "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="_()"),
                "excerpt": excerpt[:1200],
            }
        )
        if len(evidence) == 5:
            break
    return evidence


def _safe_http_url(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    url = value.strip()
    if urlsplit(url).scheme not in {"http", "https"}:
        return None
    return url


def _aggregate_model_signals(signals: list[str]) -> str:
    has_support = "entailment" in signals
    has_refutation = "contradiction" in signals
    if has_support and has_refutation:
        return "conflicting_signals"
    if has_support:
        return "support_signal"
    if has_refutation:
        return "refute_signal"
    return "inconclusive"


def _evidence_standard(signals: list[str]) -> dict[str, object]:
    support_count = signals.count("entailment")
    contradiction_count = signals.count("contradiction")
    neutral_count = signals.count("neutral")

    if contradiction_count and support_count:
        status = "conflicting"
    elif support_count >= 2:
        status = "multiple_supporting_passages"
    elif support_count == 1:
        status = "limited_support"
    elif contradiction_count:
        status = "contradicting_evidence"
    else:
        status = "insufficient"

    return {
        "status": status,
        "support_count": support_count,
        "contradiction_count": contradiction_count,
        "neutral_count": neutral_count,
        "verified_as_fact": False,
    }


@app.post("/api/verify")
def verify_claim(request: VerifyRequest):
    evidence = _retrieve_wikipedia_evidence(request.claim)
    if not evidence:
        return {
            "claim": request.claim,
            "assessment": "inconclusive",
            "evidence_standard": _evidence_standard([]),
            "model": NLI_MODEL_ID,
            "evidence": [],
            "disclaimer": "Wikipedia returned no usable evidence. This is inconclusive and does not establish that the claim is true or false.",
        }

    tokenizer, model, device = _load_nli_model()
    try:
        import torch

        encoded = tokenizer(
            [item["excerpt"] for item in evidence],
            [request.claim] * len(evidence),
            truncation="only_first",
            max_length=512,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(**encoded).logits, dim=-1)
    except Exception as exc:
        logger.exception("Failed to compare claim with retrieved evidence")
        raise HTTPException(
            status_code=503,
            detail="The ML model could not analyze the retrieved evidence.",
        ) from exc

    id_to_label = {
        int(index): str(label).casefold()
        for index, label in model.config.id2label.items()
    }
    if set(id_to_label.values()) != {"entailment", "neutral", "contradiction"}:
        logger.error("Unexpected NLI model labels: %s", id_to_label)
        raise HTTPException(status_code=503, detail="The ML model has an unsupported label configuration.")

    signals = []
    for item, scores in zip(evidence, probabilities):
        signal = id_to_label[int(scores.argmax().item())]
        item["model_signal"] = signal
        signals.append(signal)

    return {
        "claim": request.claim,
        "assessment": _aggregate_model_signals(signals),
        "evidence_standard": _evidence_standard(signals),
        "model": NLI_MODEL_ID,
        "evidence": evidence,
        "disclaimer": "The app does not verify facts. This experimental model only compares the wording of retrieved passages with the claim. No result is a factual verdict; search coverage, source quality, context, and model errors can affect it. Open and verify every source directly.",
    }


@app.post("/api/news")
def search_news(request: NewsSearchRequest):
    try:
        response = requests.get(
            GDELT_API_URL,
            params={
                "query": request.query,
                "mode": "ArtList",
                "format": "json",
                "maxrecords": 10,
                "sort": "HybridRel",
            },
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        status_code = exc.response.status_code if exc.response is not None else "unknown"
        logger.warning("GDELT returned HTTP %s for a news search", status_code)
        raise HTTPException(
            status_code=502,
            detail=f"The news provider returned HTTP {status_code}. Try again later or simplify the search.",
        ) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail="The news provider could not be reached. Try again later.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="The news provider returned an unreadable response.",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=502, detail="The news provider returned an unreadable response.")

    records = payload.get("articles")
    if not isinstance(records, list):
        raise HTTPException(status_code=502, detail="The news provider returned an unreadable response.")

    articles = []
    seen_urls = set()
    for article in records:
        if not isinstance(article, dict):
            continue
        article_url = _safe_http_url(article.get("url"))
        title = str(article.get("title", "")).strip()
        if (
            not title
            or article_url is None
            or article_url in seen_urls
        ):
            continue
        seen_urls.add(article_url)
        articles.append(
            {
                "title": title,
                "url": article_url,
                "publisher": article.get("domain", ""),
                "seen_at": article.get("seendate", ""),
                "source_country": article.get("sourcecountry", ""),
            }
        )
        if len(articles) == 10:
            break

    return {
        "query": request.query,
        "provider": "GDELT DOC API",
        "articles": articles,
        "result_count": len(articles),
        "disclaimer": "These are publisher headlines returned by GDELT, not independently verified claims. Open the source article and check its date and evidence.",
    }


def _normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _claim_match(query: str, claim: str) -> dict:
    normalized_query = _normalize_text(query)
    normalized_claim = _normalize_text(claim)
    similarity = SequenceMatcher(None, normalized_query, normalized_claim).ratio()
    is_exact = bool(normalized_query and normalized_query == normalized_claim)
    if is_exact:
        level = "exact"
    elif normalized_claim and normalized_claim in normalized_query:
        level = "strong"
    elif similarity >= 0.72:
        level = "strong"
    elif similarity >= 0.45:
        level = "related"
    else:
        level = "weak"
    return {"level": level, "similarity": round(similarity, 3)}


def _publisher_rating_category(rating: str) -> str | None:
    normalized_rating = _normalize_text(rating)
    if normalized_rating in {"true", "mostly true", "accurate", "correct"}:
        return "supports_claim"
    if normalized_rating in {
        "false",
        "mostly false",
        "incorrect",
        "not true",
        "pants on fire",
    }:
        return "contradicts_claim"
    return None


def _summarize_publisher_reviews(results: list[dict]) -> dict[str, object]:
    publisher_categories: dict[str, set[str]] = {}
    review_urls = []
    for result in results:
        if result["match"]["level"] != "exact" or not result["rating_category"]:
            result["assessment_eligible"] = False
            continue

        publisher_key = _normalize_text(
            result["publisher_site"] or result["publisher"]
        )
        if not publisher_key:
            result["assessment_eligible"] = False
            continue

        result["assessment_eligible"] = True
        publisher_categories.setdefault(publisher_key, set()).add(
            result["rating_category"]
        )
        review_urls.append(result["url"])

    categories = {
        category
        for publisher_ratings in publisher_categories.values()
        for category in publisher_ratings
    }
    if len(categories) > 1:
        status = "conflicting"
    elif len(publisher_categories) < 2:
        status = "insufficient_evidence"
    else:
        status = next(iter(categories))

    return {
        "status": status,
        "independent_publishers": len(publisher_categories),
        "review_urls": review_urls,
        "minimum_publishers_required": 2,
    }


@app.post("/api/fact-check")
def fact_check(request: FactCheckRequest):
    api_key = os.getenv("GOOGLE_FACT_CHECK_API_KEY")
    if not api_key:
        return {
            "query": request.text,
            "results": [],
            "result_count": 0,
            "fallback": True,
            "evidence_assessment": "inconclusive",
            "evidence_verdict": {
                "status": "unavailable",
                "independent_publishers": 0,
                "review_urls": [],
                "minimum_publishers_required": 2,
            },
            "search_url": "https://toolbox.google.com/factcheck/explorer/search/" + quote(request.text, safe=""),
            "disclaimer": "No API key is configured, so this app has not obtained fact-check evidence. The claim remains inconclusive until a credible review is inspected.",
        }

    try:
        response = requests.get(
            FACT_CHECK_API_URL,
            params={
                "query": request.text,
                "languageCode": "en",
                "pageSize": 10,
                "key": api_key,
            },
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail="The fact-check provider rejected the request. Verify the API key, API access, and quota.",
        ) from exc
    except requests.RequestException as exc:
        raise HTTPException(
            status_code=502,
            detail="The fact-check provider could not be reached. Try again later.",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=502,
            detail="The fact-check provider returned an unreadable response.",
        ) from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=502, detail="The fact-check provider returned an unreadable response.")

    results = []
    seen_urls = set()
    claims = payload.get("claims") or []
    if not isinstance(claims, list):
        raise HTTPException(status_code=502, detail="The fact-check provider returned an unreadable response.")
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        claim_text = claim.get("text", "")
        if not isinstance(claim_text, str):
            continue
        claim_reviews = claim.get("claimReview") or []
        if not isinstance(claim_reviews, list):
            continue
        for review in claim_reviews:
            if not isinstance(review, dict):
                continue
            review_url = _safe_http_url(review.get("url"))
            if review_url is None or review_url in seen_urls:
                continue
            seen_urls.add(review_url)
            publisher = review.get("publisher") or {}
            if not isinstance(publisher, dict):
                publisher = {}
            rating = str(review.get("textualRating") or "Rating not provided")
            publisher_name = str(publisher.get("name") or "Fact-check publisher")
            publisher_site = str(publisher.get("site") or "")
            results.append(
                {
                    "claim": claim_text,
                    "claimant": str(claim.get("claimant") or ""),
                    "publisher": publisher_name,
                    "publisher_site": publisher_site,
                    "title": str(review.get("title") or "Fact-check review"),
                    "rating": rating,
                    "rating_category": _publisher_rating_category(rating),
                    "review_date": review.get("reviewDate", ""),
                    "url": review_url,
                    "match": _claim_match(request.text, claim_text),
                }
            )
            if len(results) == 10:
                break
        if len(results) == 10:
            break

    has_strong_match = any(
        result["match"]["level"] in {"exact", "strong"}
        for result in results
    )
    if not results:
        evidence_assessment = "inconclusive"
    elif has_strong_match:
        evidence_assessment = "review_available"
    else:
        evidence_assessment = "weak_match"

    return {
        "query": request.text,
        "results": results,
        "result_count": len(results),
        "fallback": False,
        "evidence_assessment": evidence_assessment,
        "evidence_verdict": _summarize_publisher_reviews(results),
        "disclaimer": "This cautious summary reflects recognizable ratings from at least two distinct publishers reviewing an exact text match. It is not independent verification or a guarantee of truth. Ratings with ambiguous wording, non-exact matches, missing reviews, and disagreement do not produce a supported or contradicted result. Open each review and inspect its evidence.",
    }