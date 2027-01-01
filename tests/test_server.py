import os
import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
from fastapi import HTTPException

import server


class FactCheckTests(unittest.TestCase):
    def test_missing_key_returns_prefilled_public_search(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GOOGLE_FACT_CHECK_API_KEY", None)
            result = server.fact_check(
                server.FactCheckRequest(text="sample claim")
            )

        self.assertTrue(result["fallback"])
        self.assertEqual(result["result_count"], 0)
        self.assertTrue(result["search_url"].endswith("/sample%20claim"))
        self.assertEqual(result["evidence_assessment"], "inconclusive")
        self.assertEqual(result["evidence_verdict"]["status"], "unavailable")
        self.assertIn("inconclusive", result["disclaimer"].lower())

    def test_maps_publisher_rating_and_deduplicates_review_url(self):
        response = Mock()
        response.raise_for_status.return_value = None
        review = {
            "publisher": {"name": "Example Fact Check", "site": "example.org"},
            "title": "Review title",
            "textualRating": "Mostly false",
            "reviewDate": "2026-01-01T00:00:00Z",
            "url": "https://example.org/review",
        }
        response.json.return_value = {
            "claims": [
                {
                    "text": "The reviewed claim",
                    "claimant": "Example source",
                    "claimReview": [review, review],
                }
            ]
        }
        with patch.dict(os.environ, {"GOOGLE_FACT_CHECK_API_KEY": "unit-test-key"}):
            with patch.object(server.requests, "get", return_value=response) as get:
                result = server.fact_check(
                    server.FactCheckRequest(text="claim headline")
                )

        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["results"][0]["rating"], "Mostly false")
        self.assertEqual(result["results"][0]["rating_category"], "contradicts_claim")
        self.assertEqual(result["results"][0]["publisher"], "Example Fact Check")
        self.assertEqual(result["results"][0]["url"], "https://example.org/review")
        self.assertEqual(get.call_args.kwargs["params"]["query"], "claim headline")

    def test_empty_provider_results_are_not_a_truth_verdict(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"claims": []}
        with patch.dict(os.environ, {"GOOGLE_FACT_CHECK_API_KEY": "unit-test-key"}):
            with patch.object(server.requests, "get", return_value=response):
                result = server.fact_check(
                    server.FactCheckRequest(text="unreviewed claim")
                )

        self.assertEqual(result["result_count"], 0)
        self.assertFalse(result["fallback"])
        self.assertEqual(result["evidence_assessment"], "inconclusive")
        self.assertEqual(result["evidence_verdict"]["status"], "insufficient_evidence")
        self.assertIn("not independent verification", result["disclaimer"])

    def test_provider_timeout_is_reported_as_unavailable(self):
        with patch.dict(os.environ, {"GOOGLE_FACT_CHECK_API_KEY": "unit-test-key"}):
            with patch.object(
                server.requests,
                "get",
                side_effect=requests.Timeout("timeout"),
            ):
                with self.assertRaises(HTTPException) as raised:
                    server.fact_check(server.FactCheckRequest(text="claim headline"))

        self.assertEqual(raised.exception.status_code, 502)


class PublicDemoRateLimitTests(unittest.TestCase):
    def setUp(self):
        with server._public_api_request_lock:
            server._public_api_request_times.clear()

    def test_request_budget_rejects_excess_and_recovers_after_window(self):
        for index in range(server._PUBLIC_API_REQUEST_LIMIT):
            self.assertTrue(server._allow_public_api_request(now=float(index)))

        self.assertFalse(server._allow_public_api_request(now=29.5))
        self.assertTrue(
            server._allow_public_api_request(
                now=server._PUBLIC_API_WINDOW_SECONDS + 1
            )
        )


class NewsSearchTests(unittest.TestCase):
    def test_ignores_invalid_and_missing_article_urls(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "articles": [
                {"title": "Missing URL"},
                {"title": "Malformed URL", "url": None},
                {"title": "Unsafe URL", "url": "javascript:alert(1)"},
                {"title": "Valid URL", "url": "https://news.example/article"},
            ]
        }
        with patch.object(server.requests, "get", return_value=response):
            result = server.search_news(server.NewsSearchRequest(query="valid"))

        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["articles"][0]["url"], "https://news.example/article")

    def test_returns_unique_http_articles_and_indexing_metadata(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "articles": [
                {
                    "title": "A real publisher headline",
                    "url": "https://news.example/article",
                    "domain": "news.example",
                    "seendate": "20261229T120000Z",
                    "sourcecountry": "United States",
                },
                {
                    "title": "Duplicate result",
                    "url": "https://news.example/article",
                },
                {
                    "title": "Unsafe link",
                    "url": "javascript:alert(1)",
                },
            ]
        }
        with patch.object(server.requests, "get", return_value=response) as get:
            result = server.search_news(server.NewsSearchRequest(query="real headline"))

        self.assertEqual(result["provider"], "GDELT DOC API")
        self.assertEqual(result["result_count"], 1)
        self.assertEqual(result["articles"][0]["title"], "A real publisher headline")
        self.assertEqual(result["articles"][0]["seen_at"], "20261229T120000Z")
        self.assertEqual(get.call_args.args[0], server.GDELT_API_URL)
        self.assertEqual(get.call_args.kwargs["params"]["query"], "real headline")

    def test_news_provider_timeout_is_reported_as_unavailable(self):
        with patch.object(
            server.requests,
            "get",
            side_effect=requests.Timeout("timeout"),
        ):
            with self.assertRaises(HTTPException) as raised:
                server.search_news(server.NewsSearchRequest(query="real headline"))

        self.assertEqual(raised.exception.status_code, 502)


class EvidenceAssessmentTests(unittest.TestCase):
    def test_summary_requires_two_distinct_publishers_and_exact_claim_matches(self):
        reviews = [
            {
                "publisher": "Publisher One",
                "publisher_site": "one.example",
                "rating_category": "supports_claim",
                "match": {"level": "exact"},
                "url": "https://one.example/review",
            },
            {
                "publisher": "Publisher Two",
                "publisher_site": "two.example",
                "rating_category": "supports_claim",
                "match": {"level": "exact"},
                "url": "https://two.example/review",
            },
        ]

        result = server._summarize_publisher_reviews(reviews)

        self.assertEqual(result["status"], "supports_claim")
        self.assertEqual(result["independent_publishers"], 2)
        self.assertEqual(result["review_urls"], [review["url"] for review in reviews])

        one_publisher_only = server._summarize_publisher_reviews(
            [reviews[0], {**reviews[0], "url": "https://one.example/another-review"}]
        )
        self.assertEqual(one_publisher_only["status"], "insufficient_evidence")

    def test_disagreeing_publisher_ratings_produce_conflicting_assessment(self):
        reviews = [
            {
                "publisher": "Publisher One",
                "publisher_site": "one.example",
                "rating_category": "supports_claim",
                "match": {"level": "exact"},
                "url": "https://one.example/review",
            },
            {
                "publisher": "Publisher Two",
                "publisher_site": "two.example",
                "rating_category": "contradicts_claim",
                "match": {"level": "exact"},
                "url": "https://two.example/review",
            },
        ]

        self.assertEqual(
            server._summarize_publisher_reviews(reviews)["status"],
            "conflicting",
        )

    def test_unknown_rating_and_non_exact_match_are_not_used(self):
        reviews = [
            {
                "publisher": "Publisher One",
                "publisher_site": "one.example",
                "rating_category": None,
                "match": {"level": "exact"},
                "url": "https://one.example/review",
            },
            {
                "publisher": "Publisher Two",
                "publisher_site": "two.example",
                "rating_category": "supports_claim",
                "match": {"level": "strong"},
                "url": "https://two.example/review",
            },
        ]

        result = server._summarize_publisher_reviews(reviews)

        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(result["independent_publishers"], 0)
        self.assertEqual(result["review_urls"], [])

    def test_publisher_rating_is_shown_without_app_verdict(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "claims": [
                {
                    "text": "Completely different claim",
                    "claimReview": [
                        {
                            "publisher": {"name": "Example Fact Check"},
                            "textualRating": "False",
                            "url": "https://example.org/review",
                        }
                    ],
                }
            ]
        }
        with patch.dict(os.environ, {"GOOGLE_FACT_CHECK_API_KEY": "unit-test-key"}):
            with patch.object(server.requests, "get", return_value=response):
                result = server.fact_check(
                    server.FactCheckRequest(text="Completely different claim")
                )

        self.assertEqual(result["evidence_assessment"], "review_available")
        self.assertEqual(result["results"][0]["rating"], "False")
        self.assertNotIn("publisher_assessment", result["results"][0])

    def test_missing_key_is_explicitly_inconclusive(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GOOGLE_FACT_CHECK_API_KEY", None)
            result = server.fact_check(
                server.FactCheckRequest(text="An unverified claim")
            )

        self.assertEqual(result["evidence_assessment"], "inconclusive")
        self.assertIn("conclusive", result["disclaimer"].lower())


class MlEvidenceTests(unittest.TestCase):
    def test_evidence_standard_never_marks_result_as_verified_fact(self):
        strong = server._evidence_standard(["entailment", "entailment", "neutral"])
        limited = server._evidence_standard(["entailment", "neutral"])
        conflicting = server._evidence_standard(["entailment", "contradiction"])

        self.assertEqual(strong["status"], "multiple_supporting_passages")
        self.assertEqual(limited["status"], "limited_support")
        self.assertEqual(conflicting["status"], "conflicting")
        self.assertFalse(strong["verified_as_fact"])
        self.assertFalse(limited["verified_as_fact"])
        self.assertFalse(conflicting["verified_as_fact"])

    def test_signal_aggregation_requires_consistent_evidence(self):
        self.assertEqual(server._aggregate_model_signals(["neutral", "entailment"]), "support_signal")
        self.assertEqual(
            server._aggregate_model_signals(["contradiction", "entailment"]),
            "conflicting_signals",
        )
        self.assertEqual(server._aggregate_model_signals(["neutral", "neutral"]), "inconclusive")

    def test_wikipedia_search_returns_linked_extracts(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "query": {
                "pages": [
                    {
                        "pageid": 123,
                        "title": "Example Page (topic)",
                        "extract": "A sourced encyclopedia passage.",
                    }
                ]
            }
        }
        with patch.object(server.requests, "get", return_value=response) as get:
            result = server._retrieve_wikipedia_evidence("example claim")

        self.assertEqual(result[0]["excerpt"], "A sourced encyclopedia passage.")
        self.assertEqual(
            result[0]["url"],
            "https://en.wikipedia.org/wiki/Example_Page_(topic)",
        )
        self.assertEqual(get.call_args.kwargs["params"]["exlimit"], 5)

    def test_missing_evidence_is_inconclusive_without_loading_model(self):
        with patch.object(server, "_retrieve_wikipedia_evidence", return_value=[]):
            with patch.object(server, "_load_nli_model") as load_model:
                result = server.verify_claim(server.VerifyRequest(claim="A sufficiently long claim"))

        self.assertEqual(result["assessment"], "inconclusive")
        self.assertEqual(result["evidence"], [])
        load_model.assert_not_called()

    def test_verification_passes_evidence_as_nli_premise(self):
        class FakeBatch(dict):
            def to(self, _device):
                return self

        class FakeScore:
            def argmax(self):
                return SimpleNamespace(item=lambda: 0)

        evidence = [
            {
                "source": "Wikipedia",
                "title": "Example",
                "url": "https://en.wikipedia.org/wiki/Example",
                "excerpt": "Evidence text",
            }
        ]
        tokenizer = Mock(return_value=FakeBatch())
        class FakeModel:
            config = SimpleNamespace(
                id2label={0: "entailment", 1: "neutral", 2: "contradiction"}
            )

            def __call__(self, **_encoded):
                return SimpleNamespace(logits=object())

        model = FakeModel()
        fake_torch = SimpleNamespace(
            softmax=lambda _logits, dim: [FakeScore()],
            inference_mode=nullcontext,
        )
        claim = "The claim being checked"

        with patch.object(server, "_retrieve_wikipedia_evidence", return_value=evidence):
            with patch.object(server, "_load_nli_model", return_value=(tokenizer, model, "cpu")):
                with patch.dict(sys.modules, {"torch": fake_torch}):
                    result = server.verify_claim(server.VerifyRequest(claim=claim))

        self.assertEqual(tokenizer.call_args.args[0], ["Evidence text"])
        self.assertEqual(tokenizer.call_args.args[1], [claim])
        self.assertEqual(result["evidence"][0]["model_signal"], "entailment")
        self.assertEqual(result["assessment"], "support_signal")

    def test_wikipedia_timeout_is_reported_as_unavailable(self):
        with patch.object(
            server.requests,
            "get",
            side_effect=requests.Timeout("timeout"),
        ):
            with self.assertRaises(HTTPException) as raised:
                server._retrieve_wikipedia_evidence("A sufficiently long claim")

        self.assertEqual(raised.exception.status_code, 502)


if __name__ == "__main__":
    unittest.main()