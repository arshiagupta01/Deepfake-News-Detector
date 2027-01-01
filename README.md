---
title: Signal Fake News Detector
emoji: 🔎
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
---

# Signal / Fake News Detector

A local evidence-grounded machine-learning demo. It retrieves live news headlines from GDELT, searches Wikipedia for passages related to a user-submitted claim, then uses a pretrained natural-language-inference (NLI) model to compare each passage with the claim. It displays the model's per-passage signals and links to the sources. It can also search publisher fact-check reviews.

This is not a definitive truth detector. A model signal is not proof; retrieval can miss relevant context, Wikipedia may be incomplete or outdated, and the model can make mistakes. No result is marked as verified fact by the app. Check cited sources directly, especially for current or high-impact claims.

## Run locally

Use Python 3.10 or newer. From the project directory in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn server:app --reload
```

Open <http://127.0.0.1:8000>. Live news search uses the public GDELT DOC API; claim verification uses Wikipedia's public API and downloads the pinned Hugging Face model on first use (about 370 MB). Internet access is needed. The first model load can take time and requires enough memory. The app reports provider/model errors instead of fabricating results.

On Windows, the default PyTorch install is CPU-only. If using a GPU, install the PyTorch build compatible with your CUDA setup using the official PyTorch selector before starting the server.

The app has no user authentication. Its small-demo API request cap is shared by all visitors and is not sufficient protection for a high-traffic public service. Queries are sent to external providers; do not submit private or sensitive text.

## Publisher fact-check reviews

Without a key, the app provides a link to a prefilled Google Fact Check Explorer search. It does not retrieve those results inside the app.

For in-app reviews, enable the Google Fact Check Tools API in a Google Cloud project, create an API key, and set it locally before starting the server:

```powershell
$env:GOOGLE_FACT_CHECK_API_KEY = "YOUR_API_KEY"
```

Restrict the key to the Fact Check Tools API. Do not commit the key. Google returns publisher-created reviews and ratings. The app only summarizes a rating as supporting or contradicting when at least two distinct publishers reviewed an exact normalized claim-text match and their recognized ratings agree. Conflicts, ambiguous ratings, one-source results, and non-exact matches produce no assessment. This is a conservative summary of publisher opinions, not independent verification or a guarantee of truth; open each cited review. The related-text score is not a relevance, truth, or model-confidence score.

## Public demo deployment (Hugging Face Spaces)

This repository can run as a Docker Space. Create a public Space with the Docker SDK and use this repository's files. The container listens on port 7860, runs CPU-only PyTorch, and caps shared API POST traffic at 30 requests per minute per running Space process. This simple shared limit is intended for a small supervisor demo, not protection for a high-traffic public service.

If you have Google Fact Check Tools API access, add `GOOGLE_FACT_CHECK_API_KEY` under the Space's Settings → Variables and secrets. Keep it as a secret; do not put it in this repository. Without it, the app only creates a public Fact Check Explorer link. The NLI model downloads on first use and needs internet access and sufficient Space memory.

## Validate

Run the offline unit tests:

```powershell
python -m unittest discover -s tests -v
```

## Measure model performance

The optional benchmark evaluates the pinned model on labeled FEVER claim/evidence pairs, where evidence is the NLI premise and the claim is the hypothesis:

```powershell
python -m pip install -r requirements-evaluation.txt
python evaluate_fever.py
```

The evaluator downloads the pinned FEVER-NLI development data and writes accuracy, macro precision, per-class scores, and a confusion matrix to `reports/fever_nli_evaluation.json`. CPU evaluation can take several minutes. This measures pair classification when evidence has already been supplied; it does not measure Wikipedia retrieval or end-to-end fake-news detection. The model card reports 77.7% accuracy on FEVER-NLI, but that is the model author's benchmark result, not a measured accuracy for this app. Since this model was trained using FEVER-related data and the benchmark is Wikipedia-based, neither figure establishes performance on current real-world claims.

## Limitations

News search coverage and ordering depend on GDELT indexing. Wikipedia search coverage, extract length, and article freshness may be insufficient for a claim. A lack of evidence or fact-check reviews is inconclusive, not support for or against a claim. The model's three NLI labels describe how retrieved text relates to the claim; they do not establish that the source itself is correct. Open the linked article or review, check its date and methodology, and consult multiple reliable sources for important claims.

Sources: [GDELT DOC API](https://blog.gdeltproject.org/gdelt-doc-2-0-api-debuts/), [Wikipedia API](https://www.mediawiki.org/wiki/API:Search), [Google Fact Check Tools API](https://developers.google.com/fact-check/tools/api), [FEVER-NLI dataset](https://huggingface.co/datasets/pietrolesci/nli_fever), and [DeBERTa FEVER/ANLI model](https://huggingface.co/MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli).
