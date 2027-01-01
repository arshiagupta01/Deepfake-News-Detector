const newsQuery = document.querySelector("#news-query");
const newsSearchButton = document.querySelector("#news-search-button");
const newsArticleList = document.querySelector("#news-article-list");
const newsResultCount = document.querySelector("#news-result-count");
const claimInput = document.querySelector("#claim-input");
const charCount = document.querySelector("#char-count");
const verifyButton = document.querySelector("#verify-button");
const mlResult = document.querySelector("#ml-result");
const analyzeButton = document.querySelector("#analyze-button");
const analysisResult = document.querySelector("#analysis-result");
const statusText = document.querySelector("#status-text");
const newsBadge = document.querySelector("#news-badge");
const newsModelState = document.querySelector("#news-model-state");
const factCheckBadge = document.querySelector("#fact-check-badge");
const factCheckModelState = document.querySelector("#fact-check-model-state");
const mlBadge = document.querySelector("#ml-badge");
const mlModelState = document.querySelector("#ml-model-state");
let staticPreviewMode = false;

async function requestApi(path, body) {
  const response = await fetch(path, {
    method: body ? "POST" : "GET",
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined
  });
  const result = await response.json();
  if (!response.ok) throw new Error(result.detail || "The source provider returned an error.");
  return result;
}

async function checkSourceStatus() {
  try {
    const result = await requestApi("/api/status");
    newsBadge.textContent = "GDELT · SOURCE CONFIGURED";
    newsModelState.lastChild.textContent = " Provider configured";
    newsModelState.dataset.state = "ready";

    mlBadge.textContent = result.ml_verification.loaded
      ? "NLI · READY"
      : result.ml_verification.error
        ? "NLI · LOAD ERROR"
        : "NLI · LOADS ON FIRST USE";
    mlModelState.lastChild.textContent = result.ml_verification.loaded
      ? " Model loaded"
      : result.ml_verification.error
        ? " Model failed to load"
        : " Downloads on first check";
    mlModelState.dataset.state = result.ml_verification.loaded
      ? "ready"
      : result.ml_verification.error
        ? "error"
        : "pending";

    const configured = result.fact_check_search.configured;
    factCheckBadge.textContent = configured ? "GOOGLE · API READY" : "GOOGLE · EXPLORER FALLBACK";
    document.querySelector("#fact-check-availability").textContent = configured
      ? "Search publisher-created fact-check reviews. Their ratings are shown as published; this app does not invent its own true/false verdict. No matching review is not proof that the claim is true."
      : "In-app review search is not enabled because no Google Fact Check API key is configured. This button will prepare a public Fact Check Explorer link; reviews and ratings are not fetched into this app.";
    analyzeButton.querySelector("span").textContent = configured
      ? "Search publisher fact-checks"
      : "Create public Fact Check Explorer link";
    factCheckModelState.lastChild.textContent = configured
      ? " API key configured"
      : " Public search link available";
    factCheckModelState.dataset.state = configured ? "ready" : "pending";
    statusText.textContent = configured
      ? "NEWS SOURCE CONFIGURED · FACT-CHECK API READY"
      : "NEWS SOURCE CONFIGURED · PUBLIC FACT-CHECK FALLBACK";
  } catch {
    staticPreviewMode = true;
    statusText.textContent = "STATIC PREVIEW · BACKEND FEATURES OFFLINE";
    newsBadge.textContent = "GDELT · BACKEND NOT DEPLOYED";
    factCheckBadge.textContent = "GOOGLE · PUBLIC LINK ONLY";
    document.querySelector("#fact-check-availability").textContent =
      "This hosted preview cannot fetch publisher reviews. The button below creates a public Fact Check Explorer link; live news search and AI comparison require the Python backend.";
    mlBadge.textContent = "NLI · BACKEND NOT DEPLOYED";
    newsModelState.lastChild.textContent = " Requires the Python backend";
    mlModelState.lastChild.textContent = " Disabled in static preview";
    factCheckModelState.lastChild.textContent = " Public search link only";
    newsQuery.disabled = true;
    newsSearchButton.disabled = true;
    verifyButton.disabled = true;
    newsResultCount.textContent = "PREVIEW ONLY";
    newsArticleList.replaceChildren();
    showEmpty(newsArticleList, "Live news search is unavailable in this static preview.");
    analyzeButton.querySelector("span").textContent = "Create public Fact Check Explorer link";
  }
}

function updateCharacterCount() {
  charCount.textContent = `${claimInput.value.length} / 240`;
}

function showRequestError(container, message) {
  container.replaceChildren();
  const box = document.createElement("div");
  box.className = "result-placeholder request-error";
  const rule = document.createElement("span");
  rule.className = "placeholder-rule";
  const text = document.createElement("p");
  text.textContent = message;
  box.append(rule, text);
  container.append(box);
}

function showEmpty(container, message) {
  const empty = document.createElement("div");
  empty.className = "empty-state";
  const icon = document.createElement("span");
  icon.className = "empty-icon";
  icon.setAttribute("aria-hidden", "true");
  icon.textContent = "+";
  const text = document.createElement("span");
  text.textContent = message;
  empty.append(icon, text);
  container.append(empty);
}

function renderNewsArticles(result) {
  newsArticleList.replaceChildren();
  if (!result.articles.length) {
    showEmpty(newsArticleList, "No articles were returned for this search.");
  }

  result.articles.forEach((article, index) => {
    const card = document.createElement("article");
    card.className = "headline-card";

    const number = document.createElement("span");
    number.className = "headline-number";
    number.textContent = String(index + 1).padStart(2, "0");

    const copy = document.createElement("div");
    const title = document.createElement("a");
    title.className = "headline-copy article-link";
    title.href = article.url;
    title.target = "_blank";
    title.rel = "noopener noreferrer";
    title.textContent = article.title;
    const source = document.createElement("span");
    source.className = "source-label";
    const metadata = [
      article.publisher,
      article.seen_at ? `Indexed ${article.seen_at}` : "",
      article.source_country
    ]
      .filter(Boolean)
      .join(" · ");
    source.textContent = metadata || "Publisher details unavailable";
    copy.append(title, source);

    const inspect = document.createElement("button");
    inspect.className = "inspect-button";
    inspect.type = "button";
    inspect.setAttribute("aria-label", `Search publisher fact-check reviews for article ${index + 1}`);
    inspect.title = "Search publisher fact-check reviews for this headline";
    inspect.textContent = "+";
    inspect.addEventListener("click", () => {
      claimInput.value = article.title.slice(0, 240);
      updateCharacterCount();
      document.querySelector("#analyzer").scrollIntoView({ behavior: "smooth", block: "start" });
      analyzeClaim();
    });

    card.append(number, copy, inspect);
    newsArticleList.append(card);
  });
  newsResultCount.textContent = `${result.result_count} ARTICLES`;
  newsBadge.textContent = "GDELT · LIVE RESULTS";
  newsModelState.lastChild.textContent = " Publisher articles loaded";
  statusText.textContent = result.result_count
    ? "LIVE HEADLINES LOADED · NOT VERIFIED"
    : "NO LIVE ARTICLES RETURNED";
}

async function searchNews() {
  const query = newsQuery.value.trim();
  if (query.length < 3) {
    newsQuery.focus();
    showRequestError(newsArticleList, "Enter at least 3 characters to search published headlines.");
    return;
  }

  const buttonLabel = newsSearchButton.querySelector("span");
  const originalLabel = buttonLabel.textContent;
  newsSearchButton.disabled = true;
  buttonLabel.textContent = "Loading live articles...";
  try {
    const result = await requestApi("/api/news", { query });
    renderNewsArticles(result);
  } catch (error) {
    showRequestError(newsArticleList, error.message);
    newsResultCount.textContent = "0 ARTICLES";
    newsBadge.textContent = "GDELT · SEARCH ERROR";
    newsModelState.lastChild.textContent = " Provider unavailable";
    newsModelState.dataset.state = "error";
    statusText.textContent = "LIVE NEWS PROVIDER UNAVAILABLE";
  } finally {
    newsSearchButton.disabled = false;
    buttonLabel.textContent = originalLabel;
  }
}

function renderMlResult(result) {
  mlResult.replaceChildren();

  const assessmentLabels = {
    support_signal: "ML signal: retrieved evidence supports the claim",
    refute_signal: "ML signal: retrieved evidence contradicts the claim",
    conflicting_signals: "ML signals conflict across retrieved evidence",
    inconclusive: "Inconclusive — no clear model signal"
  };
  const summary = document.createElement("div");
  summary.className = "fact-check-summary";
  const label = document.createElement("span");
  label.className = "fact-check-summary-label";
  label.textContent = assessmentLabels[result.assessment] || "Inconclusive";
  const model = document.createElement("span");
  model.className = "prediction-score";
  model.textContent = "NLI MODEL";
  summary.append(label, model);
  mlResult.append(summary);

  const standard = result.evidence_standard;
  if (standard) {
    const verification = document.createElement("p");
    verification.className = "analysis-disclaimer";
    verification.textContent =
      `Evidence standard: ${standard.status.replaceAll("_", " ")} ` +
      `(${standard.support_count} supporting, ${standard.contradiction_count} contradicting, ` +
      `${standard.neutral_count} neutral passages). Not verified as fact.`;
    mlResult.append(verification);
  }

  result.evidence.forEach((item, index) => {
    const card = document.createElement("article");
    card.className = "fact-check-card";
    const title = document.createElement("a");
    title.className = "fact-check-title article-link";
    title.href = item.url;
    title.target = "_blank";
    title.rel = "noopener noreferrer";
    title.textContent = item.title;

    const signal = document.createElement("p");
    signal.className = "model-signal";
    const signalLabels = {
      entailment: "Model signal: supports claim",
      contradiction: "Model signal: contradicts claim",
      neutral: "Model signal: inconclusive for this excerpt"
    };
    signal.textContent = signalLabels[item.model_signal] || "Model signal unavailable";

    const excerpt = document.createElement("p");
    excerpt.className = "evidence-excerpt";
    excerpt.textContent = item.excerpt;
    const source = document.createElement("div");
    source.className = "fact-check-publisher";
    source.textContent = `${item.source} · Retrieved passage ${index + 1}`;
    card.append(title, signal, excerpt, source);
    mlResult.append(card);
  });

  const disclaimer = document.createElement("p");
  disclaimer.className = "analysis-disclaimer";
  disclaimer.textContent = result.disclaimer;
  mlResult.append(disclaimer);
  mlBadge.textContent = "NLI · READY";
  mlModelState.lastChild.textContent = " Model inference complete";
  mlModelState.dataset.state = "ready";
  statusText.textContent = "ML SIGNAL READY · CHECK SOURCES";
}

async function verifyClaim() {
  const claim = claimInput.value.trim();
  if (!claim) {
    claimInput.focus();
    showRequestError(mlResult, "Enter a claim or headline before running the ML evidence check.");
    return;
  }
  if (claim.length < 8) {
    showRequestError(mlResult, "Enter at least 8 characters so the evidence model can analyze the claim.");
    return;
  }

  const buttonLabel = verifyButton.querySelector("span");
  const originalLabel = buttonLabel.textContent;
  verifyButton.disabled = true;
  buttonLabel.textContent = "Retrieving evidence and loading model...";
  mlBadge.textContent = "NLI · RUNNING";
  mlModelState.lastChild.textContent = " Searching evidence and inferring";
  try {
    const result = await requestApi("/api/verify", { claim });
    renderMlResult(result);
  } catch (error) {
    showRequestError(mlResult, error.message);
    mlBadge.textContent = "NLI · CHECK ERROR";
    mlModelState.lastChild.textContent = " Check failed";
    mlModelState.dataset.state = "error";
    statusText.textContent = "ML EVIDENCE CHECK FAILED";
  } finally {
    verifyButton.disabled = false;
    buttonLabel.textContent = originalLabel;
  }
}

function renderFactChecks(result) {
  analysisResult.replaceChildren();

  const verdictLabels = {
    supports_claim: "Publisher reviews support this claim",
    contradicts_claim: "Publisher reviews contradict this claim",
    conflicting: "Publisher reviews conflict — no assessment",
    insufficient_evidence: "Insufficient matched reviews — no assessment",
    unavailable: "No in-app review search was performed"
  };
  const verdict = result.evidence_verdict || { status: "unavailable", independent_publishers: 0 };
  const summary = document.createElement("div");
  summary.className = "fact-check-summary";
  const label = document.createElement("span");
  label.className = "fact-check-summary-label";
  label.textContent = verdictLabels[verdict.status] || "Insufficient matched reviews — no assessment";
  const score = document.createElement("span");
  score.className = "prediction-score";
  score.textContent = verdict.independent_publishers
    ? `${verdict.independent_publishers} PUBLISHERS`
    : "SOURCE SEARCH";
  summary.append(label, score);
  analysisResult.append(summary);

  if (!result.fallback) {
    const rule = document.createElement("p");
    rule.className = "analysis-disclaimer";
    rule.textContent = "Assessment rule: at least two distinct publishers, an exact normalized claim-text match, and a clearly recognizable rating. These are publisher assessments, not independently verified facts.";
    analysisResult.append(rule);
  }

  if (result.fallback) {
    const card = document.createElement("article");
    card.className = "fact-check-card";
    const explanation = document.createElement("p");
    explanation.className = "fact-check-claim";
    explanation.textContent = `No in-app publisher review was retrieved for “${result.query}”. Use the public search to look for independent reviews.`;
    const link = document.createElement("a");
    link.className = "fact-check-external-link";
    link.href = result.search_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "Open public Fact Check Explorer ↗";
    card.append(explanation, link);
    analysisResult.append(card);
  }

  const citedReviews = result.results.filter((review) => review.assessment_eligible);
  if (citedReviews.length) {
    const citations = document.createElement("div");
    citations.className = "assessment-citations";
    const heading = document.createElement("strong");
    heading.textContent = "Exact-match reviews considered";
    citations.append(heading);
    citedReviews.forEach((review) => {
      const link = document.createElement("a");
      link.href = review.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = `${review.publisher}: ${review.rating} ↗`;
      citations.append(link);
    });
    analysisResult.append(citations);
  }

  result.results.forEach((review) => {
    const card = document.createElement("article");
    card.className = "fact-check-card";

    const publisher = document.createElement("div");
    publisher.className = "fact-check-publisher";
    publisher.textContent = review.publisher_site
      ? `${review.publisher} · ${review.publisher_site}`
      : review.publisher;
    const title = document.createElement("h3");
    title.className = "fact-check-title";
    title.textContent = review.title;
    const claim = document.createElement("p");
    claim.className = "fact-check-claim";
    claim.textContent = review.claim;
    const rating = document.createElement("p");
    rating.className = "fact-check-rating";
    rating.textContent = `Publisher rating: ${review.rating}`;
    const match = document.createElement("p");
    match.className = "fact-check-claim";
    match.textContent = `Text match: ${review.match.level} (${Math.round(review.match.similarity * 100)}% lexical similarity; not a confidence score)`;

    const footer = document.createElement("div");
    footer.className = "fact-check-footer";
    const date = document.createElement("span");
    date.textContent = review.review_date ? `Reviewed ${review.review_date}` : "Review date not provided";
    const link = document.createElement("a");
    link.href = review.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "Read publisher review ↗";
    footer.append(date, link);
    card.append(publisher, title, claim, rating, match, footer);
    analysisResult.append(card);
  });

  const disclaimer = document.createElement("p");
  disclaimer.className = "analysis-disclaimer";
  disclaimer.textContent = result.disclaimer;
  analysisResult.append(disclaimer);
  factCheckBadge.textContent = result.fallback ? "GOOGLE · EXPLORER LINK" : "GOOGLE · SEARCHED";
  factCheckModelState.lastChild.textContent = result.fallback
    ? " Public search link available"
    : " Fact-check source results loaded";
  factCheckModelState.dataset.state = result.fallback ? "pending" : "ready";
  statusText.textContent = result.fallback
    ? "NO IN-APP REVIEW DATA · PUBLIC SEARCH LINK"
    : "PUBLISHER EVIDENCE SUMMARY · REVIEW SOURCES";
}

async function analyzeClaim() {
  const text = claimInput.value.trim();
  if (!text) {
    claimInput.focus();
    showRequestError(analysisResult, "Enter a claim or headline to search.");
    return;
  }
  if (text.length < 8) {
    showRequestError(analysisResult, "Enter at least 8 characters to search fact-check reviews.");
    return;
  }

  if (staticPreviewMode) {
    renderFactChecks({
      query: text,
      results: [],
      result_count: 0,
      fallback: true,
      evidence_verdict: {
        status: "unavailable",
        independent_publishers: 0
      },
      search_url: `https://toolbox.google.com/factcheck/explorer/search/${encodeURIComponent(text)}`,
      disclaimer: "This static preview did not fetch fact-check results. Review the external search results and original publisher evidence yourself."
    });
    return;
  }

  const buttonLabel = analyzeButton.querySelector("span");
  const originalLabel = buttonLabel.textContent;
  analyzeButton.disabled = true;
  buttonLabel.textContent = "Searching publisher reviews...";
  try {
    const result = await requestApi("/api/fact-check", { text });
    renderFactChecks(result);
  } catch (error) {
    showRequestError(analysisResult, error.message);
  } finally {
    analyzeButton.disabled = false;
    buttonLabel.textContent = originalLabel;
  }
}

newsSearchButton.addEventListener("click", searchNews);
newsQuery.addEventListener("keydown", (event) => {
  if (event.key === "Enter") searchNews();
});
claimInput.addEventListener("input", updateCharacterCount);
analyzeButton.addEventListener("click", analyzeClaim);
verifyButton.addEventListener("click", verifyClaim);
claimInput.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter") verifyClaim();
});

document.querySelectorAll(".nav-link").forEach((link) => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("is-active"));
    link.classList.add("is-active");
  });
});

checkSourceStatus();
