const paths = {
  file: '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6M8 13h8m-8 4h6"/>',
  upload: '<path d="M12 16V4m-4 4 4-4 4 4M4 15v4a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-4"/>',
  text: '<path d="M4 6h16M4 12h16M4 18h10"/>',
  dashboard: '<rect x="3" y="3" width="8" height="8" rx="1"/><rect x="13" y="3" width="8" height="8" rx="1"/><rect x="3" y="13" width="8" height="8" rx="1"/><rect x="13" y="13" width="8" height="8" rx="1"/>',
  chart: '<path d="M3 3v18h18M8 16v-4m5 4V7m5 9V4"/>',
  wallet: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="M3 10h18m-14 5h4"/>',
  chevron: '<path d="m9 6 6 6-6 6"/>',
  left: '<path d="m15 6-6 6 6 6"/>',
  arrow: '<path d="M4 12h15m-6-6 6 6-6 6"/>',
  check: '<path d="m5 12 4 4L19 6"/>',
  lock: '<rect x="5" y="11" width="14" height="10" rx="2"/><path d="M8 11V7a4 4 0 0 1 8 0v4m-4 4v2"/>',
  chip: '<rect x="6" y="6" width="12" height="12" rx="2"/><path d="M9 3v3m6-3v3M9 18v3m6-3v3M3 9h3m-3 6h3m12-6h3m-3 6h3m-10-5h2v4h-2z"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5 9-5Zm-9 9 9 5 9-5m-18 4 9 5 9-5"/>',
  nodes: '<circle cx="12" cy="5" r="2.5"/><circle cx="5" cy="18" r="2.5"/><circle cx="19" cy="18" r="2.5"/><path d="m11 7.5-4.5 8M13 7.5l4.5 8M8 18h8"/>',
  bolt: '<path d="m13 2-9 12h7l-1 8 10-12h-7l1-8h-1Z"/>',
  info: '<circle cx="12" cy="12" r="9"/><path d="M12 11v5m0-8h.01"/>',
  warning: '<path d="M10.3 4.5 2.8 18a1.4 1.4 0 0 0 1.2 2h16a1.4 1.4 0 0 0 1.2-2L13.7 4.5a2 2 0 0 0-3.4 0ZM12 9v4m0 3h.01"/>',
  close: '<path d="m6 6 12 12M18 6 6 18"/>',
  download: '<path d="M12 3v12m-4-4 4 4 4-4M4 17v3h16v-3"/>',
  logout: '<path d="M11 4H5a1 1 0 0 0-1 1v14a1 1 0 0 0 1 1h6m-2-8h12m-4-4 4 4-4 4"/>',
  sample: '<path d="M9 3h6m-5 0v6L4.6 18a2 2 0 0 0 1.7 3h11.4a2 2 0 0 0 1.7-3L14 9V3M8 14h8"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  expand: '<path d="M9 4H4v5m11-5h5v5M4 15v5h5m11-5v5h-5"/>',
};
const icon = (name) => `<svg class="icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${paths[name] ?? ""}</svg>`;
const html = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
})[character]);
const number = (value) => new Intl.NumberFormat().format(value);
const human = (value) => String(value ?? "").replaceAll("_", " ");
const titleCase = (value) => human(value).replace(/^./, (letter) => letter.toUpperCase());
const fieldNames = {
  histologic_diagnosis: "Histologic diagnosis", tumor_size: "Tumor size",
  pathological_t_category: "Pathological T category (pT)",
  pathological_n_category: "Pathological N category (pN)",
};
const modelDetails = {
  ml: ["Logistic regression", "Linear classifier · TF-IDF", "layers"],
  svm: ["Linear SVM", "Margin classifier · TF-IDF", "nodes"],
  xgboost: ["XGBoost", "Boosted trees · TF-IDF", "bolt"],
};
const statusOptions = ["supported", "not_documented", "cannot_be_assigned", "negated", "uncertain", "conflicting", "superseded", "unsupported", "manual_review_required"];
const decisions = [["", "Choose a decision"], ["accepted", "Accept"], ["corrected", "Correct"], ["rejected", "Reject"], ["flagged_for_review", "Flag for review"]];
const views = {workbench: ["Workbench", "dashboard"], performance: ["Model performance", "chart"], billing: ["Usage & plans", "wallet"]};
const signInPath = "/sign-in";
const registrationPath = "/register";
const workspacePath = "/workspace";
const app = document.querySelector("#app");
const dialog = document.querySelector("#dialog");
const announcement = document.querySelector("#announcement");
const state = {
  session: {account: null}, draft: null, models: null, evaluation: null, billing: null,
  view: "workbench", input: "upload", file: null, pasted: "", approved: false,
  method: "xgboost", page: 1, highlight: "", notice: "", error: "", busy: "",
  sourceEdits: new Map(), reviewEdits: new Map(), reviewOpen: new Set(),
};

class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function api(path, {method = "GET", json, body, headers = {}} = {}) {
  const requestHeaders = {"X-Onco-Request": "1", ...headers};
  if (json !== undefined) {
    requestHeaders["Content-Type"] = "application/json";
    body = JSON.stringify(json);
  }
  const response = await fetch(path, {method, body, headers: requestHeaders, cache: "no-store"});
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(data?.error || "The workspace request could not be completed.", response.status);
  if (!data) throw new ApiError("The server returned an unexpected response.", response.status);
  return data;
}

const button = (label, action, {kind = "secondary", glyph = "", attrs = "", disabled = false} = {}) =>
  `<button type="button" class="btn ${kind}" data-action="${action}" ${attrs}${disabled ? " disabled" : ""}>${glyph ? icon(glyph) : ""}${html(label)}</button>`;
const tileIcon = (name) => `<span class="tile-icon">${icon(name)}</span>`;
const pill = (label, kind = "") => `<span class="pill ${kind}">${html(label)}</span>`;
const note = (message, type = "", banner = false) => `<div class="panel-note ${type}${banner ? " banner" : ""}" ${type === "error" ? 'role="alert"' : 'role="status"'}>${icon(type ? "warning" : "info")}<span>${html(message)}</span></div>`;
const cardHead = (name, sub, glyph, right = "") => `<div class="card-head">${tileIcon(glyph)}<div class="head-copy"><h2>${name}</h2>${sub ? `<p>${sub}</p>` : ""}</div>${right}</div>`;
const progress = (value, limit, label) => `<progress value="${Number(value) || 0}" max="${Number(limit) || 1}" aria-label="${html(label)}"></progress>`;
const date = (timestamp) => timestamp ? new Intl.DateTimeFormat(undefined, {dateStyle: "medium", timeStyle: "short"}).format(new Date(timestamp * 1000)) : "—";
const modelName = (method) => state.models?.find((model) => model.method === method)?.label ?? modelDetails[method]?.[0] ?? method;
const brand = () => `<span class="brand-mark"><img src="/static/mark.svg" alt="" width="39" height="39"></span><span class="wordmark">OncoExtractAI<small>Pathology workspace</small></span>`;
const guest = () => !state.session.account;
const demo = () => state.session.upload_policy === "demo";
const initial = (name) => name.trim().split(/\s+/).slice(0, 2).map((part) => Array.from(part)[0]).join("").toUpperCase();

function sidebar() {
  const {account, entitlement} = state.session;
  return `<aside class="sidebar">
    <a class="brand" href="${workspacePath}" data-nav="workbench" aria-label="OncoExtractAI workbench">${brand()}</a>
    <nav class="nav" aria-label="Workspace navigation"><span class="nav-label">Workspace</span>
      ${Object.entries(views).map(([key, [label, glyph]]) => `<button type="button" class="nav-item" data-nav="${key}" ${state.view === key ? 'aria-current="page"' : ""}>${icon(glyph)}${html(label)}</button>`).join("")}
    </nav>
    <div class="sidebar-foot">
      ${entitlement ? `<div class="quota-mini"><strong>${html(titleCase(entitlement.plan))} usage</strong>${progress(entitlement.used, entitlement.limit, "Plan quota used")}<p>${number(entitlement.used)} of ${number(entitlement.limit)} extraction runs used</p></div>` : ""}
      <div class="user-row"><span class="avatar" aria-hidden="true">${html(initial(account.company_name))}</span><div class="user-label"><strong>${html(account.company_name)}</strong><small>${html(account.email)}</small></div>${button("", "logout", {kind: "ghost icon-only", glyph: "logout", attrs: 'aria-label="Sign out" title="Sign out"', disabled: Boolean(state.busy)})}</div>
    </div>
  </aside>`;
}

function topbar() {
  const label = views[state.view][0];
  const account = state.session.account;
  return `<header class="topbar"><div class="breadcrumb"><span>Workspace</span>${icon("chevron")}<strong>${html(label)}</strong></div>
    <span class="mobile-brand"><img src="/static/mark.svg" alt="" width="25" height="25">OncoExtractAI</span>
    <div class="top-actions">${pill(demo() ? "Sample-only workspace" : "Research workspace", "live")}
    <span class="pill" title="${html(account.company_name)}">${html(account.company_name)}</span>${button("", "logout", {kind: "ghost icon-only mobile-signout", glyph: "logout", attrs: 'aria-label="Sign out" title="Sign out"', disabled: Boolean(state.busy)})}</div></header>`;
}

function hero() {
  return `<section class="hero" aria-labelledby="workbench-title"><div class="hero-copy">
    <span class="eyebrow">Lung pathology research</span>
    <h1 id="workbench-title">Extraction workbench</h1>
    <p>Extract four structured fields from a pathology report, then verify each answer against the source.</p>
    <div class="hero-actions">${button("Load sample report", "sample", {kind: "accent", glyph: "sample", disabled: Boolean(state.busy)})}${button("Model benchmark", "performance", {glyph: "chart"})}</div>
  </div></section>`;
}

function steps() {
  const verified = state.draft?.verified && !state.editingSource && !state.sourceEdits.size;
  const step = verified ? 3 : state.draft ? 2 : 1;
  const names = [["Add source", demo() ? "Load the synthetic sample" : "Upload or paste a report"], ["Verify text", "Check the transcription"], ["Extract & review", "Run a model and resolve each field"]];
  return `<ol class="steps" aria-label="Extraction progress">${names.map(([label, sub], index) => `<li class="step ${step > index + 1 ? "done" : ""}" ${step === index + 1 ? 'aria-current="step"' : ""}><span class="step-index">${step > index + 1 ? icon("check") : index + 1}</span><span><strong>${label}</strong><small>${sub}</small></span></li>`).join("")}</ol>`;
}

function ingestion() {
  if (demo()) return `<section class="card">${cardHead("Source document", "Start with the built-in research sample.", "file", pill("Sample only"))}<div class="card-body vertical">
    <div class="dropzone">${tileIcon("sample")}<strong>Synthetic pathology report</strong><small>Includes diagnosis, tumor size, pT and pN.</small>${button("Load sample report", "sample", {kind: "primary", disabled: Boolean(state.busy)})}</div>
    ${note("This workspace accepts the built-in sample. Use an approved private deployment to upload reports.")}</div></section>`;
  const upload = state.input === "upload";
  return `<section class="card">${cardHead("Source document", "Add a report to begin extraction.", "file")}
    <div class="card-body"><div class="tabs" aria-label="Source input options">
      ${[ ["upload", "Upload file", "upload"], ["paste", "Paste text", "text"] ].map(([id, label, glyph]) => `<button class="tab" type="button" data-input="${id}" aria-pressed="${state.input === id}">${icon(glyph)}${label}</button>`).join("")}
    </div>
    ${upload ? `<div class="dropzone" id="dropzone">${tileIcon("upload")}<strong id="file-name">${html(state.file?.name || "Click to upload or drag and drop")}</strong><small id="file-hint">${state.file ? `${number(Math.ceil(state.file.size / 1024))} KB selected` : "PDF, TXT, DOCX, JPG or PNG · up to 25 MB"}</small><input id="source-file" class="file-input" type="file" accept=".pdf,.txt,.docx,.jpg,.jpeg,.png"><label for="source-file"><span class="sr-only">Choose a pathology report file</span></label></div>` : `<label class="field">Report text<textarea id="paste-text" maxlength="100000" placeholder="Paste the approved report transcription here" rows="6">${html(state.pasted)}</textarea></label>`}
    <label class="checkline"><input type="checkbox" id="approve-source" ${state.approved ? "checked" : ""}><span>I confirm this report is de-identified and approved for processing here.</span></label>
    <div class="card-actions">${button("Prepare report", "prepare", {kind: "primary", glyph: "arrow", attrs: 'id="prepare-button"', disabled: !canPrepare()})}</div>
  </div></section>`;
}

function canPrepare() {
  return !state.busy && state.approved && (state.input === "upload" ? Boolean(state.file) : state.pasted.trim().length >= 20);
}

function modelsPanel() {
  const available = state.models?.find((model) => model.method === state.method)?.available;
  const blocked = state.session.entitlement && !state.session.entitlement.can_extract;
  const verified = state.draft?.verified && !state.sourceEdits.size;
  let help = "Add and verify a source report to run a model.";
  if (verified && blocked) help = state.session.entitlement.reason || "No extraction credits are available.";
  else if (verified && !available) help = "The selected model artifact is unavailable.";
  else if (verified) help = "A successful run uses one extraction credit.";
  else if (state.sourceEdits.size) help = "Verify the edited source before running extraction.";
  return `<section class="card">${cardHead("Extraction model", "Choose a model for this report.", "chip", pill("3 options"))}
    <div class="card-body"><fieldset class="model-list"><legend class="sr-only">Extraction model</legend>
    ${Object.entries(modelDetails).map(([method, [fallback, description, glyph]]) => {
      const model = state.models?.find((item) => item.method === method);
      const disabled = state.models && !model?.available;
      return `<label class="model-choice ${state.method === method ? "selected" : ""}">${tileIcon(glyph)}<span class="model-copy"><strong>${html(model?.label || fallback)}</strong><small>${html(disabled ? "Artifact unavailable" : description)}</small></span><input type="radio" value="${method}" name="model" ${state.method === method ? "checked" : ""} ${disabled || state.busy ? "disabled" : ""}></label>`;
    }).join("")}</fieldset>
    <div class="run-foot">${button(state.busy === "Running extraction…" ? state.busy : "Run extraction", "run", {kind: "primary full", glyph: "bolt", disabled: !verified || !available || Boolean(blocked) || Boolean(state.busy)})}<p class="hint">${html(help)}</p></div></div></section>`;
}

function documentPage() {
  return state.draft?.pages?.find((page) => page.page_number === state.page) ?? state.draft?.pages?.[0];
}
function pageControls(page) {
  if (!page) return "";
  const pages = state.draft.pages;
  const index = pages.indexOf(page);
  return `<div class="source-controls">
    ${button("", "previous-page", {kind: "secondary icon-only", glyph: "left", attrs: 'aria-label="Previous page"', disabled: index <= 0 || Boolean(state.busy)})}
    <label class="sr-only" for="document-page">PDF page</label><select id="document-page" class="page-select" ${state.busy ? "disabled" : ""}>${pages.map((entry) => `<option value="${entry.page_number}" ${entry === page ? "selected" : ""}>Page ${entry.page_number}${entry.accepted ? " · verified" : ""}</option>`).join("")}</select>
    ${button("", "next-page", {kind: "secondary icon-only", glyph: "chevron", attrs: 'aria-label="Next page"', disabled: index >= pages.length - 1 || Boolean(state.busy)})}
    <span class="hint">${index + 1} of ${pages.length}</span>
    ${button("Enlarge page", "enlarge-page", {kind: "ghost", glyph: "expand", disabled: Boolean(state.busy)})}</div>`;
}
const pageImageUrl = (page) => `/api/draft/pages/${page.page_number}/image?rev=${encodeURIComponent(state.draft.revision)}`;

function sourceReview(readOnly = false) {
  const draft = state.draft;
  const pdf = draft.kind === "pdf";
  const page = documentPage();
  const key = page?.page_number ?? 0;
  const edited = state.sourceEdits.get(key);
  const text = edited ?? page?.text ?? draft.text ?? "";
  const checked = edited === undefined && (page ? page.accepted : draft.verified);
  const immutable = demo() && draft.source === "synthetic";
  const badge = draft.verified ? pill("Source verified", "good") : pill("Verification needed", "warn");
  const image = page ? `<img class="source-image" loading="lazy" src="${pageImageUrl(page)}" alt="Original PDF page ${page.page_number}">` : "";
  const verifiedPages = pdf ? draft.pages.filter((entry) => entry.accepted).length : 0;
  const verification = pdf ? `<div class="vertical">${progress(verifiedPages, draft.pages.length, "PDF pages verified")}<span class="hint">${verifiedPages} of ${draft.pages.length} pages verified · ${html(titleCase(page?.extraction_method))}${page?.quality ? ` · ${html(page.quality)}` : ""}</span></div>` : "";
  const at = state.highlight ? text.indexOf(state.highlight) : -1;
  const passage = at >= 0 ? `${html(text.slice(0, at))}<mark id="evidence-match">${html(state.highlight)}</mark>${html(text.slice(at + state.highlight.length))}` : html(text);
  return `<section class="card" id="source-panel">${cardHead(readOnly ? "Verified source" : "Verify source text", readOnly ? "Select an evidence quote to locate it here." : "Check the transcription before running extraction.", "file", badge)}
    <div class="card-body">${pageControls(page)}<div class="source-preview ${image && !readOnly ? "pdf-editor" : ""}">${image}
    ${readOnly ? `<pre tabindex="0" aria-label="Verified report text">${passage}</pre>` : `<div class="vertical"><label class="field">${page ? "Page transcription" : "Report transcription"}<textarea class="text-source" id="source-text" rows="8" maxlength="100000" ${immutable || state.busy ? "readonly" : ""}>${html(text)}</textarea></label>
    <div class="card-actions">${button(checked ? "Verified" : "Verify this " + (pdf ? "page" : "text"), "verify", {kind: "primary", glyph: "check", attrs: 'id="verify-button"', disabled: checked || Boolean(state.busy) || !text.trim()})}${pdf ? button(page?.excluded_as_blank ? "Restore blank page" : "Exclude blank page", "blank", {attrs: 'id="blank-button"', disabled: Boolean(state.busy) || Boolean(text.trim())}) : ""}</div>${verification}</div>`}</div>
    ${readOnly ? `<div class="card-actions review-exports">${button("Change source or model", "reopen", {glyph: "left"})}</div>` : ""}</div></section>`;
}

function correctionForm(item, value) {
  const name = item.variable_name;
  const options = (values, selected) => values.map(([key, label]) => `<option value="${html(key)}" ${key === selected ? "selected" : ""}>${html(label)}</option>`).join("");
  return `<label class="field">Review decision<select data-field="${name}" data-key="action" aria-label="${html(fieldNames[name])} review decision" required>${options(decisions, value.action ?? "")}</select></label>
    <div data-correction="${name}" ${value.action !== "corrected" ? "hidden" : ""}>
      <label class="field">Corrected value<input data-field="${name}" data-key="corrected_value" value="${html(value.corrected_value ?? item.extracted_value ?? "")}" maxlength="2000"></label>
      <label class="field">Documentation status<select data-field="${name}" data-key="corrected_status">${options(statusOptions.map((status) => [status, titleCase(status)]), value.corrected_status ?? item.documentation_status)}</select></label>
      <label class="field">Exact quotes from the verified source<textarea data-field="${name}" data-key="quotes" rows="2" maxlength="100000">${html(value.quotes)}</textarea><span class="hint">Separate multiple quotes with a line containing three hyphens.</span></label>
      <label class="field" data-alternatives="${name}" ${(value.corrected_status ?? item.documentation_status) !== "conflicting" ? "hidden" : ""}>Conflicting alternatives<textarea data-field="${name}" data-key="alternatives" rows="2" maxlength="5000">${html(value.alternatives)}</textarea><span class="hint">One value per line, in the order of its evidence quotes.</span></label>
    </div><label class="field">Review reason<input data-field="${name}" data-key="reason" value="${html(value.reason)}" maxlength="2000"></label>`;
}

function resultsPanel() {
  const {result, reviewed} = state.draft;
  const variables = displayFields();
  return `<section class="card">${cardHead("Extracted fields", `${html(modelName(result.method))} · ${reviewed ? "review completed" : "machine draft"}`, "layers", reviewed ? pill("Reviewed", "good") : pill("Needs review", "warn"))}
    <div class="card-body vertical">
    ${result.manual_review_required && !reviewed ? note(result.review_priority_reason || "One or more fields require manual review.", "warn") : ""}
    <form id="answer-review" novalidate><div class="review-list">
    ${variables.map((item, index) => {
      const name = item.variable_name;
      const value = state.reviewEdits.get(name) ?? {};
      const status = item.documentation_status;
      return `<article class="result-field"><div class="result-heading"><h3>${html(fieldNames[name] ?? human(name))}</h3>${pill(titleCase(status), status === "supported" ? "good" : "warn")}</div>
        <p class="result-value">${html(item.extracted_value || (item.alternatives?.length ? item.alternatives.join(" / ") : "No supported value"))}</p>
        ${(item.evidence ?? []).map((span, offset) => `<button type="button" class="evidence" data-evidence="${index}:${offset}" title="Locate this quote in the source">${html(span.text)}${span.page_number ? ` · p. ${Number(span.page_number)}` : ""}</button>`).join("")}
        ${reviewed ? `<p class="hint">${html(item.review_action ? titleCase(item.review_action) : "Reviewed")}</p>` : `<details class="review-decision" data-review-detail="${name}" ${state.reviewOpen.has(name) ? "open" : ""}><summary>${html(value.action ? titleCase(value.action) : "Review field")}</summary>${correctionForm(item, value)}</details>`}</article>`;
    }).join("")}</div>
    ${reviewed ? note("Human review is complete. Download the reviewed answers below.") : `<div class="run-foot"><button type="submit" class="btn primary full" ${state.busy ? "disabled" : ""}>${icon("check")}Complete answer review</button><p class="hint">Record a decision for every field. Corrections are checked against the verified source.</p></div>`}
    </form>
    <div class="card-actions review-exports">${button("Machine JSON", "download-machine", {glyph: "download"})}${reviewed ? `${button("Reviewed JSON", "download-reviewed-json", {glyph: "download"})}${button("Reviewed CSV", "download-reviewed-csv", {glyph: "download"})}` : ""}</div>
    </div></section>`;
}

function displayFields() {
  const {result, review} = state.draft;
  if (!review?.fields) return result.variables;
  return review.fields.map((item) => ({
    ...item, extracted_value: item.reviewed_value, documentation_status: item.reviewed_status,
    alternatives: item.reviewed_alternatives,
  }));
}

function workbench() {
  const draft = state.draft;
  const results = draft?.result && !state.editingSource;
  return `${draft ? `<div class="stage-title"><div><span class="eyebrow">Extraction workbench</span><h1>${results ? "Review extraction" : "Verify document"}</h1><p>${draft.source === "synthetic" ? "Synthetic demonstration report" : "Approved report in this session"}</p></div><div class="card-actions">${draft.result && !results && !state.sourceEdits.size ? button("Return to results", "return-results", {glyph: "arrow"}) : ""}${button("New report", "clear", {glyph: "plus", disabled: Boolean(state.busy)})}</div></div>` : hero()}
    ${steps()}${feedback()}
    <div class="work-grid ${results ? "results-grid" : ""}">${draft ? sourceReview(Boolean(results)) : ingestion()}${results ? resultsPanel() : modelsPanel()}</div>`;
}

function feedback() {
  if (state.error) return note(state.error, "error", true);
  if (state.busy || state.notice) return note(state.busy || state.notice, "", true);
  return "";
}

function performance() {
  const summary = state.evaluation;
  const count = (item) => Number.isInteger(item) ? number(item) : "—";
  const unavailable = !summary ? note("No internal benchmark is configured for this installation.") : "";
  const zero = summary && Object.keys(modelDetails).every((method) => summary.models?.[method]?.tumor_size?.f1_score === 0);
  return `<div class="stage-title"><div><span class="eyebrow">Research benchmarks</span><h1>Model performance</h1><p>Internal evaluation for the configured models.</p></div></div>${feedback()}
    <div class="metrics-grid"><article class="metric"><span>Evaluation reports</span><strong>${count(summary?.test_reports)}</strong><p>Held-out test set</p></article>
    <article class="metric"><span>Training reports</span><strong>${count(summary?.training_reports)}</strong><p>${html(titleCase(summary?.training_source || "Unspecified source"))}</p></article>
    <article class="metric"><span>Fields evaluated</span><strong>4</strong><p>Diagnosis, tumor size, pT and pN</p></article></div>
    <section class="card">${cardHead("Held-out F1 by field", "Review benchmark metadata before comparing model scores.", "chart")}<div class="card-body vertical">${unavailable}
    <div class="table-wrap"><table><thead><tr><th scope="col">Field</th>${Object.keys(modelDetails).map((method) => `<th scope="col">${html(modelName(method))}</th>`).join("")}</tr></thead><tbody>
    ${Object.entries(fieldNames).map(([field, label]) => `<tr><th scope="row">${label}</th>${Object.keys(modelDetails).map((method) => {
      const f1 = summary?.models?.[method]?.[field]?.f1_score;
      return `<td class="metric-value">${Number.isFinite(f1) ? f1.toFixed(3) : "—"}</td>`;
    }).join("")}</tr>`).join("")}</tbody></table></div>
    ${zero ? note("Tumor-size F1 is zero for all three configured models. Verify and correct tumor-size values against the report.", "warn") : ""}</div></section>`;
}

function billing() {
  const data = state.billing;
  const entitlement = data?.entitlement ?? state.session.entitlement;
  const plans = data?.plans ?? {};
  const history = data?.history ?? [];
  const priceFor = (item) => item?.formatted_amount ?? item?.price?.formatted_amount;
  return `<div class="stage-title"><div><span class="eyebrow">Company settings</span><h1>Usage & plans</h1><p>View your extraction allowance and manage subscriptions.</p></div>${pill("Stripe test mode")}</div>
    ${feedback()}
    <div class="metrics-grid"><article class="metric"><span>Current plan</span><strong>${html(titleCase(entitlement?.plan ?? "—"))}</strong><p>${html(titleCase(entitlement?.status ?? ""))}</p></article><article class="metric"><span>Extraction runs used</span><strong>${number(entitlement?.used ?? 0)} / ${number(entitlement?.limit ?? 0)}</strong>${progress(entitlement?.used ?? 0, entitlement?.limit ?? 1, "Extraction quota used")}</article><article class="metric"><span>Current period ends</span><strong>${html(entitlement?.period_end ? new Intl.DateTimeFormat(undefined, {dateStyle: "medium"}).format(new Date(entitlement.period_end * 1000)) : "—")}</strong><p>${entitlement?.cancel_at_period_end ? "Cancellation scheduled" : "Usage allowance for this period"}</p></article></div>
    ${!data?.configured ? note("Stripe checkout is unavailable until test billing is configured. Your trial is available.", "", true) : ""}
    <div class="plan-grid">${["business", "enterprise"].map((plan) => `<section class="card">${cardHead(titleCase(plan), "Monthly subscription", "wallet", entitlement?.plan === plan ? pill("Current plan", "good") : "")}<div class="card-body vertical">
    <p class="plan-price">${priceFor(plans[plan]) ? `${html(priceFor(plans[plan]))}<small> / month</small>` : plans[plan]?.limit ? `${number(plans[plan].limit)}<small> runs / month</small>` : "Usage allowance"}</p>
    ${priceFor(plans[plan]) && plans[plan]?.limit ? `<p class="hint">${number(plans[plan].limit)} extraction runs per month</p>` : ""}
    <p class="hint">All three models, evidence review, and reviewed exports.</p>
    ${button(`Choose ${titleCase(plan)}`, `checkout-${plan}`, {kind: "secondary", glyph: "arrow", disabled: !plans[plan]?.available || data?.has_subscription || Boolean(state.busy)})}</div></section>`).join("")}</div>
    ${data?.has_customer ? `<div class="card-actions review-exports">${button("Manage subscription", "portal", {disabled: !data.configured || Boolean(state.busy)})}</div>` : ""}
    <section class="card review-exports">${cardHead("Recent extraction runs", "Usage records for your workspace.", "text")}
    <div class="card-body">${history.length ? `<div class="table-wrap"><table><thead><tr><th scope="col">Model</th><th scope="col">Status</th><th scope="col">Started</th><th scope="col">Completed</th></tr></thead><tbody>${history.map((run) => `<tr><td>${html(modelName(run.method))}</td><td>${pill(titleCase(run.status), run.status === "succeeded" ? "good" : "")}</td><td>${html(date(run.created_at))}</td><td>${html(date(run.completed_at))}</td></tr>`).join("")}</tbody></table></div>` : `<p class="hint">Completed extraction runs appear here.</p>`}</div></section>`;
}

function render() {
  const signedOut = guest();
  app.className = signedOut ? "auth-shell" : "shell";
  document.title = signedOut
    ? `OncoExtractAI · ${window.location.pathname === registrationPath ? "Create an account" : "Sign in"}`
    : `OncoExtractAI · ${views[state.view][0]}`;
  const active = document.activeElement;
  const focusKey = active?.id || "";
  const matching = active?.dataset?.action ? `[data-action="${CSS.escape(active.dataset.action)}"]` : active?.dataset?.nav ? `[data-nav="${CSS.escape(active.dataset.nav)}"]` : null;
  app.innerHTML = signedOut ? authPage() : `${sidebar()}<div>${topbar()}<main class="content" id="main" tabindex="-1">${({workbench, performance, billing})[state.view]()}
    <footer class="footer"><span>${icon("lock")} Report content is held for this session</span><span>OncoExtractAI · Research use only</span></footer></main></div>`;
  app.setAttribute("aria-busy", String(Boolean(state.busy)));
  if (!dialog.open && active && app.contains(active) === false && active !== document.body) {
    (focusKey ? document.getElementById(focusKey) : matching ? app.querySelector(matching) : null)?.focus({preventScroll: true});
  }
}

function setDraft(draft, reset = false) {
  if (reset || state.draft?.id !== draft?.id) {
    state.page = 1;
    state.highlight = "";
    state.sourceEdits.clear();
    state.reviewEdits.clear();
    state.reviewOpen.clear();
    state.editingSource = false;
  }
  state.draft = draft;
}

function resetInput() {
  state.file = null;
  state.approved = false;
  state.pasted = "";
}

function pageUrl(path, view = "workbench") {
  const url = new URL(window.location.href);
  url.pathname = path;
  url.hash = path === workspacePath && view !== "workbench" ? view : "";
  return url;
}

function replacePage(path, view) {
  window.history.replaceState(null, "", pageUrl(path, view));
}

function resetSession({clearCheckout = false} = {}) {
  state.session = {account: null, upload_policy: state.session.upload_policy};
  state.billing = null;
  state.models = null;
  state.evaluation = null;
  state.view = "workbench";
  setDraft(null, true);
  resetInput();
  if (dialog.open) dialog.close();
  const url = pageUrl(signInPath);
  if (clearCheckout) url.searchParams.delete("checkout_session_id");
  window.history.replaceState(null, "", url);
}

async function perform(label, task) {
  if (state.busy) return;
  state.error = "";
  state.notice = "";
  state.busy = label;
  render();
  try { await task(); }
  catch (error) {
    state.error = error instanceof ApiError ? error.message : "The workspace server is unavailable. Please retry.";
    if (error.status === 401) resetSession();
    if (error.status === 409 && state.session.account) {
      try { setDraft((await api("/api/draft")).draft, true); }
      catch { /* The error message remains visible. */ }
    }
  } finally {
    state.busy = "";
    render();
    if (guest()) document.querySelector("#main").focus({preventScroll: true});
    announcement.textContent = state.error || state.notice;
  }
}

function revision() { return {id: state.draft.id, revision: state.draft.revision}; }

async function prepare(source) {
  await perform(source === "synthetic" ? "Loading the synthetic sample…" : "Preparing the report…", async () => {
    const response = source === "uploaded"
      ? await api("/api/draft/upload", {method: "POST", body: state.file, headers: {"X-Onco-Filename": encodeURIComponent(state.file.name), "X-Onco-Approved": "1", "Content-Type": "application/octet-stream"}})
      : await api("/api/draft", {method: "POST", json: source === "pasted" ? {source, text: state.pasted, approved: state.approved} : {source}});
    setDraft(response.draft, true);
    resetInput();
    state.notice = response.draft.verified ? "Synthetic sample ready. Choose a model and run extraction." : "Source prepared. Verify the transcription to continue.";
  });
}

function clearDraft() {
  openDialog("Start a new report?", "The active report, verification, and extracted answers will be cleared from this session.", `<div class="card-actions">${button("Keep current report", "close-dialog")}${button("Clear and start new", "confirm-clear", {kind: "primary", glyph: "plus"})}</div>`);
}

function openDialog(title, copy, body) {
  dialog.classList.remove("pdf-dialog");
  dialog.innerHTML = `<div class="dialog-head"><h2 id="dialog-title">${html(title)}</h2>${button("", "close-dialog", {glyph: "close", kind: "ghost icon-only", attrs: 'aria-label="Close dialog"'})}</div>${copy ? `<p class="dialog-copy">${html(copy)}</p>` : ""}${body}`;
  if (!dialog.open) dialog.showModal();
}

function authPage() {
  const signup = window.location.pathname === registrationPath;
  const alternate = pageUrl(signup ? signInPath : registrationPath);
  return `<aside class="auth-art" aria-label="OncoExtractAI">
    <div class="brand">${brand()}</div>
    <div class="auth-art-copy"><span class="eyebrow">Lung pathology research</span><p>See the evidence behind every extracted field.</p></div>
  </aside>
  <main class="auth-main" id="main" tabindex="-1">
    <div class="auth-content">
      <span class="eyebrow">${signup ? "Company trial" : "Account access"}</span>
      <h1 id="auth-title">${signup ? "Create your workspace" : "Sign in to your workspace"}</h1>
      <p class="auth-description">${signup ? "Register your company to try pathology extraction and review." : "Use your work email to access your company workspace."}</p>
      ${feedback()}
      <form id="auth-form" data-mode="${signup ? "signup" : "login"}" aria-labelledby="auth-title">
        <div id="auth-feedback" aria-live="polite"></div>
        ${signup ? '<label class="field">Company name<input name="company_name" autocomplete="organization" maxlength="120" required></label>' : ""}
        <label class="field">Work email<input name="email" type="email" autocomplete="username" inputmode="email" maxlength="254" required></label>
        <div class="field"><label for="auth-password">Password</label><input id="auth-password" name="password" type="password" autocomplete="${signup ? "new-password" : "current-password"}" ${signup ? 'minlength="12" aria-describedby="password-hint"' : ""} maxlength="256" required>${signup ? '<span class="hint" id="password-hint">At least 12 characters.</span>' : ""}</div>
        ${signup ? '<label class="field">Confirm password<input name="confirm" type="password" autocomplete="new-password" minlength="12" maxlength="256" required></label>' : ""}
        <button type="submit" class="btn primary full"><span>${signup ? "Create workspace" : "Sign in"}</span>${icon("arrow")}</button>
      </form>
      <p class="auth-switch">${signup ? "Already have an account?" : "New to OncoExtractAI?"} <a href="${html(alternate.pathname + alternate.search)}">${signup ? "Sign in" : "Create an account"}</a></p>
    </div>
    <footer class="auth-footer">${icon("lock")} <span>OncoExtractAI · Research use only</span></footer>
  </main>`;
}

async function handleCheckoutReturn() {
  const url = new URL(window.location.href);
  const sessionID = url.searchParams.get("checkout_session_id");
  if (!sessionID || guest()) return;
  await perform("Checking Stripe test subscription…", async () => {
    state.session = await api("/api/billing/sync", {method: "POST", json: {session_id: sessionID}});
    state.notice = "Subscription refreshed from Stripe.";
    url.searchParams.delete("checkout_session_id");
    window.history.replaceState(null, "", url);
  });
}

async function authenticate(form) {
  const mode = form.dataset.mode;
  const feedbackBox = form.querySelector("#auth-feedback");
  const submit = form.querySelector("[type=submit]");
  if (submit.disabled) return;
  const values = Object.fromEntries(new FormData(form));
  if (mode === "signup" && values.password !== values.confirm) {
    feedbackBox.innerHTML = note("The passwords must match.", "error", true);
    return;
  }
  delete values.confirm;
  feedbackBox.replaceChildren();
  submit.disabled = true;
  const label = submit.querySelector("span");
  const originalLabel = label.textContent;
  label.textContent = mode === "signup" ? "Creating workspace…" : "Signing in…";
  try {
    state.session = await api(`/api/auth/${mode}`, {method: "POST", json: values});
  } catch (error) {
    feedbackBox.innerHTML = note(error instanceof ApiError ? error.message : "The account service is unavailable. Please retry.", "error", true);
    if (error.status === 401) form.elements.namedItem("password").focus();
    label.textContent = originalLabel;
    submit.disabled = false;
    return;
  }
  form.reset();
  await enterWorkspace("workbench", mode === "signup" ? "Your company workspace is ready." : "Signed in to your company workspace.");
}

async function enterWorkspace(view, notice = "") {
  const billingReturn = new URL(window.location.href).searchParams.has("checkout_session_id");
  state.view = billingReturn ? "billing" : view;
  state.notice = notice;
  state.error = "";
  replacePage(workspacePath, state.view);
  const [catalog, draft] = await Promise.allSettled([api("/api/models"), api("/api/draft")]);
  if (draft.status === "rejected" && draft.reason.status === 401) {
    resetSession();
    state.error = "Your session has expired. Sign in to continue.";
  } else {
    if (catalog.status === "fulfilled") {
      state.models = catalog.value.models;
      state.evaluation = catalog.value.evaluation;
      if (!state.models.find((model) => model.method === state.method)?.available) {
        state.method = state.models.find((model) => model.available)?.method ?? "xgboost";
      }
    }
    if (draft.status === "fulfilled") setDraft(draft.value.draft);
    if (catalog.status === "rejected" || draft.status === "rejected") {
      state.error = "Some workspace services are unavailable. Refresh to retry.";
    }
  }
  render();
  document.querySelector("#main").focus({preventScroll: true});
  window.scrollTo({top: 0, behavior: "instant"});
  if (guest()) return;
  if (billingReturn) await handleCheckoutReturn();
  if (state.view === "billing") await loadBilling();
}

async function loadBilling() {
  if (!guest()) await perform("Loading usage…", async () => { state.billing = await api("/api/billing"); });
}

function navigate(view) {
  if (!Object.hasOwn(views, view) || guest() || state.busy) return;
  state.view = view;
  state.error = "";
  state.notice = "";
  replacePage(workspacePath, view);
  render();
  document.querySelector("#main").focus({preventScroll: true});
  window.scrollTo({top: 0, behavior: "instant"});
  if (view === "billing") void loadBilling();
}

async function verify(exclude = false) {
  const page = documentPage();
  const key = page?.page_number ?? 0;
  const text = state.sourceEdits.get(key) ?? page?.text ?? state.draft.text;
  await perform("Saving source verification…", async () => {
    const payload = page
      ? {page_number: page.page_number, text, accepted: !(exclude && page.excluded_as_blank), excluded_as_blank: exclude && !page.excluded_as_blank}
      : {text, verified: true};
    setDraft((await api("/api/draft", {method: "PATCH", json: {...revision(), ...payload}})).draft);
    state.sourceEdits.delete(key);
    state.notice = state.draft.verified ? "Source verified. Choose a model and run extraction." : "Page verification updated.";
  });
}

async function review() {
  const variables = state.draft.result.variables;
  const missing = variables.find((item) => !state.reviewEdits.get(item.variable_name)?.action);
  if (missing) {
    state.reviewOpen.add(missing.variable_name);
    state.error = `Choose a review decision for ${fieldNames[missing.variable_name]}.`;
    render();
    const detail = document.querySelector(`[data-review-detail="${missing.variable_name}"]`);
    detail.querySelector("select").focus();
    return;
  }
  const payload = Object.fromEntries(variables.map((item) => {
    const edit = state.reviewEdits.get(item.variable_name);
    return [item.variable_name, {
      action: edit.action, corrected_value: edit.corrected_value ?? item.extracted_value ?? "",
      corrected_status: edit.corrected_status ?? item.documentation_status,
      corrected_evidence_texts: (edit.quotes ?? "").split(/^\s*---\s*$/m).map((word) => word.trim()).filter(Boolean),
      conflicting_alternatives: (edit.alternatives ?? "").split("\n").map((word) => word.trim()).filter(Boolean),
      reason: edit.reason ?? "",
    }];
  }));
  await perform("Validating answer review…", async () => {
    setDraft((await api("/api/review", {method: "POST", json: {...revision(), decisions: payload}})).draft);
    state.reviewEdits.clear();
    state.reviewOpen.clear();
    state.notice = "Review complete. Reviewed exports are available.";
  });
}

async function download(name) {
  await perform("Preparing export…", async () => {
    const response = await fetch(`/api/exports/${name}`, {headers: {"X-Onco-Request": "1"}, cache: "no-store"});
    if (!response.ok) throw new ApiError((await response.json().catch(() => null))?.error || "Export is unavailable.", response.status);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(await response.blob());
    link.download = `oncoextract-${name}`;
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    state.notice = "Export downloaded.";
  });
}

async function openStripe(plan) {
  await perform("Opening Stripe test mode…", async () => {
    const response = await api(`/api/billing/${plan ? "checkout" : "portal"}`, {method: "POST", json: plan ? {plan} : {}});
    const target = new URL(response.url);
    const host = plan ? "checkout.stripe.com" : "billing.stripe.com";
    if (target.protocol !== "https:" || target.hostname !== host) throw new ApiError("Stripe returned an unexpected address.", 502);
    window.location.assign(target);
  });
}

function switchPage(page) {
  if (state.busy) return;
  state.page = page;
  state.highlight = "";
  render();
}
function updateTextInput(target) {
  const page = documentPage();
  state.sourceEdits.set(page?.page_number ?? 0, target.value);
  document.querySelector("#verify-button").disabled = !target.value.trim();
  const blank = document.querySelector("#blank-button");
  if (blank) blank.disabled = Boolean(target.value.trim());
  if (state.draft?.verified) {
    document.querySelector('[data-action="run"]').disabled = true;
    document.querySelector(".run-foot .hint").textContent = "Verify the edited source before running extraction.";
    document.querySelector("#verify-button").textContent = page ? "Verify this page" : "Verify this text";
  }
}
function retainReview(target) {
  const {field, key} = target.dataset;
  const edit = state.reviewEdits.get(field) ?? {};
  edit[key] = target.value;
  state.reviewEdits.set(field, edit);
  if (key === "action") {
    document.querySelector(`[data-correction="${field}"]`).hidden = target.value !== "corrected";
    target.closest("details").querySelector("summary").textContent = target.value ? titleCase(target.value) : "Review field";
  }
  if (key === "corrected_status") document.querySelector(`[data-alternatives="${field}"]`).hidden = target.value !== "conflicting";
}
function chooseFile(file) {
  state.file = file ?? null;
  const filename = document.querySelector("#file-name");
  const hint = document.querySelector("#file-hint");
  if (filename) filename.textContent = state.file?.name || "Click to upload or drag and drop";
  if (hint) hint.textContent = state.file ? `${number(Math.ceil(state.file.size / 1024))} KB selected` : "PDF, TXT, DOCX, JPG or PNG · up to 25 MB";
  const prepareButton = document.querySelector("#prepare-button");
  if (prepareButton) prepareButton.disabled = !canPrepare();
}

const actions = {
  "close-dialog": () => dialog.close(),
  performance: () => navigate("performance"),
  sample: () => prepare("synthetic"),
  prepare: () => canPrepare() && prepare(state.input === "upload" ? "uploaded" : "pasted"),
  clear: clearDraft,
  "confirm-clear": () => {
    dialog.close();
    void perform("Clearing the current report…", async () => {
      setDraft((await api("/api/draft", {method: "DELETE"})).draft, true);
      resetInput();
    });
  },
  logout: () => perform("Signing out…", async () => {
    try { await api("/api/auth/logout", {method: "POST", json: {}}); }
    finally { resetSession({clearCheckout: true}); }
  }),
  verify: () => verify(), blank: () => verify(true),
  "previous-page": () => switchPage(documentPage().page_number - 1),
  "next-page": () => switchPage(documentPage().page_number + 1),
  "enlarge-page": () => {
    const page = documentPage();
    openDialog(`Original PDF · Page ${page.page_number}`, "", `<img class="enlarged-page" src="${pageImageUrl(page)}" alt="Original PDF page ${page.page_number}">`);
    dialog.classList.add("pdf-dialog");
  },
  reopen: () => { state.editingSource = true; state.highlight = ""; render(); },
  "return-results": () => { state.editingSource = false; state.highlight = ""; render(); },
  run: () => !state.sourceEdits.size && perform("Running extraction…", async () => {
    const response = await api("/api/extractions", {method: "POST", json: {...revision(), method: state.method}});
    setDraft(response.draft);
    state.session.entitlement = response.entitlement;
    state.billing = null;
    state.reviewEdits.clear();
    state.reviewOpen.clear();
    state.editingSource = false;
    state.highlight = "";
    state.notice = "Extraction complete. Review the suggested answers and source evidence.";
  }),
  "download-machine": () => download("machine.json"),
  "download-reviewed-json": () => download("reviewed.json"),
  "download-reviewed-csv": () => download("reviewed.csv"),
  "checkout-business": () => openStripe("business"),
  "checkout-enterprise": () => openStripe("enterprise"),
  portal: () => openStripe(null),
};

document.addEventListener("click", (event) => {
  const action = event.target.closest("[data-action], [data-nav], [data-input], [data-evidence]");
  if (!action) return;
  if (action.dataset.nav) { event.preventDefault(); navigate(action.dataset.nav); }
  else if (action.dataset.input && !state.busy) { state.input = action.dataset.input; render(); }
  else if (action.dataset.evidence && !state.busy) {
    const [row, offset] = action.dataset.evidence.split(":").map(Number);
    const span = displayFields()[row].evidence[offset];
    if (span.page_number) state.page = span.page_number;
    state.highlight = span.text;
    render();
    const target = document.querySelector("#evidence-match") ?? document.querySelector("#source-panel");
    target.scrollIntoView({block: "nearest"});
  } else actions[action.dataset.action]?.();
});

document.addEventListener("submit", (event) => {
  if (event.target.id === "auth-form") { event.preventDefault(); void authenticate(event.target); }
  if (event.target.id === "answer-review") { event.preventDefault(); if (!state.busy) void review(); }
});

document.addEventListener("input", (event) => {
  const target = event.target;
  if (target.id === "paste-text") {
    state.pasted = target.value;
    document.querySelector("#prepare-button").disabled = !canPrepare();
  }
  if (target.id === "source-text") updateTextInput(target);
  if (target.dataset.field) retainReview(target);
});

document.addEventListener("change", (event) => {
  const target = event.target;
  if (target.id === "source-file") chooseFile(target.files?.[0]);
  if (target.id === "approve-source") {
    state.approved = target.checked;
    document.querySelector("#prepare-button").disabled = !canPrepare();
  }
  if (target.name === "model") { state.method = target.value; render(); app.querySelector(`input[name="model"][value="${CSS.escape(state.method)}"]`)?.focus(); }
  if (target.id === "document-page") switchPage(Number(target.value));
});

document.addEventListener("toggle", (event) => {
  const name = event.target.dataset.reviewDetail;
  if (name && app.contains(event.target)) {
    if (event.target.open) state.reviewOpen.add(name);
    else state.reviewOpen.delete(name);
  }
}, true);

for (const type of ["dragover", "dragleave", "drop"]) {
  document.addEventListener(type, (event) => {
    const zone = event.target.closest("#dropzone");
    if (!zone || state.busy) return;
    event.preventDefault();
    zone.classList.toggle("dragging", type === "dragover");
    if (type === "drop") chooseFile(event.dataTransfer.files[0]);
  });
}
dialog.addEventListener("close", () => { dialog.replaceChildren(); });
window.addEventListener("pageshow", (event) => {
  if (event.persisted) window.location.reload();
});

async function start() {
  try { state.session = await api("/api/session"); }
  catch { state.error = "The account service is unavailable. Refresh to retry."; }
  if (guest()) {
    replacePage(window.location.pathname === registrationPath ? registrationPath : signInPath);
    render();
    return;
  }
  const target = window.location.hash.slice(1);
  await enterWorkspace(Object.hasOwn(views, target) ? target : "workbench");
}

void start();
