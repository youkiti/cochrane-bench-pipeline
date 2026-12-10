/**
 * adjudication.js - issue #17 study-level PMID adjudication UI (vanilla JS).
 *
 * Talks to the FastAPI backend (see review_app/app.py):
 *   GET  /api/adjudication/worklist
 *   GET  /api/adjudication/study?pmcid=&kind=&study_id=
 *   POST /api/adjudication/verdict
 *   POST /api/adjudication/retract
 *   POST /api/adjudication/reject
 *   POST /api/adjudication/reject/retract
 *   POST /api/adjudication/close
 *   POST /api/adjudication/close/retract
 *   GET  /api/adjudication/pmid_preview?pmid=&pmcid=&kind=&study_id=&live=1
 *
 * Candidate-level writes are positive-only by construction: every one is a
 * verdict about ONE candidate PMID -- "this PMID IS this study" (verdict,
 * into the ledger) or "this PMID is NOT this study" (reject) -- plus the
 * undo of either. Neither write is ever a claim that the study itself has
 * no PubMed record at all; see schemas.Task2CandidateRejection. There is no
 * "not in PubMed" button at the candidate level, per CLAUDE.md.
 *
 * close/close-retract are the SEPARATE study-level terminal determination
 * (schemas.Task2StudyClosure): a human closes the whole study once every
 * KNOWN candidate is exhausted (see post_adjudication_close's own guards --
 * this page never re-implements them, only surfaces the server's verdict).
 * While a study is closed, the server freezes verdict/reject/reject-retract
 * for it (409) -- this page does not duplicate that guard client-side
 * either; a rejected write's server message is shown as-is.
 */

const state = {
  tier: "",
  studies: [],
  filtered: [],
  index: -1,
  detail: null, // /api/adjudication/study payload for the current study
  detailSeq: 0, // bumped on every loadDetail call; a resolving fetch whose
  // seq no longer matches state.detailSeq lost a race against a newer
  // navigation and must not render or overwrite state.detail.
  focusEdge: 0, // index into the rendered candidate cards
  filter: localStorage.getItem("cb-adj-filter") || "todo",
  // Study key -> position in the server's order at page load. Every later
  // reload keeps this order instead of the server's re-ranked one: a
  // verdict changes sort_rank (rejecting every candidate moves a study from
  // the "candidates" block to the "pending" block), and re-sorting then
  // jumped the view there, so the next study was an already-judged one.
  order: null,
};

function studyKey(s) {
  return `${s.pmcid}\u0000${s.kind}\u0000${s.study_id}`;
}

// Keeps the page-load order across reloads; a study the page has not seen
// yet goes after every known one, in the server's order.
function applyStableOrder(studies) {
  if (!state.order) {
    state.order = new Map(studies.map((s, i) => [studyKey(s), i]));
    return studies;
  }
  const known = state.order.size;
  const pos = (s, i) => (state.order.has(studyKey(s)) ? state.order.get(studyKey(s)) : known + i);
  return studies
    .map((s, i) => [pos(s, i), s])
    .sort((a, b) => a[0] - b[0])
    .map(([, s]) => s);
}

function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

// Reads the response body exactly once (a Response's body can only be
// consumed a single time) so the non-OK path can still recover a FastAPI
// {detail: ...} message instead of failing on a second, already-drained
// read.
async function fetchJSON(url, opts) {
  const res = await fetch(url, opts);
  const text = await res.text();
  if (!res.ok) {
    let detail = text;
    try {
      const body = JSON.parse(text);
      detail = body.detail || JSON.stringify(body);
    } catch (e) {
      // Body wasn't JSON -- surface the raw text as-is.
    }
    throw new Error(`${res.status}: ${detail}`);
  }
  return JSON.parse(text);
}

// A select element's persisted localStorage value can go stale (a renamed
// option, hand-edited storage) and leave selectedIndex at -1 while the
// filter logic silently falls through to "show everything" -- validate
// against the element's own options before trusting it.
function sanitizeFilterValue(selectEl, value, fallback) {
  const values = Array.from(selectEl.options).map((o) => o.value);
  return values.includes(value) ? value : fallback;
}

const RELATION_LABELS = {
  same_report: "同一報告",
  same_study_other_report: "同一研究の別報告",
};

const FIELD_LABELS = [
  ["title", "タイトル"],
  ["author", "筆頭著者"],
  ["journal", "雑誌"],
  ["year", "年"],
  ["volume", "巻"],
  ["pages", "開始頁"],
  ["doi", "DOI"],
];

const STATE_LABELS = {
  pending: "pending（候補ゼロ）",
  candidate_found: "候補あり",
  resolved_same_report: "解決済（同一報告）",
  resolved_same_study_other_report: "解決済（別報告）",
  no_verified_pmid: "PMID確認不能（人手判定）",
  ambiguous: "ambiguous",
  insufficient_metadata: "メタデータ不足",
};

function reviewerName() {
  return document.getElementById("reviewer-input").value.trim();
}

function pubmedSearchUrl(ref) {
  const author = (ref.authors && ref.authors[0]) || "";
  const surname = author.split(",")[0].split(" ")[0];
  const term = `${ref.title || ""} ${surname}`.trim();
  return `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent(term)}`;
}

// The whole title as one quoted phrase. Inner double quotes would end the
// phrase early, and PubMed titles rarely carry the reference's trailing
// period, so both are dropped.
function pubmedTitlePhraseUrl(ref) {
  const title = (ref.title || "").replace(/"/g, " ").trim().replace(/[.\s]+$/, "");
  return `https://pubmed.ncbi.nlm.nih.gov/?term=${encodeURIComponent('"' + title + '"')}`;
}

function scholarSearchUrl(ref) {
  return `https://scholar.google.com/scholar?q=${encodeURIComponent('"' + (ref.title || "") + '"')}`;
}

function pmidUrl(pmid) {
  return `https://pubmed.ncbi.nlm.nih.gov/${encodeURIComponent(pmid)}/`;
}

function doiUrl(doi) {
  return `https://doi.org/${encodeURIComponent(String(doi).replace(/^https?:\/\/(dx\.)?doi\.org\//i, ""))}`;
}

// Identity check used everywhere a slow request's response must be
// validated against what is actually on screen by the time it resolves,
// rather than against whatever was current when the request was sent.
function studyStillCurrent(pmcid, kind, studyId) {
  const s = state.detail && state.detail.study;
  return !!s && s.pmcid === pmcid && s.kind === kind && s.study_id === studyId;
}

// ---------------------------------------------------------------- worklist

function studyLabel(s) {
  // closed (study-level closure) outranks every other marker -- a closed
  // study is settled regardless of whatever candidate/ledger state it also
  // carries.
  const flag = s.closed
    ? "⛔"
    : s.adjudicated
    ? "✓"
    : s.has_verifier_accepted
    ? "★"
    : s.n_queue_edges
    ? "○"
    : "·";
  const kindMark = s.kind === "included" ? "採用" : "除外";
  // Display-only marker -- does not affect ordering (sort_rank/actionable
  // are unchanged by rejection; see build_adjudication_worklist).
  const rejectedMark = s.all_candidates_rejected ? " ✕全棄却" : "";
  const staleMark = s.closure_stale ? " ⚠stale" : "";
  return `${flag} ${s.study_id} [${kindMark}/${s.stratum}] 候補${s.n_queue_edges}${rejectedMark}${staleMark} ${s.pmcid}`;
}

function matchesFilter(s, filter) {
  switch (filter) {
    case "todo":
      // Server-computed: still has something a human should act on. Not
      // re-derived from sort_rank here, which is only ever the server's
      // display ordering.
      return s.actionable;
    case "candidates":
      return s.n_queue_edges > 0 && !s.adjudicated;
    case "pending":
      return s.n_queue_edges === 0 && !s.adjudicated && s.state === "pending";
    case "adjudicated":
      return s.adjudicated;
    case "closed":
      return s.closed;
    default:
      return true;
  }
}

function applyFilter() {
  state.filtered = state.studies.filter((s) => matchesFilter(s, state.filter));
}

function populateSelect() {
  const sel = document.getElementById("study-select");
  sel.innerHTML = "";
  state.filtered.forEach((s, i) => {
    const opt = document.createElement("option");
    opt.value = String(i);
    opt.textContent = studyLabel(s).slice(0, 140);
    sel.appendChild(opt);
  });
  sel.value = String(state.index);
}

function refreshProgress() {
  const total = state.studies.length;
  const done = state.studies.filter((s) => s.adjudicated).length;
  const closed = state.studies.filter((s) => s.closed).length;
  const pos =
    state.filtered.length && state.index >= 0
      ? `${state.index + 1}/${state.filtered.length}`
      : "-";
  document.getElementById("progress").textContent =
    `${done} / ${total} 判定済み・closed ${closed}（表示 ${pos}）`;
}

// Toggles #empty-state/#study-root against state.filtered and reports
// whether there is anything to show (mirrors app.js's showFilteredList).
// On the empty path this also clears every piece of per-study UI/state
// that would otherwise still describe whatever study was on screen before
// the filter emptied out -- state.detail itself, the candidate/manual
// panels, and the manual PMID input -- so a hidden #study-root can never
// go stale behind the empty message.
function showFilteredStudies() {
  const emptyState = document.getElementById("empty-state");
  const root = document.getElementById("study-root");
  if (!state.filtered.length) {
    // Only overwrite the empty-state text when there ARE studies (just none
    // matching this filter) -- a genuinely empty worklist (state.studies
    // itself empty) keeps the bootstrap instructions already in the HTML
    // ("run build-task2-study-worklist ..."), which this must never clobber.
    if (state.studies.length) {
      emptyState.textContent = "このフィルタに該当するstudyはありません。";
    }
    emptyState.classList.remove("hidden");
    root.classList.add("hidden");
    state.detail = null;
    document.getElementById("candidates-list").innerHTML = "";
    document.getElementById("manual-preview").innerHTML = "";
    document.getElementById("manual-pmid").value = "";
    return false;
  }
  emptyState.classList.add("hidden");
  root.classList.remove("hidden");
  return true;
}

async function loadWorklist(keepPosition) {
  const data = await fetchJSON("/api/adjudication/worklist");
  state.tier = data.tier;
  state.studies = applyStableOrder(data.studies);
  document.getElementById("tier-badge").textContent = data.tier;
  applyFilter();
  refreshProgress();

  if (!showFilteredStudies()) return;

  if (!keepPosition) {
    state.index = 0;
  } else {
    // Anchor on the study that was actually on screen before this reload
    // (e.g. after adopting/retracting a verdict), not on the old numeric
    // index -- a study dropping out of the filtered view (or an earlier
    // study dropping out ahead of it) shifts every later position, so the
    // same index can now point at a completely different study.
    const detailStudy = state.detail && state.detail.study;
    const idx = detailStudy
      ? state.filtered.findIndex(
          (s) =>
            s.pmcid === detailStudy.pmcid &&
            s.kind === detailStudy.kind &&
            s.study_id === detailStudy.study_id
        )
      : -1;
    if (idx >= 0) {
      state.index = idx;
    } else {
      // The anchor study left the filtered view entirely (e.g. it just
      // became inactionable under the "todo" filter) -- clamp the old
      // position into range as a deliberate auto-advance to whatever now
      // occupies that slot, rather than jumping back to the top.
      state.index = Math.min(Math.max(state.index, 0), state.filtered.length - 1);
    }
  }
  populateSelect();
  await selectIndex(state.index);
}

function navigate(delta) {
  if (!state.filtered.length) return;
  const next = Math.min(Math.max(state.index + delta, 0), state.filtered.length - 1);
  if (next !== state.index) selectIndex(next);
}

async function selectIndex(i) {
  state.index = i;
  document.getElementById("study-select").value = String(i);
  refreshProgress();
  const s = state.filtered[i];
  try {
    await loadDetail(s);
  } catch (err) {
    // loadDetail only rethrows for the still-current request (a stale one
    // is silently discarded there) -- this is a real fetch failure for the
    // study now on screen, so it needs a visible message instead of
    // leaving the PREVIOUS study's panel showing with no explanation.
    showSaveStatus(`studyの読み込みに失敗しました: ${err.message}`, false);
  }
}

// ---------------------------------------------------------------- detail

async function loadDetail(s) {
  const seq = ++state.detailSeq;
  const q = new URLSearchParams({ pmcid: s.pmcid, kind: s.kind, study_id: s.study_id });
  let data;
  try {
    data = await fetchJSON(`/api/adjudication/study?${q}`);
  } catch (err) {
    // A newer loadDetail call already started (the user moved on before
    // this one came back) -- this failure belongs to a study that is no
    // longer on screen, so it must not surface.
    if (seq !== state.detailSeq) return;
    throw err;
  }
  if (seq !== state.detailSeq) return; // superseded by a newer request; discard
  const prev = state.detail && state.detail.study;
  const movedToAnotherStudy =
    !prev || prev.pmcid !== s.pmcid || prev.kind !== s.kind || prev.study_id !== s.study_id;
  state.detail = data;
  state.focusEdge = 0;
  document.getElementById("manual-pmid").value = "";
  document.getElementById("manual-preview").innerHTML = "";
  document.getElementById("manual-status").classList.add("hidden");
  document.getElementById("save-status").classList.add("hidden");
  resetCloseForm();
  renderStudy();
  if (movedToAnotherStudy) {
    // Instant, and again on the next frame, so a smooth scroll still running
    // from the previous study cannot carry the page back down.
    window.scrollTo({ top: 0, left: 0, behavior: "instant" });
    requestAnimationFrame(() => window.scrollTo({ top: 0, left: 0, behavior: "instant" }));
  }
}

// Resets the "close this study" form to a blank state -- called on every
// study navigation (mirrors the manual-PMID panel's own reset just above)
// so a half-filled reason/attestations/rationale from the PREVIOUS study
// never survives onto the next one.
function resetCloseForm() {
  document.getElementById("close-reason").value = "no_verified_pmid";
  document
    .querySelectorAll("#close-attestation-checks input[type=checkbox]")
    .forEach((el) => (el.checked = false));
  document.getElementById("close-attestation-freeform").value = "";
  document.getElementById("close-rationale").value = "";
  document.getElementById("close-status").classList.add("hidden");
}

function ledgerPmids() {
  return new Set((state.detail.ledger || []).map((r) => r.pmid));
}

// Candidate PMIDs of the study on screen that are neither confirmed nor
// rejected -- the server refuses a no_verified_pmid closure while any exist.
function openCandidatePmids() {
  if (!state.detail) return [];
  const confirmed = ledgerPmids();
  const open = new Set();
  for (const e of state.detail.edges || []) {
    if (!e.rejection && !confirmed.has(e.candidate_pmid)) open.add(e.candidate_pmid);
  }
  return [...open];
}

// A no_verified_pmid closure is offered only once every candidate is judged;
// the other two reasons stay available regardless, as the server allows.
function updateCloseButton() {
  const btn = document.getElementById("close-study-btn");
  const n = openCandidatePmids().length;
  const blocked = document.getElementById("close-reason").value === "no_verified_pmid" && n > 0;
  btn.disabled = blocked;
  btn.textContent = blocked ? `この study を閉じる（未判定の候補 ${n} 件を先に判定）` : "この study を閉じる";
}

let closeInFlight = false;

// "3": reject the focused candidate while one can be rejected; once nothing
// is left to reject (every candidate judged, or none at all), close the study
// with the form as filled in -- but only when the close button is enabled.
function threeKey() {
  if (!state.detail || state.detail.closed) return;
  const cards = document.querySelectorAll("#candidates-list .candidate-card");
  const card = cards[state.focusEdge];
  if (card && card.querySelector("[data-reject]")) {
    rejectFocused();
    return;
  }
  if (openCandidatePmids().length || ledgerPmids().size) return;
  if (document.getElementById("close-study-btn").disabled) return;
  closeStudy();
}

function renderStudy() {
  const { study, edges, ledger, source_url, closed, closure, closure_stale } = state.detail;
  document.getElementById("study-title").textContent = study.study_id;
  document.getElementById("source-link").href = source_url;
  document.getElementById("study-meta").textContent =
    `${study.pmcid}  ${study.cochrane_id || ""}  reference ${study.references.length}件 / 候補edge ${edges.length}件`;

  let chips = "";
  chips += `<span class="chip ${study.kind === "included" ? "chip-reviewed" : "chip-warning"}">${
    study.kind === "included" ? "採用研究" : "除外研究"
  }</span>`;
  chips += `<span class="chip chip-green-sample">stratum ${escapeHtml(study.stratum)}</span>`;
  // closed (study-level closure) outranks the ledger/state label -- a
  // closed study is settled, whatever its worklist `state` still says (the
  // worklist row is never rewritten by a closure; see closure's own docs).
  if (closed) {
    chips += `<span class="chip chip-reviewed">closed: ${escapeHtml(
      STATE_LABELS[closure.reason] || closure.reason
    )}</span>`;
  } else {
    chips += `<span class="chip ${ledger.length ? "chip-reviewed" : "chip-needs-review"}">${
      ledger.length ? "判定済み" : escapeHtml(STATE_LABELS[study.state] || study.state)
    }</span>`;
  }
  if (closure_stale) {
    chips += `<span class="chip chip-stale">⚠ 閉じた後に未決着の候補が出現</span>`;
  }
  if (study.verified_pmids && study.verified_pmids.length) {
    chips += `<span class="chip chip-green-sample">verified: ${study.verified_pmids.map(escapeHtml).join(", ")}</span>`;
  }
  document.getElementById("chip-row").innerHTML = chips;

  const exclEl = document.getElementById("exclusion-reason");
  if (study.exclusion_reason) {
    exclEl.textContent = `除外理由（RevMan）: ${study.exclusion_reason}`;
    exclEl.classList.remove("hidden");
  } else {
    exclEl.classList.add("hidden");
  }

  // The "close this study" form is only useful while the study is NOT
  // already closed -- once closed, closure-block (below) is the surface
  // for the retract action instead.
  document.getElementById("close-study-section").classList.toggle("hidden", closed);
  updateCloseButton();

  renderClosure();
  renderLedger();
  renderRejections();
  renderRefs();
  renderCandidates();
}

function renderLedger() {
  const ledger = state.detail.ledger || [];
  const block = document.getElementById("ledger-block");
  if (!ledger.length) {
    block.classList.add("hidden");
    return;
  }
  block.classList.remove("hidden");
  let html = '<table class="characteristics-table"><thead><tr>' +
    "<th>PMID</th><th>関係</th><th>根拠</th><th>判定者</th><th>日付</th><th></th></tr></thead><tbody>";
  for (const r of ledger) {
    html += `<tr>
      <td><a href="${pmidUrl(r.pmid)}" target="_blank" rel="noopener">${escapeHtml(r.pmid)}</a></td>
      <td>${escapeHtml(RELATION_LABELS[r.relation] || r.relation)}</td>
      <td>${escapeHtml(r.rationale || "")}</td>
      <td>${escapeHtml(r.adjudicated_by)}</td>
      <td>${escapeHtml(r.adjudicated_on)}</td>
      <td><button class="btn btn-outline btn-small" data-retract-pmid="${escapeHtml(r.pmid)}">取り消し</button></td>
    </tr>`;
  }
  html += "</tbody></table>";
  const el = document.getElementById("ledger-table");
  el.innerHTML = html;
  el.querySelectorAll("[data-retract-pmid]").forEach((btn) => {
    btn.addEventListener("click", () => retract(btn.dataset.retractPmid));
  });
}

// Same table shape as renderLedger(), one column narrower (no "関係" --
// Task2CandidateRejection has no relation field, only ledger rows do).
function renderRejections() {
  const rejections = state.detail.rejections || [];
  const block = document.getElementById("rejection-block");
  if (!rejections.length) {
    block.classList.add("hidden");
    return;
  }
  block.classList.remove("hidden");
  let html = '<table class="characteristics-table"><thead><tr>' +
    "<th>PMID</th><th>根拠</th><th>判定者</th><th>日付</th><th></th></tr></thead><tbody>";
  for (const r of rejections) {
    html += `<tr>
      <td><a href="${pmidUrl(r.pmid)}" target="_blank" rel="noopener">${escapeHtml(r.pmid)}</a></td>
      <td>${escapeHtml(r.rationale || "")}</td>
      <td>${escapeHtml(r.adjudicated_by)}</td>
      <td>${escapeHtml(r.adjudicated_on)}</td>
      <td><button class="btn btn-outline btn-small" data-retract-reject-pmid="${escapeHtml(r.pmid)}">取り消し</button></td>
    </tr>`;
  }
  html += "</tbody></table>";
  const el = document.getElementById("rejection-table");
  el.innerHTML = html;
  el.querySelectorAll("[data-retract-reject-pmid]").forEach((btn) => {
    btn.addEventListener("click", () => retractRejection(btn.dataset.retractRejectPmid));
  });
}

// The study-level closure (schemas.Task2StudyClosure) -- at most one per
// study, so this renders a single detail block rather than a table of
// rows like renderLedger()/renderRejections() above.
function renderClosure() {
  const { closure, closure_stale } = state.detail;
  const block = document.getElementById("closure-block");
  if (!closure) {
    block.classList.add("hidden");
    return;
  }
  block.classList.remove("hidden");
  const attestations = (closure.search_attestations || []).map(escapeHtml).join("; ");
  // closure が立っている間 /close は 409 (already closed) を返すので、
  // 取り消し無しに「再度closureする」ことはできない -- 実際の手順は
  // 取り消す -> 新しく出現した候補を決着させる（採用/棄却） -> 改めて閉じる、
  // の3段階（reason によらず共通、下のいずれの文言でも同じ）。
  //
  // reason ごとに stale の意味が違う（tasks/task2_study_status.py の
  // effective_study_status 参照）:
  //   - no_verified_pmid: 未決着の候補が1件でもあれば stale（閉じた時点の
  //     既知候補かどうかを問わない、最も厳しい規則）。
  //   - insufficient_metadata / ambiguous: closure.known_candidate_pmids に
  //     無い候補（= closure を書いた後に新しく現れた候補）が未決着のときだけ
  //     stale。closure 時点で既に見えていた候補が未決着のままでも、それだけ
  //     では stale にならない。
  const STALE_NOTES = {
    no_verified_pmid:
      "この closure が書かれた後に、未決着の候補が出現しています。",
    insufficient_metadata:
      "この closure が書かれた後に、新しい候補（closure時点では見えていなかったPMID）が出現しています。",
    ambiguous:
      "この closure が書かれた後に、新しい候補（closure時点では見えていなかったPMID）が出現しています。",
  };
  const staleNote = closure_stale
    ? '<div class="prose">⚠ ' +
      escapeHtml(STALE_NOTES[closure.reason] || STALE_NOTES.no_verified_pmid) +
      "下の「closure を取り消す」でいったん取り消し、新しい候補を採用/棄却で決着させてから、" +
      "改めてこの study を閉じてください。</div>"
    : "";
  const html = `
    <table class="characteristics-table"><tbody>
      <tr><th>理由</th><td>${escapeHtml(STATE_LABELS[closure.reason] || closure.reason)}</td></tr>
      <tr><th>根拠</th><td>${escapeHtml(closure.rationale || "")}</td></tr>
      <tr><th>検索申告</th><td>${attestations}</td></tr>
      <tr><th>判定者</th><td>${escapeHtml(closure.adjudicated_by)}</td></tr>
      <tr><th>日付</th><td>${escapeHtml(closure.adjudicated_on)}</td></tr>
    </tbody></table>
    ${staleNote}
    <button class="btn btn-outline btn-small" id="closure-retract-btn">closure を取り消す</button>`;
  const el = document.getElementById("closure-detail");
  el.innerHTML = html;
  el.querySelector("#closure-retract-btn").addEventListener("click", retractClosure);
}

function renderRefs() {
  const { study } = state.detail;
  const el = document.getElementById("refs-list");
  if (!study.references.length) {
    el.innerHTML = '<p class="empty-note">(referenceなし)</p>';
    return;
  }
  el.innerHTML = study.references
    .map((ref) => {
      const biblio = [
        ref.source,
        ref.pub_year,
        ref.volume ? `${ref.volume}${ref.issue ? "(" + ref.issue + ")" : ""}` : "",
        ref.pages,
      ]
        .filter(Boolean)
        .join(" ; ");
      return `
      <div class="ref-card">
        <div class="ref-card-head">
          <strong>ref #${ref.reference_index}</strong>
          ${ref.reference_type ? `<span class="chip chip-green-sample">${escapeHtml(ref.reference_type)}</span>` : ""}
          ${ref.unresolved_reason ? `<span class="chip chip-needs-review">${escapeHtml(ref.unresolved_reason)}</span>` : ""}
        </div>
        <div class="prose">${escapeHtml(ref.title || "(タイトルなし)")}</div>
        <div class="ref-biblio">${escapeHtml((ref.authors || []).join("; "))}</div>
        <div class="ref-biblio">${escapeHtml(biblio)}</div>
        ${ref.doi ? `<div class="ref-biblio">DOI: <a href="${doiUrl(ref.doi)}" target="_blank" rel="noopener">${escapeHtml(ref.doi)}</a></div>` : ""}
        <div class="ref-links">
          <a class="btn btn-outline btn-small" href="${pubmedSearchUrl(ref)}" target="_blank" rel="noopener">PubMed検索 &#8599;</a>
          ${(ref.title || "").trim() ? `<a class="btn btn-outline btn-small" href="${pubmedTitlePhraseUrl(ref)}" target="_blank" rel="noopener">PubMedタイトル句 &#8599;</a>` : ""}
          <a class="btn btn-outline btn-small" href="${scholarSearchUrl(ref)}" target="_blank" rel="noopener">Scholar検索 &#8599;</a>
        </div>
      </div>`;
    })
    .join("");
}

// One comparison table: reference-side values vs record-side values, rows
// colored by the server-computed match flags.
function comparisonTable(refVals, recVals, flags) {
  let html = '<table class="compare-table"><thead><tr>' +
    "<th></th><th>Cochrane reference</th><th>PubMed record</th></tr></thead><tbody>";
  for (const [field, label] of FIELD_LABELS) {
    const flag = flags[field] || "missing";
    html += `<tr class="cmp-${flag}">
      <th>${escapeHtml(label)}</th>
      <td>${escapeHtml(refVals[field] ?? "")}</td>
      <td>${escapeHtml(recVals[field] ?? "")}</td>
    </tr>`;
  }
  html += "</tbody></table>";
  return html;
}

function edgeRefVals(edge) {
  return {
    title: edge.title,
    author: (edge.authors || []).join("; "),
    journal: edge.source,
    year: edge.pub_year ?? "",
    volume: edge.volume,
    pages: edge.pages,
    doi: edge.doi || "",
  };
}

function edgeRecVals(edge) {
  return {
    title: edge.record_title,
    author: (edge.record_authors || []).join("; "),
    journal: edge.record_journal,
    year: edge.record_year ?? "",
    volume: edge.record_volume,
    pages: edge.record_first_page,
    doi: edge.record_doi || "",
  };
}

// Stable per-card identity used to reconcile a re-rendered candidate list
// against what was on screen before the re-render (a card's DOM index can
// stay the same across a refresh, but nothing guarantees it -- the queue
// file backing it is read fresh from disk every time).
function edgeKey(edge) {
  return `${edge.reference_index}:${edge.candidate_pmid}`;
}

// Snapshots the rationale text a human may have edited in any candidate
// card, plus which card is focused, keyed by edgeKey() rather than DOM
// index -- restoreEdgeState() below reapplies this after a server refresh
// rebuilds the whole panel, so an edit in one card survives adopting a
// DIFFERENT card, and a retract at the top of the ledger doesn't snap
// focus back to the first candidate.
function captureEdgeState() {
  if (!state.detail) return null;
  const cards = document.querySelectorAll("#candidates-list .candidate-card");
  const edges = state.detail.edges || [];
  const rationales = {};
  cards.forEach((card, idx) => {
    const edge = edges[idx];
    if (!edge) return;
    const textarea = card.querySelector('[data-role="rationale"]');
    if (textarea) rationales[edgeKey(edge)] = textarea.value;
  });
  const focused = edges[state.focusEdge];
  return { rationales, focusKey: focused ? edgeKey(focused) : null };
}

// opts.skipFocus lets a caller restore rationale text only and decide focus
// itself afterward (used by the post-reject auto-advance below, which wants
// the NEXT non-rejected candidate rather than the card that was just
// rejected).
function restoreEdgeState(captured, opts) {
  if (!captured || !state.detail) return;
  const cards = document.querySelectorAll("#candidates-list .candidate-card");
  const edges = state.detail.edges || [];
  let focusIndex = 0;
  edges.forEach((edge, idx) => {
    const key = edgeKey(edge);
    if (Object.prototype.hasOwnProperty.call(captured.rationales, key)) {
      const textarea = cards[idx] && cards[idx].querySelector('[data-role="rationale"]');
      if (textarea) textarea.value = captured.rationales[key];
    }
    if (captured.focusKey && key === captured.focusKey) focusIndex = idx;
  });
  if (!opts || !opts.skipFocus) {
    setFocusEdge(focusIndex, { scroll: false });
  }
}

// Post-reject focus advance (2026-09-15): after rejecting a candidate, stay
// in place is the wrong default -- the human is working through a study's
// candidates and wants the next one, not `j` every time. anchorKey is the
// edgeKey() of the candidate that was just rejected, captured by the caller
// BEFORE the refresh (edges keep a stable order across a refresh of the same
// study, but never assume the DOM index is still meaningful after a
// re-render -- look the anchor back up by key). Search forward from the
// anchor (inclusive, since the anchor itself is now rejected and will be
// skipped) for the first still-open candidate; if the tail is exhausted,
// search backward from just before the anchor; if every candidate is now
// rejected, fall back to the anchor's own position. Unlike the silent
// restore in restoreEdgeState(), this DOES scroll (setFocusEdge's default):
// the focus has moved to a different card, and in a study with dozens of
// candidates repeated "3" presses would otherwise walk the focus off-screen.
function focusNextNonRejected(anchorKey) {
  const edges = (state.detail && state.detail.edges) || [];
  if (!edges.length) return;
  let anchorIndex = edges.findIndex((e) => edgeKey(e) === anchorKey);
  if (anchorIndex < 0) anchorIndex = 0;
  for (let i = anchorIndex; i < edges.length; i++) {
    if (!edges[i].rejection) {
      setFocusEdge(i, { align: "start" });
      return;
    }
  }
  for (let i = anchorIndex - 1; i >= 0; i--) {
    if (!edges[i].rejection) {
      setFocusEdge(i, { align: "start" });
      return;
    }
  }
  // Everything is rejected: the study is about to be closed and left, so a
  // scroll here would only fight the jump to the next study's top.
  setFocusEdge(anchorIndex, { scroll: false });
}

function renderCandidates() {
  const { edges } = state.detail;
  const el = document.getElementById("candidates-list");
  if (!edges.length) {
    el.innerHTML =
      '<p class="empty-note">機械提示の候補はありません。左のreferenceからPubMed/Scholarを検索し、' +
      "見つけたPMIDを下の「PMID手動確認」で確認してください。</p>";
    return;
  }
  const confirmed = ledgerPmids();
  let html = "";
  let lastRef = null;
  edges.forEach((edge, i) => {
    if (edge.reference_index !== lastRef) {
      lastRef = edge.reference_index;
      html += `<div class="ref-group-head">ref #${edge.reference_index} への候補</div>`;
    }
    const badges = [];
    if (edge.verifier_accepted) badges.push('<span class="chip chip-reviewed">★ verifier採用</span>');
    if (confirmed.has(edge.candidate_pmid)) badges.push('<span class="chip chip-reviewed">✓ 判定済み</span>');
    // edge.rejection is this human's OWN past verdict on this exact
    // candidate (from study_detail) -- distinct from reject_reasons below,
    // which are the machine resolution pipeline's own rejections, so the
    // label/wording is kept clearly different to avoid confusing the two.
    if (edge.rejection) badges.push('<span class="chip chip-needs-review">✕ 棄却済み（人）</span>');
    for (const m of edge.proposed_by_methods || []) {
      badges.push(`<span class="chip chip-green-sample">${escapeHtml(m)}</span>`);
    }
    for (const r of edge.reject_reasons || []) {
      badges.push(`<span class="chip chip-warning">却下: ${escapeHtml(r)}</span>`);
    }
    const hasRecord = !!(edge.record_title || edge.record_journal);
    const rejectionInfo = edge.rejection
      ? `<div class="prose">棄却理由: ${escapeHtml(edge.rejection.rationale || "")}
          （${escapeHtml(edge.rejection.adjudicated_by)} / ${escapeHtml(edge.rejection.adjudicated_on)}）</div>`
      : "";
    const rejectButtonHtml = edge.rejection
      ? `<button class="btn btn-outline" data-retract-reject="1" data-pmid="${escapeHtml(edge.candidate_pmid)}">棄却を取り消し</button>`
      : `<button class="btn btn-outline" data-reject="1" data-pmid="${escapeHtml(edge.candidate_pmid)}">3: この候補ではない</button>`;
    html += `
    <div class="candidate-card" data-edge="${i}">
      <div class="candidate-head">
        <a href="${pmidUrl(edge.candidate_pmid)}" target="_blank" rel="noopener" class="pmid-link">PMID ${escapeHtml(edge.candidate_pmid)} &#8599;</a>
        <div class="chip-row">${badges.join("")}</div>
      </div>
      ${
        hasRecord
          ? comparisonTable(edgeRefVals(edge), edgeRecVals(edge), edge.match_flags)
          : '<p class="empty-note">EFetchレコード未取得 — 下の「PMID手動確認」にこのPMIDを入れて取得できます。</p>'
      }
      ${rejectionInfo}
      <textarea class="note" data-role="rationale" placeholder="根拠（編集可）">${escapeHtml(edge.auto_rationale || "")}</textarea>
      <div class="decision-buttons">
        <button class="btn btn-ok" data-adopt="same_report" data-pmid="${escapeHtml(edge.candidate_pmid)}">1: 同一報告として採用</button>
        <button class="btn btn-unsure" data-adopt="same_study_other_report" data-pmid="${escapeHtml(edge.candidate_pmid)}">2: 同一研究の別報告</button>
        ${rejectButtonHtml}
      </div>
    </div>`;
  });
  el.innerHTML = html;

  el.querySelectorAll(".candidate-card").forEach((card) => {
    card.addEventListener("click", () => setFocusEdge(parseInt(card.dataset.edge, 10)));
    const textarea = card.querySelector('[data-role="rationale"]');
    card.querySelectorAll("[data-adopt]").forEach((btn) => {
      btn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        adopt(btn.dataset.pmid, btn.dataset.adopt, textarea.value);
      });
    });
    const rejectBtn = card.querySelector("[data-reject]");
    if (rejectBtn) {
      rejectBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        reject(rejectBtn.dataset.pmid, textarea.value, parseInt(card.dataset.edge, 10));
      });
    }
    const retractRejectBtn = card.querySelector("[data-retract-reject]");
    if (retractRejectBtn) {
      retractRejectBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        retractRejection(retractRejectBtn.dataset.pmid);
      });
    }
  });
  setFocusEdge(0, { scroll: false });
}

function setFocusEdge(i, opts) {
  const cards = document.querySelectorAll("#candidates-list .candidate-card");
  if (!cards.length) return;
  state.focusEdge = Math.min(Math.max(i, 0), cards.length - 1);
  cards.forEach((c, idx) => c.classList.toggle("active-focus", idx === state.focusEdge));
  if (opts && opts.align === "start") {
    // Put the card's top just under the sticky top bar.
    const bar = document.querySelector(".topbar");
    const offset = (bar ? bar.getBoundingClientRect().height : 0) + 8;
    const top = cards[state.focusEdge].getBoundingClientRect().top + window.scrollY - offset;
    window.scrollTo({ top: Math.max(top, 0), behavior: "smooth" });
  } else if (!opts || opts.scroll !== false) {
    cards[state.focusEdge].scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

function adoptFocused(relation) {
  // No candidate list is necessarily on screen yet (initial load still in
  // flight, or the worklist is empty) -- querying cards blindly would throw
  // on a null card lookup below.
  if (!state.detail || !state.filtered.length) return;
  const cards = document.querySelectorAll("#candidates-list .candidate-card");
  if (!cards.length) return;
  const card = cards[state.focusEdge];
  const btn = card.querySelector(`[data-adopt="${relation}"]`);
  if (!btn) return;
  const rationale = card.querySelector('[data-role="rationale"]').value;
  adopt(btn.dataset.pmid, relation, rationale);
}

// Shaped like adoptFocused() above, for the "3" shortcut. If the focused
// card has no reject button (it is already rejected, or -- the manual-PMID
// preview card -- has no reject button at all) this does nothing, same as
// adoptFocused() when the requested relation button is absent.
//
// Ignored while a previous reject is still saving: reject() moves focus to
// the next candidate once its refresh lands, so a second "3" that arrives
// before then would otherwise act on a card the human has not looked at yet
// (or re-POST the same one). The keydown handler separately drops held-key
// auto-repeat, which is the other way a single press could reject several.
let rejectInFlight = false;

function rejectFocused() {
  if (rejectInFlight) return;
  if (!state.detail || !state.filtered.length) return;
  const cards = document.querySelectorAll("#candidates-list .candidate-card");
  if (!cards.length) return;
  const card = cards[state.focusEdge];
  const btn = card.querySelector("[data-reject]");
  if (!btn) return;
  const rationale = card.querySelector('[data-role="rationale"]').value;
  reject(btn.dataset.pmid, rationale, parseInt(card.dataset.edge, 10));
}

// ---------------------------------------------------------------- writes

function showSaveStatus(msg, ok) {
  const el = document.getElementById("save-status");
  el.textContent = msg;
  el.className = "status-message " + (ok ? "success" : "error");
  el.classList.remove("hidden");
}

// After a verdict lands (adopt) or a retract is attempted, the ledger and
// the worklist's own priority/actionable flags are recomputed server-side
// (sort_rank, n_pending_edges, adjudicated) in ways this page cannot
// reproduce locally -- re-fetching both is the only way the view stays
// correct. Restores the human's in-progress rationale edits and card focus
// across the resulting full re-render, but only when the study on screen
// afterward is still the one this refresh was for (a fast navigation during
// the round trip can land the user on a different study).
//
// rejectAnchorKey is set only by reject()'s call: when present, this skips
// the normal "restore focus to the same card" behavior and instead advances
// focus to the next non-rejected candidate past that key (see
// focusNextNonRejected() above) -- adopt()/retract()/retractRejection()/
// closeStudy()/retractClosure() all call this with no argument and keep the
// original stay-on-the-same-card behavior unchanged.
async function refreshAfterVerdict(rejectAnchorKey) {
  if (!state.detail || !state.detail.study) return;
  const { pmcid, kind, study_id } = state.detail.study;
  const captured = captureEdgeState();
  try {
    // loadWorklist(true) re-anchors on this exact study (by identity, not
    // by numeric index -- see its own comment) and its selectIndex call is
    // what performs the one detail fetch; no separate loadDetail() here,
    // or that fetch would just be immediately superseded (and its result
    // discarded by the seq token) by the one loadWorklist triggers next.
    await loadWorklist(true);
  } catch (err) {
    // The verdict/retract write already landed server-side by the time this
    // runs; a refresh hiccup here only leaves the view stale until the next
    // navigation, so it must not be reported as if the write itself failed.
    return;
  }
  if (studyStillCurrent(pmcid, kind, study_id)) {
    if (rejectAnchorKey) {
      restoreEdgeState(captured, { skipFocus: true });
      focusNextNonRejected(rejectAnchorKey);
    } else {
      restoreEdgeState(captured);
    }
  }
}

async function adopt(pmid, relation, rationale) {
  const reviewer = reviewerName();
  if (!reviewer) {
    showSaveStatus("判定者名を入力してください（右上）", false);
    document.getElementById("reviewer-input").focus();
    return;
  }
  if (!state.detail || !state.detail.study) {
    showSaveStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  const { pmcid, kind, study_id, tier } = state.detail.study;
  const body = {
    pmcid,
    tier: tier || state.tier,
    study_id,
    kind,
    pmid,
    relation,
    rationale: rationale || "",
    adjudicated_by: reviewer,
    adjudicated_on: "",
  };
  try {
    await fetchJSON("/api/adjudication/verdict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (err) {
    showSaveStatus("保存失敗: " + err.message, false);
    return;
  }
  // Refresh before announcing success: the refresh's own loadDetail calls
  // hide #save-status as part of their normal per-study reset, so showing
  // the message first would just have it erased a moment later.
  await refreshAfterVerdict();
  showSaveStatus(`保存しました: PMID ${pmid} (${RELATION_LABELS[relation]})`, true);
}

async function retract(pmid) {
  if (!state.detail || !state.detail.study) {
    showSaveStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  const { pmcid, kind, study_id } = state.detail.study;
  let removed;
  try {
    const res = await fetchJSON("/api/adjudication/retract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pmcid, kind, study_id, pmid }),
    });
    removed = res.removed;
  } catch (err) {
    showSaveStatus("取り消し失敗: " + err.message, false);
    return;
  }
  // Refresh regardless of whether a row was actually removed, so the UI
  // resyncs with disk either way -- see the removed-count check below.
  await refreshAfterVerdict();
  if (!removed) {
    showSaveStatus("取り消し対象の行が見つかりませんでした。ページを再読み込みしてください", false);
  } else {
    showSaveStatus(`取り消しました: PMID ${pmid}`, true);
  }
}

// reject() mirrors adopt() (same reviewer check, same body shape minus
// `relation`, same refresh-then-announce sequencing). rationale is optional
// (2026-09-15 owner decision) -- the positive determination is the human's
// explicit rejection of this one candidate PMID after viewing the
// side-by-side comparison, not the presence of typed text -- so it just
// travels through to the server as typed (possibly ""). edgeIndex is this
// candidate's index into state.detail.edges AT CALL TIME (from the button's
// own card, not necessarily the focused card -- a click can reject a card
// that never had focus) -- it is turned into an edgeKey() below, before the
// request goes out, so refreshAfterVerdict can find the same candidate again
// after the refresh replaces the whole edges array.
async function reject(pmid, rationale, edgeIndex) {
  const reviewer = reviewerName();
  if (!reviewer) {
    showSaveStatus("判定者名を入力してください（右上）", false);
    document.getElementById("reviewer-input").focus();
    return;
  }
  if (!state.detail || !state.detail.study) {
    showSaveStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  const anchorKey =
    typeof edgeIndex === "number" && state.detail.edges[edgeIndex]
      ? edgeKey(state.detail.edges[edgeIndex])
      : null;
  const { pmcid, kind, study_id, tier } = state.detail.study;
  const body = {
    pmcid,
    tier: tier || state.tier,
    study_id,
    kind,
    pmid,
    rationale,
    adjudicated_by: reviewer,
    adjudicated_on: "",
  };
  rejectInFlight = true;
  try {
    try {
      await fetchJSON("/api/adjudication/reject", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } catch (err) {
      // Surfaces a 409 (already confirmed in the ledger -- retract that
      // first) the same way any other save failure is surfaced: the server's
      // `detail` message, via fetchJSON's Error, tells the human what to do.
      showSaveStatus("保存失敗: " + err.message, false);
      return;
    }
    // Only auto-advance when the study this reject was saved against is
    // still the one on screen. refreshAfterVerdict() compares against
    // whatever study is displayed when IT runs, so if the human navigated
    // away during the POST it would otherwise apply this study's anchorKey
    // to the new study and yank focus; passing null keeps its ordinary
    // stay-on-the-same-card restore for the study they moved to.
    const stillOnSourceStudy = studyStillCurrent(pmcid, kind, study_id);
    await refreshAfterVerdict(stillOnSourceStudy ? anchorKey : null);
    if (!state.detail) {
      showSaveStatus(`この候補ではないと記録しました: PMID ${pmid}`, true);
      return;
    }
    // Once every candidate of this study is rejected or confirmed, move on to
    // the next study; while any is still open, the focus advance above keeps
    // the human on this study's remaining candidates.
    const edges = (state.detail && state.detail.edges) || [];
    const confirmed = ledgerPmids();
    if (
      stillOnSourceStudy &&
      studyStillCurrent(pmcid, kind, study_id) &&
      edges.length > 0 &&
      edges.every((e) => e.rejection) &&
      confirmed.size === 0 &&
      !["resolved_same_report", "resolved_same_study_other_report"].includes(state.detail.study.state) &&
      !(state.detail.study.verified_pmids || []).length &&
      !state.detail.closed
    ) {
      try {
        await fetchJSON("/api/adjudication/close", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            pmcid,
            tier: tier || state.tier,
            study_id,
            kind,
            reason: "no_verified_pmid",
            rationale: "全候補を棄却（最後の候補の棄却時に自動クローズ）",
            search_attestations: [],
            adjudicated_by: reviewer,
            adjudicated_on: "",
          }),
        });
      } catch (err) {
        showSaveStatus("棄却は保存しました。自動クローズに失敗: " + err.message, false);
        return;
      }
      await loadWorklist(true);
      // The todo filter already moves to the study now occupying this slot.
      if (
        studyStillCurrent(pmcid, kind, study_id) &&
        state.index + 1 < state.filtered.length
      ) {
        await selectIndex(state.index + 1);
      }
      showSaveStatus(`この候補ではないと記録し、studyを閉じました: PMID ${pmid}（候補がすべて棄却済みのため自動クローズ）`, true);
      return;
    }
    const allSettled = edges.every((e) => e.rejection || confirmed.has(e.candidate_pmid));
    if (
      stillOnSourceStudy &&
      studyStillCurrent(pmcid, kind, study_id) &&
      allSettled &&
      state.index + 1 < state.filtered.length
    ) {
      await selectIndex(state.index + 1);
      showSaveStatus(`この候補ではないと記録しました: PMID ${pmid}（候補がすべて判定済みのため次のstudyへ）`, true);
      return;
    }
    showSaveStatus(`この候補ではないと記録しました: PMID ${pmid}`, true);
  } finally {
    rejectInFlight = false;
  }
}

async function retractRejection(pmid) {
  if (!state.detail || !state.detail.study) {
    showSaveStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  const { pmcid, kind, study_id } = state.detail.study;
  let removed;
  try {
    const res = await fetchJSON("/api/adjudication/reject/retract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pmcid, kind, study_id, pmid }),
    });
    removed = res.removed;
  } catch (err) {
    showSaveStatus("取り消し失敗: " + err.message, false);
    return;
  }
  await refreshAfterVerdict();
  if (!removed) {
    showSaveStatus("取り消し対象の棄却行が見つかりませんでした。ページを再読み込みしてください", false);
  } else {
    showSaveStatus(`棄却を取り消しました: PMID ${pmid}`, true);
  }
}

// -------------------------------------------------------------- study close
//
// Deliberately NO keyboard shortcut for closing a study (unlike 1/2/3/j/k/n/p
// below) -- a mistaken keypress here would be far more disruptive than a
// mis-adopted or mis-rejected candidate (it freezes the whole study, not one
// edge), so this is click-only by design.

function showCloseStatus(msg, ok) {
  const el = document.getElementById("close-status");
  el.textContent = msg;
  el.className = "status-message " + (ok ? "success" : "error");
  el.classList.remove("hidden");
}

async function closeStudy() {
  const reviewer = reviewerName();
  if (!reviewer) {
    showCloseStatus("判定者名を入力してください（右上）", false);
    document.getElementById("reviewer-input").focus();
    return;
  }
  if (!state.detail || !state.detail.study) {
    showCloseStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  // rationale and search_attestations are both optional (2026-09-15 owner
  // decision) -- the "positive determination, not an empty-search
  // inference" guarantee is already carried by `reason` plus the human's
  // explicit close action here, so an empty textarea/no checked boxes no
  // longer blocks the save.
  const rationale = document.getElementById("close-rationale").value;
  const checked = Array.from(
    document.querySelectorAll("#close-attestation-checks input[type=checkbox]:checked")
  ).map((el) => el.value);
  const freeform = document.getElementById("close-attestation-freeform").value.trim();
  const attestations = freeform ? [...checked, freeform] : checked;
  const reason = document.getElementById("close-reason").value;
  const { pmcid, kind, study_id, tier } = state.detail.study;
  const body = {
    pmcid,
    tier: tier || state.tier,
    study_id,
    kind,
    reason,
    rationale,
    search_attestations: attestations,
    adjudicated_by: reviewer,
    adjudicated_on: "",
  };
  if (closeInFlight) return;
  if (reason === "no_verified_pmid" && openCandidatePmids().length) {
    showCloseStatus("未判定の候補が残っています。候補をすべて判定してから閉じてください", false);
    return;
  }
  closeInFlight = true;
  try {
    await fetchJSON("/api/adjudication/close", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (err) {
    // The server is authoritative for every guard (already-ledgered,
    // already-closed, machine-resolved, unsettled candidates remaining for
    // reason="no_verified_pmid") -- its message is shown verbatim, never
    // paraphrased, so a 409's explanation reaches the human as written.
    showCloseStatus("保存失敗: " + err.message, false);
    closeInFlight = false;
    return;
  }
  try {
    await refreshAfterVerdict();
  } finally {
    closeInFlight = false;
  }
  showCloseStatus(`studyを閉じました: ${STATE_LABELS[reason] || reason}`, true);
}

async function retractClosure() {
  if (!state.detail || !state.detail.study) {
    showCloseStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  const { pmcid, kind, study_id } = state.detail.study;
  let removed;
  try {
    const res = await fetchJSON("/api/adjudication/close/retract", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ pmcid, kind, study_id }),
    });
    removed = res.removed;
  } catch (err) {
    showCloseStatus("取り消し失敗: " + err.message, false);
    return;
  }
  await refreshAfterVerdict();
  if (!removed) {
    showCloseStatus("取り消し対象のclosureが見つかりませんでした。ページを再読み込みしてください", false);
  } else {
    showCloseStatus("closureを取り消しました", true);
  }
}

// ------------------------------------------------------- manual PMID check

function manualStatus(msg, ok) {
  const el = document.getElementById("manual-status");
  el.textContent = msg;
  el.className = "status-message " + (ok ? "success" : "error");
  el.classList.remove("hidden");
}

async function manualCheck() {
  const pmid = document.getElementById("manual-pmid").value.trim();
  if (!/^[0-9]{1,9}$/.test(pmid)) {
    manualStatus("PMIDは数字のみです", false);
    return;
  }
  if (!state.detail || !state.detail.study) {
    manualStatus("studyが表示されていません。再読み込みしてください", false);
    return;
  }
  const { pmcid, kind, study_id } = state.detail.study;
  const q = new URLSearchParams({ pmid, pmcid, kind, study_id, live: "true" });
  manualStatus("取得中…", true);
  let data;
  try {
    data = await fetchJSON(`/api/adjudication/pmid_preview?${q}`);
  } catch (err) {
    // If the user has since moved to a different study, this failure is not
    // about anything on screen anymore.
    if (!studyStillCurrent(pmcid, kind, study_id)) return;
    manualStatus("取得失敗: " + err.message, false);
    return;
  }
  // The server compared this PMID against pmcid/kind/study_id's OWN
  // reference list -- rendering that comparison against a different study
  // now on screen would mix two studies' data under one set of adopt
  // buttons.
  if (!studyStillCurrent(pmcid, kind, study_id)) return;
  if (!data.found) {
    manualStatus(data.error || `PMID ${pmid} のレコードを取得できませんでした`, false);
    document.getElementById("manual-preview").innerHTML = "";
    return;
  }
  manualStatus(data.fetched_live ? "NCBIから取得しました" : "キャッシュから取得しました", true);
  renderManualPreview(data);
}

function renderManualPreview(data) {
  const rec = data.record;
  const { study } = state.detail;
  const recVals = {
    title: rec.title,
    author: (rec.authors && rec.authors.length ? rec.authors : rec.collective_authors || []).join("; "),
    journal: rec.journal,
    year: rec.pub_year ?? "",
    volume: rec.volume,
    pages: rec.first_page,
    doi: rec.doi || "",
  };
  const byIndex = {};
  for (const ref of study.references) byIndex[ref.reference_index] = ref;
  // Prefill the rationale from the best-matching reference (#match desc).
  let best = null;
  let bestScore = -1;
  for (const pr of data.per_reference) {
    const score = Object.values(pr.match_flags).filter((f) => f === "match").length;
    if (score > bestScore) {
      bestScore = score;
      best = pr;
    }
  }
  // No "active-focus" here: this card lives outside #candidates-list, so
  // adoptFocused() (keys 1/2) can never reach it -- marking it focused
  // would highlight a card that a keypress cannot actually act on.
  let html = `<div class="candidate-card">
    <div class="candidate-head">
      <a href="${pmidUrl(rec.pmid)}" target="_blank" rel="noopener" class="pmid-link">PMID ${escapeHtml(rec.pmid)} &#8599;</a>
      <div class="chip-row"><span class="chip chip-green-sample">手動確認</span></div>
    </div>`;
  for (const pr of data.per_reference) {
    const ref = byIndex[pr.reference_index];
    if (!ref) continue;
    const refVals = {
      title: ref.title,
      author: (ref.authors || []).join("; "),
      journal: ref.source,
      year: ref.pub_year ?? "",
      volume: ref.volume,
      pages: ref.pages,
      doi: ref.doi || "",
    };
    html += `<div class="ref-group-head">vs ref #${pr.reference_index}</div>`;
    html += comparisonTable(refVals, recVals, pr.match_flags);
  }
  html += `
    <textarea class="note" data-role="rationale" placeholder="根拠（編集可）">${escapeHtml(
      (best ? best.auto_rationale + "; " : "") + "manual search"
    )}</textarea>
    <div class="decision-buttons">
      <button class="btn btn-ok" data-adopt="same_report" data-pmid="${escapeHtml(rec.pmid)}">同一報告として採用</button>
      <button class="btn btn-unsure" data-adopt="same_study_other_report" data-pmid="${escapeHtml(rec.pmid)}">同一研究の別報告</button>
    </div>
  </div>`;
  const el = document.getElementById("manual-preview");
  el.innerHTML = html;
  el.querySelectorAll("[data-adopt]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const rationale = el.querySelector('[data-role="rationale"]').value;
      adopt(btn.dataset.pmid, btn.dataset.adopt, rationale);
    });
  });
}

// ---------------------------------------------------------------- events

document.getElementById("study-select").addEventListener("change", (e) => {
  selectIndex(parseInt(e.target.value, 10));
});
document.getElementById("prev-btn").addEventListener("click", () => navigate(-1));
document.getElementById("next-btn").addEventListener("click", () => navigate(1));
document.getElementById("manual-check-btn").addEventListener("click", manualCheck);
document.getElementById("manual-pmid").addEventListener("keydown", (e) => {
  if (e.key === "Enter") manualCheck();
});
document.getElementById("close-study-btn").addEventListener("click", closeStudy);
document.getElementById("close-reason").addEventListener("change", updateCloseButton);

const filterSel = document.getElementById("filter-select");
state.filter = sanitizeFilterValue(filterSel, state.filter, "todo");
filterSel.value = state.filter;
filterSel.addEventListener("change", () => {
  state.filter = filterSel.value;
  localStorage.setItem("cb-adj-filter", state.filter);
  state.index = 0;
  applyFilter();
  populateSelect();
  refreshProgress();
  if (!showFilteredStudies()) return;
  selectIndex(0);
});

const reviewerInput = document.getElementById("reviewer-input");
reviewerInput.value = localStorage.getItem("cb-reviewer") || "";
reviewerInput.addEventListener("change", () => {
  localStorage.setItem("cb-reviewer", reviewerInput.value.trim());
});

document.addEventListener("keydown", (ev) => {
  const tag = ev.target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || tag === "INPUT") return;
  // Held-key auto-repeat must never save: with "3" auto-advancing to the next
  // candidate after each reject, a held key would reject candidates the
  // human never looked at. Navigation keys (j/k/n/p) keep repeating.
  if (ev.repeat && (ev.key === "1" || ev.key === "2" || ev.key === "3")) return;
  if (ev.key === "1") adoptFocused("same_report");
  else if (ev.key === "2") adoptFocused("same_study_other_report");
  else if (ev.key === "3") threeKey();
  else if (ev.key === "j" || ev.key === "J") setFocusEdge(state.focusEdge + 1);
  else if (ev.key === "k" || ev.key === "K") setFocusEdge(state.focusEdge - 1);
  else if (ev.key === "n" || ev.key === "N") navigate(1);
  else if (ev.key === "p" || ev.key === "P") navigate(-1);
  // Same as the gold-review page (app.js). Modifier combos are left to the
  // browser (Alt+← is history back).
  else if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
  else if (ev.key === "ArrowRight") { ev.preventDefault(); navigate(1); }
  else if (ev.key === "ArrowLeft") { ev.preventDefault(); navigate(-1); }
});

loadWorklist(false).catch((err) => {
  const emptyState = document.getElementById("empty-state");
  emptyState.classList.remove("hidden");
  emptyState.textContent = "ワークリスト読み込みエラー: " + err.message;
});
