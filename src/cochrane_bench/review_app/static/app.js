/**
 * app.js - Cochrane-bench gold-review app (vanilla JS, no build step).
 *
 * Talks to the FastAPI backend (see review_app/app.py):
 *   GET    /api/worklist
 *   GET    /api/review/{pmcid}
 *   POST   /api/verdict/{pmcid}
 *   DELETE /api/verdict/{pmcid}/{task}
 */

const state = {
  worklist: [],
  filtered: [], // current filter's view of worklist; index points into THIS
  index: -1,
  currentReview: null,
  currentEntry: null, // the worklist entry loadReview() actually loaded, kept
  // separate from state.filtered[state.index] because that index can move
  // on to a different review while a loadReview() fetch is still in flight.
  reviewSeq: 0, // bumped on every loadReview call; a resolving fetch whose
  // seq no longer matches state.reviewSeq lost a race against a newer
  // navigation and must not overwrite state.currentReview/state.currentEntry.
  verdicts: {}, // task -> {status, note}
  // Tasks judged (button click, or a note blur on an already-judged task)
  // during the CURRENTLY LOADED review, since its last loadReview() call.
  // saveVerdicts() POSTs only these tasks -- never the whole of
  // state.verdicts, which is restored wholesale from the existing verdict
  // file on load purely for display. See eval/gold_review.py's
  // merge_verdict docstring for why: posting untouched tasks back would
  // re-stamp their provenance as "judged against current gold" even though
  // nobody looked at them this session.
  judgedNow: new Set(),
  // Bumped by every call site that starts a save of new judgement data
  // (recordVerdict, the note-blur handler) for the CURRENTLY LOADED review.
  // advanceToNextRecordAfterTask3Save captures this at the moment its own
  // save started and refuses to navigate if a later edit bumped it again
  // while that save was in flight -- see that function's own comment.
  saveGen: 0,
  // task -> sha256 of the gold CURRENTLY on disk for that task, read from
  // GET /api/review's `gold_hashes` field (review_app/app.py's get_review;
  // absent for a task with no gold right now). This is the DECLARATION
  // saveVerdicts sends back as each posted TaskVerdict's own `gold_hash` --
  // "this is the gold I actually had on screen when I judged it" -- which
  // post_verdict verifies against the CURRENT on-disk hash before accepting
  // the save (see saveVerdicts' 409 handling below). Reset on every
  // loadReview call, same timing as state.verdicts/state.judgedNow.
  goldHashes: {},
  activeTask: "task1",
  filter: "needs_attention",
  todayCompleted: new Set(),
  todayDate: null,
};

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
      // FastAPI's `detail` is USUALLY a plain string, but an endpoint can
      // also raise HTTPException(detail={...}) with a structured payload --
      // e.g. post_verdict's 409 gold_hash-mismatch response is
      // {"message": "...", "tasks": [...]}  (review_app/app.py). A bare
      // object dropped into the template literal below would stringify to
      // the useless "[object Object]", silently swallowing exactly the
      // "which task(s) mismatched" detail the server went out of its way to
      // provide -- so unwrap it here, once, for every caller of fetchJSON
      // (not just the 409 case: this is a general type guard, not a
      // status-code-specific branch).
      const raw = body.detail !== undefined ? body.detail : body;
      if (typeof raw === "string") {
        detail = raw;
      } else if (raw && typeof raw === "object" && typeof raw.message === "string") {
        detail = raw.message;
      } else {
        detail = JSON.stringify(raw);
      }
    } catch (e) {
      // Body wasn't JSON -- surface the raw text as-is.
    }
    const err = new Error(`${res.status}: ${detail}`);
    // A caller that needs to branch on the exact HTTP status (e.g.
    // saveVerdicts distinguishing a 409 gold_hash mismatch -- which needs a
    // reload, not a retry -- from any other failure) reads this instead of
    // pattern-matching the message string, which would be brittle and
    // locale/wording-dependent.
    err.status = res.status;
    throw err;
  }
  return JSON.parse(text);
}

// Validate the initial filter against the element's own options so a
// renamed option cannot leave selectedIndex at -1 while the filter logic
// silently falls through to "show everything".
function sanitizeFilterValue(selectEl, value, fallback) {
  const values = Array.from(selectEl.options).map((o) => o.value);
  return values.includes(value) ? value : fallback;
}

const ELIGIBILITY_LABELS = {
  types_of_studies: "研究デザイン (Types of studies)",
  types_of_participants: "対象 (Participants)",
  types_of_interventions: "介入 (Interventions)",
  types_of_outcomes: "アウトカム (Outcomes)",
  exclusion_notes: "除外に関する注記",
  inclusion_criteria_text: "組み入れ基準（自由文）",
  index_tests: "インデックステスト (Index tests)",
  target_conditions: "対象疾患 (Target conditions)",
  reference_standards: "参照基準 (Reference standards)",
  phenomena_of_interest: "関心のある現象 (Phenomena of interest)",
  settings: "セッティング (Settings)",
  other_criteria: "その他の基準 (Other criteria)",
};

function renderEligibility(elig) {
  if (!elig) return '<p class="empty-note">(なし)</p>';
  let html = "";
  for (const [key, label] of Object.entries(ELIGIBILITY_LABELS)) {
    const val = elig[key];
    if (val) {
      html += `<dt>${escapeHtml(label)}</dt><dd>${escapeHtml(val)}</dd>`;
    }
  }
  return html || '<p class="empty-note">(適格基準の抽出なし)</p>';
}

function renderSearchStrategies(list) {
  if (!list || !list.length) return '<p class="empty-note">(検索式なし)</p>';
  return list
    .map((s) => {
      const linesHtml =
        s.lines && s.lines.length
          ? s.lines.map(escapeHtml).join("\n")
          : escapeHtml(s.raw_text || "");
      return `<h4 style="margin-top:8px;font-size:12px;color:var(--muted)">${escapeHtml(
        s.database
      )} (${s.lines ? s.lines.length : 0} lines)</h4>
      <div class="scroll-box strategy-lines">${linesHtml}</div>`;
    })
    .join("");
}

function renderStudyRefs(list) {
  if (!list || !list.length) return '<p class="empty-note">(なし)</p>';
  return list
    .map(
      (s) => `
    <div style="margin-bottom:8px;padding-bottom:8px;border-bottom:1px solid #eee;">
      <strong>${escapeHtml(s.study_id)}</strong>
      ${s.pmids && s.pmids.length ? " &mdash; PMID: " + s.pmids.map(escapeHtml).join(", ") : ""}
      <div class="prose" style="margin-top:2px;">${escapeHtml(s.raw_citation || "")}</div>
    </div>`
    )
    .join("");
}

function pmidChipList(list) {
  if (!list || !list.length) return '<p class="empty-note">(なし)</p>';
  return `<div class="pmid-chip-list">${list
    .map((p) => `<span class="pmid-chip">${escapeHtml(p)}</span>`)
    .join("")}</div>`;
}

function excludedReasonCoverageInfo(gold) {
  const total = gold.excluded_pmids ? gold.excluded_pmids.length : 0;
  if (!total) return { total: 0, covered: 0, pct: null };
  const reasoned = new Set();
  for (const r of gold.excluded_reasons || []) {
    for (const p of r.pmids || []) reasoned.add(p);
  }
  const covered = gold.excluded_pmids.filter((p) => reasoned.has(p)).length;
  return { total, covered, pct: Math.round((covered / total) * 100) };
}

function renderExcludedReasons(reasons) {
  if (!reasons || !reasons.length) return '<p class="empty-note">(なし)</p>';
  let html = '<div class="scroll-box"><table class="characteristics-table"><thead><tr>';
  html += "<th>study_id</th><th>PMIDs</th><th>reason</th></tr></thead><tbody>";
  for (const r of reasons) {
    html += `<tr><td>${escapeHtml(r.study_id)}</td><td>${pmidChipList(
      r.pmids
    )}</td><td>${escapeHtml(r.reason || "")}</td></tr>`;
  }
  html += "</tbody></table></div>";
  return html;
}

function renderTask2Body(gold) {
  const reasons = gold.excluded_reasons || [];
  const cov = excludedReasonCoverageInfo(gold);
  const coverageHtml =
    gold.excluded_reason_coverage === null || gold.excluded_reason_coverage === undefined
      ? '<p class="prose"><strong>Exclusion-reason coverage:</strong> N/A (no excluded PMIDs)</p>'
      : `<p class="prose"><strong>Exclusion-reason coverage:</strong> ${cov.pct}% (${cov.covered}/${cov.total})</p>`;

  return `
    <details class="pmid-list" open><summary>Included PMIDs (${gold.included_pmids.length}件)</summary>${pmidChipList(
    gold.included_pmids
  )}</details>
    <details class="pmid-list"><summary>Excluded PMIDs (${gold.excluded_pmids.length}件)</summary>${pmidChipList(
    gold.excluded_pmids
  )}</details>
    <details class="pmid-list"><summary>Included without PMID (${
      gold.included_without_pmid.length
    }件)</summary>${pmidChipList(gold.included_without_pmid)}</details>
    ${coverageHtml}
    <details class="pmid-list"><summary>Exclusion reasons (${reasons.length}件)</summary>${renderExcludedReasons(
    reasons
  )}</details>
  `;
}

function renderTask3Body(gold) {
  // Show exactly the review's own sheet columns. DTA and qualitative reviews
  // have no methods/participants/interventions/outcomes columns at all, so
  // always prepending those showed four all-blank columns; for ordinary
  // reviews it showed each of them twice. raw_fields holds every column
  // verbatim; the fixed row fields are only a fallback.
  const baseCols = ["methods", "participants", "interventions", "outcomes", "notes"];
  const schema = gold.extraction_schema || [];
  const cols = schema.length ? schema : baseCols;
  let html = `<p class="prose"><strong>Included study IDs:</strong> ${gold.included_study_ids.length}件</p>`;
  html += `<p class="prose"><strong>Extraction schema（抽出シートの列）:</strong> ${
    schema.length ? schema.map(escapeHtml).join(", ") : "(なし)"
  }</p>`;
  if (!gold.rows.length) {
    html += '<p class="empty-note">(Characteristics rows なし)</p>';
    return html;
  }
  html += '<div class="scroll-box"><table class="characteristics-table"><thead><tr><th>study_id</th>';
  for (const c of cols) html += `<th>${escapeHtml(c)}</th>`;
  html += "</tr></thead><tbody>";
  for (const row of gold.rows) {
    html += `<tr><td>${escapeHtml(row.study_id)}</td>`;
    for (const c of cols) {
      const raw = row.raw_fields || {};
      html += `<td>${escapeHtml((c in raw ? raw[c] : row[c]) || "")}</td>`;
    }
    html += "</tr>";
  }
  html += "</tbody></table></div>";
  return html;
}

function statusLabel(status) {
  return { ok: "OK", needs_fix: "要修正", unsure: "保留" }[status] || status;
}

// Every status message on this page (save/delete success or failure,
// missing-reviewer-name, the 409 gold-changed messages) goes through this
// one helper onto the fixed-position #save-status toast (.status-toast in
// style.css), instead of each call site repeating textContent/className/
// classList.remove("hidden"). Centralizing it also centralizes the
// auto-hide timer: a fresh message ALWAYS cancels whatever timer the
// previous one left running, so a delayed auto-hide from an old success
// toast can never blank out a newer error that replaced it on screen.
// "error" messages get no timer at all -- they sit until the next status
// message, or a click on the toast (see the listener registered below).
let statusHideTimer = null;

function showStatus(text, kind) {
  if (kind === "error") hideCompletionStatus();
  const statusEl = document.getElementById("save-status");
  if (statusHideTimer) {
    clearTimeout(statusHideTimer);
    statusHideTimer = null;
  }
  statusEl.textContent = text;
  statusEl.className = "status-message status-toast " + kind;
  statusEl.classList.remove("hidden");
  if (kind === "success") {
    statusHideTimer = setTimeout(() => {
      statusEl.classList.add("hidden");
      statusHideTimer = null;
    }, 3000);
  }
}

function hideStatus() {
  if (statusHideTimer) {
    clearTimeout(statusHideTimer);
    statusHideTimer = null;
  }
  document.getElementById("save-status").classList.add("hidden");
}

document.getElementById("save-status").addEventListener("click", hideStatus);

// ------------------------------------------------------------------ worklist

function matchesFilter(e, filter) {
  switch (filter) {
    case "needs_attention":
      return e.validation_state !== "complete";
    case "unreviewed":
      return e.validation_state === "unreviewed";
    case "partial":
      return e.validation_state === "partial";
    case "stale":
      return e.validation_state === "stale";
    case "warning":
      return e.warning_buckets.length > 0;
    case "needs_review":
      return e.needs_review;
    case "green":
      return e.is_green_sample;
    default:
      return true;
  }
}

function applyFilter() {
  state.filtered = state.worklist.filter((e) => matchesFilter(e, state.filter));
}

function showFilteredList() {
  const emptyState = document.getElementById("empty-state");
  const root = document.getElementById("review-root");
  if (!state.filtered.length) {
    emptyState.textContent = state.worklist.length
      ? "このフィルタに該当するレビューはありません。"
      : emptyState.textContent;
    emptyState.classList.remove("hidden");
    root.classList.add("hidden");
    return false;
  }
  emptyState.classList.add("hidden");
  root.classList.remove("hidden");
  return true;
}

async function loadWorklist() {
  const data = await fetchJSON("/api/worklist");
  document.getElementById("tier-badge").textContent = data.tier;
  state.worklist = data.entries;
  state.todayCompleted = new Set(data.today_completed_pmcids || []);
  state.todayDate = data.today_date;
  applyFilter();
  refreshProgress();

  if (!showFilteredList()) return;
  populateSelect();

  let startIdx = state.filtered.findIndex((e) => e.validation_state !== "complete");
  if (startIdx === -1) startIdx = 0;
  await selectIndex(startIdx);
}

// Marker shown per worklist entry: complete/partial/stale/unreviewed, kept
// in one place so populateSelect and any future summary UI agree on it.
const VALIDATION_STATE_MARK = { complete: "✓", partial: "◐", stale: "⟳", unreviewed: " " };

function resetTodayIfDateChanged() {
  const now = new Date();
  const today = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
  if (state.todayDate !== today) {
    state.todayCompleted.clear();
    state.todayDate = today;
  }
}

function refreshProgress() {
  resetTodayIfDateChanged();
  const total = state.worklist.length;
  const counts = { unreviewed: 0, partial: 0, stale: 0, complete: 0 };
  for (const e of state.worklist) {
    counts[e.validation_state] = (counts[e.validation_state] || 0) + 1;
  }
  const remaining = total - counts.complete;
  const percent = total ? Math.round(counts.complete / total * 100) : 100;
  document.getElementById("progress-remaining").textContent =
    remaining === 0 ? "🎉 全件完了！" : `残り ${remaining} 件`;
  document.getElementById("progress-panel").classList.toggle("all-complete", remaining === 0);
  document.getElementById("progress-summary").textContent =
    `${counts.complete} / ${total} 完了（${percent}%）`;
  document.getElementById("progress-bar").value = percent;
  document.getElementById("progress-stale").textContent = `要再検証 ${counts.stale}`;
  document.getElementById("progress-partial").textContent = `一部 ${counts.partial}`;
  document.getElementById("progress-unreviewed").textContent = `未着手 ${counts.unreviewed}`;
  document.getElementById("progress-tasks").textContent = ["task1", "task2", "task3"]
    .map((task, i) => {
      const count = state.worklist.filter((e) => e[`has_${task}_gold`] &&
        (!(e.reviewed_tasks || []).includes(task) || task in (e.stale_tasks || {}))).length;
      return `Task ${i + 1} 残り ${count}`;
    }).join(" ・ ");
  const today = state.todayCompleted.size;
  document.getElementById("progress-today").textContent =
    today ? `今日 +${today} 件 🎉` : "今日はまだ 0 件";
}

let completionHideTimer = null;

function hideCompletionStatus() {
  clearTimeout(completionHideTimer);
  completionHideTimer = null;
  document.getElementById("completion-status").classList.add("hidden");
}

function trackCompletion(entry, wasComplete, saved = false) {
  resetTodayIfDateChanged();
  if (entry.validation_state !== "complete") {
    state.todayCompleted.delete(entry.pmcid);
    return;
  }
  const alreadyCounted = state.todayCompleted.has(entry.pmcid);
  // A save stamps a human judgement today; a delete cannot establish its date.
  if (saved) state.todayCompleted.add(entry.pmcid);
  const remaining = state.worklist.filter((e) => e.validation_state !== "complete").length;
  const today = state.todayCompleted.size;
  const milestone = saved && !alreadyCounted && today % 10 === 0;
  if (wasComplete && !milestone) return;
  // Keep completion feedback independent of navigation's save-status toast.
  const saveStatus = document.getElementById("save-status");
  if (saveStatus.classList.contains("error") && !saveStatus.classList.contains("hidden")) return;
  hideCompletionStatus();
  const el = document.getElementById("completion-status");
  el.textContent = milestone ? `🎉 今日 ${today} 件目！ 残り ${remaining} 件` :
    remaining === 0 ? "🎉 全件完了！ お疲れさまでした！" : `✓ 完了！ 残り ${remaining} 件`;
  el.className = "completion-status" + (milestone || remaining === 0 ? " milestone" : "");
  completionHideTimer = setTimeout(hideCompletionStatus, 5000);
}

function populateSelect() {
  const sel = document.getElementById("worklist-select");
  sel.innerHTML = "";
  state.filtered.forEach((e, i) => {
    const opt = document.createElement("option");
    const flag = e.is_priority ? "⚠" : e.is_green_sample ? "🟢" : " ";
    const done = VALIDATION_STATE_MARK[e.validation_state] || " ";
    opt.value = String(i);
    const label = `${flag}${done} ${e.pmcid} ${e.cochrane_id ? "[" + e.cochrane_id + "]" : ""} ${e.title}`;
    opt.textContent = label.slice(0, 140);
    sel.appendChild(opt);
  });
  sel.value = String(state.index);
}

function navigate(delta) {
  if (!state.filtered.length) return;
  const next = Math.min(Math.max(state.index + delta, 0), state.filtered.length - 1);
  // Returned so a caller that needs to know when the new review has
  // actually loaded (advanceToNextRecordAfterTask3Save, below) can await
  // it; existing fire-and-forget callers (the nav buttons, keyboard
  // shortcuts) are unaffected by a function now returning a promise they
  // don't use.
  return selectIndex(next);
}

async function navigateToNextIncomplete() {
  for (let offset = 1; offset <= state.filtered.length; offset += 1) {
    const index = (state.index + offset) % state.filtered.length;
    if (state.filtered[index].validation_state !== "complete") {
      try {
        await selectIndex(index);
      } catch (err) {
        showStatus("読み込み失敗: " + err.message, "error");
      }
      return;
    }
  }
  showStatus("未完了のレビューはありません", "success");
}

async function selectIndex(i) {
  state.index = i;
  const sel = document.getElementById("worklist-select");
  sel.value = String(i);
  const entry = state.filtered[i];
  await loadReview(entry);
}

// -------------------------------------------------------------------- review

async function loadReview(entry) {
  const seq = ++state.reviewSeq;
  let data;
  try {
    data = await fetchJSON(`/api/review/${encodeURIComponent(entry.pmcid)}`);
  } catch (err) {
    // A newer loadReview call already started (the user moved on before
    // this one came back) -- this failure belongs to a review that is no
    // longer on screen, so it must not surface.
    if (seq !== state.reviewSeq) return;
    throw err;
  }
  if (seq !== state.reviewSeq) return; // superseded by a newer request; discard
  state.currentReview = data;
  state.currentEntry = entry;
  state.verdicts = {};
  state.judgedNow = new Set(); // switching reviews resets "judged this session"
  // task -> sha256 for every task that currently has gold (see the
  // state.goldHashes field comment) -- reset in lockstep with verdicts/
  // judgedNow above since all three describe "what this loaded review's
  // session looks like right now".
  state.goldHashes = data.gold_hashes || {};
  if (data.existing_verdict) {
    for (const v of data.existing_verdict.verdicts) {
      state.verdicts[v.task] = { status: v.status, note: v.note };
    }
  }
  renderReview();
  setActiveTask("task1");
  window.scrollTo({ top: 0 }); // a new review always starts from the top
}

function renderTaskCard(task, goldObj, bodyFn) {
  const card = document.querySelector(`.task-card[data-task="${task}"]`);
  const body = card.querySelector('[data-role="body"]');
  body.innerHTML = goldObj ? bodyFn(goldObj) : '<p class="empty-note">(このタスクのgoldなし)</p>';
  const note = card.querySelector('[data-role="note"]');
  const saved = state.verdicts[task];
  note.value = saved ? saved.note || "" : "";
}

function updateTaskCardUI() {
  // A task can have a saved verdict AND be stale (gold_changed /
  // no_provenance / orphaned since it was judged) -- shown as
  // "OK（要再検証）" rather than a bare "OK" so a reviewer can tell at a
  // glance that a saved verdict isn't necessarily current. Mirrors
  // eval.audit_worklist.annotate_reviewed's stale_tasks on the Python side.
  const entry = state.currentEntry;
  const staleTasks = (entry && entry.stale_tasks) || {};
  document.querySelectorAll(".task-card").forEach((card) => {
    const task = card.dataset.task;
    const saved = state.verdicts[task];
    const chip = card.querySelector('[data-role="chip"]');
    chip.className = "verdict-chip " + (saved ? saved.status : "none");
    let label = saved ? statusLabel(saved.status) : "未検証";
    if (saved && staleTasks[task]) label += "（要再検証）";
    chip.textContent = label;
    card.querySelectorAll(".decision-buttons .btn").forEach((btn) => {
      btn.classList.toggle("active", !!saved && saved.status === btn.dataset.status);
    });
    // The delete-verdict escape hatch (DELETE /api/verdict/{pmcid}/{task},
    // review_app/app.py's delete_verdict_task) is a safety valve for
    // ORPHANED judgements only -- a task whose gold still exists is
    // rejected server-side with 400 ("re-judge it instead of deleting").
    // Mirror that on the client by only ever showing the button when this
    // task's own staleness reason is exactly "orphaned" -- never for
    // "gold_changed"/"no_provenance" (both re-judgeable), and never for a
    // task with no saved verdict at all (nothing to delete).
    const orphanActions = card.querySelector('[data-role="orphan-actions"]');
    if (orphanActions) {
      orphanActions.classList.toggle("hidden", staleTasks[task] !== "orphaned");
    }
  });
}

// Renders the chip row from state.currentEntry alone -- called both from
// renderReview() (on load/navigation) and saveVerdicts() (after a save
// changes entry.validation_state/stale_tasks via recomputeValidationState),
// so the two never fall out of sync with two copies of this markup.
function renderChipRow() {
  const entry = state.currentEntry;
  if (!entry) return;
  let chips = "";
  for (const b of entry.warning_buckets) {
    chips += `<span class="chip chip-warning">⚠ ${escapeHtml(b)}</span>`;
  }
  if (entry.needs_review) chips += '<span class="chip chip-needs-review">needs_review</span>';
  if (entry.is_green_sample) chips += '<span class="chip chip-green-sample">green sample</span>';
  // "検証済み" is reserved for validation_state === "complete" -- never used
  // for partial/stale, which get their own chip below instead.
  if (entry.validation_state === "complete") {
    chips += '<span class="chip chip-reviewed">✓ 検証済み</span>';
  } else if (entry.validation_state === "partial") {
    chips += '<span class="chip chip-partial">◐ 一部検証</span>';
  } else if (entry.validation_state === "stale") {
    const reasons = Object.entries(entry.stale_tasks || {})
      .map(([task, reason]) => `${task} (${reason})`)
      .join(", ");
    chips += `<span class="chip chip-stale">⟳ 要再検証: ${escapeHtml(reasons)}</span>`;
  }
  document.getElementById("chip-row").innerHTML = chips;
}

function renderReview() {
  const { review, gold, source_url } = state.currentReview;
  document.getElementById("review-title").textContent = review.title || "(no title)";
  document.getElementById("source-link").href = source_url;
  document.getElementById("review-meta").textContent =
    `${review.pmcid}  ${review.cochrane_id || ""}  ${review.article_type}  ${review.pub_year || ""}`;

  renderChipRow();

  document.getElementById("src-objectives").textContent = review.objectives || "(なし)";
  document.getElementById("src-eligibility").innerHTML = renderEligibility(review.eligibility);
  document.getElementById("src-search-methods").textContent = review.search_methods_text || "(なし)";
  document.getElementById("src-included-studies").innerHTML = renderStudyRefs(review.included_studies);
  document.getElementById("src-excluded-studies").innerHTML = renderStudyRefs(review.excluded_studies);

  renderTaskCard(
    "task1",
    gold.task1,
    (g) => `
      <h3>Objectives</h3><p class="prose">${escapeHtml(g.objectives || "(なし)")}</p>
      <dl class="prose-dl">${renderEligibility(g.eligibility)}</dl>
      <h3>Search strategies</h3>
      ${renderSearchStrategies(g.search_strategies)}
    `
  );
  renderTaskCard("task2", gold.task2, renderTask2Body);
  renderTaskCard("task3", gold.task3, renderTask3Body);

  updateTaskCardUI();
  document.getElementById("save-status").classList.add("hidden");
}

function setActiveTask(task) {
  state.activeTask = task;
  document.querySelectorAll(".task-card").forEach((card) => {
    card.classList.toggle("active-focus", card.dataset.task === task);
  });
}

function advanceActiveTask(currentTask) {
  const order = ["task1", "task2", "task3"];
  const idx = order.indexOf(currentTask);
  const nextTask = order[(idx + 1) % order.length];
  setActiveTask(nextTask);
  scrollTaskCardToTop(nextTask);
}

// Brings a task card's top edge just below the sticky .topbar, which would
// otherwise cover the card header after a plain scrollIntoView().
function scrollTaskCardToTop(task) {
  const card = document.querySelector(`.task-card[data-task="${task}"]`);
  if (!card) return;
  const topbar = document.querySelector(".topbar");
  const offset = (topbar ? topbar.offsetHeight : 0) + 8;
  window.scrollTo({ top: card.getBoundingClientRect().top + window.scrollY - offset, behavior: "smooth" });
}

// Validates the reviewer-name field and returns its (trimmed) value, or
// shows an error + focuses the field and returns null. MUST be called
// BEFORE any judgement state is mutated (state.verdicts/state.judgedNow) or
// repainted (updateTaskCardUI) -- calling it only deep inside saveVerdicts,
// AFTER recordVerdict had already flipped a card to "OK" and called
// saveVerdicts, meant the UI could show three "OK" cards from three quick
// button clicks while the reviewer-name field was still empty, none of
// which were ever actually persisted (saveVerdicts silently no-ops on this
// same check). Every caller that can add to judgedNow -- recordVerdict and
// the note-blur handler -- calls this FIRST and bails out entirely (no
// state mutation, no repaint) when it returns null.
function requireReviewerName() {
  const reviewerInputEl = document.getElementById("reviewer-input");
  const reviewerName = reviewerInputEl.value.trim();
  if (reviewerName) return reviewerName;
  showStatus("検証者名を入力してください", "error");
  reviewerInputEl.focus();
  return null;
}

function recordVerdict(task, status) {
  if (!state.currentReview || !state.currentEntry) return;
  // Checked BEFORE any state mutation -- see requireReviewerName's own
  // comment for why this ordering matters.
  if (!requireReviewerName()) return;
  const card = document.querySelector(`.task-card[data-task="${task}"]`);
  const note = card.querySelector('[data-role="note"]').value;
  state.verdicts[task] = { status, note };
  state.judgedNow.add(task);
  state.saveGen += 1;
  const gen = state.saveGen;
  updateTaskCardUI();
  const savePromise = saveVerdicts();
  if (task === "task3") {
    // Task 3 is the last card in the task1->task2->task3 order, so
    // "advancing" from here means moving to the NEXT RECORD, not the next
    // card on this same review -- unlike task1/task2 below, which advance
    // focus immediately without waiting for the save. Jumping to a
    // different review while this save is still in flight can lose the
    // judgement outright if the save then fails (loadReview wipes
    // state.judgedNow/state.verdicts), so this waits for the save's own
    // result and never navigates on failure.
    advanceToNextRecordAfterTask3Save(savePromise, gen);
  } else {
    advanceActiveTask(task);
  }
}

// Moves to the next record after a Task 3 save, but only when all hold:
// (1) the save actually succeeded -- a failed save's error toast must stay
// on screen, not get replaced by a navigation that looks like nothing went
// wrong; (2) no LATER save of new judgement data (this task re-judged, a
// note blur, any task) has started on this same review since -- checked via
// state.saveGen, bumped by every such call site (see the field comment).
// Without this, two quick judgements on the same review race: save #1
// succeeds and navigates away while save #2 is still in flight, and if #2
// then fails the second judgement is gone with no retry (loadReview wiped
// state.judgedNow/state.verdicts on the way out). The later call's own
// advanceToNextRecordAfterTask3Save (if it was itself a task3 judgement)
// still runs its own check against its own save, so the latest successful
// save still advances; (3) nobody has already navigated away with
// prev/next/n/p while the POST was in flight -- state.currentEntry is
// still the exact entry object this save was for (loadReview always
// installs a NEW entry object on every load, so an identity check is
// enough to catch this); (4) this isn't already the last record in the
// current filter -- there is nothing to advance to, and the toast alone
// says so.
async function advanceToNextRecordAfterTask3Save(savePromise, gen) {
  const savedEntry = state.currentEntry;
  // state.index moves synchronously when a navigation starts, while
  // state.currentEntry only changes once that review has loaded -- so a
  // double-pressed "3" whose second save resolves mid-load would pass the
  // entry check alone and skip a record. Checking both closes that window.
  const savedIndex = state.index;
  const ok = await savePromise;
  if (!ok) return;
  if (state.saveGen !== gen) return; // a later edit started -- let its own save decide
  if (state.currentEntry !== savedEntry || state.index !== savedIndex) return;
  if (state.index >= state.filtered.length - 1) {
    showStatus("保存しました（最後のレコードです）", "success");
    return;
  }
  const targetIndex = state.index + 1; // what navigate(1) is about to select
  try {
    await navigate(1);
  } catch (err) {
    // The save succeeded but loading the next record failed (e.g. GET
    // /api/review dropped) -- selectIndex already moved state.index and the
    // <select> to targetIndex before the fetch rejected, so a later "next"
    // would skip the record that never actually rendered. Restore only if
    // nothing else has navigated in the meantime (state.index/currentEntry
    // still show exactly what this failed attempt left behind); otherwise
    // leave the newer navigation alone.
    showStatus(
      "保存しました。次のレコードの読み込みに失敗しました: " + err.message,
      "error"
    );
    if (state.currentEntry === savedEntry && state.index === targetIndex) {
      state.index = savedIndex;
      document.getElementById("worklist-select").value = String(savedIndex);
    }
    return;
  }
  // Set AFTER navigate's loadReview has finished, not before: loadReview
  // -> renderReview unconditionally hides #save-status at the end of every
  // load (see renderReview), so a message set before navigating would
  // vanish the instant the new review finished loading.
  showStatus("保存しました → 次のレコード", "success");
}

// Mirrors eval/gold_review.py's verdict_state (the shared stale > partial >
// complete priority order that eval/audit_worklist.py's annotate_reviewed
// and eval/gold_review_report.py both call) -- but does NOT recompute
// per-task staleness from gold hashes the way the Python side does: the
// client has no current gold hash to compare against (the /api/review
// response's `gold` dict is display-only by design, so a gold row's hash
// never reaches the browser). Instead this trusts two facts about what the
// save that just succeeded actually did (see gold_review.merge_verdict,
// which post_verdict calls): every judged task WITH current gold was just
// re-stamped with that gold's hash (so it is fresh by construction), and
// every task NOT in `judgedTasks` was left byte-for-byte untouched, so
// whatever staleness it had before this save (if any) must carry over
// unchanged rather than being silently cleared.
//
// One exception, mirroring annotate_reviewed's `current_hash is None`
// branch: a judged task with NO gold at all right now (has_${task}_gold is
// false) can never be "fresh" -- merge_verdict still writes it with
// gold_hash="" (there's nothing to stamp it against), and the very next
// worklist read (annotate_reviewed) classifies that as stale_tasks[task] =
// "orphaned". Clearing staleness for it here would show "fresh" for one
// page view and then flip back to stale on the next load/refresh.
//
// This function mirrors only THREE of annotate_reviewed's four states --
// stale/partial/complete, never "unreviewed". It is unreachable here: the
// one caller (saveVerdicts) returns early whenever state.judgedNow is
// empty, and only calls this function AFTER a POST just succeeded for a
// non-empty judgedTasks -- so the loop below always adds at least one task
// to reviewedTasks before validationState is ever decided, i.e. this is a
// pure-ADDITION path that can only ever grow reviewedTasks, never empty it.
// The "unreviewed" state is reachable only from the OPPOSITE direction --
// deleting a review's last remaining judged task -- which is exactly why
// deleteVerdictTask below calls the separate
// recomputeValidationStateAfterDelete instead of this function.
function recomputeValidationState(entry, judgedTasks) {
  const reviewedTasks = new Set(entry.reviewed_tasks || []);
  const staleTasks = { ...(entry.stale_tasks || {}) };
  for (const task of judgedTasks) {
    reviewedTasks.add(task);
    if (entry[`has_${task}_gold`]) {
      delete staleTasks[task];
    } else {
      staleTasks[task] = "orphaned";
    }
  }
  const requiredTasks = ["task1", "task2", "task3"].filter((t) => entry[`has_${t}_gold`]);
  let validationState;
  if (Object.keys(staleTasks).length > 0) {
    validationState = "stale";
  } else if (requiredTasks.some((t) => !reviewedTasks.has(t))) {
    validationState = "partial";
  } else {
    validationState = "complete";
  }
  entry.reviewed_tasks = Array.from(reviewedTasks).sort();
  entry.stale_tasks = staleTasks;
  entry.validation_state = validationState;
  entry.reviewed = validationState === "complete";
}

// The mirror image of recomputeValidationState, for deleteVerdictTask: a
// DELETE removes one task's verdict entirely rather than adding/refreshing
// one, and CAN shrink reviewedTasks all the way to empty (e.g. the deleted
// task was this review's only judged task) -- the "unreviewed" state
// recomputeValidationState can provably never reach (see its own comment
// above). This keeps the exact same stale > partial > complete priority
// order as both recomputeValidationState and Python's
// eval.gold_review.verdict_state, with "unreviewed" checked first as its
// own fourth state -- the SAME overall four-state priority Python's
// eval.audit_worklist.annotate_reviewed decides (unreviewed is a fact about
// there being no judged tasks left at all, which that function's own
// `verdict is None or not verdict.verdicts` early return also treats as
// "unreviewed", ahead of ever calling verdict_state).
function recomputeValidationStateAfterDelete(entry, deletedTask) {
  const reviewedTasks = new Set(entry.reviewed_tasks || []);
  reviewedTasks.delete(deletedTask);
  const staleTasks = { ...(entry.stale_tasks || {}) };
  delete staleTasks[deletedTask]; // the deleted task can't be stale -- it's gone
  const requiredTasks = ["task1", "task2", "task3"].filter((t) => entry[`has_${t}_gold`]);
  let validationState;
  if (reviewedTasks.size === 0) {
    validationState = "unreviewed";
  } else if (Object.keys(staleTasks).length > 0) {
    validationState = "stale";
  } else if (requiredTasks.some((t) => !reviewedTasks.has(t))) {
    validationState = "partial";
  } else {
    validationState = "complete";
  }
  entry.reviewed_tasks = Array.from(reviewedTasks).sort();
  entry.stale_tasks = staleTasks;
  entry.validation_state = validationState;
  entry.reviewed = validationState === "complete";
}

// The orphaned-verdict escape hatch (server: DELETE /api/verdict/{pmcid}/
// {task}, review_app/app.py's delete_verdict_task). Only ever exposed by
// updateTaskCardUI for a task whose OWN staleness reason is "orphaned" --
// the server independently re-enforces the same rule with a 400 (a task
// whose gold still exists must be re-judged, never deleted), so this is
// belt-and-suspenders, not the only guard.
async function deleteVerdictTask(task) {
  const entry = state.currentEntry;
  if (!entry) return;
  // Destructive and, unlike a save, not something re-judging can undo by
  // itself (the deleted note/status is gone) -- confirm before firing.
  if (!confirm(`Task ${task} の判定を削除します。よろしいですか？`)) return;
  try {
    await fetchJSON(
      `/api/verdict/${encodeURIComponent(entry.pmcid)}/${encodeURIComponent(task)}`,
      { method: "DELETE" }
    );
    delete state.verdicts[task];
    state.judgedNow.delete(task);
    const card = document.querySelector(`.task-card[data-task="${task}"]`);
    card.querySelector('[data-role="note"]').value = ""; // nothing saved to show anymore
    const wasComplete = entry.validation_state === "complete";
    recomputeValidationStateAfterDelete(entry, task);
    trackCompletion(entry, wasComplete);
    updateTaskCardUI();
    renderChipRow();
    populateSelect();
    refreshProgress();
    showStatus("判定を削除しました", "success");
  } catch (err) {
    showStatus("削除失敗: " + err.message, "error");
  }
}

// Returns true only once the POST has actually succeeded; false for every
// other outcome (no current review, no reviewer name, a 409 gold-hash
// mismatch, or any other request failure). recordVerdict's Task 3 path
// (advanceToNextRecordAfterTask3Save, above) awaits this to decide whether
// it's safe to move to the next record -- it must never navigate away from
// a judgement that didn't actually get saved.
async function saveVerdicts() {
  const entry = state.currentEntry;
  if (!entry) {
    showStatus("保存失敗: 表示中のレビューがありません", "error");
    return false;
  }
  if (!state.judgedNow.size) return true; // nothing judged this session -- no-op
  // Last-line-of-defense only: every caller that adds to state.judgedNow
  // (recordVerdict, the note-blur handler) already calls
  // requireReviewerName() BEFORE doing so, so under normal use judgedNow
  // cannot be non-empty here without a reviewer name already present. Kept
  // anyway as the final guard right before the network round trip, mirroring
  // the server's own belt-and-suspenders check (post_verdict's reviewer
  // guard, review_app/app.py) -- state.verdicts/state.judgedNow are left
  // untouched if this somehow still fires, same as before.
  const reviewerName = requireReviewerName();
  if (!reviewerName) return false;
  const judgedTasks = Array.from(state.judgedNow);
  const body = {
    pmcid: entry.pmcid,
    tier: entry.tier,
    reviewer: reviewerName,
    // Only the task(s) judged THIS session -- never the whole of
    // state.verdicts (see the judgedNow field comment / merge_verdict).
    verdicts: judgedTasks.map((task) => ({
      task,
      status: state.verdicts[task].status,
      note: state.verdicts[task].note || "",
      // The DECLARATION post_verdict verifies against the CURRENT on-disk
      // gold hash before accepting anything (see state.goldHashes' own
      // comment) -- "" for a task with no gold at all right now, which the
      // server expects and treats the same as "no provenance to check".
      gold_hash: state.goldHashes[task] ?? "",
    })),
    overall_note: "",
    reviewed_at: "",
  };
  try {
    await fetchJSON(`/api/verdict/${encodeURIComponent(entry.pmcid)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const wasComplete = entry.validation_state === "complete";
    recomputeValidationState(entry, judgedTasks);
    trackCompletion(entry, wasComplete, true);
    updateTaskCardUI();
    renderChipRow();
    populateSelect();
    refreshProgress();
    showStatus("保存しました", "success");
    return true;
  } catch (err) {
    if (err.status === 409) {
      // post_verdict's all-or-nothing gold_hash check rejected the WHOLE
      // save and wrote NOTHING (review_app/app.py's post_verdict docstring)
      // -- the gold this save's judgements were declared against no longer
      // matches what's on disk (someone ran build-gold while this review
      // was open). The only correct recovery is to show the human the
      // CURRENT gold and have them re-judge it, not silently retry with
      // stale data -- reload the review from scratch, which re-fetches
      // gold/gold_hashes and resets state.verdicts/state.judgedNow (see
      // loadReview), so the judgement that just failed to save is gone and
      // must be re-entered against the fresh gold.
      //
      // Only do that if `entry` (captured at the top of this call, from
      // state.currentEntry at POST time) is STILL the review on screen.
      // The POST's round trip can outlive the user navigating to a
      // different review before this catch runs -- loadReview's own
      // `seq !== state.reviewSeq` guard protects an IN-FLIGHT fetch from
      // overwriting a NEWER one, but that guard fires from inside a load
      // that's already running; this is the opposite situation, deciding
      // whether to START a brand-new load at all. Without this check, a
      // 409 for a review the user already left would silently reload IT
      // and yank the screen back to a review nobody asked to see anymore
      // -- same "a stale operation for a no-longer-displayed review must
      // not surface" reasoning loadReview's own early returns apply, just
      // decided here instead because nothing inside loadReview can see it.
      if (state.currentEntry !== entry) return false;
      try {
        await loadReview(entry);
      } catch (reloadErr) {
        // The save already failed (409) and the RECOVERY reload also
        // failed (e.g. the network just dropped) -- this must never be
        // left as an unhandled promise rejection: saveVerdicts' callers
        // (recordVerdict, the note-blur handler) do not await it, so a
        // throw here would vanish silently with no message ever reaching
        // #save-status -- exactly the "human's judgement is lost with no
        // on-screen trace" class of bug the gold_hash feature exists to
        // prevent in the first place.
        showStatus(
          "gold が更新されたため保存できませんでした。読み込み直しにも失敗したので、ページを再読み込みしてください。",
          "error"
        );
        return false;
      }
      // Set AFTER the reload, not before: loadReview -> renderReview
      // unconditionally hides #save-status at the end of every load, so a
      // message set before the reload would vanish the instant it finished.
      showStatus(
        "gold が更新されたため保存できませんでした。読み込み直しました。もう一度判定してください。",
        "error"
      );
      return false;
    }
    // Any OTHER failure (network error, unrelated 4xx/5xx) leaves
    // state.judgedNow/state.verdicts untouched so the user can fix the
    // problem and retry the same save without re-judging.
    showStatus("保存失敗: " + err.message, "error");
    return false;
  }
}

// -------------------------------------------------------------------- events

document.getElementById("worklist-select").addEventListener("change", (e) => {
  selectIndex(parseInt(e.target.value, 10));
});
document.getElementById("prev-btn").addEventListener("click", () => navigate(-1));
document.getElementById("next-btn").addEventListener("click", () => navigate(1));

document.getElementById("next-incomplete-btn").addEventListener("click", navigateToNextIncomplete);
document.querySelectorAll("[data-progress-filter]").forEach((chip) => {
  chip.addEventListener("click", () => {
    filterSel.value = chip.dataset.progressFilter;
    filterSel.dispatchEvent(new Event("change"));
  });
});

const filterSel = document.getElementById("filter-select");
state.filter = sanitizeFilterValue(filterSel, state.filter, "needs_attention");
filterSel.value = state.filter;
filterSel.addEventListener("change", () => {
  state.filter = filterSel.value;
  state.index = 0;
  applyFilter();
  populateSelect();
  refreshProgress();
  if (!showFilteredList()) {
    state.currentReview = null;
    state.currentEntry = null;
    return;
  }
  selectIndex(0);
});

const reviewerInput = document.getElementById("reviewer-input");
reviewerInput.value = localStorage.getItem("cb-reviewer") || "";
reviewerInput.addEventListener("change", () => {
  localStorage.setItem("cb-reviewer", reviewerInput.value.trim());
});

document.querySelectorAll(".task-card").forEach((card) => {
  const task = card.dataset.task;
  card.addEventListener("click", () => setActiveTask(task));
  card.querySelectorAll(".decision-buttons .btn").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      setActiveTask(task);
      recordVerdict(task, btn.dataset.status);
    });
  });
  const note = card.querySelector('[data-role="note"]');
  note.addEventListener("blur", () => {
    const saved = state.verdicts[task];
    if (!saved) return; // no verdict yet -- a bare note with no decision is not a judgement
    // state.verdicts is restored WHOLESALE from the on-disk verdict file
    // purely for display (see loadReview) -- it is NOT evidence the human
    // touched anything this session. Without this check, merely clicking
    // into an already-judged task's note field to read it and then
    // clicking elsewhere (no edit at all) would still fire blur, add the
    // task to judgedNow, and POST it -- re-stamping that task's gold_hash/
    // reviewer/reviewed_at provenance as "just verified" even though no
    // human re-examined the gold. That is exactly the hole the gold_hash
    // provenance feature exists to close, so only an ACTUAL text change
    // counts as a (re-)judgement.
    if (note.value === (saved.note || "")) return;
    // Checked BEFORE mutating state -- same ordering rule as recordVerdict
    // (see requireReviewerName's own comment).
    if (!requireReviewerName()) return;
    saved.note = note.value;
    state.judgedNow.add(task);
    state.saveGen += 1;
    saveVerdicts();
  });
  note.addEventListener("focus", () => setActiveTask(task));
  const deleteBtn = card.querySelector('[data-role="delete-verdict"]');
  if (deleteBtn) {
    deleteBtn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      deleteVerdictTask(task);
    });
  }
});

document.addEventListener("keydown", (ev) => {
  const tag = ev.target.tagName;
  if (tag === "TEXTAREA" || tag === "SELECT" || tag === "INPUT") return;
  if (ev.key === "1") recordVerdict(state.activeTask, "ok");
  else if (ev.key === "2") recordVerdict(state.activeTask, "needs_fix");
  else if (ev.key === "3") recordVerdict(state.activeTask, "unsure");
  else if (ev.key === "n" || ev.key === "N") navigate(1);
  else if (ev.key === "p" || ev.key === "P") navigate(-1);
  else if ((ev.key === "m" || ev.key === "M") && !ev.altKey && !ev.ctrlKey && !ev.metaKey) navigateToNextIncomplete();
  // Modifier combos are left to the browser (Alt+← is history back).
  else if (ev.altKey || ev.ctrlKey || ev.metaKey || ev.shiftKey) return;
  else if (ev.key === "ArrowRight") { ev.preventDefault(); navigate(1); }
  else if (ev.key === "ArrowLeft") { ev.preventDefault(); navigate(-1); }
});

setInterval(refreshProgress, 60000);

loadWorklist().catch((err) => {
  const emptyState = document.getElementById("empty-state");
  emptyState.classList.remove("hidden");
  emptyState.textContent = "ワークリスト読み込みエラー: " + err.message;
});
