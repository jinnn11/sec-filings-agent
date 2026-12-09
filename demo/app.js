/* SEC Filings Agent replay. Plain JavaScript; reads data/*.json built from the saved
   run logs by scripts/build_demo_data.py. No model calls, no external requests. */
(() => {
  "use strict";

  const TYPE_NAMES = {
    lookup: "Lookup",
    yoy_pct: "YoY % change",
    two_quarter: "Two-quarter change",
    cross_company: "Cross-company",
    multi_quarter_sum: "Multi-quarter sum",
  };
  const FIELD_NAMES = { revenue: "Revenue", net_income: "Net income", eps_diluted: "Diluted EPS" };
  const MAIN = ["closed_book", "rag", "agent", "oracle"];
  const EXTRA = ["sonnet", "no_list", "no_list_no_filters"];
  const AGENTS = new Set(["agent", "sonnet", "no_list", "no_list_no_filters"]);
  const SHORT = { closed_book: "Closed book", rag: "RAG", agent: "Agent", oracle: "Oracle" };
  const MAX_TURNS = 14;
  const PAGE = 60;
  const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

  const RULE_LABELS = {
    "retrieval miss": {
      rag: "a release that holds the answer was not among the top 8 chunks",
      agent: "the agent never opened a release that holds the answer",
    },
    "no answer": {
      closed_book: "it declined to give a number",
      rag: "chunks from every release that holds the answer were in its context, but it gave no number",
      other: "it had every release that holds the answer, but gave no number",
    },
    "unit/scale slip": "right digits, wrong power of ten",
    "sign error": "right size, wrong sign",
    "wrong period": "the figure matches the same company's result for another period",
    "wrong line item": "a different figure for the right period, such as adjusted, non-GAAP or a segment",
    arithmetic: "within 5% of the right answer, so the inputs or the arithmetic were slightly off",
    "made-up number": "none of the checks explain the number",
  };
  const HAND_LABELS = {
    "wrong line item": "Wrong line item",
    "restated figure": "Restated figure",
    "rounding/arithmetic": "Rounding or arithmetic",
    "turn limit": "Turn limit",
    "ended without submitting": "Ended without submitting",
    "gave up": "Gave up",
    "data error": "Data error",
  };

  const ICON_OK = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M3.6 8.4l2.9 2.9 5.9-6.6"/></svg>';
  const ICON_BAD = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M4.6 4.6l6.8 6.8M11.4 4.6l-6.8 6.8"/></svg>';
  const ICON_EXT = '<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M7 3.5H3.5v9h9V9M9.5 3.5h3v3M12.5 3.5 7.5 8.5"/></svg>';

  const state = {
    index: null,
    runInfo: {},
    rows: [],
    byId: new Map(),
    filtered: [],
    shown: PAGE,
    type: "",
    query: "",
    ragWrong: false,
    current: null,
    traceOpen: false,
    shards: new Map(),
    traces: new Map(),
  };

  const $ = (sel, el = document) => el.querySelector(sel);
  const $$ = (sel, el = document) => Array.from(el.querySelectorAll(sel));
  const wide = window.matchMedia("(min-width: 980px)");

  // ---- formatting ------------------------------------------------------------------

  function esc(value) {
    return String(value ?? "").replace(/[&<>"']/g, (c) => (
      { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
    ));
  }

  function nf(x, minD, maxD) {
    return x.toLocaleString("en-US", { minimumFractionDigits: minD, maximumFractionDigits: maxD });
  }

  function count(n) {
    return n.toLocaleString("en-US");
  }

  function plural(n, word, many) {
    return `${count(n)} ${n === 1 ? word : many || word + "s"}`;
  }

  function pct(x, digits = 1) {
    return `${(x * 100).toFixed(digits)}%`;
  }

  /* A value in the question's unit: USD, USD/share or percent. */
  function fmtValue(v, unit) {
    if (v === null || v === undefined || !Number.isFinite(v)) return null;
    const sign = v < 0 ? "−" : "";
    const a = Math.abs(v);
    if (unit === "percent") return `${sign}${nf(a, 2, 2)}%`;
    if (unit === "USD/share") return `${sign}$${nf(a, 2, 4)}`;
    if (a >= 1e6) return `${sign}$${nf(a / 1e6, 0, 3)} million`;
    return `${sign}$${nf(a, 0, 2)}`;
  }

  function fmtTol(tol, unit) {
    if (unit === "percent") return `± ${nf(tol, 2, tol < 0.01 ? 4 : 2)} percentage points`;
    if (unit === "USD/share") return `± $${nf(tol, 2, 4)}`;
    if (tol >= 1e4) return `± $${nf(tol / 1e6, 0, 3)} million`;
    return `± $${nf(tol, 0, 0)}`;
  }

  function fmtCost(usd) {
    if (!usd) return "$0";
    return `$${usd >= 0.01 ? usd.toFixed(3) : usd.toPrecision(2)}`;
  }

  function fmtDate(s) {
    if (!s) return "";
    const [y, m, d] = s.split("-").map(Number);
    return `${MONTHS[m - 1]} ${d}, ${y}`;
  }

  function utc(s) {
    const [y, m, d] = s.split("-").map(Number);
    return Date.UTC(y, m - 1, d);
  }

  function periodLabel(ptype, start, end) {
    if (ptype === "quarter") return `quarter ended ${fmtDate(end)}`;
    if (ptype === "full_year") return `year ended ${fmtDate(end)}`;
    const months = Math.round(((utc(end) - utc(start)) / 864e5 + 1) / 30.44);
    const word = { 3: "three", 6: "six", 9: "nine", 12: "twelve" }[months] || String(months);
    return `${word} months ended ${fmtDate(end)}`;
  }

  function capitalize(s) {
    return s ? s.charAt(0).toUpperCase() + s.slice(1) : s;
  }

  function companyName(tk) {
    const c = state.index.companies[tk];
    return c ? c[0] : tk;
  }

  function edgarURL(acc, tk) {
    const c = state.index.companies[tk];
    if (!c || !c[1]) return null;
    return `https://www.sec.gov/Archives/edgar/data/${c[1]}/${acc.replace(/-/g, "")}/${acc}-index.htm`;
  }

  /* Escape, then set tool names in monospace. */
  function codeify(text) {
    return esc(text).replace(/\b(list_releases|search_releases|read_release|submit_answer)\b/g, "<code>$1</code>");
  }

  function icon(ok) {
    return `<span class="icon ${ok ? "icon-ok" : "icon-bad"}">${ok ? ICON_OK : ICON_BAD}</span>`;
  }

  // ---- data ------------------------------------------------------------------------

  async function getJSON(url) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    return res.json();
  }

  function shardName(i) {
    return String(Math.floor(i / state.index.shard_size)).padStart(2, "0");
  }

  function loadShard(i) {
    const name = shardName(i);
    if (!state.shards.has(name)) {
      const p = getJSON(`data/q/${name}.json`);
      p.catch(() => state.shards.delete(name));
      state.shards.set(name, p);
    }
    return state.shards.get(name);
  }

  function loadTraces(i) {
    const name = shardName(i);
    if (!state.traces.has(name)) {
      const p = getJSON(`data/t/${name}.json`);
      p.catch(() => state.traces.delete(name));
      state.traces.set(name, p);
    }
    return state.traces.get(name);
  }

  function prepare(index) {
    state.index = index;
    for (const r of index.runs) state.runInfo[r.key] = r;
    state.rows = index.questions.map(([id, t, tk, q, flags], i) => {
      const names = tk.map((x) => companyName(x).toLowerCase());
      return { id, i, type: index.types[t], tk, q, flags, names };
    });
    for (const r of state.rows) state.byId.set(r.id, r);
  }

  // ---- headline table --------------------------------------------------------------

  function renderResults() {
    const idx = state.index;
    const rows = idx.headline.map((key) => {
      const r = state.runInfo[key];
      const lo = Math.max(0, r.lo * 100);
      const hi = Math.min(100, r.hi * 100);
      const label = `${pct(r.acc)} correct, ${count(r.correct)} of ${count(r.questions)}; 95% interval ${pct(r.lo)} to ${pct(r.hi)}`;
      return `<tr class="${key === "agent" ? "is-main" : ""}">
        <th scope="row"><span class="sys-name">${esc(key === "sonnet" ? "Tool-calling agent (Sonnet 5.5)" : r.name)}</span><span class="sys-sub">${esc(r.brief)}</span></th>
        <td class="acc-cell" data-label="Accuracy">
          <div class="acc">
            <span class="acc-text"><span class="acc-v">${pct(r.acc)}</span><span class="acc-ci"><span class="ci-prefix">95% CI </span>${pct(r.lo)}–${pct(r.hi)}</span></span>
            <span class="meter" role="img" aria-label="${esc(label)}" title="${esc(label)}">
              <span class="meter-fill" style="width:${(r.acc * 100).toFixed(2)}%"></span>
              <span class="meter-ci" style="left:${lo.toFixed(2)}%;width:${Math.max(0, hi - lo).toFixed(2)}%"></span>
            </span>
          </div>
        </td>
        <td class="num" data-after="per 1,000 questions"><strong>$${r.usd_per_1k.toFixed(2)}</strong></td>
        <td class="num" data-after="median latency"><strong>${r.p50.toFixed(1)} s</strong><span class="latency-p95">p95 ${r.p95.toFixed(1)} s</span></td>
      </tr>`;
    }).join("");
    $("#results-table").innerHTML = `<table class="rtable">
      <caption class="visually-hidden">Accuracy with 95% confidence interval, cost per 1,000 questions and latency for each system</caption>
      <thead><tr><th scope="col">System</th><th scope="col">Accuracy (95% CI)</th><th scope="col" class="num">$ per 1,000 questions</th><th scope="col" class="num">Median latency</th></tr></thead>
      <tbody>${rows}</tbody></table>`;

    const s = idx.same_questions || {};
    const notes = [];
    const son = state.runInfo.sonnet;
    if (s.first_200 && son) {
      notes.push(`On the same first 200 questions, the Haiku 5.5 agent scored ${s.first_200.agent_haiku}/200 and Sonnet 5.5 ${son.correct}/200, at about ${Math.round(son.usd_per_1k / state.runInfo.agent.usd_per_1k)} times the cost.`);
    }
    const nl = state.runInfo.no_list;
    const nf2 = state.runInfo.no_list_no_filters;
    if (s.first_100 && nl && nf2) {
      notes.push(`Ablations on the first 100 questions: without <code>list_releases</code> ${nl.correct}/100, without <code>list_releases</code> or any search filter ${nf2.correct}/100, against ${s.first_100.agent_haiku}/100 for the full agent.`);
    }
    notes.push("The 95% intervals are Wilson intervals.");
    $("#results-note").innerHTML = notes.join(" ");
    if (idx.spend_total) {
      $("#footer-spend").textContent = `Total API spend for the project, smoke tests and ablations included: $${idx.spend_total.toFixed(2)}.`;
    }
  }

  // ---- list ------------------------------------------------------------------------

  function matches(row, query) {
    if (!query) return true;
    const upper = query.toUpperCase();
    const lower = query.toLowerCase();
    if (row.tk.includes(upper)) return true;
    if (/^[0-9a-f]{12}$/.test(lower) && row.id === lower) return true;
    if (query.length < 2) return false;
    if (row.tk.some((t) => t.startsWith(upper))) return true;
    return row.names.some((n) => n.startsWith(lower) || n.includes(" " + lower) || (lower.length >= 4 && n.includes(lower)));
  }

  function applyFilters({ keepShown = false } = {}) {
    const query = state.query.trim();
    state.filtered = state.rows.filter((r) =>
      (!state.type || r.type === state.type)
      && (!state.ragWrong || r.flags[1] === "0")
      && matches(r, query));
    if (!keepShown) state.shown = PAGE;
    renderList();
    renderSummary();
    renderNav();
  }

  function renderSummary() {
    const n = state.filtered.length;
    const el = $("#list-summary");
    if (!n) {
      el.innerHTML = "No questions match these filters.";
      return;
    }
    const parts = MAIN.map((key, j) => {
      const ok = state.filtered.reduce((s, r) => s + (r.flags[j] === "1" ? 1 : 0), 0);
      return `${SHORT[key]} <strong>${pct(ok / n)}</strong>`;
    });
    el.innerHTML = `<strong>${count(n)}</strong> of ${count(state.rows.length)} questions. Correct on these: ${parts.join(" · ")}`;
  }

  function rowHTML(r) {
    const current = r.id === state.current;
    const marks = MAIN.map((key, j) => {
      const ok = r.flags[j] === "1";
      return `<span class="mk">${icon(ok)}${SHORT[key]}<span class="visually-hidden"> ${ok ? "correct" : "wrong"},</span></span>`;
    }).join("");
    return `<li><a class="qrow${current ? " is-current" : ""}" href="#q=${r.id}" data-id="${r.id}"${current ? ' aria-current="true"' : ""}>
      <span class="qrow-meta"><span class="qnum">#${r.i + 1}</span><span class="tag">${TYPE_NAMES[r.type]}</span><span class="qtk">${esc(r.tk.join(" · "))}</span></span>
      <span class="qrow-text">${esc(r.q)}</span>
      <span class="qrow-marks">${marks}</span>
    </a></li>`;
  }

  function renderList() {
    const list = $("#qlist");
    if (!state.filtered.length) {
      list.innerHTML = '<li class="empty">Nothing here. Try another type or clear the search.</li>';
      return;
    }
    const visible = state.filtered.slice(0, state.shown);
    let html = visible.map(rowHTML).join("");
    const left = state.filtered.length - visible.length;
    if (left > 0) {
      html += `<li class="list-more"><button type="button" class="button button-small" id="more">Show ${Math.min(PAGE, left)} more (${count(left)} left)</button></li>`;
    }
    list.innerHTML = html;
    const more = $("#more");
    if (more) {
      more.addEventListener("click", () => {
        state.shown += PAGE;
        const top = list.scrollTop;
        renderList();
        list.scrollTop = top;
      });
    }
  }

  function markCurrent() {
    for (const a of $$("#qlist .qrow")) {
      const on = a.dataset.id === state.current;
      a.classList.toggle("is-current", on);
      if (on) a.setAttribute("aria-current", "true");
      else a.removeAttribute("aria-current");
    }
  }

  function revealRow(id) {
    const idx = state.filtered.findIndex((r) => r.id === id);
    if (idx < 0) return;
    if (idx >= state.shown) {
      state.shown = Math.ceil((idx + 1) / PAGE) * PAGE;
      renderList();
    }
    const el = $(`#qlist a[data-id="${id}"]`);
    if (!el) return;
    if (wide.matches) {
      const box = $("#qlist");
      const top = el.offsetTop;
      if (top < box.scrollTop || top + el.offsetHeight > box.scrollTop + box.clientHeight) {
        box.scrollTop = Math.max(0, top - box.clientHeight / 3);
      }
    } else {
      el.scrollIntoView({ block: "center" });
    }
  }

  // ---- detail ----------------------------------------------------------------------

  /* One release: ticker, period (linked to the filing on SEC EDGAR), gold mark, accession. */
  function releaseHTML(acc, shard, q) {
    const m = shard.releases[acc];
    const badge = q.ga.includes(acc)
      ? ' <span class="badge-gold" title="A release that holds the answer">gold</span>'
      : "";
    if (!m) return `<span class="rel"><span class="rel-acc">${esc(acc)}</span>${badge}</span>`;
    const [tk, end, filed, kind] = m;
    const what = `${kind === "K" ? "Annual/Q4 release, period ended" : "Period ended"} ${fmtDate(end)}`;
    const title = `${companyName(tk)} earnings release, filed ${fmtDate(filed)}`;
    const url = edgarURL(acc, tk);
    const label = url
      ? `<a class="rel-label" href="${esc(url)}" target="_blank" rel="noopener noreferrer" title="${esc(title)} (opens SEC EDGAR)">${esc(what)}${ICON_EXT}</a>`
      : `<span class="rel-label" title="${esc(title)}">${esc(what)}</span>`;
    return `<span class="rel"><span class="rel-tk">${esc(tk)}</span> ${label}${badge} <span class="rel-acc">${esc(acc)}</span></span>`;
  }

  function printedIn(acc, shard) {
    const m = shard.releases[acc];
    const url = m ? edgarURL(acc, m[0]) : null;
    const what = m ? `Printed in the earnings release filed ${fmtDate(m[2])}` : "Printed in release";
    const acct = `<span class="rel-acc">${esc(acc)}</span>`;
    if (!url) return `${esc(what)}${acct}`;
    return `${esc(what)}<a href="${esc(url)}" target="_blank" rel="noopener noreferrer" title="Open the filing on SEC EDGAR">${acct}${ICON_EXT}</a>`;
  }

  function sourceHTML(s, shard, q) {
    const m = /^(\d{10}-\d{2}-\d{6})(?:#\d+)?([\s\S]*)$/.exec(s);
    if (m) {
      const extra = m[2].trim().replace(/^[(–—:,;-]+\s*/, "").replace(/\)\s*$/, "").trim();
      return `<li>${releaseHTML(m[1], shard, q)}${extra ? `<span class="src-note">${esc(extra)}</span>` : ""}</li>`;
    }
    return `<li class="src-text">${esc(s)}</li>`;
  }

  function goldHTML(q, shard) {
    const baseUnit = q.field === "eps_diluted" ? "USD/share" : "USD";
    const inputs = q.in.map(([tk, field, ptype, start, end, value, acc]) => `
      <div class="input-row">
        <span class="input-what"><code>${esc(tk)}</code>${esc(FIELD_NAMES[field] || field)}, ${esc(periodLabel(ptype, start, end))}</span>
        <span class="input-value">${esc(fmtValue(value, baseUnit))}</span>
        <span class="input-rel">${printedIn(acc, shard)}</span>
      </div>`).join("");
    const v = q.in.map((x) => fmtValue(x[5], baseUnit));
    const gold = fmtValue(q.gold, q.unit);
    let formula = "";
    if (q.type === "yoy_pct") formula = `(${v[0]} ÷ ${v[1]} − 1) × 100 = ${gold}`;
    else if (q.type === "two_quarter") formula = `later − earlier: ${v[1]} − ${v[0]} = ${gold}`;
    else if (q.type === "cross_company") formula = `${q.in[0][0]} − ${q.in[1][0]}: ${v[0]} − ${v[1]} = ${gold}`;
    else if (q.type === "multi_quarter_sum") formula = `${v.join(" + ")} = ${gold}`;
    return `<section class="gold" aria-label="Gold answer">
      <span class="label">Gold answer, from XBRL</span>
      <div class="gold-top">
        <span class="gold-value">${esc(gold)}</span>
        <span class="gold-tol">graded correct within ${esc(fmtTol(q.tol, q.unit))}</span>
      </div>
      <div class="inputs">
        <span class="label">XBRL ${q.in.length === 1 ? "fact" : "facts"} and the release that prints ${q.in.length === 1 ? "it" : "each"}</span>
        ${inputs}
        ${formula ? `<p class="formula">${esc(formula)}</p>` : ""}
      </div>
    </section>`;
  }

  function whyHTML(key, rec) {
    if (rec.ok || rec.end) return "";
    if (key === "closed_book" && rec.err === "no answer") return "";
    if (rec.hand) {
      const [label, reason] = rec.hand;
      const text = /^a different line/i.test(reason)
        ? "took a defensible but different line from the one the XBRL tag uses (see its note)"
        : reason.replace(/\.\s*$/, "");
      return `<p class="why"><strong>${esc(HAND_LABELS[label] || capitalize(label))}</strong>: ${esc(text)}.<span class="why-src">read by hand</span></p>`;
    }
    if (!rec.err) return "";
    let text = RULE_LABELS[rec.err];
    if (text && typeof text === "object") {
      text = rec.err === "no answer"
        ? (text[key] || text.other)
        : (key === "rag" ? text.rag : text.agent);
    }
    return `<p class="why"><strong>${esc(capitalize(rec.err))}</strong>${text ? `: ${esc(text)}.` : ""}<span class="why-src">rule label</span></p>`;
  }

  function answerHTML(rec, q) {
    if (rec.end === "turn_limit") {
      return `<p class="ans-none">No answer: it used all ${MAX_TURNS} model turns without calling <code>submit_answer</code>.</p>`;
    }
    if (rec.end === "no_submit") {
      return '<p class="ans-none">No answer: it replied in plain text instead of calling <code>submit_answer</code>, which the harness counts as no answer.</p>';
    }
    const val = fmtValue(rec.p, q.unit);
    if (val === null) return '<p class="ans-none">No answer (it returned null).</p>';
    return `<p><span class="ans-value">${esc(val)}</span><span class="ans-raw">answer <code>${esc(String(rec.a))}</code>, scale <code>${esc(rec.sc)}</code></span></p>`;
  }

  function cardHTML(key, rec, q, shard) {
    const run = state.runInfo[key];
    const ok = rec.ok === 1;
    const rows = [];
    rows.push(["Answer", answerHTML(rec, q) + whyHTML(key, rec)]);
    if (rec.note) rows.push(["Model's note", `<p class="note">${esc(rec.note)}</p>`]);
    if (rec.src && rec.src.length) {
      const memo = key === "closed_book" ? '<p class="ctx-sum">Cited from memory; nothing was retrieved.</p>' : "";
      rows.push(["Cited", `${memo}<ul class="srcs">${rec.src.map((s) => sourceHTML(s, shard, q)).join("")}</ul>`]);
    }
    if (key === "rag" && rec.ctx) {
      const gold = q.ga.length === 1
        ? (rec.gs ? "including the gold release" : "but not the gold release")
        : `including ${rec.gs} of the ${q.ga.length} gold releases`;
      const sum = `${plural(rec.ctx.length, "release")} in the top 8 chunks, ${gold}`;
      rows.push(["In context", `<p class="ctx-sum">${esc(sum)}</p><ul class="srcs">${rec.ctx.map((a) => `<li>${releaseHTML(a, shard, q)}</li>`).join("")}</ul>`]);
    }
    const stats = [
      ["Cost", fmtCost(rec.usd)],
      ["Time", `${rec.sec.toFixed(1)} s`],
      ["Model calls", count(rec.llm)],
    ];
    if (AGENTS.has(key)) {
      stats.push(["Tool calls", count(rec.tools)]);
      stats.push(["Gold releases seen", `${rec.gs} of ${q.ga.length}`]);
    }
    stats.push(["Tokens", `${count(rec.tin)} in · ${count(rec.tout)} out`]);
    const trace = AGENTS.has(key) ? `
      <details class="trace" data-run="${key}"${key === "agent" && state.traceOpen ? " open" : ""}>
        <summary><svg class="chev" viewBox="0 0 16 16" aria-hidden="true" focusable="false"><path d="M6 3.5 10.5 8 6 12.5"/></svg><span class="trace-title">Step-by-step trace</span><span class="trace-count">${plural(rec.tools, "tool call")}, ${plural(rec.llm, "model turn")}</span></summary>
        <div class="trace-body"><p class="placeholder">Loading the trace&hellip;</p></div>
      </details>` : "";
    return `<article class="card" data-run="${key}">
      <header class="card-head">
        <div class="card-title">
          <h4>${codeify(run.name)}<span class="card-model">${esc(run.model)}</span></h4>
          <p class="card-about">${codeify(run.about)}</p>
        </div>
        <span class="verdict ${ok ? "verdict-ok" : "verdict-bad"}">${icon(ok)}${ok ? "Correct" : "Wrong"}</span>
      </header>
      <div class="card-body">
        ${rows.map(([k, v]) => `<div class="kv"><span class="kv-k">${k}</span><div class="kv-v">${v}</div></div>`).join("")}
        <dl class="stats">${stats.map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("")}</dl>
      </div>
      ${trace}
    </article>`;
  }

  function argsHTML(args) {
    const parts = Object.entries(args || {}).map(([k, v]) =>
      `<span class="arg"><span class="arg-k">${esc(k)}</span>=<span class="arg-v">${esc(JSON.stringify(v))}</span></span>`);
    return `(${parts.join(", ")})`;
  }

  function traceHTML(steps, rec, q, shard) {
    const items = steps.map(([tool, args, out], n) => {
      if (tool === "submit_answer") {
        const src = rec.src || [];
        const call = `(answer=${esc(String(rec.a))}, scale=${esc(JSON.stringify(rec.sc))}, sources=[${plural(src.length, "release")}], note=…)`;
        const val = fmtValue(rec.p, q.unit);
        return `<li class="step step-final"><span class="step-n">${n + 1}</span><div class="step-body">
          <div class="call"><code class="tool">submit_answer</code><code class="args">${call}</code></div>
          <div class="final">
            <p class="final-answer">Final answer: <strong>${esc(val === null ? "null (no number)" : val)}</strong></p>
            ${src.length ? `<ul class="srcs">${src.map((s) => sourceHTML(s, shard, q)).join("")}</ul>` : ""}
          </div>
        </div></li>`;
      }
      return `<li class="step"><span class="step-n">${n + 1}</span><div class="step-body">
        <div class="call"><code class="tool">${esc(tool)}</code><code class="args">${argsHTML(args)}</code></div>
        ${out ? `<pre class="out"><span class="out-label">Result</span>${esc(out)}</pre>` : ""}
      </div></li>`;
    }).join("");
    let end = "";
    if (rec.end === "turn_limit") end = `<p class="trace-end">Stopped after ${MAX_TURNS} model turns without calling <code>submit_answer</code>.</p>`;
    if (rec.end === "no_submit") end = '<p class="trace-end">The model then replied in plain text instead of calling <code>submit_answer</code>; the run ends with no answer.</p>';
    return `<ol class="steps">${items}</ol>${end}`;
  }

  async function fillTrace(details, q, shard) {
    const body = $(".trace-body", details);
    if (details.dataset.loading) return;
    details.dataset.loading = "1";
    try {
      const t = await loadTraces(q.i);
      const steps = ((t.traces || {})[q.id] || {})[details.dataset.run];
      if (!steps) throw new Error("missing trace");
      body.innerHTML = traceHTML(steps, q.runs[details.dataset.run], q, shard);
    } catch (err) {
      delete details.dataset.loading;
      body.innerHTML = '<p class="trace-error">The trace could not be loaded. Close and reopen it to try again.</p>';
    }
  }

  function renderNav() {
    const nav = $("#qnav");
    if (!nav || !state.current) return;
    const row = state.byId.get(state.current);
    const list = state.filtered.some((r) => r.id === state.current) ? state.filtered : state.rows;
    const k = list.findIndex((r) => r.id === state.current);
    const prev = list[k - 1];
    const next = list[k + 1];
    const scope = list === state.filtered && list.length < state.rows.length
      ? ` · ${count(k + 1)} of ${count(list.length)} shown`
      : "";
    nav.innerHTML = `
      <a class="button button-small back" href="#">← All questions</a>
      <span class="qnav-pos">Question ${count(row.i + 1)} of ${count(state.rows.length)}${scope}</span>
      <span class="qnav-buttons">
        <a class="button button-small" ${prev ? `href="#q=${prev.id}"` : 'aria-disabled="true"'} rel="prev">‹ Previous</a>
        <a class="button button-small" ${next ? `href="#q=${next.id}"` : 'aria-disabled="true"'} rel="next">Next ›</a>
      </span>`;
  }

  function renderDetail(q, shard) {
    const companies = q.tk.map((t) => `<span class="company"><code>${esc(t)}</code> ${esc(companyName(t))}</span>`).join("");
    const main = MAIN.filter((k) => q.runs[k]).map((k) => cardHTML(k, q.runs[k], q, shard)).join("");
    const extra = EXTRA.filter((k) => q.runs[k]);
    const extraHTML = extra.length ? `
      <div class="cards-head"><h3>Other runs on this question</h3><p>${q.i < 100 ? "The Sonnet 5.5 run covers the first 200 questions; the two ablations the first 100." : "The Sonnet 5.5 run covers the first 200 questions."}</p></div>
      <div class="cards">${extra.map((k) => cardHTML(k, q.runs[k], q, shard)).join("")}</div>` : "";
    const detail = $("#detail");
    detail.innerHTML = `
      <nav class="qnav" id="qnav" aria-label="Question navigation"></nav>
      <article class="question-card">
        <div class="qmeta"><span class="tag">${esc(TYPE_NAMES[q.type])}</span>${companies}<span class="qid" title="Question id">${esc(q.id)}</span></div>
        <h2 class="qtitle" id="qtitle" tabindex="-1">${esc(q.q)}</h2>
      </article>
      ${goldHTML(q, shard)}
      <div class="cards-head"><h3>What each system answered</h3><p>Claude Haiku 5.5 in all four</p></div>
      <div class="cards">${main}</div>
      ${extraHTML}`;
    renderNav();
    for (const d of $$("details.trace", detail)) {
      d.addEventListener("toggle", () => {
        if (d.dataset.run === "agent") state.traceOpen = d.open;  // kept while browsing
        if (d.open) fillTrace(d, q, shard);
      });
      if (d.open) fillTrace(d, q, shard);
    }
  }

  async function openQuestion(id, { scroll = false, focus = false } = {}) {
    const row = state.byId.get(id);
    if (!row) return;
    state.current = id;
    markCurrent();
    const detail = $("#detail");
    if (!state.shards.has(shardName(row.i))) {
      detail.innerHTML = `<p class="placeholder">Loading question ${count(row.i + 1)}&hellip;</p>`;
    }
    let shard;
    try {
      shard = await loadShard(row.i);
    } catch (err) {
      if (state.current === id) detail.innerHTML = '<p class="placeholder">This question could not be loaded. Please reload the page.</p>';
      return;
    }
    if (state.current !== id) return;
    const q = shard.questions[row.i - shard.from];
    renderDetail(q, shard);
    revealRow(id);
    if (scroll) {
      const top = detail.getBoundingClientRect().top;
      if (!wide.matches || top < 0 || top > window.innerHeight * 0.4 || scroll === "force") {
        window.scrollTo({ top: Math.max(0, window.scrollY + top - 16) });
      }
    }
    if (focus) $("#qtitle").focus({ preventScroll: true });
  }

  // ---- routing and controls --------------------------------------------------------

  function route(initial = false) {
    const params = new URLSearchParams(location.hash.replace(/^#/, ""));
    const id = params.get("q");
    if (params.get("trace") === "1") state.traceOpen = true;
    if (id && state.byId.has(id)) {
      document.body.classList.add("has-q");
      openQuestion(id, { scroll: initial ? "force" : true, focus: !initial && !wide.matches });
      return;
    }
    document.body.classList.remove("has-q");
    if (wide.matches && !state.current) {
      openQuestion(state.index.featured || state.rows[0].id);
    } else if (!wide.matches && state.current && !initial) {
      requestAnimationFrame(() => revealRow(state.current));
    }
  }

  function bindControls() {
    for (const chip of $$("#type-filter .chip")) {
      chip.addEventListener("click", () => {
        state.type = chip.dataset.type;
        for (const c of $$("#type-filter .chip")) c.setAttribute("aria-pressed", String(c === chip));
        applyFilters();
      });
    }
    let timer = 0;
    $("#search").addEventListener("input", (e) => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        state.query = e.target.value;
        applyFilters();
      }, 120);
    });
    const ragWrong = $("#rag-wrong");
    ragWrong.addEventListener("change", () => {
      state.ragWrong = ragWrong.checked;
      applyFilters();
    });
    $("#random").addEventListener("click", () => {
      const pool = state.filtered.length ? state.filtered : state.rows;
      let pick = pool[Math.floor(Math.random() * pool.length)];
      if (pool.length > 1 && pick.id === state.current) pick = pool[(pool.indexOf(pick) + 1) % pool.length];
      location.hash = `q=${pick.id}`;
    });
    $("#detail").addEventListener("click", (e) => {
      const back = e.target.closest("a.back");
      if (back) {
        e.preventDefault();
        location.hash = "";
      }
      const off = e.target.closest('a[aria-disabled="true"]');
      if (off) e.preventDefault();
    });
    wide.addEventListener("change", () => {
      if (wide.matches && !state.current) route();
    });
    window.addEventListener("hashchange", () => route());
  }

  async function init() {
    let index;
    try {
      index = await getJSON("data/index.json");
    } catch (err) {
      const msg = "The replay data could not be loaded. If you opened this file from disk, serve the folder over HTTP instead, for example <code>python3 -m http.server --directory demo</code>.";
      $("#results-table").innerHTML = `<p class="placeholder" style="padding:16px 18px">${msg}</p>`;
      $("#detail").innerHTML = "";
      $("#qlist").innerHTML = "";
      return;
    }
    prepare(index);
    renderResults();
    const ragWrong = state.rows.filter((r) => r.flags[1] === "0").length;
    $(".switch-label").textContent = `Only questions RAG got wrong (${count(ragWrong)})`;
    bindControls();
    applyFilters();
    route(true);
  }

  init();
})();
