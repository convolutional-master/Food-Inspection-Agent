/* Food Inspection Agent: front-end. Plain JavaScript, no libraries.
   All text from models, OCR and file names is inserted as text nodes, never as HTML. */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => [...root.querySelectorAll(sel)];

function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "style") el.style.cssText = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c.nodeType ? c : document.createTextNode(String(c)));
  }
  return el;
}

async function api(path, options) {
  const resp = await fetch(path, options);
  let data = null;
  try { data = await resp.json(); } catch (e) { /* not JSON */ }
  if (!resp.ok) throw new Error((data && data.error) || `Request failed (${resp.status})`);
  return data;
}

const pct = (v, digits = 0) => (v === null || v === undefined) ? "-" : `${(v * 100).toFixed(digits)}%`;
const VERDICT_CLASS = { "in date": "in-date", "expired": "expired", "needs human review": "review" };
const stamp = (verdict, small) => h("span", { class: `stamp ${VERDICT_CLASS[verdict] || "review"}${small ? " small" : ""}` }, verdict);

function when(iso) {
  const d = new Date(iso);
  return isNaN(d) ? iso : d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hour12: false });
}

/* ------------------------------------------------------------------ tabs */
const TABS = ["inspect", "history", "results", "failures"];
const loaders = { history: loadHistory, results: loadResults, failures: loadFailures };

function showTab() {
  // "#history/<id>" opens one saved inspection.
  const [name, id] = location.hash.slice(1).split("/");
  const tab = TABS.includes(name) ? name : "inspect";
  for (const t of TABS) $(`#view-${t}`).hidden = t !== tab;
  $$(".tabs a").forEach(a => a.classList.toggle("on", a.dataset.tab === tab));
  if (tab === "history" && id) loadHistory().then(() => openInspection(id, false)).catch(() => {});
  else if (loaders[tab]) loaders[tab]();
}
window.addEventListener("hashchange", showTab);

/* ------------------------------------------------------------------ status */
let ready = false;
async function pollStatus() {
  const box = $("#status"), text = $("#status-text");
  try {
    const s = await api("/api/status");
    ready = s.status === "ready";
    box.className = `status ${s.status}`;
    text.textContent = s.status === "ready" ? "Models ready"
      : s.status === "loading" ? "Loading models"
      : s.status === "view-only" ? "View only" : "Models failed to load";
    box.title = s.error || `Planner ${s.models.planner}; spoilage on ${s.spoilage_device}`;
    $("#limits").textContent = s.limits;
    if (s.today) $("#today").textContent = s.today;
  } catch (e) {
    ready = false;
    box.className = "status error";
    text.textContent = "Server not reachable";
  }
  setTimeout(pollStatus, ready ? 15000 : 3000);
}

/* ------------------------------------------------------------------ inspect form */
const files = { label: null, food: null };

function setFile(which, file) {
  const drop = $(`#drop-${which}`), img = $("img", drop);
  files[which] = file || null;
  if (img.src.startsWith("blob:")) URL.revokeObjectURL(img.src);
  if (file) { img.src = URL.createObjectURL(file); }
  img.hidden = !file;
  $(".drop-empty", drop).hidden = !!file;
  $(".clear", drop).hidden = !file;
  drop.classList.toggle("has", !!file);
  if (!file) $("input", drop).value = "";
  $("#go").disabled = !(files.label || files.food) || busy;
  $("#form-note").textContent = "";
}

function wireDrop(which) {
  const drop = $(`#drop-${which}`), input = $("input", drop);
  input.addEventListener("change", () => setFile(which, input.files[0]));
  $(".clear", drop).addEventListener("click", e => { e.preventDefault(); setFile(which, null); });
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", e => {
    const f = [...e.dataTransfer.files].find(x => x.type.startsWith("image/"));
    if (f) setFile(which, f); else $("#form-note").textContent = "That file is not an image.";
  });
}

let busy = false;
function setBusy(on) {
  busy = on;
  $("#go").disabled = on || !(files.label || files.food);
  $("#go").textContent = on ? "Inspecting..." : "Inspect";
  $$(".sample").forEach(b => b.disabled = on);
}

function showProgress(stage, checkSpoilage) {
  $("#result-empty").hidden = true;
  $("#report").hidden = true;
  $("#progress").hidden = false;
  const order = ["date", "food", "report"];
  const s = (stage || "").toLowerCase();
  const at = s.includes("food") || s.includes("spoilage") ? 1 : s.includes("report") ? 2 : s.includes("date") ? 0 : -1;
  $$(".steps li").forEach(li => {
    const i = order.indexOf(li.dataset.stage);
    li.className = i < at ? "done" : i === at ? "doing" : "";
    if (li.dataset.stage === "food" && !checkSpoilage) li.className = at > 1 ? "skip" : "skip";
  });
  $("#stage-text").textContent = stage || "";
}

async function runInspection(body, checkSpoilage) {
  setBusy(true);
  showProgress("Sending the photos", checkSpoilage);
  try {
    const { job } = await api("/api/inspect", { method: "POST", body });
    for (;;) {
      await new Promise(r => setTimeout(r, 900));
      const j = await api(`/api/jobs/${job}`);
      if (j.status === "error") throw new Error(j.error || "The inspection failed.");
      if (j.status === "done") {
        const record = await api(`/api/inspections/${j.inspection_id}`);
        $("#progress").hidden = true;
        const box = $("#report");
        box.replaceChildren(renderReport(record));
        box.hidden = false;
        refreshHistoryCount();
        break;
      }
      showProgress(`${j.stage} (${Math.round(j.elapsed)} s)`, checkSpoilage);
    }
  } catch (e) {
    $("#progress").hidden = true;
    const box = $("#report");
    box.replaceChildren(h("p", { class: "err" }, e.message));
    box.hidden = false;
  } finally {
    setBusy(false);
  }
}

$("#form").addEventListener("submit", e => {
  e.preventDefault();
  if (!files.label && !files.food) return;
  const body = new FormData();
  if (files.label) body.append("label", files.label);
  if (files.food) body.append("food", files.food);
  body.append("check_spoilage", $("#spoilage").checked);
  runInspection(body, $("#spoilage").checked);
});

async function loadSamples() {
  try {
    const list = await api("/api/samples");
    $("#samples").replaceChildren(...list.map(s => h("button", {
      type: "button", class: "sample", title: `Printed date ${s.label_answer}, checked against today`,
      onclick: () => {
        const body = new FormData();
        body.append("sample", s.id);
        body.append("check_spoilage", $("#spoilage").checked);
        runInspection(body, $("#spoilage").checked && !!s.food_url);
        $("#result").scrollIntoView({ behavior: "smooth", block: "nearest" });
      },
    },
      h("span", { class: "pair" },
        h("img", { src: s.label_url, alt: "label photo", loading: "lazy" }),
        s.food_url ? h("img", { src: s.food_url, alt: s.food_kind, loading: "lazy" }) : h("span", {}, "no food photo")),
      h("b", {}, s.title))));
  } catch (e) {
    $("#samples").replaceChildren(h("p", { class: "small-note" }, "Samples are not available."));
  }
}

/* ------------------------------------------------------------------ report */
function describeStep(st) {
  const a = st.args || {}, r = st.result || {};
  const names = {
    first_look: "First look at the whole photo", find_text: "Find text (OCR)", zoom: "Zoom on a text box",
    zoom_region: "Zoom on a region", rotate: "Rotate", enhance: "Enhance", read_date: "Specialist reader",
    reset: "Back to the whole photo", answer: "Answer",
  };
  let title = names[st.tool] || st.tool, out = "";
  if (st.tool === "first_look") out = r.reading ? `read "${r.reading}"` : "found no date";
  else if (st.tool === "find_text") {
    const boxes = r.boxes || [];
    const dates = boxes.filter(b => b.looks_like_date).map(b => b.text);
    out = `${boxes.length} text boxes` + (dates.length ? `; date-like: ${dates.slice(0, 4).join(", ")}` : "; none looks like a date");
  } else if (st.tool === "zoom") { title += ` (${a.margin || "normal"})`; out = r.error || `OCR text of the box: "${r.ocr_text_of_box}"`; }
  else if (st.tool === "zoom_region") { title += `: ${a.region}`; out = r.error || ""; }
  else if (st.tool === "rotate") { title += ` ${a.degrees} degrees`; out = r.error || ""; }
  else if (st.tool === "enhance") { title += `: ${a.mode}`; out = r.error || ""; }
  else if (st.tool === "read_date") out = r.error || `read "${r.reading}"`;
  else if (st.tool === "answer") out = `"${a.date_text || ""}"` + (a.reason ? `. ${a.reason}` : "");
  else if (st.tool === "(trim answer)") { title = "Trim to the date"; out = `"${r.from}" became "${r.to}"`; }
  else if (st.tool === "(code check)") { title = "Code check"; out = `"${r.from || "nothing"}" replaced by "${r.to}": ${r.why}`; }
  else if (st.tool === "(text reply)") { title = "Answer"; out = `"${r.date_text || ""}"`; }
  else out = r.error || "";
  return h("li", {}, h("span", {}, h("b", {}, title), out ? h("span", { class: "out" }, out) : null));
}

function shot(url, originalUrl, caption, keys) {
  if (!url) return null;
  const img = h("img", { src: url, alt: caption, loading: "lazy", onclick: () => openLightbox(img.src) });
  let marked = true;
  const toggle = originalUrl ? h("button", {
    type: "button", class: "toggle", onclick: () => {
      marked = !marked;
      img.src = marked ? url : originalUrl;
      toggle.textContent = marked ? "Show original" : "Show marks";
    },
  }, "Show original") : null;
  return h("figure", { class: "shot" }, img,
    h("figcaption", {}, caption,
      ...(keys || []).map(([color, name]) => h("span", { class: "key" }, h("i", { style: `background:${color}` }), name)),
      toggle));
}

// A run whose compare date is not the day it was made: only test scripts can do that.
function ranOn(r) { return (r.meta && r.meta.run_on) || (r.created || "").slice(0, 10); }
function isTestDate(r) { return !!r.compared_with && !!ranOn(r) && r.compared_with !== ranOn(r); }

function renderReport(r) {
  const root = h("div", {});
  const expected = r.meta && r.meta.expected_verdict;
  if (isTestDate(r)) root.append(h("div", { class: "test-banner" },
    h("b", {}, "Test run with a set date. "),
    `The printed date was compared with ${r.compared_with}, not with ${ranOn(r)}, the day it was run. The verdict below holds for that set date only.`));
  root.append(h("div", { class: "verdict-row" }, stamp(r.verdict),
    h("div", { class: "summary" },
      // The stamp already states the verdict, so the lead the code put in front is not repeated.
      (r.summary || "").replace(/^(In date|Expired|Needs human review)\.\s*/i, "") || r.reasons[0],
      expected ? h("div", { class: `check-line ${expected === r.verdict ? "ok" : "bad"}` },
        expected === r.verdict ? `Matches the expected verdict for this sample (${expected}).`
          : `Expected "${expected}" for this sample.`) : null)));

  root.append(h("h3", {}, "Why"), h("ul", { class: "why" },
    ...r.reasons.map(x => h("li", {}, x)), ...(r.notes || []).map(x => h("li", {}, x))));

  const share = r.spoiled_share;
  const looked = r.spoilage_checked || r.second_look_says_spoiled === true || r.second_look_says_spoiled === false;
  root.append(h("div", { class: "facts" },
    h("div", { class: "fact" }, h("span", {}, "Date as read"), h("b", {}, r.date_read || "none")),
    h("div", { class: "fact" }, h("span", {}, "Means"), h("b", {}, (r.date_readings && r.date_readings.length) ? r.date_readings.join(" or ") : "unclear")),
    h("div", { class: `fact${isTestDate(r) ? " warn" : ""}` }, h("span", {}, isTestDate(r) ? "Compared with (set date)" : "Compared with (day of the check)"), h("b", {}, r.compared_with)),
    h("div", { class: "fact" }, h("span", {}, "Reading confirmed"), h("b", {}, r.date_confident ? "yes" : "no")),
    h("div", { class: "fact" }, h("span", {}, "Visible spoilage"), h("b", {}, looked ? (r.spoilage_seen ? "seen" : "none seen") : "not checked")),
    r.spoilage_seen ? h("div", { class: "fact" }, h("span", {}, "Outlined share of food"), h("b", {}, !share ? "none outlined" : share >= 0.6 ? "unclear" : pct(share))) : null));
  if (r.second_look_saw && looked) root.append(h("p", { class: "small-note" }, `What the look at the food photo reported: ${r.second_look_saw}.`));

  const u = r.urls || {};
  const both = u.food_marked && u.label_marked;
  const shots = h("div", { class: "shots" },
    // With one photo, the single marked picture carries the date box and the spoilage marks.
    shot(u.label_marked, u.label || (u.food_marked ? null : u.food), both || !r.spoilage_checked ? "Label" : "Photo",
      [["var(--blue)", "date"], ...(!both && r.spoilage_checked ? [["#16a34a", "food"], ["#dc2626", "spoilage"]] : [])]),
    shot(u.food_marked, u.food, "Food", [["#16a34a", "food outline"], ["#dc2626", "spoilage"]]),
    (!u.food_marked && u.food && u.label) ? shot(u.food, null, "Food (nothing outlined)") : null);
  root.append(shots);

  if (r.date_steps && r.date_steps.length) {
    const sup = r.date_support || {};
    const agree = [["first_look_agrees", "first look"], ["ocr_agrees", "OCR"], ["reader_agrees", "specialist reader"]]
      .filter(([k]) => sup[k]).map(([, n]) => n);
    root.append(h("details", {}, h("summary", {}, `How the date was read (${r.date_steps.length} steps)`),
      h("ol", { class: "trace" }, ...r.date_steps.map(describeStep)),
      h("p", { class: "small-note" }, agree.length
        ? `Sources that gave the final date: ${agree.join(", ")}. The reading counts as confirmed when at least two agree.`
        : "No source confirmed the final date.")));
  }
  const secs = r.seconds || {};
  const total = Object.values(secs).reduce((a, b) => a + b, 0);
  root.append(h("p", { class: "small-note" },
    `Took ${total.toFixed(0)} s` + Object.entries(secs).map(([k, v]) => ` · ${k} ${v.toFixed(0)} s`).join("") +
    " · saved as ", h("a", { href: `#history/${r.id}` }, r.id)));
  root.append(h("p", { class: "small-note" }, r.limits));
  return root;
}

function openLightbox(src) { const lb = $("#lightbox"); $("img", lb).src = src; lb.hidden = false; }
$("#lightbox").addEventListener("click", () => { $("#lightbox").hidden = true; });
document.addEventListener("keydown", e => { if (e.key === "Escape") $("#lightbox").hidden = true; });

/* ------------------------------------------------------------------ history */
let historyFilter = "all";
async function refreshHistoryCount() {
  try { const list = await api("/api/inspections"); $("#history-count").textContent = list.filter(r => !isTestDate(r)).length || ""; return list; }
  catch (e) { return []; }
}

async function loadHistory() {
  const list = await refreshHistoryCount();
  const grid = $("#history"), detail = $("#history-detail");
  detail.hidden = true; grid.hidden = false; $("#history-filters").hidden = false;
  // Runs made with a set date are test runs. They are kept apart so that a verdict in the main
  // list always means "against the day it was checked".
  const real = list.filter(r => !isTestDate(r)), tests = list.filter(isTestDate);
  const kinds = ["all", "in date", "expired", "needs human review", ...(tests.length ? ["test runs"] : [])];
  if (!kinds.includes(historyFilter)) historyFilter = "all";
  const label = k => k === "all" ? `All (${real.length})` : k === "test runs" ? `Test runs with a set date (${tests.length})`
    : `${k[0].toUpperCase()}${k.slice(1)} (${real.filter(r => r.verdict === k).length})`;
  $("#history-filters").replaceChildren(...kinds.map(k => h("button", {
    type: "button", class: `chip${historyFilter === k ? " on" : ""}`,
    onclick: () => { historyFilter = k; loadHistory(); },
  }, label(k))));
  const shown = historyFilter === "test runs" ? tests : real.filter(r => historyFilter === "all" || r.verdict === historyFilter);
  if (!shown.length) {
    grid.replaceChildren(h("p", { class: "lede" }, real.length ? "Nothing with that verdict yet."
      : tests.length ? "No inspections against today's date yet. Run one from the Inspect tab." : "No inspections yet. Run one from the Inspect tab."));
    return;
  }
  grid.replaceChildren(...shown.map(r => {
    const thumb = (r.urls.food_marked || r.urls.label_marked || r.urls.label);
    const title = (r.meta && (r.meta.title || r.meta.label_name)) || "Uploaded photo";
    return h("button", { type: "button", class: "hcard", onclick: () => { location.hash = `history/${r.id}`; } },
      h("img", { src: thumb, alt: "", loading: "lazy" }),
      h("span", { class: "row" }, stamp(r.verdict, true), h("span", { class: "when" }, when(r.created))),
      h("span", { class: "title" }, title),
      isTestDate(r) ? h("span", { class: "testpill" }, `set date ${r.compared_with}`) : null,
      h("span", { class: "row" }, h("span", { class: "mono" }, r.date_read || "no date"),
        h("span", { class: "when" }, r.spoilage_seen ? "spoilage seen" : (r.spoilage_checked || r.second_look_says_spoiled === false) ? "no spoilage seen" : "")));
  }));
}

async function openInspection(id, scroll = true) {
  const detail = $("#history-detail");
  let record;
  try { record = await api(`/api/inspections/${id}`); }
  catch (e) { location.hash = "history"; return; }
  detail.replaceChildren(
    h("button", { type: "button", class: "back", onclick: () => { location.hash = "history"; } }, "Back to all inspections"),
    h("h2", {}, (record.meta && record.meta.title) || `Inspection ${record.id}`),
    renderReport(record),
    h("p", { class: "small-note" },
      h("a", { href: `/files/${record.id}/report.json`, target: "_blank", rel: "noopener" }, "Open the saved report (JSON)"),
      " · ",
      h("a", { href: "#history", onclick: async e => {
        e.preventDefault();
        if (!confirm("Delete this inspection and its photos?")) return;
        await api(`/api/inspections/${record.id}`, { method: "DELETE" });
        location.hash = "history";
      } }, "Delete")));
  $("#history").hidden = true;
  $("#history-filters").hidden = true;
  detail.hidden = false;
  if (scroll) detail.scrollIntoView({ behavior: "smooth", block: "start" });
}

/* ------------------------------------------------------------------ results */
function bars(rows, key) {
  return h("div", { class: "bars" }, ...rows.map(r => h("div", {
    class: `bar-row${r.key === "agent" ? " focus" : ""}${r.key === "llava_true_crop" ? " ceiling" : ""}`,
  },
    h("span", { class: "bar-label" }, r.name),
    h("div", { class: "track" }, h("div", { class: "fill", style: `width:${Math.max(0, r[key] * 100)}%` })),
    h("span", { class: "bar-val" }, pct(r[key])))));
}

function table(headers, rows) {
  return h("div", { class: "tablewrap" }, h("table", {},
    h("thead", {}, h("tr", {}, ...headers.map(([name, num]) => h("th", { class: num ? "num" : "" }, name)))),
    h("tbody", {}, ...rows.map(cells => h("tr", {}, ...cells.map((c, i) => h("td", { class: headers[i][1] ? "num" : "" }, c)))))));
}

async function loadResults() {
  const box = $("#results");
  let d;
  try { d = await api("/api/results"); } catch (e) { box.replaceChildren(h("p", { class: "err" }, e.message)); return; }
  const out = [];

  if (d.today_check) {
    const t = d.today_check, bad = t.real.wrongly_in_date + t.generated.wrongly_in_date;
    const days = n => n === 0 ? "today" : `${Math.abs(n)} day${Math.abs(n) === 1 ? "" : "s"} ${n < 0 ? "ago" : "ahead"}`;
    out.push(h("div", { class: "card block" },
      h("h3", {}, "Against today's date"),
      h("p", { class: "note" }, `Run on ${t.today} through this app with no compare date sent, exactly as the page does. A printed date before that day must never come back "in date".`),
      h("div", { class: "tiles" },
        h("div", { class: `tile ${bad === 0 ? "good" : "warn"}` }, h("b", {}, String(bad)), h("span", {}, `past dates wrongly called "in date" (of ${t.real.n + t.generated.n} checks)`)),
        h("div", { class: `tile ${t.real.as_expected === t.real.n ? "good" : "warn"}` }, h("b", {}, `${t.real.as_expected} / ${t.real.n}`), h("span", {}, "real label photos (all dates in the past) with the expected verdict")),
        h("div", { class: `tile ${t.generated.as_expected === t.generated.n ? "good" : "warn"}` }, h("b", {}, `${t.generated.as_expected} / ${t.generated.n}`), h("span", {}, "drawn labels dated around today with the expected verdict"))),
      h("h3", { style: "font-size:.95rem;margin:16px 0 6px" }, "Drawn labels dated around today"),
      h("p", { class: "small-note" }, "No real photo carries a future date, so these are drawn pictures of a label. The verdict must flip exactly at today."),
      table([["Printed date is"], ["Printed"], ["Read"], ["Expected"], ["Got"], [""]],
        t.generated.rows.map(r => [days(r.offset_days), r.printed, r.date_read || "none", r.expected, r.verdict || "error",
          h("span", { class: `pill ${r.verdict === r.expected ? "ok" : "no"}` }, r.verdict === r.expected ? "as expected" : "differs")])),
      h("details", {}, h("summary", {}, `The ${t.real.n} real label photos`),
        table([["Photo"], ["Printed"], ["Read"], ["Expected"], ["Got"], [""]],
          t.real.rows.map(r => [r.source, r.printed, r.date_read || "none", r.expected, r.verdict || "error",
            h("span", { class: `pill ${r.verdict === r.expected ? "ok" : "no"}` }, r.verdict === r.expected ? "as expected" : "differs")])))));
  }

  if (d.end_to_end) {
    const s = d.end_to_end.summary;
    out.push(h("div", { class: "card block" },
      h("h3", {}, "Every verdict rule, on real photos with set dates"),
      h("p", { class: "note" }, `${s.n} test cases run through this app: a real label photo and a real food photo. Real photos only carry past dates, so each case sets its own compare date (shown in the table) to cover both sides of every rule. The page itself never does this: it always compares with today. The expected verdict comes from the true printed date and the true condition of the food.`),
      h("div", { class: "tiles" },
        h("div", { class: `tile ${s.verdict_correct === s.n ? "good" : "warn"}` }, h("b", {}, `${s.verdict_correct} / ${s.n}`), h("span", {}, "verdicts as expected")),
        h("div", { class: "tile" }, h("b", {}, `${s.date_correct} / ${s.n}`), h("span", {}, "dates read correctly")),
        h("div", { class: "tile" }, h("b", {}, `${s.spoilage_correct} / ${s.spoilage_n}`), h("span", {}, "food photos judged correctly")),
        h("div", { class: "tile" }, h("b", {}, `${s.mean_seconds.toFixed(0)} s`), h("span", {}, "average per case"))),
      table([["Case"], ["Printed"], ["Read"], ["Set compare date"], ["Food photo"], ["Spoilage seen"], ["Expected"], ["Got"], [""]],
        d.end_to_end.cases.map(c => [c.title, c.label_answer, c.date_read || "none", c.compare_with || "", c.food_kind || "none",
          c.spoilage_seen === true ? "yes" : c.spoilage_seen === false ? "no" : "-", c.expected_verdict, c.verdict,
          h("span", { class: `pill ${c.ok ? "ok" : "no"}` }, c.ok ? "as expected" : "differs")]))));
  }

  if (d.date) {
    const agent = d.date.rows.find(r => r.key === "agent"), qwen = d.date.rows.find(r => r.key === "qwen_full"),
      llava = d.date.rows.find(r => r.key === "llava_full"), pipe = d.date.rows.find(r => r.key === "fixed_pipeline");
    let take = "";
    if (agent && llava) {
      take = `The agent gives the right calendar date on ${pct(agent.same_date)} of photos, against ${pct(llava.same_date)} for LLaVA alone`;
      if (pipe) take += ` and ${pct(pipe.same_date)} for the fixed pipeline`;
      take += ".";
      if (qwen) {
        const cmp = agent.same_date > qwen.same_date ? "below the agent" : agent.same_date < qwen.same_date ? "above the agent" : "the same";
        take += ` Qwen3-VL alone, with no tools, reaches ${pct(qwen.same_date)} (${cmp}), so the planner's own reading does most of the work. What the agent adds is the check: it marks a reading as confirmed only when two sources agree, and shows where the date is.`;
      }
    }
    out.push(h("div", { class: "card block" },
      h("h3", {}, "Reading the date"),
      h("p", { class: "note" }, `${d.date.n} full product photos from the ExpDate real test set, the same photos for every method. No model was trained on them, but the agent's rules were adjusted while looking at these ${d.date.n}, so the further photos below are the fairer check.`),
      take ? h("p", { class: "takeaway" }, take) : null,
      h("h3", { style: "font-size:.95rem;margin:10px 0 8px" }, "Right calendar date"),
      bars(d.date.rows, "same_date"),
      h("h3", { style: "font-size:.95rem;margin:18px 0 8px" }, "Exact text as printed"),
      bars(d.date.rows, "exact"),
      h("details", {}, h("summary", {}, "All numbers"),
        table([["Method"], ["Exact text", true], ["Same date", true], ["Digits", true], ["Seconds per photo", true]],
          d.date.rows.map(r => [r.name, pct(r.exact), pct(r.same_date), pct(r.digits), r.sec_per_photo.toFixed(1)])),
        d.date.agent ? h("p", { class: "small-note" },
          `The agent used ${d.date.agent.mean_steps.toFixed(1)} tool calls per photo.`) : null)));
    if (d.date.agent) {
      const a = d.date.agent, f = d.date.fresh, card = out[out.length - 1];
      const tiles = h("div", { class: "tiles", style: "margin-top:18px" },
        h("div", { class: "tile" }, h("b", {}, pct(a.confident_share)), h("span", {}, `of readings marked confirmed (${d.date.n} photos)`)),
        h("div", { class: `tile ${a.same_date_when_confident >= 0.99 ? "good" : "warn"}` }, h("b", {}, pct(a.same_date_when_confident)), h("span", {}, "of confirmed readings gave the right date")));
      if (f) tiles.append(
        h("div", { class: "tile" }, h("b", {}, pct(f.same_date)), h("span", {}, `right date on ${f.n} further photos, never seen while building`)),
        h("div", { class: `tile ${f.same_date_when_confident >= 0.99 ? "good" : "warn"}` }, h("b", {}, pct(f.same_date_when_confident)), h("span", {}, `of confirmed readings right on those (${pct(f.confident_share)} confirmed)`)));
      card.insertBefore(tiles, card.querySelector("details"));
      const nConf = f ? Math.round(f.confident_share * f.n) : 0, nWrong = f ? Math.round((1 - f.same_date_when_confident) * nConf) : 0;
      card.insertBefore(h("p", { class: "small-note" }, "Unconfirmed readings are never trusted: the verdict sends them to a person."
        + (nWrong ? ` A confirmed reading can still be wrong: ${nWrong} of ${nConf} was on the further photos.` : "")), card.querySelector("details"));
    }
  }

  if (d.spoilage) {
    const o = d.spoilage.overall, iou = o.all_with_masks.iou, c = d.spoilage.combined;
    const used = c ? ({ second_look: "second_look", either: "either", outline: "masks" })[c.rule_used] : null;
    const flag = c ? c.overall[used] : o.all;
    const card = h("div", { class: "card block" },
      h("h3", {}, "Visible spoilage"),
      h("p", { class: "note" }, `No training. Grounding DINO boxes possible spoiled areas and SAM outlines them. The planner answers one yes/no question about the whole photo, and that answer decides whether spoilage counts as seen; the outlines show where. ${o.all.n} held-out test photos; every setting and the rule were chosen on separate development photos.`),
      h("div", { class: "tiles" },
        h("div", { class: `tile ${iou >= 0.5 ? "good" : "warn"}` }, h("b", {}, iou.toFixed(2)), h("span", {}, `outline overlap (IoU) on ${o.all_with_masks.n} spoiled photos; the plan's bar is 0.50`)),
        h("div", { class: "tile" }, h("b", {}, pct(flag.found)), h("span", {}, "of spoiled photos sent to a person")),
        h("div", { class: "tile" }, h("b", {}, pct(flag.false_alarm)), h("span", {}, "of clean photos sent to a person by mistake"))));
    if (c) {
      const cell = t => (t.found === null ? "-" : pct(t.found)) + " / " + (t.false_alarm === null ? "-" : pct(t.false_alarm));
      card.append(h("h3", { style: "font-size:.95rem;margin:6px 0 8px" }, "Spoiled photos flagged / clean photos flagged by mistake"),
        table([["Photos"], ["Spoiled", true], ["Clean", true], ...[["masks", "Outlines alone"], ["second_look", "Yes/no look alone"], ["either", "Either"], ["both", "Both"]]
          .map(([k, name]) => [name + (k === used ? " (used)" : ""), true])],
          [...Object.entries(c.kinds), ["All test photos", c.overall]].map(([g, t]) =>
            [g, t.n_spoiled, t.n_clean, cell(t.masks), cell(t.second_look), cell(t.either), cell(t.both)])),
        h("p", { class: "small-note" }, `Errors over all ${c.n} photos (missed spoiled plus false alarms): outlines alone ${c.overall.masks.errors}, yes/no look alone ${c.overall.second_look.errors}, either ${c.overall.either.errors}, both ${c.overall.both.errors}.`));
    }
    card.append(h("details", {}, h("summary", {}, "Outlines by group"),
      table([["Photos"], ["Count", true], ["Outline IoU", true], ["Flagged", true], ["False alarms", true]],
        Object.entries(d.spoilage.groups).map(([g, t]) => [g, t.n, t.iou === null ? "-" : t.iou.toFixed(2),
          t.found === null ? "-" : pct(t.found), t.false_alarm === null ? "-" : pct(t.false_alarm)]))));
    out.push(card);
  }

  if (d.challenger && (d.challenger.spoilage_dev || d.challenger.dates)) {
    const ch = d.challenger, card = h("div", { class: "card block" },
      h("h3", {}, "A second model as challenger: measured, not used"),
      h("p", { class: "note" }, `${ch.model} was asked the same questions offline. The plan keeps it only if it reduces errors. It does not, and it does not fit on the GPU next to the other two models, so the app does not use it.`));
    if (ch.spoilage_dev) {
      card.append(h("h3", { style: "font-size:.95rem;margin:14px 0 6px" }, `Spoilage yes/no, ${ch.spoilage_dev.n} development photos`),
        table([["Who decides"], ["Spoiled found", true], ["Clean flagged", true], ["Errors", true]],
          Object.entries(ch.spoilage_dev.ways).map(([name, t]) => [name[0].toUpperCase() + name.slice(1), pct(t.found), pct(t.false_alarm), String(t.errors)])));
    }
    for (const [key, label] of [["dates", "the 50 photos used while building"], ["dates_fresh", "the 100 further photos"]]) {
      const t = ch[key];
      if (!t) continue;
      card.append(h("h3", { style: "font-size:.95rem;margin:18px 0 6px" }, `Dates, ${label}`),
        h("p", { class: "small-note" }, `The challenger alone gives the right date on ${pct(t.challenger_alone.same_date)}.`),
        table([["Rule for a confirmed reading"], ["Confirmed", true], ["Confirmed but wrong", true], ["Sent to a person", true]],
          Object.entries(t.ways).map(([name, w]) => [name[0].toUpperCase() + name.slice(1), pct(w.confirmed_share), String(w.confirmed_and_wrong), String(w.sent_to_a_person)])));
    }
    out.push(card);
  }

  if (d.fit) {
    out.push(h("div", { class: "card block" },
      h("h3", {}, "GPU memory"),
      h("p", {}, `${d.fit.gpu}: Qwen3-VL and LLaVA loaded together peak at ${d.fit.peak_gb} GB of ${d.fit.total_gb} GB, leaving ${d.fit.headroom_gb} GB, when LLaVA reads one image at a time.`)));
  }
  if (!out.length) out.push(h("p", { class: "lede" }, "No results yet. Run the scripts in the scripts folder."));
  box.replaceChildren(...out);
}

/* ------------------------------------------------------------------ failures */
async function loadFailures() {
  const box = $("#failures");
  let d;
  try { d = await api("/api/failures"); } catch (e) { box.replaceChildren(h("p", { class: "err" }, e.message)); return; }
  const out = [];
  const dateCard = h("div", { class: "card block" }, h("h3", {}, "Dates the agent did not copy exactly"),
    h("p", { class: "note" }, d.date_n ? `${d.date.length} of ${d.date_n} test photos.` : "No date results yet."));
  for (const f of d.date) {
    const img = h("img", { src: f.url, alt: f.source, loading: "lazy", onclick: () => openLightbox(f.url) });
    dateCard.append(h("div", { class: "fail" }, img, h("div", {},
      h("p", {}, h("b", {}, f.source), " ", h("span", { class: `pill ${f.same_date ? "ok" : "no"}` }, f.same_date ? "same date, different text" : "wrong date"),
        f.group ? h("span", { class: "small-note" }, `  from ${f.group}`) : null),
      h("p", {}, "Printed ", h("code", {}, f.answer), ", answered ", h("code", {}, f.pred || "(nothing)")),
      h("p", {}, `First look: ${f.first_look || "none"}. Specialist reader: ${f.readings.join(", ") || "not used"}. Date-like text found by OCR: ${f.ocr_dates.join(", ") || "none"}.`),
      h("p", {}, `Tools: ${f.tools.join(" > ")}`),
      h("p", {}, `Marked as confirmed: ${f.confident ? "yes" : "no"}`))));
  }
  out.push(dateCard);
  out.push(h("div", { class: "card block" }, h("h3", {}, "Spoilage masks on test photos"),
    h("p", { class: "note" }, "Red is what the method marked as spoiled. The white line is the true spoiled area. The green line is the food outline it found."),
    d.spoilage.length ? h("div", { class: "gallery" }, ...d.spoilage.map(s => h("figure", {},
      h("img", { src: s.url, alt: s.name, loading: "lazy", onclick: () => openLightbox(s.url) }),
      h("figcaption", {}, s.name)))) : h("p", { class: "small-note" }, "No marked-up test photos yet.")));
  box.replaceChildren(...out);
}

/* ------------------------------------------------------------------ start */
wireDrop("label");
wireDrop("food");
showTab();
pollStatus();
loadSamples();
refreshHistoryCount();
