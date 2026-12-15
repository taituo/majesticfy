import { loadLexicon, classify, byCategory, detectLang, splitSentences, missingAnchors } from "./classifier.js";

const TRANSFORMERS = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2";
const ENC_MODEL = "Xenova/multilingual-e5-small";
const JEV_URL = "https://api.typesafe.ai/v1/systemone";
const MAX_SLOP = 15;
// Cosine threshold for "meaning kept" with e5. A starting point, not yet
// calibrated (see ROADMAP item 3), so the check is advisory here.
const E5_MEANING = 0.82;

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const store = {
  get(k) { try { return localStorage.getItem(k); } catch { return null; } },
  set(k, v) { try { v == null ? localStorage.removeItem(k) : localStorage.setItem(k, v); } catch { /* storage unavailable */ } },
};

const state = { lex: null, seed: [], ins: null, jevQ: null, voice: "majestic", enc: null, seedEmb: null, jevLast: null, engine: "api" };

async function getJSON(p) { const r = await fetch(p); if (!r.ok) throw new Error(`${p}: HTTP ${r.status}`); return r.json(); }

async function boot() {
  const [en, fi, seedTxt, ins, jevQ] = await Promise.all([
    getJSON("lexicon/en.json"), getJSON("lexicon/fi.json"),
    fetch("data/seed.jsonl").then(r => r.text()), getJSON("instructions.json"), getJSON("jev.json"),
  ]);
  state.lex = [loadLexicon(en), loadLexicon(fi)];
  state.seed = seedTxt.split("\n").filter(Boolean).map(l => JSON.parse(l));
  state.ins = ins; state.jevQ = jevQ;
  if (store.get("mj-remember") === "1") {
    $("remember").checked = true;
    $("aKey").value = store.get("mj-akey") || "";
    $("tKey").value = store.get("mj-tkey") || "";
  }
  const draft = store.get("mj-draft");
  if (draft) { $("inp").value = draft; $("sampleNote").hidden = true; }
  renderVoices(); setVoice(store.get("mj-voice") || "majestic");
  analyse();
}

/* ---------- judge 1: lexicon ---------- */

function renderReport(r) {
  let html = "", p = 0;
  for (const h of r.hits) {
    html += esc(r.text.slice(p, h.start)) + `<mark${h.category === "art" ? ' class="art"' : ""} title="${esc(h.name)}">${esc(r.text.slice(h.start, h.end))}</mark>`;
    p = h.end;
  }
  $("marked").innerHTML = (html + esc(r.text.slice(p))) || '<span class="note">Nothing to mark yet.</span>';
  $("slopN").textContent = r.slop;
  $("slopBar").style.width = r.slop + "%";
  $("artN").textContent = "ART " + r.art;
  $("langTag").textContent = "LANG " + r.lang.toUpperCase();
  const cats = byCategory(r);
  $("cats").innerHTML = Object.values(cats).map(list => `<div class="f"><h3>${esc(list[0].name)}<i>${list.length}</i></h3><p>${esc(list[0].why)}</p><div class="chips">${
    list.map(h => `<span class="chip${h.measured ? " m" : ""}">${esc(h.text)}</span>`).join("")}</div></div>`).join("")
    || '<p class="empty">No slop found. If the art count is low, give each instruction a number or a "done when".</p>';
}

function lamp(id, cls, label, detail) {
  const l = $("l" + id);
  l.className = "lamp " + cls; l.textContent = label;
  if (detail !== undefined) $("d" + id).textContent = detail;
}

const votes = { 1: null, 2: null, 3: null };

function consensus() {
  const ran = Object.values(votes).filter(v => v);
  if (!ran.length) { $("cons").textContent = "·"; return; }
  const slop = ran.filter(v => v === "slop").length;
  const word = slop * 2 > ran.length ? "SLOP" : slop * 2 === ran.length ? "SPLIT" : "CLEAN";
  $("cons").textContent = `${slop} OF ${ran.length} JUDGE${ran.length > 1 ? "S" : ""}: SLOP · VERDICT ${word}` + (ran.length < 3 ? ` · ${3 - ran.length} NOT RUN` : "");
}

let timer = null;
function analyse() {
  const text = $("inp").value;
  const r = classify(text, state.lex);
  renderReport(r);
  votes[1] = text.trim() ? (r.slop >= 30 ? "slop" : "clean") : null;
  lamp(1, votes[1] || "", votes[1] ? votes[1].toUpperCase() : "·", `Rule score ${r.slop}/100, ${r.hits.length - r.art} hits.`);
  votes[3] = null;
  if (state.jevLast !== text) lamp(3, $("tKey").value ? "wait" : "", $("tKey").value ? "STANDBY" : "NO KEY", "TypeSafe judge, blind to the rewriter.");
  consensus();
  clearTimeout(timer);
  if (state.enc) timer = setTimeout(() => encoderJudge(text), 400);
  store.set("mj-draft", text);
}

/* ---------- judge 2: multilingual encoder ---------- */

async function embed(texts) {
  const out = await state.enc(texts.map(t => "query: " + t), { pooling: "mean", normalize: true });
  return out.tolist();
}
const dot = (a, b) => a.reduce((s, x, i) => s + x * b[i], 0);

async function loadEncoder() {
  const btn = $("encBtn");
  btn.disabled = true;
  lamp(2, "wait", "LOADING", "Downloading the model…");
  try {
    const { pipeline } = await import(TRANSFORMERS);
    const seen = {};
    state.enc = await pipeline("feature-extraction", ENC_MODEL, {
      dtype: "q8",
      progress_callback: p => {
        if (p.status === "progress" && p.total) {
          seen[p.file] = [p.loaded, p.total];
          const [l, t] = Object.values(seen).reduce((a, [x, y]) => [a[0] + x, a[1] + y], [0, 0]);
          $("encNote").textContent = `Downloading ${(l / 1e6).toFixed(1)} of ${(t / 1e6).toFixed(1)} MB`;
        }
      },
    });
    $("encNote").textContent = "Embedding the labelled seed sentences…";
    state.seedEmb = await embed(state.seed.map(s => s.text));
    $("encNote").textContent = `Encoder ready: ${ENC_MODEL}, compared against ${state.seed.length} labelled sentences.`;
    btn.textContent = "Encoder loaded";
    encoderJudge($("inp").value);
  } catch (e) {
    state.enc = null;
    btn.disabled = false;
    lamp(2, "", "ERROR", "Could not load the model.");
    $("encNote").textContent = "Encoder failed to load: " + (e && e.message ? e.message : e);
  }
}

// Each sentence is labelled by its 7 nearest labelled sentences, weighted by
// similarity. The prompt's value is the mean over its sentences.
async function encoderJudge(text) {
  const sents = splitSentences(text);
  if (!sents.length) { votes[2] = null; lamp(2, "", "·", "Nothing to judge."); consensus(); return; }
  const em = await embed(sents);
  if ($("inp").value !== text) return;
  const ps = em.map(v => {
    const near = state.seedEmb.map((s, i) => [dot(v, s), state.seed[i].label]).sort((a, b) => b[0] - a[0]).slice(0, 7);
    const w = near.reduce((a, [s]) => a + Math.max(s, 0), 0) || 1;
    return near.reduce((a, [s, lab]) => a + (lab === "slop" ? Math.max(s, 0) : 0), 0) / w;
  });
  const p = ps.reduce((a, b) => a + b, 0) / ps.length;
  votes[2] = p >= 0.5 ? "slop" : "clean";
  lamp(2, votes[2], votes[2].toUpperCase(), `Mean p(slop) ${p.toFixed(2)} over ${ps.length} sentence${ps.length > 1 ? "s" : ""}.`);
  consensus();
}

/* ---------- judge 3: Jev ---------- */

async function jev(stateObj, questions) {
  const key = $("tKey").value.trim();
  if (!key) throw new Error("Add a TypeSafe API key to ask Jev.");
  let r;
  try {
    r = await fetch(JEV_URL, { method: "POST", headers: { "Content-Type": "application/json", "Authorization": "Bearer " + key },
      body: JSON.stringify({ model: state.jevQ.model, state: stateObj, questions }) });
  } catch {
    throw new Error("The browser blocked the call to TypeSafe (likely CORS). Run Jev from the CLI: majesticfy score --jev live.");
  }
  if (!r.ok) throw new Error(`TypeSafe returned HTTP ${r.status}.`);
  return (await r.json()).answers;
}

async function askJev() {
  const text = $("inp").value;
  lamp(3, "wait", "ASKING", "Waiting for Jev…");
  try {
    const a = await jev({ prompt: text }, state.jevQ.prompt);
    const depth = a.depth.score;
    votes[3] = depth < 1.5 ? "slop" : "clean";
    state.jevLast = text;
    lamp(3, votes[3], votes[3].toUpperCase(),
      `Depth ${depth.toFixed(2)}/3 · finish line ${(a.finish_line.noul * 100).toFixed(0)}% · outside check ${(a.outside_check.noul * 100).toFixed(0)}%`);
  } catch (e) {
    votes[3] = null;
    lamp(3, "", "NOT RUN", e.message);
  }
  consensus();
}

/* ---------- rewrite ---------- */

function renderVoices() {
  $("voices").innerHTML = Object.keys(state.ins.voices).map(v => `<button type="button" data-v="${esc(v)}">${esc(v[0].toUpperCase() + v.slice(1))}</button>`).join("");
  for (const b of $("voices").querySelectorAll("button")) b.addEventListener("click", () => setVoice(b.dataset.v));
}
function setVoice(v) {
  if (!state.ins.voices[v]) v = "majestic";
  state.voice = v; store.set("mj-voice", v);
  for (const b of $("voices").querySelectorAll("button")) b.classList.toggle("on", b.dataset.v === v);
  $("vdesc").textContent = state.ins.voices[v];
}

function instructions(text, feedback) {
  const lang = detectLang(text);
  let s = state.ins.templates[`${state.voice}:${lang}`].replace("@@TEXT@@", text);
  if (feedback && feedback.length) {
    s = s.replace("\nReturn JSON only", "\nA previous rewrite failed these checks. Fix them:\n" + feedback.map(f => "- " + f).join("\n") + "\n\nReturn JSON only");
  }
  return s;
}

function parseReply(raw) {
  const m = raw.match(/\{[\s\S]*\}/);
  if (m) {
    try { const d = JSON.parse(m[0]); if (String(d.prompt || "").trim()) return d; } catch { /* fall through to plain text */ }
  }
  if (raw.trim()) return { prompt: raw.trim(), changes: [], outside_check: "" };
  throw new Error("The reply is empty.");
}

async function claude(ins) {
  const key = $("aKey").value.trim();
  if (!key) throw new Error("Add an Anthropic API key, or use Copy and paste.");
  const r = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: { "content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01",
               "anthropic-dangerous-direct-browser-access": "true" },
    body: JSON.stringify({ model: $("aModel").value.trim() || "claude-sonnet-5-5", max_tokens: 2000, messages: [{ role: "user", content: ins }] }),
  });
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg += ": " + (await r.json()).error.message; } catch { /* keep status */ }
    throw new Error("Anthropic API " + msg);
  }
  const d = await r.json();
  return parseReply(d.content.map(b => b.text || "").join(""));
}

async function check(original, data) {
  const before = classify(original, state.lex).slop;
  const out = String(data.prompt).trim();
  const after = classify(out, state.lex);
  const checks = [], failures = [];
  const slopOk = after.slop <= MAX_SLOP && after.slop <= before;
  checks.push(["slop", slopOk ? "ok" : "no", `${before} → ${after.slop} (must be ≤ ${MAX_SLOP})`]);
  if (!slopOk) failures.push(`slop score ${after.slop} is above ${MAX_SLOP}; remove: ${[...new Set(after.hits.filter(h => h.category !== "art").map(h => h.text))].join(", ")}`);
  const miss = missingAnchors(original, out);
  checks.push(["anchors", miss.length ? "no" : "ok", miss.length ? "dropped: " + miss.join(", ") : "every number, path, URL and quote kept"]);
  if (miss.length) failures.push("dropped from the original: " + miss.join(", "));
  if (state.enc) {
    const [a, b] = await embed([original, out]);
    const sim = dot(a, b);
    checks.push(["meaning", sim >= E5_MEANING ? "ok" : "adv", `e5 cosine ${sim.toFixed(3)} (advisory, threshold ${E5_MEANING} not yet calibrated)`]);
  } else {
    checks.push(["meaning", "adv", "encoder not loaded; load it for a similarity check"]);
  }
  let jevRan = false;
  if ($("tKey").value.trim()) {
    try {
      const m = await jev({ original, rewrite: out }, state.jevQ.meaning);
      jevRan = true;
      const ok = m.meaning.choice === "same_task" && (m.meaning.confidence || 0) >= 0.7 && m.invented_facts.noul < 0.5;
      checks.push(["jev", ok ? "ok" : "no", `${m.meaning.choice} (confidence ${(m.meaning.confidence || 0).toFixed(2)}), invented facts ${(m.invented_facts.noul * 100).toFixed(0)}%`]);
      if (!ok) failures.push(`Jev judged the rewrite as ${m.meaning.choice}`);
    } catch (e) {
      checks.push(["jev", "adv", e.message]);
    }
  } else {
    checks.push(["jev", "adv", "no TypeSafe key, so the result cannot be verified"]);
  }
  const status = failures.length ? "failed" : jevRan ? "verified" : "unverified";
  return { out, data, after: after.slop, checks, failures, status };
}

function showResult(res, attempts) {
  $("status").className = "status " + res.status;
  $("status").textContent = res.status.toUpperCase() + (attempts > 1 ? ` · ${attempts} ATTEMPTS` : "");
  $("rout").textContent = res.out;
  $("checks").innerHTML = res.checks.map(([n, s, d]) => `<li><span class="${s}">${s === "ok" ? "PASS" : s === "no" ? "FAIL" : "NOTE"}</span><span><b>${esc(n)}</b>: ${esc(d)}</span></li>`).join("");
  $("oc").textContent = res.data.outside_check ? "Outside check named: " + res.data.outside_check : "";
  $("cp").hidden = false; $("use").hidden = false;
}

async function rewrite() {
  const text = $("inp").value.trim();
  if (!text) return;
  $("go").disabled = true; $("goNote").textContent = "Rewriting…";
  $("status").className = "status"; $("status").textContent = "WORKING";
  try {
    let best = null, feedback = null, n = 0;
    for (n = 1; n <= 2; n++) {
      const res = await check(text, await claude(instructions(text, feedback)));
      if (!best || res.failures.length < best.failures.length || (res.failures.length === best.failures.length && res.after < best.after)) best = res;
      if (!res.failures.length) break;
      feedback = res.failures;
      $("goNote").textContent = "First attempt failed a check. Trying once more with the reasons…";
    }
    showResult(best, Math.min(n, 2));
    $("goNote").textContent = "";
  } catch (e) {
    $("status").className = "status failed"; $("status").textContent = "ERROR";
    $("goNote").textContent = e.message;
  } finally {
    $("go").disabled = false;
  }
}

function setEngine(e) {
  state.engine = e;
  $("tabApi").classList.toggle("on", e === "api"); $("tabMan").classList.toggle("on", e === "man");
  $("apiBox").hidden = e !== "api"; $("manBox").hidden = e !== "man";
}

function saveKeys() {
  const on = $("remember").checked;
  store.set("mj-remember", on ? "1" : null);
  store.set("mj-akey", on ? $("aKey").value : null);
  store.set("mj-tkey", on ? $("tKey").value : null);
}

async function copy(text, btn) {
  const old = btn.textContent;
  try { await navigator.clipboard.writeText(text); btn.textContent = "Copied"; } catch { btn.textContent = "Select and copy by hand"; }
  setTimeout(() => (btn.textContent = old), 1600);
}

$("inp").addEventListener("input", () => { $("sampleNote").hidden = true; analyse(); });
$("encBtn").addEventListener("click", loadEncoder);
$("jevBtn").addEventListener("click", askJev);
$("go").addEventListener("click", rewrite);
$("tabApi").addEventListener("click", () => setEngine("api"));
$("tabMan").addEventListener("click", () => setEngine("man"));
$("copyIns").addEventListener("click", e => copy(instructions($("inp").value.trim()), e.currentTarget));
$("checkPaste").addEventListener("click", async () => {
  try { showResult(await check($("inp").value.trim(), parseReply($("paste").value)), 1); }
  catch (e) { $("status").className = "status failed"; $("status").textContent = "ERROR"; $("rout").textContent = e.message; }
});
$("cp").addEventListener("click", e => copy($("rout").textContent, e.currentTarget));
$("use").addEventListener("click", () => { $("inp").value = $("rout").textContent; $("sampleNote").hidden = true; analyse(); $("inp").scrollIntoView({ behavior: "smooth", block: "center" }); });
for (const id of ["aKey", "tKey", "remember"]) $(id).addEventListener("change", () => { saveKeys(); analyse(); });

boot().catch(e => { $("marked").textContent = "Could not load the lexicons: " + e.message + ". Serve the built site/ folder, not web/."; });
