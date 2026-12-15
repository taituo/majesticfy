// Browser and Node port of majesticfy/rules.py and the anchor check in pipeline.py.
// The lexicons are the same JSON files; tests/test_parity.py checks that both
// implementations return the same hits and scores.

const W = "\\p{L}\\p{N}_";
const WB = `(?:(?<=[${W}])(?![${W}])|(?<![${W}])(?=[${W}]))`;
const JS_SYNTAX = "^$\\.*+?()[]{}|/-";

// Python's re treats \w and \b as Unicode-aware; JavaScript's do not, even with
// the u flag. Translate them, and drop escapes that u-mode rejects (re.escape
// escapes spaces, for example).
export function pyToJs(p) {
  let out = "", inClass = false;
  for (let i = 0; i < p.length; i++) {
    const c = p[i];
    if (c === "\\") {
      const n = p[++i];
      if (n === "w") out += inClass ? W : `[${W}]`;
      else if (n === "W") out += inClass ? "" : `[^${W}]`;
      else if (n === "b" && !inClass) out += WB;
      else if (/[A-Za-z0-9]/.test(n)) out += "\\" + n;
      else if (JS_SYNTAX.includes(n)) out += "\\" + n;
      else out += n;
      continue;
    }
    if (c === "[" && !inClass) {
      inClass = true; out += c;
      if (p[i + 1] === "^") { out += "^"; i++; }
      if (p[i + 1] === "]") { out += "\\]"; i++; }
      continue;
    }
    if (c === "]" && inClass) inClass = false;
    out += c;
  }
  return out;
}

const rx = (p, cs) => new RegExp(pyToJs(p), cs ? "gu" : "giu");

const FI_WORDS = new Set("ja on ei että se tämä kun jos mitä olet tee ole kaikki myös vain sekä".split(" "));
const EN_WORDS = new Set("the and is to of a you this that for with make be it are".split(" "));
const FI_ENDING = new RegExp(`[${W}]{2,}(ssa|ssä|sta|stä|lla|llä|lta|ltä|lle|ksi|nen|isen|uksen|ineen|ta|tä)$`, "u");
const EN_ENDING = new RegExp(`[${W}]{2,}(ing|tion|ed|ly|ness|ment)$`, "u");

export function detectLang(text) {
  const low = text.toLowerCase();
  const words = low.match(new RegExp(`[${W}]+`, "gu")) || [];
  const fi = words.filter(w => FI_WORDS.has(w)).length + 2 * (low.match(/[äöå]/g) || []).length
    + words.filter(w => FI_ENDING.test(w)).length + (low.match(/(aa|ii|uu|yy)/g) || []).length;
  const en = words.filter(w => EN_WORDS.has(w)).length + words.filter(w => EN_ENDING.test(w)).length;
  return fi > en ? "fi" : "en";
}

export function loadLexicon(data) {
  return {
    lang: data.lang,
    measured: new Set(data.measured || []),
    categories: data.categories.map(c => ({
      id: c.id, weight: c.weight, name: c.name, why: c.why, boundedOk: !!c.bounded_ok,
      regexes: c.patterns.map(p => rx(p, c.case_sensitive)),
    })),
    bound: data.bound.map(p => rx(p, false)),
    art: data.art.map(p => rx(p, false)),
  };
}

function sentenceAt(text, i) {
  const a = (i === 0 ? -1 : Math.max(text.lastIndexOf(".", i - 1), text.lastIndexOf("\n", i - 1))) + 1;
  const m = text.slice(i).search(/[.\n]/);
  return text.slice(a, m < 0 ? text.length : i + m);
}

// Python's round() rounds halves to even; match it so scores agree exactly.
function pyRound(x) {
  const f = Math.floor(x), d = x - f;
  if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1;
  return Math.round(x);
}

function allMatches(re, text) {
  re.lastIndex = 0;
  return [...text.matchAll(re)];
}

export function classify(text, lexicons) {
  const found = [];
  for (const lex of lexicons) {
    for (const cat of lex.categories) {
      for (const re of cat.regexes) {
        for (const m of allMatches(re, text)) {
          if (cat.boundedOk) {
            const sent = sentenceAt(text, m.index);
            if (lex.bound.some(b => { b.lastIndex = 0; return b.test(sent); })) continue;
          }
          found.push({ start: m.index, end: m.index + m[0].length, text: m[0], category: cat.id, name: cat.name,
                       why: cat.why, weight: cat.weight, lang: lex.lang, measured: lex.measured.has(m[0].toLowerCase()) });
        }
      }
    }
    for (const re of lex.art) {
      for (const m of allMatches(re, text)) {
        found.push({ start: m.index, end: m.index + m[0].length, text: m[0], category: "art", name: "Art signal",
                     why: "Names a source, a method, a number or a finish line.", weight: 0, lang: lex.lang, measured: false });
      }
    }
  }
  found.sort((x, y) => x.start - y.start || (y.end - y.start) - (x.end - x.start));
  const hits = [];
  let end = -1;
  for (const h of found) if (h.start >= end) { hits.push(h); end = h.end; }
  const t = text.trim();
  const words = t ? t.split(/\s+/u).length : 0;
  const pts = hits.filter(h => h.category !== "art").reduce((n, h) => n + h.weight, 0);
  const slop = words ? Math.min(100, pyRound(pts / Math.max(words, 12) * 260)) : 0;
  const art = hits.filter(h => h.category === "art").length;
  return { text, lang: detectLang(text), words, slop, art, hits, verdict: verdict(slop) };
}

export function verdict(slop) {
  return slop >= 60 ? "slop" : slop >= 30 ? "mixed" : slop === 0 ? "clean" : "nearly clean";
}

export function byCategory(report) {
  const out = {};
  for (const h of report.hits) if (h.category !== "art") (out[h.category] ||= []).push(h);
  return out;
}

export function splitSentences(text) {
  return text.split(/(?<=[.!?])\s+|\n+/u).map(s => s.trim()).filter(s => s.length > 2);
}

const SHOUT = /^[A-ZÄÖÅ]{3,}$/u;

export function anchors(text) {
  const found = new Set();
  const add = arr => { for (const a of arr) found.add(a); };
  add(text.match(/https?:\/\/\S+/g) || []);
  add([...text.matchAll(/`([^`]+)`/g)].map(m => m[1]));
  add([...text.matchAll(/"([^"]{2,60})"/g)].map(m => m[1]));
  add(text.match(new RegExp(`${WB}[${W}./-]*\\d[${W}./-]*${WB}`, "gu")) || []);
  add(text.match(new RegExp(`${WB}[${W}]+[._/][${W}][${W}./]*${WB}`, "gu")) || []);
  const out = new Set();
  for (const a of found) {
    const s = a.replace(/^[.,;:]+|[.,;:]+$/g, "");
    if (s && !SHOUT.test(s)) out.add(s);
  }
  return out;
}

export function missingAnchors(original, rewrite) {
  const low = rewrite.toLowerCase();
  return [...anchors(original)].filter(a => !low.includes(a.toLowerCase())).sort();
}
