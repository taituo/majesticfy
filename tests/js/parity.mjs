// Usage: node tests/js/parity.mjs <repo root> <cases.json>
// Prints the JS classifier's results for each case as JSON, for test_parity.py.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { pathToFileURL } from "node:url";

const [root, casesPath] = process.argv.slice(2);
const C = await import(pathToFileURL(join(root, "web/classifier.js")).href);
const lex = ["en", "fi"].map(l => C.loadLexicon(JSON.parse(readFileSync(join(root, `majesticfy/lexicon/${l}.json`), "utf8"))));
const cases = JSON.parse(readFileSync(casesPath, "utf8"));
const out = cases.map(c => {
  const r = C.classify(c.text, lex);
  return {
    lang: r.lang, slop: r.slop, art: r.art, words: r.words,
    hits: r.hits.map(h => [h.start, h.end, h.category, h.lang]),
    anchors: c.rewrite === undefined ? null : C.missingAnchors(c.text, c.rewrite),
  };
});
process.stdout.write(JSON.stringify(out));
