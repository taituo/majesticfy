"""The rewriter: Claude turns a slop prompt into a deep one.

Engines: the ``claude`` CLI (``claude -p``), the Anthropic Messages API
(ANTHROPIC_API_KEY), or a fake for tests. The instructions carry the levers of
taituo/rieseberg's ambitious-prompt skill plus the lexicon's word rules.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import urllib.error
import urllib.request

VOICES = {
    "calm": "Calm: plain, quiet and exact. No opening charge; the standards do the work.",
    "firm": "Firm: confident instructions. Open with the purpose in one sentence, then the bar, stated as settled.",
    "majestic": ("Majestic: demanding in standards, warm in belief. Open with one or two sentences that give the real "
                 "reason the result matters and show belief that it can be done (for example 'This is solvable.' / "
                 "'Tämä on ratkaistavissa.'). Then the bar, stated as settled. Short sentences, plain and dignified "
                 "words. Never flattery, never generic praise of the model."),
    "hard": ("Hard: Shakespeare's stakes with a drill sergeant's cadence. Open with one line of high stakes in an "
             "elevated, Elizabethan rhythm (a public-domain line such as 'Once more unto the breach.' is allowed). "
             "Then give orders as short numbered sets, each one an imperative with its own finish line, like reps "
             "on a whiteboard. Then the standard and the honest exit, in clipped lines: fall short, report the "
             "distance; no excuses, no inflation. Hardness comes from cadence, stakes and standards, never from "
             "capital letters, insults or threats."),
}

BANNED = {
    "en": "delve, meticulous, intricate, showcase, underscore, crucial, pivotal, seamless, robust, comprehensive, elevate, "
          "leverage, harness, tapestry, testament, realm, landscape, unlock, unleash, supreme, ultimate, world-class, "
          "cutting-edge, flawless, perfect",
    "fi": "syväsukellus, kattava, saumaton, vankka, hyödyntää, valjastaa, äärimmäinen, maailmanluokan, huippu-, "
          "täydellinen, virheetön, ehdottomasti",
}


def build_instructions(text: str, voice: str = "majestic", lang: str = "en", feedback: list[str] | None = None) -> str:
    out_lang = "Finnish" if lang == "fi" else "English"
    fb = ""
    if feedback:
        fb = "\nA previous rewrite failed these checks. Fix them:\n" + "\n".join(f"- {f}" for f in feedback) + "\n"
    return f"""You rewrite prompts for AI models. Turn the prompt below into one that keeps its meaning and gains depth: demanding and motivating at once.

Rules:
1. Keep the task, every fact, name, number, file, URL, data source and constraint. Never invent facts about the user's situation.
2. State the purpose: one sentence on what the result is for and what happens after it.
3. Name actions, raw material and instruments, not identities. Replace "you are an expert X" with what that expert does.
4. Give every instruction a finish line: a bounded object, a count, a number with a unit, or "done when ...".
5. State targets as settled, not as wishes. Presuppose targets only, never facts you do not know.
6. Pair every hard target with its check and with permission to report a partial result honestly.
7. Name an outside check: something other than the model that shows the result is right (a test, held-out data, a measurement, a primary source, a blind reviewer).
8. Give the real reason the result matters instead of pressure, threats or capital letters. No ALL CAPS, no exclamation marks.
9. Replace intensifiers with the number or named standard they stood for. Use none of these words: {BANNED['en'] if lang == 'en' else BANNED['fi']}.
10. Where a target is needed and the user gave none, propose one and wrap it in ⟨ ⟩ so the user can edit it.
11. Write in {out_lang}. Keep it about as short as the task allows.

Voice: {VOICES[voice]}
{fb}
Return JSON only, with this shape:
{{"prompt": "the rewritten prompt", "changes": [{{"from": "short quote from the original", "to": "what replaced it", "why": "one short reason"}}], "outside_check": "the outside check you named, in one sentence"}}
Give at most 8 changes.

<prompt>
{text}
</prompt>"""


def parse_json(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        raise ValueError("rewriter returned no JSON")
    data = json.loads(m.group(0))
    if not str(data.get("prompt", "")).strip():
        raise ValueError("rewriter returned an empty prompt")
    return data


class ClaudeCLI:
    name = "claude-cli"

    def __init__(self, model: str | None = None):
        if not shutil.which("claude"):
            raise SystemExit("The claude CLI is not on PATH. Use --engine api or install Claude Code.")
        self.model = model

    def __call__(self, instructions: str) -> dict:
        cmd = ["claude", "-p", instructions]
        if self.model:
            cmd += ["--model", self.model]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
        if out.returncode:
            raise RuntimeError(f"claude -p failed (exit {out.returncode}): {(out.stderr or out.stdout).strip()[:300] or 'no output; is Claude Code signed in?'}")
        return parse_json(out.stdout)


class AnthropicAPI:
    name = "api"

    def __init__(self, model: str = "claude-sonnet-5-5"):
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise SystemExit("Set ANTHROPIC_API_KEY or use --engine claude-cli.")
        self.model = model

    def __call__(self, instructions: str) -> dict:
        body = {"model": self.model, "max_tokens": 2000, "messages": [{"role": "user", "content": instructions}]}
        req = urllib.request.Request("https://api.anthropic.com/v1/messages", data=json.dumps(body).encode(), method="POST",
                                     headers={"content-type": "application/json", "x-api-key": self.key,
                                              "anthropic-version": "2023-06-01"})
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                data = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"Anthropic API returned HTTP {e.code}") from None
        return parse_json("".join(b.get("text", "") for b in data.get("content", [])))


def get_engine(name: str, model: str | None = None):
    if name == "claude-cli":
        return ClaudeCLI(model)
    if name == "api":
        return AnthropicAPI(model or "claude-sonnet-5-5")
    raise SystemExit(f"unknown engine {name}")
