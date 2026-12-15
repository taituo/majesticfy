"""Jev as the outside judge, through the TypeSafe API.

Follows the conventions of taituo/jev: stdlib only, one request carries all
questions over shared state, live calls need TYPESAFE_API_KEY, every response
is cached so replay needs no key, and no key or header is ever stored.

Jev never sees the rewriter's reasoning: only the original and the rewrite.
That is what makes it a blind reviewer.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = "https://api.typesafe.ai/v1/systemone"
MODEL = "jev-latest"
KEY_ENV = "TYPESAFE_API_KEY"

# Questions about one prompt. Wording follows the TypeSafe guidance: one
# dimension per question, levels described as situations, Nouls phrased so a
# high value means yes.
PROMPT_QUESTIONS = {
    "depth": {
        "type": "score",
        "instructions": "How checkable are the instructions in `prompt`?",
        "criteria": [
            "The prompt is mostly praise words, emphasis or wishes; no instruction could be checked.",
            "Some instructions name a concrete output, but most have no number, source or finish line.",
            "Most instructions name a concrete output with a number, a source or a finish line.",
            "Every instruction names its raw material or method and a finish line, and the prompt names a check outside the model.",
        ],
    },
    "finish_line": {
        "type": "noul",
        "instructions": "Does `prompt` say when the work is finished?",
        "criteria": {"true": "The prompt states a count, a number, or a condition that ends the work.",
                     "false": "The work could go on without end and still match the prompt."},
    },
    "outside_check": {
        "type": "noul",
        "instructions": "Does `prompt` name a check of the result done by something other than the model?",
        "criteria": {"true": "It names a test, held-out data, a measurement, a primary source or a separate reviewer.",
                     "false": "Only the model's own judgment would decide whether the result is right."},
    },
    "shouting": {
        "type": "noul",
        "instructions": "Does `prompt` use capital letters, exclamation marks or threats for emphasis?",
        "criteria": {"true": "Emphasis comes from volume or pressure.",
                     "false": "Emphasis comes from reasons and standards, or there is none."},
    },
}

# Questions about a rewrite against its original.
MEANING_QUESTIONS = {
    "meaning": {
        "type": "choice",
        "instructions": "How does the task in `rewrite` relate to the task in `original`?",
        "criteria": {
            "same_task": "The rewrite asks for the same task with the same facts, names, numbers and constraints; it may add standards, checks or proposed targets marked with angle brackets.",
            "lost_constraint": "The rewrite asks for the same task but drops or changes a fact, name, number or constraint from the original.",
            "changed_task": "The rewrite asks for a different task or a different kind of output than the original.",
        },
    },
    "invented_facts": {
        "type": "noul",
        "instructions": "Does `rewrite` state facts about the user's situation that `original` does not contain?",
        "criteria": {"true": "It asserts data, systems, people or history the original never mentions, outside angle-bracket proposals.",
                     "false": "Every fact about the situation comes from the original, or is marked as a proposal in angle brackets."},
    },
}


class JevError(RuntimeError):
    pass


def request_hash(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Jev:
    """mode: 'live' (needs key, caches), 'replay' (cache only) or 'auto'."""

    def __init__(self, mode: str = "auto", cache_dir: Path = Path(".majesticfy/jev-cache"), model: str = MODEL):
        self.mode, self.cache_dir, self.model = mode, Path(cache_dir), model

    @property
    def available(self) -> bool:
        return self.mode == "replay" or bool(os.environ.get(KEY_ENV))

    def ask(self, state: dict, questions: dict) -> dict:
        body = {"model": self.model, "state": state, "questions": questions}
        h = request_hash(body)
        path = self.cache_dir / f"{h}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        if self.mode == "replay":
            raise JevError(f"no cached response for request {h[:12]}; run with --jev live")
        key = os.environ.get(KEY_ENV)
        if not key:
            raise JevError(f"set {KEY_ENV} to call Jev live")
        req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resp = json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raise JevError(f"TypeSafe returned HTTP {e.code}") from None
        except urllib.error.URLError as e:
            raise JevError(f"could not reach TypeSafe: {e.reason}") from None
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"request_hash": h, "model_requested": self.model, "response": resp},
                                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return resp

    def judge_prompt(self, prompt: str) -> dict:
        a = self.ask({"prompt": prompt}, PROMPT_QUESTIONS)["answers"]
        return {"depth": a["depth"]["score"], "depth_confidence": a["depth"].get("confidence"),
                "finish_line": a["finish_line"]["noul"], "outside_check": a["outside_check"]["noul"],
                "shouting": a["shouting"]["noul"]}

    def judge_meaning(self, original: str, rewrite: str) -> dict:
        a = self.ask({"original": original, "rewrite": rewrite}, MEANING_QUESTIONS)["answers"]
        return {"meaning": a["meaning"]["choice"], "meaning_confidence": a["meaning"].get("confidence"),
                "invented_facts": a["invented_facts"]["noul"]}


class FakeJev:
    """Test stub with the same interface."""

    available = True

    def __init__(self, prompt=None, meaning=None):
        self._p = prompt or {"depth": 2.5, "depth_confidence": 0.9, "finish_line": 0.9, "outside_check": 0.8, "shouting": 0.05}
        self._m = meaning or {"meaning": "same_task", "meaning_confidence": 0.93, "invented_facts": 0.1}

    def judge_prompt(self, prompt):
        return dict(self._p)

    def judge_meaning(self, original, rewrite):
        return dict(self._m)
