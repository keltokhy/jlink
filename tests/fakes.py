"""A fake Jev for offline tests. Give it a rule from (pair state, question) to a probability."""

from __future__ import annotations

import json

import httpx


def judged_pairs(body: dict) -> list[tuple[str, dict, dict]]:
    """(question id, pair state, question) for each pair a request asks about, alone or grouped."""
    state = body["state"]
    if "items" not in state:
        return [(qid, state, q) for qid, q in body["questions"].items()]
    return [(qid, {"record_a": state["context"]["record_a"], "record_b": state["items"][qid.split(".")[0]]}, q)
            for qid, q in body["questions"].items()]


class FakeJev:
    def __init__(self, rule=None, *, tokens: int = 330, cost: float | None = 0.0000139):
        self.rule = rule or (lambda state, question: 0.5)
        self.tokens, self.cost, self.bodies = tokens, cost, []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        answers = {qid: {"type": "noul", "noul": float(self.rule(state, q))}
                   for qid, state, q in judged_pairs(body)}
        usage = {"input_tokens": self.tokens, "output_tokens": 1}
        if self.cost is not None:
            usage["cost"] = self.cost
        return httpx.Response(200, json={"model": body["model"], "answers": answers, "usage": usage})

    @property
    def pairs(self) -> list[tuple[dict, dict]]:
        """Every (record A, record B) put to the model, however the requests grouped them."""
        return [(state["record_a"], state["record_b"]) for body in self.bodies for _, state, _ in judged_pairs(body)]

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)
