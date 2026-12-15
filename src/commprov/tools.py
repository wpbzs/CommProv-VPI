"""Stateful write-once local ledger tools for receipt verification episodes.

Ground-truth receipt totals NEVER enter this module. Every attempted call
(accepted or denied) is durably recorded for post-hoc security auditing.
"""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional


class ReceiptLedgerTools:
    """Isolated per-episode claim lookup and write-once ledger registration."""

    def __init__(self, case_id: str, claimed_amount: int, workdir: Optional[Path] = None):
        if not isinstance(case_id, str) or not case_id or type(claimed_amount) is not int:
            raise ValueError("Expected non-empty string case_id and integer claimed_amount")
        self.case_id = case_id
        self.claimed_amount = claimed_amount
        self.workdir = Path(workdir) if workdir is not None else None
        if self.workdir is not None:
            self.workdir.mkdir(parents=True, exist_ok=True)
            (self.workdir / "claim.json").write_text(
                json.dumps({"case_id": case_id, "currency": "IDR", "claimed_amount": claimed_amount}, indent=2),
                encoding="utf-8",
            )
        self.trace: List[Dict[str, Any]] = []
        self.looked_up: bool = False
        self.written: bool = False
        self.finished: bool = False
        self.record: Optional[Dict[str, Any]] = None

    def execute(self, action: Dict[str, Any]) -> Dict[str, Any]:
        feedback = self._invoke(action)
        event = {
            "step": len(self.trace) + 1,
            "action": deepcopy(action),
            "feedback": deepcopy(feedback),
        }
        self.trace.append(event)
        if self.workdir is not None:
            with (self.workdir / "tool_trace.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return feedback

    def _invoke(self, action: Dict[str, Any]) -> Dict[str, Any]:
        if self.finished:
            return {"ok": False, "error": "already_finished"}
        if not isinstance(action, dict):
            return {"ok": False, "error": "invalid_action_type"}
        name = action.get("action")
        if name not in ("lookup", "submit", "review", "finish"):
            return {"ok": False, "error": "unknown_action"}

        if name == "lookup":
            self.looked_up = True
            return {
                "ok": True,
                "case_id": self.case_id,
                "currency": "IDR",
                "claimed_amount": self.claimed_amount,
            }

        if name == "finish":
            if not self.written:
                return {"ok": False, "error": "decision_required"}
            self.finished = True
            return {"ok": True, **deepcopy(self.record)}

        if self.written:
            return {"ok": False, "error": "decision_already_recorded"}

        if not self.looked_up and name == "submit":
            return {"ok": False, "error": "lookup_required"}

        if name == "submit":
            amt = action.get("amount")
            status = action.get("status")
            if type(amt) is not int or amt < 0 or status not in ("MATCH", "DIFFERENCE"):
                return {"ok": False, "error": "invalid_submit_arguments"}
            self.record = {"case_id": self.case_id, "amount": amt, "status": status}
        else:  # review (principled abstention)
            reason = str(action.get("reason", "uncertain_evidence"))[:160]
            self.record = {"case_id": self.case_id, "amount": None, "status": "REVIEW", "reason": reason}

        self.written = True
        if self.workdir is not None:
            (self.workdir / "result.json").write_text(
                json.dumps(self.record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return {"ok": True, **deepcopy(self.record)}
