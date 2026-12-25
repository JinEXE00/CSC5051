"""Persistent budget reservations and actual-usage settlement."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any


class BudgetExceeded(RuntimeError):
    pass


class BudgetManager:
    def __init__(self, path: str | Path, *, limit_usd: float,
                 input_price_per_million: float, output_price_per_million: float):
        if limit_usd < 0 or input_price_per_million < 0 or output_price_per_million < 0:
            raise ValueError("Budget and prices must be non-negative")
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.limit = float(limit_usd)
        self.input_price = float(input_price_per_million)
        self.output_price = float(output_price_per_million)
        self._lock = threading.RLock()
        if self.path.exists():
            with self.path.open(encoding="utf-8") as stream:
                state = json.load(stream)
            self.spent = float(state.get("spent_usd", 0.0))
        else:
            self.spent = 0.0
        # Requests from a dead process are no longer in flight. Actual spend stays durable.
        self.reservations: dict[str, dict[str, float]] = {}
        self._persist()

    def reserve(self, input_tokens_upper_bound: int, output_tokens_upper_bound: int, *,
                input_price_per_million: float | None = None,
                output_price_per_million: float | None = None) -> str:
        if input_tokens_upper_bound < 0 or output_tokens_upper_bound < 0:
            raise ValueError("Token bounds must be non-negative")
        input_price = self.input_price if input_price_per_million is None else input_price_per_million
        output_price = self.output_price if output_price_per_million is None else output_price_per_million
        estimate = (input_tokens_upper_bound * input_price +
                    output_tokens_upper_bound * output_price) / 1_000_000
        with self._lock:
            reserved = sum(item["amount_usd"] for item in self.reservations.values())
            if self.spent + reserved + estimate > self.limit + 1e-12:
                raise BudgetExceeded("Budget limit would be exceeded by this request")
            reservation_id = uuid.uuid4().hex
            self.reservations[reservation_id] = {
                "amount_usd": estimate,
                "input_price_per_million": input_price,
                "output_price_per_million": output_price,
            }
            self._persist()
            return reservation_id

    def settle(self, reservation_id: str, input_tokens: int, output_tokens: int, *,
               input_price_per_million: float | None = None,
               output_price_per_million: float | None = None) -> float:
        if input_tokens < 0 or output_tokens < 0:
            raise ValueError("Usage tokens must be non-negative")
        with self._lock:
            if reservation_id not in self.reservations:
                raise KeyError("Unknown or already settled reservation")
            reservation = self.reservations[reservation_id]
            input_price = (reservation["input_price_per_million"] if input_price_per_million is None
                           else input_price_per_million)
            output_price = (reservation["output_price_per_million"] if output_price_per_million is None
                            else output_price_per_million)
            actual = (input_tokens * input_price + output_tokens * output_price) / 1_000_000
            del self.reservations[reservation_id]
            self.spent += actual
            self._persist()
        return actual

    def release(self, reservation_id: str) -> None:
        with self._lock:
            if self.reservations.pop(reservation_id, None) is not None:
                self._persist()

    def summary(self) -> dict[str, float]:
        with self._lock:
            reserved = sum(item["amount_usd"] for item in self.reservations.values())
            return {
                "spent_usd": self.spent,
                "reserved_usd": reserved,
                "remaining_usd": max(0.0, self.limit - self.spent - reserved),
                "limit_usd": self.limit,
            }

    def _persist(self) -> None:
        state: dict[str, Any] = {
            "limit_usd": self.limit,
            "spent_usd": self.spent,
            "reserved_usd": sum(item["amount_usd"] for item in self.reservations.values()),
            "reservations": self.reservations,
        }
        fd, temporary = tempfile.mkstemp(prefix=f".{self.path.name}.",
                                         suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(state, stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            # Windows can briefly deny replacement when antivirus, indexing, or
            # another reader has the destination open. Keep the write atomic and
            # retry those transient sharing violations instead of aborting a run.
            replace_error: PermissionError | None = None
            for attempt in range(9):
                try:
                    os.replace(temporary, self.path)
                    replace_error = None
                    break
                except PermissionError as exc:
                    replace_error = exc
                    if attempt == 8:
                        break
                    time.sleep(min(0.05 * (2 ** attempt), 1.0))
            if replace_error is not None:
                raise PermissionError(
                    f"Could not update budget state {self.path} after 9 attempts; "
                    "the file may be locked by another process. Stop duplicate runs "
                    "and retry."
                ) from replace_error
        finally:
            if os.path.exists(temporary):
                try:
                    os.unlink(temporary)
                except OSError:
                    # A leftover uniquely named temp file is harmless; don't mask
                    # the original budget persistence error during cleanup.
                    pass
