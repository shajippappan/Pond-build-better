from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class AccountsSchema:
    columns: List[str] = (
        ["account_id", "created_at", "label"]
    )


@dataclass(frozen=True)
class InteractionsSchema:
    columns: List[str] = (
        ["src_account_id", "dst_account_id", "timestamp", "type", "value"]
    )


