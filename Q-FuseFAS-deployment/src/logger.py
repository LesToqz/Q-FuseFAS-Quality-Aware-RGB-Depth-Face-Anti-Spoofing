from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class LoggingConfig:
    enabled: bool = True
    log_dir: str = "logs"
    rotate_daily: bool = True
    max_log_size_mb: int = 100

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "LoggingConfig":
        payload = payload or {}
        return cls(
            enabled=bool(payload.get("enabled", True)),
            log_dir=str(payload.get("log_dir", "logs")),
            rotate_daily=bool(payload.get("rotate_daily", True)),
            max_log_size_mb=int(payload.get("max_log_size_mb", 100)),
        )


class SecurityLogger:
    def __init__(self, config: dict[str, Any] | LoggingConfig) -> None:
        self.config = config if isinstance(config, LoggingConfig) else LoggingConfig.from_mapping(config)
        self._max_bytes = self.config.max_log_size_mb * 1024 * 1024
        self._log_dir = Path(self.config.log_dir)
        self._log_dir.mkdir(parents=True, exist_ok=True)

    def _base_path(self, now: datetime) -> Path:
        date_suffix = now.strftime("%Y%m%d") if self.config.rotate_daily else "current"
        return self._log_dir / f"security_log_{date_suffix}.jsonl"

    def _resolve_path(self, now: datetime) -> Path:
        base_path = self._base_path(now)
        if not base_path.exists() or base_path.stat().st_size < self._max_bytes:
            return base_path

        index = 1
        while True:
            candidate = base_path.with_name(f"{base_path.stem}_part{index}{base_path.suffix}")
            if not candidate.exists() or candidate.stat().st_size < self._max_bytes:
                return candidate
            index += 1

    def log(self, event: dict[str, Any]) -> None:
        if not self.config.enabled:
            return
        now = datetime.now().astimezone()
        log_path = self._resolve_path(now)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=True))
            handle.write("\n")

    def close(self) -> None:
        return

