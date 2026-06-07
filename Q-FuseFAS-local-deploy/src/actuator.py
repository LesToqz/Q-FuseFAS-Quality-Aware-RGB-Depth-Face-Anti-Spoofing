from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import Any

try:  # pragma: no cover - Windows specific
    import winsound
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None


@dataclass(slots=True)
class ActuatorConfig:
    enabled: bool = True
    type: str = "console"
    use_color: bool = True
    beep_on_spoof: bool = False
    beep_frequency_hz: int = 1000
    beep_duration_ms: int = 200

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "ActuatorConfig":
        payload = payload or {}
        return cls(
            enabled=bool(payload.get("enabled", True)),
            type=str(payload.get("type", "console")),
            use_color=bool(payload.get("use_color", True)),
            beep_on_spoof=bool(payload.get("beep_on_spoof", False)),
            beep_frequency_hz=int(payload.get("beep_frequency_hz", 1000)),
            beep_duration_ms=int(payload.get("beep_duration_ms", 200)),
        )


class DummyActuator:
    def __init__(self) -> None:
        self.last_event: dict[str, Any] | None = None

    def act(self, event: dict[str, Any]) -> None:
        self.last_event = dict(event)

    def close(self) -> None:
        return


class ConsoleActuator:
    _ANSI = {
        "gray": "\033[90m",
        "green": "\033[92m",
        "yellow": "\033[93m",
        "red": "\033[91m",
        "reset": "\033[0m",
    }

    def __init__(self, config: ActuatorConfig) -> None:
        self.config = config
        self._last_signature: tuple[str | None, str | None] | None = None
        self._last_beeped_spoof = False

    def _supports_color(self) -> bool:
        return self.config.use_color and sys.stdout.isatty()

    def _colorize(self, text: str, color: str) -> str:
        if not self._supports_color():
            return text
        return f"{self._ANSI[color]}{text}{self._ANSI['reset']}"

    def _maybe_beep(self, decision: str) -> None:
        if not self.config.beep_on_spoof or winsound is None:
            return
        if decision == "spoof" and not self._last_beeped_spoof:  # pragma: no cover - Windows specific
            winsound.Beep(self.config.beep_frequency_hz, self.config.beep_duration_ms)
            self._last_beeped_spoof = True
        elif decision != "spoof":
            self._last_beeped_spoof = False

    def _format_line(self, event: dict[str, Any]) -> tuple[str, str]:
        decision = str(event.get("decision", "unknown"))
        confidence = event.get("confidence")
        qdepth = event.get("qdepth")
        reason = event.get("reason")

        if decision == "live":
            return (
                self._colorize("LIVE", "green"),
                f"confidence={float(confidence):.3f} qdepth={float(qdepth):.3f}" if qdepth is not None else f"confidence={float(confidence):.3f}",
            )
        if decision == "spoof":
            return (
                self._colorize("SPOOF", "red"),
                f"confidence={float(confidence):.3f} qdepth={float(qdepth):.3f}" if qdepth is not None else f"confidence={float(confidence):.3f}",
            )
        if decision == "uncertain":
            detail = f"qdepth={float(qdepth):.3f}" if qdepth is not None else "qdepth=n/a"
            if reason:
                detail = f"{detail} reason={reason}"
            return (self._colorize("UNCERTAIN", "yellow"), detail)
        return (self._colorize("NO FACE DETECTED", "gray"), "waiting_for_face")

    def act(self, event: dict[str, Any]) -> None:
        decision = str(event.get("decision", "unknown"))
        label, detail = self._format_line(event)
        signature = (decision, detail)
        if signature != self._last_signature:
            frame_id = event.get("frame_id")
            print(f"[frame {frame_id}] {label}  {detail}")
            self._last_signature = signature
        self._maybe_beep(decision)

    def close(self) -> None:
        return


def build_actuator(config_payload: dict[str, Any] | ActuatorConfig | None) -> DummyActuator | ConsoleActuator:
    config = config_payload if isinstance(config_payload, ActuatorConfig) else ActuatorConfig.from_mapping(config_payload)
    if not config.enabled or config.type.lower() != "console":
        return DummyActuator()
    return ConsoleActuator(config)
