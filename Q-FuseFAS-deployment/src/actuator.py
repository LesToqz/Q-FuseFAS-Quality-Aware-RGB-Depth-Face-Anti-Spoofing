from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

try:
    import RPi.GPIO as GPIO
except ImportError:  # pragma: no cover - hardware dependency
    GPIO = None


@dataclass(slots=True)
class ActuatorConfig:
    enabled: bool = True
    type: str = "gpio"
    green_led_pin: int = 17
    red_led_pin: int = 27
    buzzer_pin: int | None = None
    relay_pin: int | None = None
    unlock_duration_s: float = 3.0
    alert_duration_s: float = 3.0

    @classmethod
    def from_mapping(cls, payload: dict[str, Any] | None) -> "ActuatorConfig":
        payload = payload or {}
        return cls(
            enabled=bool(payload.get("enabled", True)),
            type=str(payload.get("type", "gpio")),
            green_led_pin=int(payload.get("green_led_pin", 17)),
            red_led_pin=int(payload.get("red_led_pin", 27)),
            buzzer_pin=(
                int(payload["buzzer_pin"]) if payload.get("buzzer_pin") is not None else None
            ),
            relay_pin=(
                int(payload["relay_pin"]) if payload.get("relay_pin") is not None else None
            ),
            unlock_duration_s=float(payload.get("unlock_duration_s", 3.0)),
            alert_duration_s=float(payload.get("alert_duration_s", 3.0)),
        )


class DummyActuator:
    def __init__(self) -> None:
        self.last_event: dict[str, Any] | None = None

    def act(self, event: dict[str, Any]) -> None:
        self.last_event = dict(event)

    def close(self) -> None:
        return


class GPIOActuator:
    def __init__(self, config: ActuatorConfig) -> None:
        if GPIO is None:  # pragma: no cover - hardware dependency
            raise RuntimeError("RPi.GPIO is not installed. Use DummyActuator on non-Pi systems.")
        self.config = config
        GPIO.setmode(GPIO.BCM)
        GPIO.setwarnings(False)
        self._pins = [pin for pin in (
            self.config.green_led_pin,
            self.config.red_led_pin,
            self.config.buzzer_pin,
            self.config.relay_pin,
        ) if pin is not None]
        for pin in self._pins:
            GPIO.setup(pin, GPIO.OUT, initial=GPIO.LOW)

    def _write_pin(self, pin: int | None, state: bool) -> None:
        if pin is None:
            return
        GPIO.output(pin, GPIO.HIGH if state else GPIO.LOW)

    def _set_pin_temporarily(self, pin: int | None, state: bool, duration_s: float) -> None:
        if pin is None:
            return
        GPIO.output(pin, GPIO.HIGH if state else GPIO.LOW)
        timer = threading.Timer(duration_s, lambda: GPIO.output(pin, GPIO.LOW))
        timer.daemon = True
        timer.start()

    def _blink_green(self, duration_s: float, blink_interval_s: float = 0.25) -> None:
        cycles = max(int(duration_s / blink_interval_s), 1)

        def _toggle(remaining: int) -> None:
            if remaining <= 0:
                GPIO.output(self.config.green_led_pin, GPIO.LOW)
                return
            current = GPIO.input(self.config.green_led_pin)
            GPIO.output(self.config.green_led_pin, GPIO.LOW if current else GPIO.HIGH)
            timer = threading.Timer(blink_interval_s, _toggle, args=(remaining - 1,))
            timer.daemon = True
            timer.start()

        _toggle(cycles)

    def act(self, event: dict[str, Any]) -> None:
        decision = event.get("decision")
        if decision == "live":
            self._set_pin_temporarily(self.config.green_led_pin, True, self.config.unlock_duration_s)
            self._set_pin_temporarily(self.config.relay_pin, True, self.config.unlock_duration_s)
            self._write_pin(self.config.red_led_pin, False)
            self._write_pin(self.config.buzzer_pin, False)
        elif decision == "spoof":
            self._write_pin(self.config.relay_pin, False)
            self._set_pin_temporarily(self.config.red_led_pin, True, self.config.alert_duration_s)
            self._set_pin_temporarily(self.config.buzzer_pin, True, 0.5)
            self._write_pin(self.config.green_led_pin, False)
        elif decision == "uncertain":
            self._write_pin(self.config.relay_pin, False)
            self._write_pin(self.config.red_led_pin, False)
            self._write_pin(self.config.buzzer_pin, False)
            self._blink_green(self.config.alert_duration_s)

    def close(self) -> None:
        if GPIO is None:  # pragma: no cover - hardware dependency
            return
        for pin in self._pins:
            GPIO.output(pin, GPIO.LOW)
        GPIO.cleanup(self._pins)


def build_actuator(config_payload: dict[str, Any] | ActuatorConfig | None) -> DummyActuator | GPIOActuator:
    config = config_payload if isinstance(config_payload, ActuatorConfig) else ActuatorConfig.from_mapping(config_payload)
    if not config.enabled or config.type.lower() != "gpio" or GPIO is None:
        return DummyActuator()
    return GPIOActuator(config)
