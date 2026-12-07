"""OS action execution via pynput with dry-run support and global Esc kill switch.

pynput is chosen over pyautogui because it provides:
1. Explicit press/release primitives for drag-and-drop and hold-mode actions.
2. Zero artificial per-call pause (pyautogui enforces a 0.1s PAUSE by default).
3. A native global keyboard listener for the Esc kill switch even when the
   GestureForge HUD window does not have OS focus.
"""

from __future__ import annotations

import ctypes
import logging
import sys
import threading
from dataclasses import dataclass
from typing import Callable

from pynput import keyboard, mouse

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ScreenSize:
    """Primary display resolution in OS cursor coordinates."""

    width: int
    height: int


def get_screen_size() -> ScreenSize:
    """Detect primary screen dimensions across Windows, macOS, and Linux."""
    if sys.platform == "win32":
        try:
            user32 = ctypes.windll.user32
            try:
                user32.SetProcessDPIAware()
            except Exception:
                pass
            width = int(user32.GetSystemMetrics(0))
            height = int(user32.GetSystemMetrics(1))
            if width > 0 and height > 0:
                return ScreenSize(width=width, height=height)
        except Exception as exc:
            logger.warning("Windows screen size query failed: %s", exc)

    try:
        import tkinter as tk

        root = tk.Tk()
        root.withdraw()
        width = int(root.winfo_screenwidth())
        height = int(root.winfo_screenheight())
        root.destroy()
        if width > 0 and height > 0:
            return ScreenSize(width=width, height=height)
    except Exception as exc:
        logger.warning("Tkinter screen size query failed: %s", exc)

    return ScreenSize(width=1920, height=1080)


class ActionExecutor:
    """Executes OS mouse/keyboard actions or logs them in ``dry_run`` mode."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self.screen = get_screen_size()
        self._mouse = None if dry_run else mouse.Controller()
        self._keyboard = None if dry_run else keyboard.Controller()
        self._pressed_buttons: set[mouse.Button] = set()

    def move_mouse(self, x: float, y: float) -> tuple[int, int]:
        """Move the OS cursor to clamped screen coordinates ``(x, y)``."""
        cx = int(max(0, min(self.screen.width - 1, round(x))))
        cy = int(max(0, min(self.screen.height - 1, round(y))))
        if self.dry_run:
            logger.debug("[DRY-RUN] move_mouse(%d, %d)", cx, cy)
            return cx, cy
        assert self._mouse is not None
        self._mouse.position = (cx, cy)
        return cx, cy

    def click_mouse(self, button_name: str = "left", count: int = 1) -> None:
        """Perform a mouse button click."""
        btn = self._resolve_button(button_name)
        if self.dry_run:
            logger.info("[DRY-RUN] click_mouse(%s, count=%d)", button_name, count)
            return
        assert self._mouse is not None
        self._mouse.click(btn, count)

    def press_mouse(self, button_name: str = "left") -> None:
        """Press and hold a mouse button."""
        btn = self._resolve_button(button_name)
        self._pressed_buttons.add(btn)
        if self.dry_run:
            logger.info("[DRY-RUN] press_mouse(%s)", button_name)
            return
        assert self._mouse is not None
        self._mouse.press(btn)

    def release_mouse(self, button_name: str = "left") -> None:
        """Release a held mouse button."""
        btn = self._resolve_button(button_name)
        self._pressed_buttons.discard(btn)
        if self.dry_run:
            logger.info("[DRY-RUN] release_mouse(%s)", button_name)
            return
        assert self._mouse is not None
        self._mouse.release(btn)

    def scroll_mouse(self, dx: float = 0.0, dy: float = 0.0) -> None:
        """Scroll mouse wheel."""
        if self.dry_run:
            logger.info("[DRY-RUN] scroll_mouse(dx=%.2f, dy=%.2f)", dx, dy)
            return
        assert self._mouse is not None
        self._mouse.scroll(dx, dy)

    def release_all(self) -> None:
        """Safely release any held mouse buttons on pause or kill switch."""
        for btn in list(self._pressed_buttons):
            self._pressed_buttons.discard(btn)
            if not self.dry_run and self._mouse is not None:
                try:
                    self._mouse.release(btn)
                except Exception:
                    pass

    @staticmethod
    def _resolve_button(button_name: str) -> mouse.Button:
        mapping = {
            "left": mouse.Button.left,
            "right": mouse.Button.right,
            "middle": mouse.Button.middle,
        }
        if button_name not in mapping:
            raise ValueError(f"Unsupported mouse button: {button_name}")
        return mapping[button_name]


class KillSwitchMonitor:
    """Global keyboard listener that triggers an emergency stop on ``Esc``."""

    def __init__(
        self,
        trigger_key: str = "esc",
        on_trigger: Callable[[], None] | None = None,
    ) -> None:
        self._trigger_key = trigger_key.lower()
        self._on_trigger = on_trigger
        self._triggered = threading.Event()
        self._listener: keyboard.Listener | None = None

    @property
    def triggered(self) -> bool:
        """Return whether the kill switch has been activated."""
        return self._triggered.is_set()

    def trigger(self) -> None:
        """Programmatically activate the kill switch."""
        if not self._triggered.is_set():
            self._triggered.set()
            logger.warning("Global kill switch activated!")
            if self._on_trigger is not None:
                self._on_trigger()

    def start(self) -> None:
        """Start the background pynput keyboard listener (non-blocking)."""
        if self._listener is not None:
            return
        try:
            self._listener = keyboard.Listener(on_press=self._handle_key_press)
            self._listener.daemon = True
            self._listener.start()
        except Exception as exc:
            logger.warning("Global key listener unavailable: %s", exc)
            self._listener = None

    def stop(self) -> None:
        """Stop the global keyboard listener."""
        if self._listener is not None:
            try:
                self._listener.stop()
            except Exception:
                pass
            self._listener = None

    def _handle_key_press(self, key: keyboard.Key | keyboard.KeyCode | None) -> None:
        if key is None:
            return
        name = ""
        if isinstance(key, keyboard.Key):
            name = key.name.lower()
        elif isinstance(key, keyboard.KeyCode) and key.char:
            name = key.char.lower()
        if name == self._trigger_key:
            self.trigger()
