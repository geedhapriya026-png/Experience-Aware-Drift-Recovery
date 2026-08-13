"""
Centralized event manager supporting registration of handlers for pygame events
and custom application events.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, DefaultDict, List, Optional

import pygame

from core.logger import AppLogger


EventHandler = Callable[[pygame.event.Event], None]


class EventManager:
    """Dispatches pygame and custom events to registered handlers."""

    def __init__(self) -> None:
        self._logger = AppLogger.get()
        self._handlers: DefaultDict[int, List[EventHandler]] = defaultdict(list)
        self._custom_handlers: DefaultDict[str, List[Callable]] = defaultdict(list)
        self._quit_requested = False

    def register(self, event_type: int, handler: EventHandler) -> None:
        """Register a handler for a pygame event type."""
        if handler not in self._handlers[event_type]:
            self._handlers[event_type].append(handler)
            self._logger.debug(f"Registered handler for event type {event_type}")

    def unregister(self, event_type: int, handler: EventHandler) -> None:
        """Remove a previously registered handler."""
        if handler in self._handlers[event_type]:
            self._handlers[event_type].remove(handler)

    def register_custom(self, event_name: str, handler: Callable) -> None:
        """Register a handler for a named custom event."""
        if handler not in self._custom_handlers[event_name]:
            self._custom_handlers[event_name].append(handler)

    def unregister_custom(self, event_name: str, handler: Callable) -> None:
        """Remove a custom event handler."""
        if handler in self._custom_handlers[event_name]:
            self._custom_handlers[event_name].remove(handler)

    def emit_custom(self, event_name: str, **payload) -> None:
        """Emit a custom event to all registered handlers."""
        for handler in self._custom_handlers.get(event_name, []):
            try:
                handler(**payload)
            except Exception as exc:
                self._logger.error(f"Custom event handler error ({event_name}): {exc}")

    def process(self) -> bool:
        """
        Process the current pygame event queue.
        Returns False if a quit was requested, otherwise True.
        """
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._quit_requested = True
                self._dispatch(event)
                return False

            self._dispatch(event)

        return not self._quit_requested

    def _dispatch(self, event: pygame.event.Event) -> None:
        """Call all handlers registered for the given event type."""
        for handler in self._handlers.get(event.type, []):
            try:
                handler(event)
            except Exception as exc:
                self._logger.error(f"Event handler error (type={event.type}): {exc}")

    @property
    def quit_requested(self) -> bool:
        return self._quit_requested

    def request_quit(self) -> None:
        """Signal that the application should shut down."""
        self._quit_requested = True
        self._logger.info("Quit requested via EventManager")
