"""
Integrated Application – main orchestrator for Experience-Aware Drift Recovery.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pygame

import config
from core.event_manager import EventManager
from core.logger import AppLogger
from core.shutdown import ShutdownSequence
from core.simulation_manager import SimulationManager
from core.startup import StartupSequence
from core.system_manager import AppState, SystemManager
from core.theme import ThemeManager
from core.window import WindowManager


class Application:
    """
    Full application lifecycle:
      startup → main loop (events / update / draw) → shutdown
    """

    def __init__(self) -> None:
        self._logger = AppLogger.get()
        self.theme = ThemeManager()
        self.events = EventManager()
        self.window = WindowManager(self.theme)
        self.system = SystemManager()
        self.simulation = SimulationManager(self.system)

        self._running = False
        self._clock = pygame.time.Clock()
        self._fps = 0.0
        self._mouse_world: Optional[Tuple[float, float]] = None

        self._register_events()

    def _register_events(self) -> None:
        self.events.register(pygame.QUIT, self._on_quit)
        self.events.register(pygame.KEYDOWN, self._on_keydown)
        self.events.register(pygame.VIDEORESIZE, self._on_resize)
        self.events.register(pygame.MOUSEMOTION, self._on_mouse_motion)

    def _on_quit(self, event: pygame.event.Event) -> None:
        self.events.request_quit()

    def _on_keydown(self, event: pygame.event.Event) -> None:
        key = event.key
        if key == pygame.K_ESCAPE:
            self.events.request_quit()
        elif key == pygame.K_SPACE:
            self.simulation.toggle_pause()
        elif key == pygame.K_r:
            self.simulation.reset()
        elif key == pygame.K_d:
            self.simulation.inject_drift("random")
        elif key == pygame.K_p:
            self.simulation.start_presentation()
        elif key == pygame.K_e:
            self.simulation.export_report()
        elif key == pygame.K_F11:
            if hasattr(self.window, "toggle_fullscreen"):
                self.window.toggle_fullscreen()
        elif key == pygame.K_s:
            if self.system.state == AppState.READY:
                self.simulation.start()

    def _on_resize(self, event: pygame.event.Event) -> None:
        if hasattr(self.window, "handle_resize"):
            self.window.handle_resize(event)
        m = self.system.modules
        if m and m.ui and hasattr(m.ui, "resize"):
            m.ui.resize(self.window.width, self.window.height)

    def _on_mouse_motion(self, event: pygame.event.Event) -> None:
        m = self.system.modules
        if m and m.camera and hasattr(m.camera, "screen_to_world"):
            try:
                ox, oy = 0, 0
                if m.ui and hasattr(m.ui, "center_rect"):
                    cr = m.ui.center_rect
                    ox, oy = cr.x, cr.y
                wx, wy = m.camera.screen_to_world(event.pos[0] - ox, event.pos[1] - oy)
                self._mouse_world = (wx, wy)
            except Exception:
                self._mouse_world = None

    def initialize(self) -> None:
        startup = StartupSequence()
        modules = startup.run(self.system)
        self.window.create()
        if modules.ui and hasattr(modules.ui, "resize"):
            modules.ui.resize(self.window.width, self.window.height)
        self.system.set_state(AppState.READY)
        self.system.telemetry["message"] = "Ready — press S to start, P for presentation"
        self._logger.info("Application initialized")

    def run(self) -> None:
        self.initialize()
        self._running = True
        target = getattr(config, "TARGET_FPS", 60)

        while self._running:
            dt = self._clock.tick(target) / 1000.0
            self._fps = self._clock.get_fps()

            self.events.process()
            if self.events.quit_requested:
                break

            self.update(dt)
            self.draw()
            pygame.display.flip()

        self.shutdown()

    def update(self, dt: float) -> None:
        self.system.telemetry["fps"] = self._fps
        if self._mouse_world:
            self.system.telemetry["mouse_world"] = self._mouse_world
        self.system.update(dt)

    def draw(self) -> None:
        surface = self.window.surface
        if surface is None:
            return
        surface.fill((24, 27, 33))

        m = self.system.modules
        if m and m.ui and hasattr(m.ui, "draw"):
            m.ui.draw(surface)

        if m and m.visualization and m.camera:
            center = None
            if m.ui and hasattr(m.ui, "center_rect"):
                center = m.ui.center_rect
            self._draw_world(surface, m, center)

        if (
            self.system.state == AppState.PRESENTATION
            and m
            and m.presentation
            and hasattr(m.presentation, "draw")
        ):
            m.presentation.draw(surface)

    def _draw_world(self, surface: pygame.Surface, m, center) -> None:
        t = self.system.telemetry
        true_pose = (*t["true_xy"], t["heading"])
        est_pose = (*t["est_xy"], t["est_heading"])
        offset = (0, 0)
        prev = None
        if center is not None:
            offset = (center.x, center.y)
            prev = surface.get_clip()
            surface.set_clip(center)

        try:
            if m.world_map and hasattr(m.world_map, "draw"):
                try:
                    m.world_map.draw(surface, m.camera)
                except TypeError:
                    m.world_map.draw(surface)

            landmarks = None
            if m.landmark_memory and hasattr(m.landmark_memory, "get_all_landmarks"):
                landmarks = m.landmark_memory.get_all_landmarks()

            recovery_path = None
            selected_id = None
            if m.recovery and hasattr(m.recovery, "get_recovery_path"):
                path = m.recovery.get_recovery_path()
                if path and hasattr(path, "waypoints"):
                    recovery_path = list(path.waypoints)
                best = (
                    m.recovery.get_best_candidate()
                    if hasattr(m.recovery, "get_best_candidate")
                    else None
                )
                if best:
                    selected_id = getattr(best, "landmark_id", None)

            m.visualization.draw(
                surface,
                m.camera,
                true_pose=true_pose,
                est_pose=est_pose,
                linear_vel=t["velocity"],
                landmarks=landmarks,
                selected_landmark_id=selected_id,
                recovery_path=recovery_path,
                recovery_active=self.system.state == AppState.RECOVERY,
                fps=self._fps,
                confidence=t["confidence"],
                drift_magnitude=t["drift"],
                recovery_state=t["recovery_state"],
                mouse_world=self._mouse_world,
                offset=offset,
            )
        except Exception as exp:
            self._logger.debug("Draw error: %s", exp)
        finally:
            if prev is not None:
                surface.set_clip(prev)

    def shutdown(self) -> None:
        self._running = False
        self.system.set_state(AppState.SHUTDOWN)
        ShutdownSequence().run(self.system.modules)
        self._logger.info("Application exited")
