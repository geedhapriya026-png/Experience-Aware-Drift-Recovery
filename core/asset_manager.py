"""
Asset manager responsible for loading and caching fonts, icons and textures.
Gracefully handles missing assets by providing safe fallbacks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pygame

import config
from core.logger import AppLogger


class AssetManager:
    """Loads and caches application assets with fallback support."""

    def __init__(self) -> None:
        self._logger = AppLogger.get()
        self._fonts: Dict[Tuple[str, int, bool], pygame.font.Font] = {}
        self._icons: Dict[str, pygame.Surface] = {}
        self._textures: Dict[str, pygame.Surface] = {}
        self._missing_logged: set[str] = set()

    def get_font(
        self,
        size: int = config.DEFAULT_FONT_SIZE,
        bold: bool = False,
        name: Optional[str] = None,
    ) -> pygame.font.Font:
        """
        Return a cached font. Falls back to system default if the requested
        font file or system font is unavailable.
        """
        font_name = name or config.DEFAULT_FONT_NAME
        key = (font_name, size, bold)

        if key in self._fonts:
            return self._fonts[key]

        font: Optional[pygame.font.Font] = None

        # Try loading from assets/fonts first
        font_path = Path(config.FONTS_DIR) / f"{font_name}.ttf"
        if font_path.exists():
            try:
                font = pygame.font.Font(str(font_path), size)
                if bold:
                    font.set_bold(True)
            except Exception as exc:
                self._logger.warning(f"Failed to load font file '{font_path}': {exc}")

        # Fallback to system font
        if font is None:
            try:
                font = pygame.font.SysFont(font_name, size, bold=bold)
            except Exception:
                font = pygame.font.SysFont(None, size, bold=bold)

        self._fonts[key] = font
        return font

    def get_icon(self, name: str, size: Optional[Tuple[int, int]] = None) -> pygame.Surface:
        """
        Load and cache an icon. Returns a solid-color placeholder if the file
        is missing.
        """
        cache_key = f"{name}_{size}" if size else name
        if cache_key in self._icons:
            return self._icons[cache_key]

        icon_path = Path(config.ICONS_DIR) / f"{name}.png"
        surface: Optional[pygame.Surface] = None

        if icon_path.exists():
            try:
                surface = pygame.image.load(str(icon_path)).convert_alpha()
                if size is not None:
                    surface = pygame.transform.smoothscale(surface, size)
            except Exception as exc:
                self._logger.warning(f"Failed to load icon '{icon_path}': {exc}")

        if surface is None:
            if name not in self._missing_logged:
                self._logger.debug(f"Icon '{name}' not found – using placeholder")
                self._missing_logged.add(name)
            w, h = size if size else (24, 24)
            surface = pygame.Surface((w, h), pygame.SRCALPHA)
            surface.fill((80, 90, 110, 180))

        self._icons[cache_key] = surface
        return surface

    def get_texture(self, name: str, size: Optional[Tuple[int, int]] = None) -> pygame.Surface:
        """
        Load and cache a texture. Returns a checkerboard placeholder on failure.
        """
        cache_key = f"{name}_{size}" if size else name
        if cache_key in self._textures:
            return self._textures[cache_key]

        texture_path = Path(config.TEXTURES_DIR) / f"{name}.png"
        surface: Optional[pygame.Surface] = None

        if texture_path.exists():
            try:
                surface = pygame.image.load(str(texture_path)).convert_alpha()
                if size is not None:
                    surface = pygame.transform.smoothscale(surface, size)
            except Exception as exc:
                self._logger.warning(f"Failed to load texture '{texture_path}': {exc}")

        if surface is None:
            if name not in self._missing_logged:
                self._logger.debug(f"Texture '{name}' not found – using placeholder")
                self._missing_logged.add(name)
            w, h = size if size else (64, 64)
            surface = self._create_checkerboard(w, h)

        self._textures[cache_key] = surface
        return surface

    def _create_checkerboard(self, width: int, height: int, cell: int = 8) -> pygame.Surface:
        """Generate a simple checkerboard placeholder surface."""
        surface = pygame.Surface((width, height))
        color_a = (50, 55, 65)
        color_b = (70, 78, 90)
        for y in range(0, height, cell):
            for x in range(0, width, cell):
                color = color_a if ((x // cell) + (y // cell)) % 2 == 0 else color_b
                pygame.draw.rect(surface, color, (x, y, cell, cell))
        return surface

    def clear_cache(self) -> None:
        """Release all cached assets."""
        self._fonts.clear()
        self._icons.clear()
        self._textures.clear()
        self._missing_logged.clear()
        self._logger.info("Asset cache cleared")
