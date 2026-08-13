"""
Centralized application logger with console and rotating file support.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

import config


class AppLogger:
    """Singleton-style application logger."""

    _instance: Optional["AppLogger"] = None

    def __init__(self) -> None:
        if AppLogger._instance is not None:
            raise RuntimeError("AppLogger is a singleton. Use AppLogger.get().")

        self._logger = logging.getLogger(config.APP_NAME)
        self._logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
        self._logger.handlers.clear()
        self._logger.propagate = False

        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        if config.LOG_TO_CONSOLE:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self._logger.addHandler(console_handler)

        if config.LOG_TO_FILE:
            log_dir = Path(config.LOGS_DIR)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / config.LOG_FILE_NAME

            file_handler = RotatingFileHandler(
                filename=str(log_path),
                maxBytes=config.LOG_MAX_BYTES,
                backupCount=config.LOG_BACKUP_COUNT,
                encoding="utf-8",
            )
            file_handler.setFormatter(formatter)
            self._logger.addHandler(file_handler)

        AppLogger._instance = self

    @classmethod
    def get(cls) -> "AppLogger":
        if cls._instance is None:
            cls._instance = AppLogger()
        return cls._instance

    def debug(self, message: str, *args) -> None:
        self._logger.debug(message, *args)

    def info(self, message: str, *args) -> None:
        self._logger.info(message, *args)

    def warning(self, message: str, *args) -> None:
        self._logger.warning(message, *args)

    def error(self, message: str, *args) -> None:
        self._logger.error(message, *args)

    def exception(self, message: str, *args) -> None:
        self._logger.exception(message, *args)

    @property
    def logger(self) -> logging.Logger:
        return self._logger