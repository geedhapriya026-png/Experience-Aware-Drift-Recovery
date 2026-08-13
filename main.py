"""
Experience-Aware Drift Recovery – application entry point.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> int:
    from core.logger import AppLogger
    from core.application import Application

    logger = AppLogger.get()
    try:
        app = Application()
        app.run()
        return 0
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
        return 0
    except Exception:
        logger.error("Fatal error:\n%s", traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
