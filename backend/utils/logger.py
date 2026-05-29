"""
Logger Setup — Beautiful, structured logging using loguru.

Features:
- Color-coded console output
- Rotating file logs with auto-cleanup
- UTF-8 throughout (Arabic text works correctly)

Usage:
    from backend.utils.logger import get_logger
    log = get_logger(__name__)
    log.info("Processing started")
"""

import sys

from loguru import logger

from backend.core.config import get_absolute_path, get_settings

_configured = False


def setup_logger() -> None:
    """Configure the global loguru logger (idempotent)."""
    global _configured
    if _configured:
        return

    settings = get_settings()
    log_config = settings.logging

    logger.remove()  # Remove default handler

    # Console handler
    if log_config.console_logging:
        logger.add(
            sys.stderr,
            level=log_config.level,
            format=(
                "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                "<level>{level: <8}</level> | "
                "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                "<level>{message}</level>"
            ),
            colorize=True,
            backtrace=True,
            diagnose=True,
        )

    # File handler (rotating)
    if log_config.file_logging:
        logs_dir = get_absolute_path(settings.paths.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)

        logger.add(
            str(logs_dir / "crm_intelligence_{time:YYYY-MM-DD}.log"),
            level=log_config.level,
            format=(
                "{time:YYYY-MM-DD HH:mm:ss.SSS} | "
                "{level: <8} | "
                "{name}:{function}:{line} | "
                "{message}"
            ),
            rotation=log_config.rotation,
            retention=log_config.retention,
            compression="zip",
            encoding="utf-8",      # Critical for Arabic
            enqueue=True,
        )

    _configured = True
    logger.info("✓ Logger initialized")


def get_logger(name: str = "crm_intelligence"):
    """Get a logger bound to a specific module."""
    if not _configured:
        setup_logger()
    return logger.bind(name=name)


if __name__ == "__main__":
    log = get_logger("test")
    log.debug("Debug message")
    log.info("Info message")
    log.warning("Warning")
    log.error("Error")
    log.success("Success")
    log.info("اختبار العربية — Arabic test")
    log.info("Mixed: العميل قام بـ Login بنجاح")
    print("\n✅ Logger working!")
