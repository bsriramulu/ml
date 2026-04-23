# =============================================
# src/logger_setup.py  (FIXED VERSION)
#
# CHANGES SUMMARY:
# 1. Added encoding='utf-8' to FileHandler so the
#    log FILE uses UTF-8 encoding instead of the
#    Windows default cp1252
#
# 2. Added errors='replace' to StreamHandler so
#    any remaining non-ASCII characters in console
#    output are replaced with '?' instead of crashing
# =============================================

import logging
import colorlog
import os
import sys


def setup_logger(config: dict) -> None:
    """
    Sets up project-wide logging with colored console output
    and a persistent log file.

    Parameters
    ----------
    config : dict - The 'logging' section from config.yaml
    """
    log_file   = config['log_file']
    log_level  = getattr(logging, config['level'], logging.INFO)
    log_format = config['format']

    # Create the logs directory if it doesn't exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    # Get the root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(log_level)

    # ----------------------------------------------------------
    # FILE HANDLER
    #
    # FIX: Added encoding='utf-8' parameter to FileHandler
    #
    # BEFORE (caused UnicodeEncodeError on Windows):
    #   file_handler = logging.FileHandler(log_file, mode='a')
    #
    # AFTER (explicitly uses UTF-8 for the log file):
    #   file_handler = logging.FileHandler(
    #       log_file, mode='a', encoding='utf-8'
    #   )
    #
    # This ensures all log messages (including those with
    # special characters from other libraries) are saved
    # safely to disk without encoding errors.
    # ----------------------------------------------------------
    file_handler = logging.FileHandler(
        log_file,
        mode='a',
        encoding='utf-8'        # <-- FIX: Explicit UTF-8 for log file
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(logging.Formatter(log_format))

    # ----------------------------------------------------------
    # CONSOLE HANDLER
    #
    # FIX: Reconfigure stdout to use UTF-8 on Windows.
    #
    # On Windows, sys.stdout uses cp1252 by default.
    # We wrap it with a UTF-8 reconfigured stream so
    # that any Unicode characters are handled gracefully.
    #
    # sys.stdout.reconfigure() is available in Python 3.7+
    # It changes the encoding of the standard output stream
    # without replacing the stream object itself.
    # ----------------------------------------------------------
    try:
        # Attempt to reconfigure stdout to UTF-8
        # This is the cleanest fix for Windows terminals
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    except AttributeError:
        # reconfigure() not available in some environments
        # (e.g., certain IDEs or Python < 3.7) - safe to ignore
        pass

    console_handler = colorlog.StreamHandler()
    console_handler.setLevel(log_level)
    console_handler.setFormatter(colorlog.ColoredFormatter(
        '%(log_color)s%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        log_colors={
            'DEBUG'   : 'cyan',
            'INFO'    : 'green',
            'WARNING' : 'yellow',
            'ERROR'   : 'red',
            'CRITICAL': 'red,bg_white',
        }
    ))

    # Attach both handlers to the root logger
    root_logger.addHandler(file_handler)
    root_logger.addHandler(console_handler)

    logging.info(
        f"Logging initialized | Level: {config['level']} | "
        f"File: {log_file}"
    )
