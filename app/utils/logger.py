"""
Logger simple et centralisé.

Pourquoi pas juste print() ? Parce que sur un hébergeur comme Render/Railway,
les logs structurés avec timestamp + niveau (INFO/ERROR) sont essentiels pour
déboguer un bot qui tourne en arrière-plan sans terminal interactif.
"""

import logging
import sys


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:  # évite les handlers dupliqués si get_logger est appelé plusieurs fois
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger
