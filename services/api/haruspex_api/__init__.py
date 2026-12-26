"""Haruspex read-only FastAPI platform catalog and inference serving package."""

from .app import app, create_app

__all__ = ["app", "create_app"]
