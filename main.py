"""Vercel / ASGI entrypoint exporting the FastAPI `app` instance."""

from jarvis.server import create_app

app = create_app()
