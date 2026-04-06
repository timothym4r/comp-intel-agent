"""Application entrypoint."""

from app.api.router import create_app

app = create_app()

