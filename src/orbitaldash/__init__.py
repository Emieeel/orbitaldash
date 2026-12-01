"""Public package interface for orbitaldash.

Exports:
	- :func:`orbitaldash.app.launch_app`: Entry point to start the Dash UI.
	- :mod:`orbitaldash.export`: static images (PDF, SVG, PNG) without a browser.

``launch_app`` is imported on first use, so that ``orbitaldash.export`` works without Dash.
"""

__all__ = ["launch_app"]


def __getattr__(name):
    if name == "launch_app":
        from .app import launch_app

        return launch_app
    raise AttributeError(f"module 'orbitaldash' has no attribute {name!r}")
