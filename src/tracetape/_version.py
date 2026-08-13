"""Single source of truth for the package version.

Build metadata (pyproject ``dynamic = ["version"]``), runtime (``__version__``),
and trace provenance (manifest ``tracetape.version``) all read from here, so they
can never drift.
"""

__version__ = "0.4.1"
