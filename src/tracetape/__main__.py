"""Allow ``python -m tracetape`` as an alias for the ``tt`` CLI."""

import sys

from .cli.main import main

if __name__ == "__main__":
    sys.exit(main())
