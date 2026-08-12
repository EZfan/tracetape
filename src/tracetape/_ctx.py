"""Process-local handle to the currently-active TraceTape runtime.

Kept in its own module so that :mod:`tracetape.session` and the adapter
modules can both import it without a circular import.
"""

from __future__ import annotations

import contextvars

#: The active :class:`tracetape.session.Runtime` while inside ``with vcr.run()``,
#: or ``None`` outside one. Adapters consult this to decide whether a call is
#: being recorded/replayed or should just pass through live.
current: contextvars.ContextVar = contextvars.ContextVar("tracetape_runtime", default=None)
