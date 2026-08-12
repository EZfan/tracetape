"""TraceTape adapters.

An adapter wraps one class of nondeterministic boundary (a tool, an LLM SDK,
...) and routes its calls through the active :class:`tracetape.session.Runtime`.
"""
