---
name: Bug Report
about: Report a bug in TraceTape
title: "[BUG] "
labels: bug
---

**Describe the bug**
A clear description of what the bug is.

**To Reproduce**
```bash
# Minimal reproduction
tt record demo -- python agent.py
tt replay demo -- python agent.py
```

**Expected behavior**
What you expected to happen.

**Actual behavior**
What actually happened (include full error output).

**Environment**
- TraceTape version: (`tt --version`)
- Python version:
- OS:
- OpenAI SDK version (if applicable):

**Trace file (if relevant)**
Attach or paste the `.tracetape/runs/<name>/manifest.json` (secrets are auto-redacted).
