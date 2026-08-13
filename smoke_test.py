"""Install smoke test: record then replay a tool against the *installed* wheel.

Run by the CI ``package`` job after ``pip install dist/*.whl`` to prove the
distribution contract (not just the editable dev install) works end to end.
"""

import tempfile

from tracetape import VCR

root = tempfile.mkdtemp(prefix="tracetape_smoke_")

v = VCR("smoke", mode="record", store_root=root)


@v.tool
def add(a, b):
    return a + b


with v.run():
    assert add(2, 3) == 5

v2 = VCR("smoke", mode="replay", store_root=root)


@v2.tool
def add(a, b):
    return -1  # must not be called during replay


with v2.run():
    assert add(2, 3) == 5

print("smoke ok")
