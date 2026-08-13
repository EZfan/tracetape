"""v0.2.1 workspace state capture/restore tests."""

from tracetape import VCR
from tracetape.state import WorkspaceBackend
from tracetape.storage import BlobStore


def test_workspace_capture_restore_roundtrip(tmp_path):
    ws = tmp_path / "ws"
    (ws / "sub").mkdir(parents=True)
    (ws / "a.txt").write_text("hello")
    (ws / "sub" / "b.txt").write_bytes(b"\x00\x01\x02")
    bs = BlobStore(tmp_path / "blobs")
    wb = WorkspaceBackend(ws, bs)
    ref = wb.capture()

    # mutate the workspace after capturing
    (ws / "a.txt").write_text("CHANGED")
    (ws / "c.txt").write_text("new")
    (ws / "sub" / "b.txt").unlink()

    dest = tmp_path / "dest"
    wb.restore(ref, dest)  # restore the captured (pre-mutation) state
    assert (dest / "a.txt").read_text() == "hello"
    assert (dest / "sub" / "b.txt").read_bytes() == b"\x00\x01\x02"
    assert not (dest / "c.txt").exists()


def test_workspace_ignores_vcs_and_store(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "keep.txt").write_text("x")
    (ws / ".git").mkdir()
    (ws / ".git" / "config").write_text("g")
    (ws / ".tracetape").mkdir()
    (ws / ".tracetape" / "run.json").write_text("{}")
    bs = BlobStore(tmp_path / "blobs")
    wb = WorkspaceBackend(ws, bs)

    dest = tmp_path / "d"
    wb.restore(wb.capture(), dest)
    assert (dest / "keep.txt").exists()
    assert not (dest / ".git").exists()
    assert not (dest / ".tracetape").exists()


def test_record_captures_state_checkpoints(store_root, tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    v = VCR("s", mode="record", store_root=store_root, report=False, workspace=ws)

    @v.tool
    def write_file(name, content):
        (ws / name).write_text(content)
        return "ok"

    with v.run():
        write_file("a.txt", "A")
        write_file("b.txt", "B")

    run = v.store.load("s")
    assert run.manifest.get("state_initial")  # captured at run start
    assert all(s.state_after for s in run.spans)  # every span has a checkpoint

    # restoring the final boundary state materializes both files
    blobs = BlobStore(v.store.run_dir("s") / "blobs")
    dest = tmp_path / "dest"
    WorkspaceBackend(ws, blobs).restore(run.spans[-1].state_after, dest)
    assert (dest / "a.txt").read_text() == "A"
    assert (dest / "b.txt").read_text() == "B"
