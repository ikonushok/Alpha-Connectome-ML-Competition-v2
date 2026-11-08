from pathlib import Path
from types import SimpleNamespace

from alpha_connectome import research_t06_gpu_backend as backend


def test_runtime_contract_is_pinned_to_gpu_only_image():
    assert backend.IMAGE_ID.startswith("sha256:")
    assert len(backend.IMAGE_ID) == 71
    assert backend.GPU_UUID.startswith("GPU-")
    command = backend._base_command(Path.cwd())
    assert command[:5] == ["docker", "run", "--rm", "--gpus", "all"]
    assert backend.IMAGE in command
    assert backend.WORKER == command[-1]


def test_validate_runtime_rejects_another_image(monkeypatch):
    outputs = iter(("sha256:" + "0" * 64 + "\n", ""))

    def fake_run(_command, **_kwargs):
        return SimpleNamespace(stdout=next(outputs))

    monkeypatch.setattr(backend, "_run", fake_run)
    try:
        backend.validate_runtime()
    except RuntimeError as error:
        assert "image differs" in str(error)
    else:
        raise AssertionError("another GPU runtime image was accepted")


def test_mount_is_explicit_and_readonly(tmp_path):
    value = backend._mount(tmp_path, "/workspace", readonly=True)
    assert value == f"type=bind,source={tmp_path.resolve()},target=/workspace,readonly"
