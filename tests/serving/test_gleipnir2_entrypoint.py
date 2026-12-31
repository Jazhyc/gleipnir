"""The version 2 image's entrypoint: serve by default, or run a given command."""

import subprocess

import pytest

from gleipnir.repository import repo_root

IMAGE = repo_root(__file__) / "experiments/release_serving/gleipnir2"
PYTHON = "/opt/gleipnir/venv/bin/python"


def run(tmp_path, *args, key=""):
    """Run the script with its fixed paths moved under ``tmp_path``."""
    text = (IMAGE / "entrypoint.sh").read_text()
    for old, new in (
        (PYTHON, "python"),
        ("/start.sh >", "ssh >"),
        ("/var/log/", ""),
        ("/opt/gleipnir/repo", ""),
    ):
        assert old in text
        text = text.replace(old, f"{tmp_path}/{new}")
    for name in ("python", "ssh"):
        stub = tmp_path / name
        stub.write_text(f'#!/bin/bash\necho {name} "$@"\n')
        stub.chmod(0o755)
    script = tmp_path / "entrypoint.sh"
    script.write_text(text + "\n")
    done = subprocess.run(
        ["bash", str(script), *args],
        env={"PATH": "/usr/bin:/bin", "PUBLIC_KEY": key},
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    return done.stdout.strip()


@pytest.mark.parametrize("args", [(), ("--prefix-caching", "--", "--x", "a b")])
def test_options_go_to_the_server(tmp_path, args):
    expected = ["python -m experiments.release_serving.gleipnir2.serve", *args]
    assert run(tmp_path, *args) == " ".join(expected)
    assert not (tmp_path / "gleipnir-ssh-start.log").exists()


def test_a_command_replaces_the_server(tmp_path):
    assert run(tmp_path, "echo", "hello", key="ssh-ed25519 A") == "hello"


def test_public_key_starts_ssh_beside_the_server(tmp_path):
    assert run(tmp_path, key="ssh-ed25519 A").startswith("python -m")
    assert (tmp_path / "gleipnir-ssh-start.log").exists()


def test_image_ships_no_host_keys():
    text = (IMAGE / "Dockerfile").read_text()
    assert "rm -f /etc/ssh/ssh_host_*" in text
    assert "ssh-keygen -A" in (IMAGE.parent / "image/slim/start.sh").read_text()
