"""Tests for the main.py command line entry point."""
from __future__ import annotations

import importlib.util
import subprocess
import sys

import pytest

from src.utils.config import PROJECT_ROOT

# Load root main.py explicitly so api/main.py cannot shadow it in sys.modules
_spec = importlib.util.spec_from_file_location("root_main", PROJECT_ROOT / "main.py")
main = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(main)


def test_every_command_maps_to_an_existing_script():
    for name, script in main.SCRIPTS.items():
        assert (PROJECT_ROOT / "scripts" / script).is_file(), name


def test_script_commands_pass_extra_arguments_through():
    command = main.build_command("train", ["--arch", "cnn", "--epochs", "3"])
    assert command[0] == sys.executable and command[1].endswith("train.py")
    assert command[2:] == ["--arch", "cnn", "--epochs", "3"]


def test_ui_command_uses_port_5000_and_the_project_database():
    command = main.build_command("ui", [])
    assert "mlflow" in command and "ui" in command
    assert command[command.index("--port") + 1] == "5000"
    assert command[command.index("--backend-store-uri") + 1].endswith("/mlflow.db")


def test_test_command_defaults_to_quiet_pytest():
    assert main.build_command("test", [])[-2:] == ["pytest", "-q"]


def test_unknown_command_is_rejected():
    with pytest.raises(ValueError):
        main.build_command("banana", [])
    with pytest.raises(SystemExit):
        main.main(["banana"])


def test_main_runs_the_environment_check_in_a_subprocess():
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "main.py"), "check"],
                            capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert result.returncode == 0 and "ALL CHECKS PASSED" in result.stdout


def test_help_lists_all_commands():
    result = subprocess.run([sys.executable, str(PROJECT_ROOT / "main.py"), "--help"],
                            capture_output=True, text=True, cwd=PROJECT_ROOT)
    assert result.returncode == 0
    for name in ("benchmark", "tune", "register", "predict", "ui"):
        assert name in result.stdout