"""run_lmms_eval.py: lmms-eval runs data parallel over every visible GPU, one process per GPU."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("run_lmms_eval", os.path.join(ROOT, "run_lmms_eval.py"))
rle = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rle)

ARGS = ["--model", "onboard_gemma4", "--tasks", "mmstar,pope", "--output_path", "/x"]


def _n(cmd):
    return int(cmd[cmd.index("--num_processes") + 1])


def test_relaunch_one_process_per_gpu():
    cmd = rle.relaunch_command(ARGS, 4, {})
    assert cmd[1:3] == ["-m", "accelerate.commands.launch"] and "--multi_gpu" in cmd and _n(cmd) == 4
    assert cmd[-len(ARGS):] == ARGS and os.path.basename(cmd[-len(ARGS) - 1]) == "run_lmms_eval.py"
    assert 0 < int(cmd[cmd.index("--main_process_port") + 1]) < 65536


def test_no_relaunch():
    assert rle.relaunch_command(ARGS, 1, {}) is None  # one GPU (trajectory_eval's per-GPU jobs)
    assert rle.relaunch_command(ARGS, 4, {"LOCAL_RANK": "0", "RANK": "0", "WORLD_SIZE": "4"}) is None  # already launched
    assert rle.relaunch_command(ARGS, 4, {"ONBOARD_LMMS_PROCESSES": "1"}) is None
    assert rle.relaunch_command(["--tasks", "list"], 4, {}) is None
    assert rle.relaunch_command(["--help"], 4, {}) is None


def test_process_cap():
    assert _n(rle.relaunch_command(ARGS, 4, {"ONBOARD_LMMS_PROCESSES": "2"})) == 2
    assert _n(rle.relaunch_command(ARGS, 2, {"ONBOARD_LMMS_PROCESSES": "8"})) == 2


def test_output_path():
    assert rle._output_path(ARGS) == "/x" and rle._output_path(["--output_path=/y"]) == "/y" and rle._output_path([]) is None
