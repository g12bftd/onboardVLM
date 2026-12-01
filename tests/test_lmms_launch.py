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


def test_doc_to_visual_patch_keeps_keyword_only_parameters_out():
    """lmms-eval 0.7.4 called mmmu_doc_to_visual(doc, *, interleaved=False) with 2 positional arguments."""

    def mmmu_like(doc, *, interleaved=False):
        return ["img", doc, interleaved]

    def with_kwargs(doc, kw):
        return ["img", doc, kw]

    class Cfg:
        doc_to_visual = None

    class Task:  # the shape of lmms_eval.api.task.ConfigurableTask.doc_to_visual in 0.7.4
        def __init__(self, fn, kw):
            self.config, self.lmms_eval_specific_kwargs = Cfg(), kw
            self.config.doc_to_visual = fn

        def doc_to_visual(self, doc):
            import inspect

            fn = self.config.doc_to_visual
            return fn(doc, self.lmms_eval_specific_kwargs) if self.lmms_eval_specific_kwargs is not None and len(inspect.signature(fn).parameters) == 2 else fn(doc)

    kw = {"prompt_type": "format"}
    try:
        Task(mmmu_like, kw).doc_to_visual("d")
        raise AssertionError("the unpatched behaviour should fail")
    except TypeError:
        pass
    rle.patch_doc_to_visual(Task)
    rle.patch_doc_to_visual(Task)  # idempotent
    assert Task(mmmu_like, kw).doc_to_visual("d") == ["img", "d", False]
    assert Task(with_kwargs, kw).doc_to_visual("d") == ["img", "d", kw]
