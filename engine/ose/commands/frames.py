"""Named scratch datasets for `frame create`, `frame name { ... }`, and `frame drop`."""

import re
from contextlib import contextmanager

from ..dataset import Dataset
from ..errors import Unsupported
from ..interp import command


def _frame_name(name):
    if name == "default" or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,31}", name):
        error = Unsupported("frame expects one non-default frame name")
        error.cmd = "frame"
        raise error
    return name


@command("frame")
def cmd_frame(it, rest):
    parts = rest.split(maxsplit=1)
    if len(parts) != 2 or parts[0] not in ("create", "drop") or it.in_data_frame:
        raise Unsupported("frame syntax outside create, scoped block and drop")
    action, arg = parts
    name = _frame_name(arg)
    if action == "create":
        if name in it.data_frames:
            raise Unsupported("frame create with an existing name")
        it.data_frames[name] = Dataset()
    else:
        if name not in it.data_frames:
            raise Unsupported("frame drop with an unknown name")
        del it.data_frames[name]


def is_frame_block(block):
    return block.head.text.split(None, 1)[0:1] == ["frame"]


@contextmanager
def frame_scope(it, block):
    """Run the body against the named frame's dataset; the caller's dataset object
    comes back on return, a captured error or a refusal."""
    from .control import _head
    it.cur_lineno = block.head.lineno
    name = _frame_name(_head(it, block)[1])
    if it.in_data_frame or name not in it.data_frames or not block.close.lineno or block.close.text != "}":
        error = Unsupported("nested, unknown or unterminated frame block")
        error.cmd = "frame"
        raise error
    caller = it.ds
    it.ds = it.data_frames[name]
    it.ds.varabbrev = it.settings["varabbrev"] == "on"
    it.in_data_frame = True
    try:
        yield
    finally:
        # `use` replaces the dataset object, so retain the new object in the named frame.
        it.data_frames[name] = it.ds
        it.ds = caller
        it.in_data_frame = False


def run_frame(it, rest, block):
    """A frame block inside a loop or program body: no echo of its own."""
    with frame_scope(it, block):
        it.run_tree(block.body, echo=False)
