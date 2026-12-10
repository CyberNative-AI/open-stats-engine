import errno


STORAGE_FAILURE_MESSAGES = {
    code: f"ose: engine storage failure ({name})"
    for code, name in errno.errorcode.items()
    if name in {"ENOSPC", "EDQUOT"}
}


class StataError(Exception):
    """A user-facing error with a return code, printed as the language does."""

    def __init__(self, msg, rc=198):
        super().__init__(msg)
        self.msg = msg
        self.rc = rc


class Unsupported(StataError):
    """Raised for anything the engine does not implement. Never guess."""

    def __init__(self, what):
        super().__init__(f"ose: not implemented: {what}", 199)
        self.what = what
        self.cmd = None  # command name, set by dispatch; used for the transcript's last line


class ControlFlow(Exception):
    """A do-file control statement unwinding the run; never an engine failure."""


class ExitDo(ControlFlow):
    """`exit` inside a do-file."""


class LoopExit(ControlFlow):
    """`continue` (next pass) or `continue, break` (leave) for the innermost loop."""

    def __init__(self, leave):
        super().__init__()
        self.leave = leave
