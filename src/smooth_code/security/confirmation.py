import asyncio
import json
import os
import sys
from collections.abc import Awaitable, Callable

from rich.console import Console
from rich.text import Text

from smooth_code.security.models import Approval, ApprovalRequest

_CHOICES = {"a": Approval.ONCE, "s": Approval.SESSION, "p": Approval.ALWAYS, "d": Approval.DENY}
_PREVIEW_LENGTH = 1200


class TerminalConfirmation:
    def __init__(
        self, console: Console, *, secret: str = "", read: Callable[[], Awaitable[str]] | None = None,
    ) -> None:
        self._console = console
        self._secret = secret
        self._read = read

    async def __call__(self, request: ApprovalRequest) -> Approval:
        if self._read is None and not (sys.stdin and sys.stderr and sys.stdin.isatty() and sys.stderr.isatty()):
            return Approval.DENY

        header = f"工具 {request.tool}，来源 {request.source}，操作 {request.operation}"
        if request.outside_workspace:
            header += "，访问工作区外路径"
        self._console.print(Text(terminal_text(_redact(header, self._secret))))
        if request.target is not None:
            self._console.print(Text(f"目标 {terminal_text(_redact(str(request.target), self._secret))}"))
        arguments = json.dumps(_redact(request.arguments, self._secret), ensure_ascii=False, indent=2)
        arguments = terminal_text(arguments, multiline=True)
        self._console.print(Text(arguments[:_PREVIEW_LENGTH]))
        long = len(arguments) > _PREVIEW_LENGTH
        if long:
            self._console.print(Text("参数预览已截断，按 v 查看完整参数。"))

        self._console.print(Text("等待审批。审批期间暂停整轮任务计时。"))
        read = self._read if self._read is not None else _read_choice
        session = "  [s] 本会话允许" if request.session_available else ""
        while True:
            options = f"[a] 允许一次{session}  [p] 永久允许  [d] 拒绝"
            self._console.print(Text(options + ("  [v] 查看参数" if long else "")))
            choice = (await read()).strip().lower()
            if choice == "v" and long:
                self._console.print(Text(arguments))
            elif choice in _CHOICES and (choice != "s" or request.session_available):
                return _CHOICES[choice]
            elif not choice:
                return Approval.DENY


def _redact(value, secret: str):
    if isinstance(value, str):
        return value.replace(secret, "[已隐藏]") if secret else value
    if isinstance(value, list):
        return [_redact(item, secret) for item in value]
    if isinstance(value, dict):
        return {_redact(key, secret): _redact(item, secret) for key, item in value.items()}
    return value


def terminal_text(value: str, *, multiline: bool = False) -> str:
    return "".join(
        char if char.isprintable() or (multiline and char in "\n\t") else ascii(char)[1:-1]
        for char in value
    )


async def _read_choice() -> str:
    if os.name == "nt":
        import msvcrt

        while True:
            if msvcrt.kbhit():
                char = msvcrt.getwch()
                if char in ("\0", "\xe0"):
                    msvcrt.getwch()
                elif char == "\x03":
                    raise KeyboardInterrupt
                elif char in "aAsSpPdDvV\r\x1b":
                    return char if char != "\x1b" else ""
            await asyncio.sleep(0.05)

    loop = asyncio.get_running_loop()
    fd = sys.stdin.fileno()
    pending = loop.create_future()

    def ready() -> None:
        if not pending.done():
            try:
                pending.set_result(os.read(fd, 4096).decode("utf-8", errors="replace"))
            except OSError:
                pending.set_result("")

    loop.add_reader(fd, ready)
    try:
        return await pending
    finally:
        loop.remove_reader(fd)
