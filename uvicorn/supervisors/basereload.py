from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from socket import socket
from types import FrameType
from typing import Any

from uvicorn._ansi import style
from uvicorn._subprocess import get_subprocess, spawn
from uvicorn.config import Config

HANDLED_SIGNALS = (
    signal.SIGINT,  # Unix signal 2. Sent by Ctrl+C.
    signal.SIGTERM,  # Unix signal 15. Sent by `kill <pid>`.
)

logger = logging.getLogger("uvicorn.error")


def _notify_when_started(target: Callable[..., Any], ready: Any) -> None:
    """Set the readiness event once the worker's server has started accepting connections."""
    while isinstance(target, partial):
        target = target.func
    server = getattr(target, "__self__", None)
    if server is not None and hasattr(server, "started"):
        # ``Server.started`` becomes true only after the lifespan startup completed and
        # the listening sockets were handed to the event loop.
        while not server.started:
            if getattr(server, "should_exit", False):
                return
            time.sleep(0.05)
    ready.set()


def _run_target(target: Callable[..., Any], ready: Any, sockets: list[socket] | None = None) -> Any:
    threading.Thread(target=_notify_when_started, args=(target, ready), daemon=True).start()
    return target(sockets)


class _ReloadProcess:
    """A spawned worker with a readiness event shared with the reloader."""

    def __init__(
        self,
        config: Config,
        target: Callable[[list[socket] | None], None],
        sockets: list[socket],
    ) -> None:
        self.ready = spawn.Event()
        self.process = get_subprocess(
            config=config,
            target=partial(_run_target, target, self.ready),
            sockets=sockets,
        )

    def start(self) -> None:
        self.process.start()

    def wait_until_ready(self, timeout: float, should_exit: threading.Event | None = None) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if should_exit is not None and should_exit.is_set():
                return False
            if self.ready.is_set():
                return True
            if not self.process.is_alive():
                return False
            time.sleep(0.05)
        return self.ready.is_set()

    def terminate(self) -> None:
        self.process.terminate()

    def kill(self) -> None:
        self.process.kill()

    def join(self) -> None:
        self.process.join()

    @property
    def pid(self) -> int | None:
        return self.process.pid

    def is_alive(self) -> bool:
        return self.process.is_alive()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.process, name)


class BaseReload:
    def __init__(
        self,
        config: Config,
        target: Callable[[list[socket] | None], None],
        sockets: list[socket],
    ) -> None:
        self.config = config
        self.target = target
        self.sockets = sockets
        self.should_exit = threading.Event()
        self.pid = os.getpid()
        self.is_restarting = False
        self.reloader_name: str | None = None
        self._draining: list[_ReloadProcess] = []

    def signal_handler(self, sig: int, frame: FrameType | None) -> None:  # pragma: full coverage
        """
        A signal handler that is registered with the parent process.
        """
        if sys.platform == "win32" and self.is_restarting:
            self.is_restarting = False
        else:
            self.should_exit.set()

    def run(self) -> None:
        self.startup()
        for changes in self:
            if changes:
                logger.warning(
                    "%s detected changes in %s. Reloading...",
                    self.reloader_name,
                    ", ".join(map(_display_path, changes)),
                )
                self.restart()

        self.shutdown()

    def pause(self) -> None:
        if self.should_exit.wait(self.config.reload_delay):
            raise StopIteration()

    def __iter__(self) -> Iterator[list[Path] | None]:
        return self

    def __next__(self) -> list[Path] | None:
        self._reap_draining()
        return self.should_restart()

    def startup(self) -> None:
        message = f"Started reloader process [{self.pid}] using {self.reloader_name}"
        color_message = "Started reloader process [{}] using {}".format(
            style(str(self.pid), fg="cyan", bold=True),
            style(str(self.reloader_name), fg="cyan", bold=True),
        )
        logger.info(message, extra={"color_message": color_message})

        for sig in HANDLED_SIGNALS:
            signal.signal(sig, self.signal_handler)

        self.process = self._start_process()

    def _start_process(self) -> _ReloadProcess:
        process = _ReloadProcess(self.config, self.target, self.sockets)
        process.start()
        return process

    def restart(self) -> None:
        new_process = self._start_process()

        if not new_process.wait_until_ready(self.config.timeout_worker_healthcheck, self.should_exit):
            new_process.kill()
            new_process.join()
            if not self.should_exit.is_set():
                logger.error(
                    "New server process [%s] failed to start; keeping the current process [%s].",
                    new_process.pid,
                    self.process.pid,
                )
            return

        old_process = self.process
        self.process = new_process

        self._terminate(old_process)
        self._draining.append(old_process)
        self._reap_draining()

    def _terminate(self, process: _ReloadProcess) -> None:
        if sys.platform == "win32":  # pragma: py-not-win32
            self.is_restarting = True
            if process.pid is not None:
                os.kill(process.pid, signal.CTRL_C_EVENT)

            # This is a workaround to ensure the Ctrl+C event is processed
            sys.stdout.write(" ")  # This has to be a non-empty string
            sys.stdout.flush()
        else:  # pragma: py-win32
            process.terminate()

    def _reap_draining(self) -> None:
        """Reap workers that finished draining without blocking on ones still serving requests."""
        for process in list(self._draining):
            if not process.is_alive():
                process.join()
                self._draining.remove(process)

    def shutdown(self) -> None:
        processes = [self.process, *self._draining]
        self._draining.clear()
        for process in processes:
            self._terminate(process)
        for process in processes:
            process.join()

        for sock in self.sockets:
            sock.close()

        message = f"Stopping reloader process [{str(self.pid)}]"
        color_message = "Stopping reloader process [{}]".format(style(str(self.pid), fg="cyan", bold=True))
        logger.info(message, extra={"color_message": color_message})

    def should_restart(self) -> list[Path] | None:
        raise NotImplementedError("Reload strategies should override should_restart()")


def _display_path(path: Path) -> str:
    try:
        return f"'{path.relative_to(Path.cwd())}'"
    except ValueError:
        return f"'{path}'"
