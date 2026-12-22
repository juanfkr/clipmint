"""Run memory-hungry functions in a process that is thrown away afterwards."""

import multiprocessing as mp
import traceback
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any, Concatenate

from clipmint.errors import PipelineError
from clipmint.media import ProgressCallback


def _child[**P, T](
    connection: Connection,
    function: Callable[Concatenate[ProgressCallback, P], T],
    args: tuple[Any, ...],
) -> None:
    """Run the function and send progress, then its result or error, to the parent."""
    try:
        result = function(lambda value: connection.send(("progress", value)), *args)  # type: ignore[call-arg]
        connection.send(("result", result))
    except Exception:
        connection.send(("error", traceback.format_exc()))


def run_isolated[T](function: Callable[..., T], *args: object, on_progress: ProgressCallback) -> T:
    """Call ``function(on_progress, *args)`` in a new process and return its result.

    Exiting the process is the only reliable way to give the memory used by native
    libraries back to the system before the next stage starts.

    Raises:
        PipelineError: If the function fails or the process is killed.
    """
    context = mp.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    process = context.Process(target=_child, args=(sender, function, args), daemon=True)
    process.start()
    sender.close()
    try:
        while True:
            kind, value = receiver.recv()
            if kind == "progress":
                on_progress(value)
            elif kind == "error":
                raise PipelineError(f"Falha em {function.__name__}:\n{value}")
            else:
                result: T = value
                return result
    except EOFError:
        raise PipelineError(
            "O processamento foi encerrado pelo sistema, provavelmente por falta de memória. "
            "Feche outros programas e tente de novo."
        ) from None
    finally:
        receiver.close()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join()
