# Copyright DB InfraGO AG and contributors
# SPDX-License-Identifier: MIT

"""Tool-layer error translation: one place mapping ``PolarionError`` subclasses
to the LLM-facing ``PermissionError`` / ``ValueError`` / ``RuntimeError`` every
tool used to hand-roll. Message wording (entity nouns, list-tool hints) stays at
the call site — passed in — so no context is lost across ~40 former blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager

from polarion_mcp.core.exceptions import (
    PolarionAuthError,
    PolarionError,
    PolarionNotFoundError,
)


@contextmanager
def translate_polarion_errors(
    *,
    action: str,
    not_found: str | None = None,
    runtime_detail: str | None = None,
    extra: Callable[[PolarionError], Exception | None] | None = None,
) -> Iterator[None]:
    """Translate ``PolarionError`` subclasses raised inside the block.

    ``action`` fills both the auth message (``Cannot {action} -- ...``) and the
    generic runtime message (``Failed to {action}: {message}``). ``not_found``
    is the full ``ValueError`` text for a 404; ``None`` re-raises the 404
    unchanged (caller handles it, e.g. deferred existence checks).
    ``runtime_detail`` overrides the ``{action}`` clause of the runtime message
    when a tool wants extra context (e.g. a specific id). ``extra`` handles
    non-standard statuses (409/413): return a replacement exception, or ``None``
    to fall through to the generic ``RuntimeError``.
    """
    try:
        yield
    except PolarionNotFoundError:
        if not_found is None:
            raise
        raise ValueError(not_found) from None
    except PolarionAuthError as exc:
        raise PermissionError(
            f"Cannot {action} -- check your POLARION_PAT permissions."
        ) from exc
    except PolarionError as exc:
        if extra is not None:
            replacement = extra(exc)
            if replacement is not None:
                raise replacement from exc
        detail = runtime_detail if runtime_detail is not None else action
        raise RuntimeError(f"Failed to {detail}: {exc.message}") from exc


__all__: list[str] = ["translate_polarion_errors"]
