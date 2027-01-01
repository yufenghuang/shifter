"""Ownership while something is built from parts, and its release whatever fails.

Rules, for a recipe as for the engine: whoever builds holds every finished part until the whole exists; a failure
releases them newest first; one that cannot be released does not keep the others from being released, stays owned
so that it can be tried again, and never hides the error that started it.
"""
from __future__ import annotations

import logging
from contextlib import contextmanager

_abandoned: list = []


def abandoned() -> list:
    """Resources of failed constructions that could not be released. They are kept here because their memory may still
    be in use; ``close()`` on one tries again."""
    return list(_abandoned)


def attempt(errors, call, *args) -> bool:
    """Whether ``call`` succeeded; its error joins ``errors``."""
    try:
        call(*args)
    except Exception as error:
        errors.append(error)
        return False
    return True


def add_note(error, text):
    """`BaseException.add_note`, which Python 3.10 does not have. There the text is kept in the same place and logged,
    because that version's tracebacks do not print it. It never raises: it runs while an error is being handled."""
    try:
        error.add_note(text)
    except AttributeError:
        try:
            error.__notes__ = [*getattr(error, "__notes__", ()), text]
        except AttributeError:              # an exception without a dictionary
            pass
        logging.getLogger(__name__).error("%s: %s", type(error).__name__, text)


def note(error, others):
    for other in others:
        add_note(error, f"cleanup also failed: {other!r}")


def raise_first(errors):
    if errors:
        note(errors[0], errors[1:])
        raise errors[0]


@contextmanager
def or_return(give_back, *args):
    """What is done with something just acquired: if it fails, ``give_back(*args)`` returns that thing and the first error is the one raised."""
    try:
        yield
    except BaseException as error:
        try:
            give_back(*args)
        except BaseException as again:
            note(error, (again,))
        raise


class Resources:
    """What has been built so far. Use it as a context manager while building: an error releases everything, and leaving
    without one does too unless :meth:`keep` was called: then what was built closes them with :meth:`close`."""

    def __init__(self):
        self._closers, self._kept = [], False

    def callback(self, close, *args):
        self._closers.append((close, args))

    def keep(self):
        """Everything exists. Call it last: nothing after it is covered."""
        self._kept = True

    def _release(self) -> list:
        errors, kept = [], []
        while self._closers:
            close, args = self._closers.pop()
            if not attempt(errors, close, *args):
                kept.append((close, args))
        self._closers = kept[::-1]
        return errors

    def close(self):
        """Release everything. What fails stays owned: its error is raised, and calling this again retries only that."""
        errors = self._release()
        if not errors and self in _abandoned:
            _abandoned.remove(self)
        raise_first(errors)

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        if error is not None:
            note(error, self._release())
            if self._closers:
                _abandoned.append(self)
        elif not self._kept:
            self.close()
        return False
