"""Semantic traits owned by operation classes."""

from __future__ import annotations

from enum import StrEnum


class OpTrait(StrEnum):
    PURE = "pure"
    MAY_RAISE = "may_raise"
    DISCARDABLE = "discardable"
    HOST = "host"
    NO_CSE = "no_cse"
    ELEMENTWISE = "elementwise"
    REDUCTION = "reduction"
    SCAN = "scan"
    ORDERING = "ordering"
    INDEXING = "indexing"
    CREATION = "creation"
    VIEW = "view"
    LINALG = "linalg"
    FFT = "fft"
    REGION_BRANCH = "region_branch"


def produces_c_layout(operation):
    """Whether this operation lays its result out in C order.

    The layout question an allocated array answers from its flags, put to
    the operation that will make one instead: a view or an explicitly
    Fortran-ordered producer makes no promise, and a library call lays out
    whatever the library does.  An operation answers it, so an array that
    exists and one that is still waiting on a call are asking the same
    thing.

    It lives beside the traits rather than with the operands because a
    deferred array asks it, and the operands are what a deferred array is
    one of.
    """
    return not (OpTrait.VIEW in operation.traits
                or operation.attrs.get('order') == 'F'
                or operation.attrs.get('layout') == 'library')
