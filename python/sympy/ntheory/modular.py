"""Exact modular arithmetic and bounded simultaneous congruences."""

from __future__ import annotations

from typing import Any, Optional, Sequence, Tuple
from .. import _exact_integer_value, _not_integer_message
from ..core import (
    _active_callback_session, _invoke_supervised_callback, _native,
)

_MAX_CONGRUENCES = 1024


def mod_inverse(a: Any, m: Any) -> int:
    """Return the exact integer inverse with the sign of the modulus.

    Admit built-in integers and supported SymPy Integer atoms through 65536
    bits per input. Binary transit, inversion and publication share bounded
    native work and the captured caller budget. The result is a built-in int;
    a proved non-inverse raises ValueError, and resource refusal remains an
    error. Moduli +/-1 have no inverse in the pinned profile. A zero modulus
    raises ZeroDivisionError for a = +/-1 and ValueError otherwise.
    """
    session = _active_callback_session()
    _charge(session)
    a_int = _exact_integer_value(a)
    if a_int is None:
        raise ValueError(_not_integer_message(a))
    m_int = _exact_integer_value(m)
    if m_int is None:
        raise ValueError(_not_integer_message(m))
    return _native.mod_inverse_fn(a_int, m_int, session=session)


def _charge(session: Any, steps: int = 0) -> None:
    if session is not None:
        try:
            session.charge_nested_steps_atomic(steps)
        except Exception:
            try:
                session.cancel()
            except Exception:
                pass
            raise


def _refuse(session: Any, message: str) -> None:
    if session is not None:
        try:
            session.cancel()
        except Exception:
            pass
    raise RuntimeError(f"congruence request: {message}")


def _collect(values: Any, session: Any, limit: int) -> tuple[int, ...]:
    result = []
    for value in values:
        _charge(session, 1)
        if len(result) >= limit:
            _refuse(session, f"at most {limit} values are admitted per input")
        integer = _exact_integer_value(value)
        if integer is None:
            raise ValueError(_not_integer_message(value))
        result.append(integer)
    _charge(session)
    return tuple(result)


def _integers(values: Any, session: Any, limit: int = _MAX_CONGRUENCES):
    # Built-in storage cannot override iteration. Unknown iterable code uses
    # the supervised callback boundary; its bounded result is still admitted
    # again as exact built-in integers by the native owner.
    if type(values) in (list, tuple, range):
        try:
            size = len(values)
        except OverflowError:
            _refuse(session, f"at most {limit} values are admitted per input")
        if size > limit:
            _refuse(session, f"at most {limit} values are admitted per input")
        return _collect(values, session, limit)
    return _invoke_supervised_callback(
        "congruence_input",
        "bounded_integer_iterable",
        None,
        _collect,
        (values, session, limit),
        input_exprs=(None,),
        session=session,
    )


def _flag(value: Any, session: Any) -> bool:
    if type(value) in (
        type(None), bool, int, float, str, bytes,
        tuple, list, dict, set, frozenset, range,
    ):
        return bool(value)
    return _invoke_supervised_callback(
        "congruence_flag",
        "boolean_option",
        None,
        bool,
        (value,),
        input_exprs=(None,),
        session=session,
    )


def crt(
    m: Sequence[Any],
    r: Sequence[Any],
    symmetric: bool = False,
    check: bool = True,
) -> Optional[Tuple[int, int]]:
    """Solve simultaneous integer congruences with a bounded native request.

    The coprime formula first returns a candidate modulo the product. With
    check=True, failed residue checks fall back to complete generalized CRT,
    allowing consistent noncoprime systems and returning None exactly when
    that system is inconsistent. A valid product-period candidate keeps its
    period. check=False preserves the unchecked coprime formula.

    This lane admits exact integers, at most 1024 entries per column, 65536
    bits per scalar and in the sum of modulus heights, and 262144 aggregate
    source bits. Input, candidate, checks, fallback and output share bounded
    native work; exhaustion raises RuntimeError, never a false None result.
    Empty input returns (0, 1). Returned components are built-in integers.
    """
    session = _active_callback_session()
    _charge(session)
    moduli = _integers(m, session)
    remainders = _integers(r, session)
    return _native.crt_fn(
        moduli, remainders, symmetric=_flag(symmetric, session),
        check=_flag(check, session),
        session=session,
    )


def solve_congruence(*remainder_modulus_pairs: Any, **hint: Any):
    """Solve exact remainder/modulus pairs, including noncoprime moduli.

    Return a residue and a period, or None for a proved inconsistent system.
    symmetric=True applies the pinned signed representative convention.
    check=True discards equal repeated signed moduli after checking their
    residues. The unchecked path preserves the input sequence and its period
    signs. This is the same bounded exact-integer lane as crt; resource or
    cancellation failures are errors and cannot become nonexistence.
    """
    session = _active_callback_session()
    _charge(session)
    if len(remainder_modulus_pairs) > _MAX_CONGRUENCES:
        _refuse(session, f"at most {_MAX_CONGRUENCES} congruences are admitted")
    moduli = []
    remainders = []
    for pair in remainder_modulus_pairs:
        if type(pair) in (list, tuple) and len(pair) != 2:
            if len(pair) < 2:
                raise ValueError(
                    f"not enough values to unpack (expected 2, got {len(pair)})"
                )
            raise ValueError("too many values to unpack (expected 2)")
        remainder, modulus = _integers(pair, session, limit=2)
        remainders.append(remainder)
        moduli.append(modulus)
    return _native.solve_congruence_fn(
        tuple(moduli), tuple(remainders),
        symmetric=_flag(hint.get("symmetric", False), session),
        check=_flag(hint.get("check", True), session),
        session=session,
    )


__all__ = [
    "crt",
    "mod_inverse",
    "solve_congruence",
]
