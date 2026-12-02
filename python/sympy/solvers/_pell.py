"""Bounded exact unit-norm Pell fundamentals and integer families.

The native solver checks a complete minimal continued-fraction period before
publishing either fundamental unit or absence of a negative unit. The shell
keeps the existing Diophantine source/domain checks and constructs the
conjugate-power presentation, including checked oblique integer bases and integral translations.
General right-hand sides and nonintegral centers are outside this lane.
"""

from math import gcd, isqrt

from .. import core
from ._checksol import _Unsupported, _Work, _require_original, _source_nodes
from .diophantine import _NATIVE_PELL


def _interfaces():
    from .diophantine import _source_storage_interfaces

    _require_original()
    _source_storage_interfaces()
    if core._native.pell_fundamentals_native is not _NATIVE_PELL:
        raise NotImplementedError("diophantine: original Pell solver interface changed")


def _fundamentals(d, work):
    from .diophantine import _NATIVE_EXPR, _NATIVE_IS_INTEGER, _NATIVE_NUMERATOR, _linear_coefficient

    _interfaces()
    work.charge(d.bit_length() + 1)
    native = _NATIVE_PELL(core._native_expr(core.Integer(d)), session=work.diophantine_session)
    _interfaces()
    if type(native) is not tuple or len(native) != 2:
        raise ArithmeticError("diophantine: invalid Pell fundamental result")

    def pair(value, norm):
        if type(value) is not tuple or len(value) != 2:
            raise ArithmeticError("diophantine: invalid Pell coordinate pair")
        integers = []
        for coordinate in value:
            if (type(coordinate) is not _NATIVE_EXPR
                    or _NATIVE_IS_INTEGER.__get__(coordinate, _NATIVE_EXPR) is not True):
                raise ArithmeticError("diophantine: noninteger Pell fundamental")
            integers.append(_linear_coefficient(_NATIVE_NUMERATOR(coordinate), work))
        p, q = integers
        pb, qb, db = p.bit_length(), q.bit_length(), d.bit_length()
        work.charge(pb*pb + qb*qb + db*(2*qb) + 2*max(2*pb, db+2*qb) + 1)
        if p <= 0 or q <= 0 or p*p-d*q*q != norm:
            raise ArithmeticError("diophantine: invalid Pell fundamental norm")
        return p, q

    positive = pair(native[0], 1)
    negative = None if native[1] is None else pair(native[1], -1)
    work.charge()
    return positive, negative


def fundamental_solutions(d, norm, parameter=None):
    """The fundamental nonnegative pair for positive D and norm +/-1."""
    from .diophantine import _linear_integer_atom, _linear_source_snapshot, _linear_source_unchanged

    work = _Work()
    work.diophantine_session = core._active_callback_session()
    try:
        _interfaces()
        literals = []
        for value in (d, norm):
            if type(value) is int:
                if abs(value).bit_length() > 4096:
                    raise ValueError("diop_DN: integer coefficient height exceeds 4096 bits")
                value = core.Integer(value)
            if type(value) not in (core.Integer, core.Zero, core.One, core.NegativeOne):
                raise ValueError("diop_DN: literal integer D and N are required")
            literals.append(value)
        records = _source_nodes(tuple(literals), work)
        snapshot = _linear_source_snapshot(records, work)
        d, norm = (_linear_integer_atom(value, (), work) for value in literals)
        if d <= 0 or norm not in (-1, 1):
            raise NotImplementedError("diop_DN: this lane requires positive D and N equal to +/-1")
        work.charge(d.bit_length()**2 + 1)
        root = isqrt(d)
        if root*root == d:
            result = [(1, 0)] if norm == 1 else ([(0, 1)] if d == 1 else [])
        else:
            positive, negative = _fundamentals(d, work)
            chosen = positive if norm == 1 else negative
            result = [] if chosen is None else [chosen]
        _linear_source_unchanged(snapshot, work)
        return result
    except _Unsupported:
        if work.failure is not None:
            raise work.failure
        raise NotImplementedError("diop_DN: exact Pell work limit exceeded") from None


def _second_axis_families(d, norm, positive, negative, parameter, work):
    """Pinned rational-coordinate presentation when the unit axis sorts last.

    Its transformed equation is X**2-D*Y**2=-D*norm. The coordinate map
    divides X by D, so the reference presentation partitions powers into
    residue classes modulo the first unit congruent to (1, 0) modulo D.
    Each class remains an exact integer family. The finite search is bounded
    before any result is published; its exhaustion is not insolubility.
    """
    from .diophantine import _linear_coefficient

    def multiply(left, right):
        a, b = left
        c, e = right
        ab, bb, cb, eb, db = (abs(value).bit_length() for value in (a, b, c, e, d))
        work.charge(ab*cb + bb*eb + db*(bb+eb) + ab*eb + bb*cb
                    + 2*(ab+bb+cb+eb+db) + 1)
        return (_linear_coefficient(a*c+d*b*e, work),
                _linear_coefficient(a*e+b*c, work))

    step = positive
    count = 1
    while (step[0]-1) % d or step[1] % d:
        if count >= 64:
            raise NotImplementedError("diophantine: Pell presentation period exceeds 64 classes")
        step = multiply(step, positive)
        count += 1
    radical = core.Pow(core.Integer(d), core.Rational(1, 2))
    forward = core.Pow(core.Integer(step[0])+core.Integer(step[1])*radical, parameter)
    backward = core.Pow(core.Integer(step[0])-core.Integer(step[1])*radical, parameter)
    seed = (0, 1) if norm == 1 else (d*negative[1], negative[0])
    points = set()
    for index in range(count):
        work.charge(128 + sum(abs(value).bit_length() for value in seed))
        r, q = seed
        if r % d:
            raise ArithmeticError("diophantine: Pell presentation loses coordinate integrality")
        for sign in (1, -1):
            first = (core.Integer(sign*r)+core.Integer(sign*q)*radical)*forward
            second = (core.Integer(sign*r)-core.Integer(sign*q)*radical)*backward
            x = core.Rational(norm, 2*d)*first + core.Rational(norm, 2*d)*second
            y = core.Rational(1, 2*d)*radical*core.Add(first, -second)
            points.add((x, y))
        if index+1 < count:
            seed = multiply(seed, positive)
    return points


def _diagonal_pell_form(values, work):
    a, _, c, linear_x, linear_y, constant = values
    if a*c >= 0:
        return None
    # Completing each square preserves the entire integer lattice exactly
    # when its center is integral. A half-integral center would need extra
    # congruence conditions on the Pell orbit.
    shift_x, rx = divmod(-linear_x, 2*a)
    shift_y, ry = divmod(-linear_y, 2*c)
    if rx or ry:
        return None
    if shift_x or shift_y:
        work.charge(1 + sum(abs(v).bit_length() for v in values))
        constant -= a*shift_x**2 + c*shift_y**2
    if not constant:
        return None
    content = gcd(gcd(abs(a), abs(c)), abs(constant))
    a, c, constant = a//content, c//content, constant//content
    swapped = abs(a) != 1
    if swapped:
        a, c = c, a
    if abs(a) != 1:
        return None
    d, norm = -c//a, -constant//a
    if norm not in (-1, 1):
        return None

    return d, norm, swapped, (shift_x, shift_y)


def quadratic_family(coefficients, axes, original_axes, parameter, work, source_snapshot):
    """Return a complete admitted family and snapshot, or None for another form."""
    from .diophantine import (
        _SOURCE_ASSUMPTIONS, _check_quadratic_coefficients, _linear_source_snapshot,
        _linear_source_unchanged,
    )

    values = tuple(coefficients.get(key, 0) for key in ("xx", "xy", "yy", "x", "y", "1"))
    _check_quadratic_coefficients(values)
    basis = None
    if values[1]:
        from ._pell_coordinates import oblique_pell_form

        # Reduce in canonical axis order so syms only permutes the output.
        reverse = axes[1].name < axes[0].name
        a, b, c, d, e, f = values
        form = oblique_pell_form((c, b, a, e, d, f) if reverse else values, work)
        if form is None:
            return None
        d, norm, center, basis = form
        if reverse:
            center, basis = center[::-1], basis[::-1]
        swapped = False
    else:
        form = _diagonal_pell_form(values, work)
        if form is None:
            return None
        d, norm, swapped, center = form
    shift_x, shift_y = center

    def publish(points):
        # Input-order offsets apply after the unit-axis/orbit permutation.
        # Charge construction and capture the lifted coordinates themselves.
        if basis is not None:
            (p, r), (q, s) = basis
            work.charge(len(points)*(8 + sum(abs(n).bit_length() for n in (p, q, r, s, *center))))
            points = {(p*u + r*v + shift_x, q*u + s*v + shift_y) for u, v in points}
        elif (shift_x or shift_y) and points:
            work.charge(len(points)*(abs(shift_x).bit_length() + abs(shift_y).bit_length() + 2))
            points = {(x + shift_x, y + shift_y) for x, y in points}
        snapshot = _linear_source_snapshot(_source_nodes(tuple(v for p in points for v in p), work), work)
        return points, snapshot

    _interfaces()
    _linear_source_unchanged(source_snapshot, work)
    work.charge(d.bit_length()**2 + 1)
    root = isqrt(d)
    if root*root == d:
        if norm == 1:
            points = {(core.Integer(-1), core.Integer(0)), (core.Integer(1), core.Integer(0))}
        elif d == 1:
            points = {(core.Integer(0), core.Integer(-1)), (core.Integer(0), core.Integer(1))}
        else:
            points = set()
        if swapped:
            points = {(y, x) for x, y in points}
        return publish(points)

    if parameter is None:
        parameter = core.Symbol("t", integer=True)
        if parameter in original_axes:
            parameter = core.Dummy("t", integer=True)
    elif type(parameter) not in (core.Symbol, core.Dummy):
        raise NotImplementedError("diophantine: Pell families require an integer symbol parameter")
    parameter_snapshot = _linear_source_snapshot(_source_nodes((parameter,), work), work)
    if parameter.is_integer is not True:
        raise NotImplementedError("diophantine: Pell families require an integer symbol parameter")
    if parameter in original_axes:
        raise NotImplementedError("diophantine: Pell parameter must be independent of source coordinates")
    # Both positive and negative declarations can restrict Z: prime=False,
    # for example, excludes integer indices just as odd=True does. Admit only
    # facts that hold for an unrestricted integer, including redundant ones.
    unrestricted = core.Symbol("_fsym_pell_integer_parameter", integer=True)
    declared = _SOURCE_ASSUMPTIONS.__get__(parameter, core.Symbol)
    if any(getattr(unrestricted, "is_"+name, None) is not truth
           for name, truth in declared.items()):
        raise NotImplementedError("diophantine: Pell parameter must range over all integers")
    positive, negative = _fundamentals(d, work)
    _linear_source_unchanged(source_snapshot, work)
    _linear_source_unchanged(parameter_snapshot, work)
    if norm == -1 and negative is None:
        return set(), ()
    canonical_axes = sorted(axes, key=lambda symbol: symbol.name)
    unit_axis = axes[1] if swapped else axes[0]
    if basis is None and unit_axis == canonical_axes[1]:
        result = _second_axis_families(d, norm, positive, negative, parameter, work)
        if axes[0] != canonical_axes[0]:
            result = {(y, x) for x, y in result}
        lifted = publish(result)
        _linear_source_unchanged(parameter_snapshot, work)
        return lifted
    u, v = positive
    p, q = positive if norm == 1 else negative
    work.charge(64 + sum(abs(value).bit_length() for value in (d, u, v, p, q)))
    radical = core.Pow(core.Integer(d), core.Rational(1, 2))
    forward = core.Pow(core.Integer(u) + core.Integer(v)*radical, parameter)
    backward = core.Pow(core.Integer(u) - core.Integer(v)*radical, parameter)
    # Four explicit terms preserve the pinned public presentation without an
    # unbounded expand. For norm +1 its conventional seed has negative y.
    result = set()
    for sign in (1, -1):
        y_sign = -sign if norm == 1 else sign
        x = core.Add(
            core.Rational(sign*p, 2)*forward, core.Rational(sign*p, 2)*backward,
            core.Rational(sign*q, 2)*radical*forward, core.Rational(-sign*q, 2)*radical*backward,
        )
        y = core.Add(
            core.Rational(y_sign*q, 2)*forward, core.Rational(y_sign*q, 2)*backward,
            core.Rational(y_sign*p, 2*d)*radical*forward,
            core.Rational(-y_sign*p, 2*d)*radical*backward,
        )
        result.add((y, x) if swapped else (x, y))
    lifted = publish(result)
    _linear_source_unchanged(parameter_snapshot, work)
    return lifted
