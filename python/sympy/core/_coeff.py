"""Bounded exact factor matching for the commutative ``Expr.coeff`` lane.

This is a structural query, without expansion, factoring, or division by the
target. The existing unit-target, zeroth-power and noncommutative paths stay
in Expr.coeff. In particular, this module makes no domain-cancellation claim.
"""


def commutative_coeff(expression, target, exponent):
    from . import (
        Add, Basic, Dummy, Float, Half, Integer, Mul, NegativeOne, One, Pow,
        Rational, Symbol, Zero, _ExactDecimalFloat, _ONE, _ZERO,
        _charge_nested_if_active, _native, _native_expr,
    )
    from ._opaque_arithmetic import _admit_source, _key, _subclass, contains_opaque, stored_args
    from ..polys._evaluation_owners import require_original_owners

    require_original_owners()
    if not _subclass(type(target), Basic):
        return _ZERO
    integers = (Integer, Zero, One, NegativeOne)
    numbers = (*integers, Rational, Half)
    if type(exponent) is int:
        power = exponent
    elif type(exponent) in integers:
        power = exponent.p
    else:
        raise ValueError("coeff exponent must be an integer")
    # These preexisting paths have additional pinned public semantics. Keep
    # this change focused on nonzero-power exact factor extraction.
    if power == 0 or target is _ONE:
        return None
    if contains_opaque(expression) or contains_opaque(target):
        if type(target) in (Symbol, Dummy) and target.is_commutative is False:
            return None
        raise NotImplementedError("coeff requires closed built-in commutative expressions")
    _admit_source((expression, target), check_identity=True)
    for value in (expression, target):
        _native.CompiledFunction._validate_source(_native_expr(value))
    # Symbol assumption queries charge the enclosing request and can yield
    # before factor matching begins. Capture both original operands first.
    original = tuple((_key(value), _native_expr(value)) for value in (expression, target))

    def check():
        require_original_owners()
        current = tuple((_key(value), _native_expr(value)) for value in (expression, target))
        if current != original:
            raise RuntimeError("coeff source changed during structural matching")

    if (expression.is_commutative is not True or target.is_commutative is not True
            or any(symbol.is_commutative is False
                   for value in (expression, target) for symbol in value.free_symbols)):
        check()
        return None
    if target == 0:
        check()
        return _ZERO
    if expression == target:
        check()
        return _ONE if power == 1 else _ZERO
    if power.bit_length() > 4096:
        raise ValueError("coeff exponent exceeds its literal limit")

    remaining = 65_536
    cache = {}

    def charge(depth=0):
        nonlocal remaining
        amount = 1 + 2 * sum(len(key[0]) for key, _ in original)
        if depth > 64 or amount > remaining:
            raise ValueError("coeff exceeds its work/depth limit")
        remaining -= amount
        check()
        _charge_nested_if_active(amount)
        check()

    def children(value):
        identity = id(value)
        if identity not in cache:
            retained = stored_args(value)
            cache[identity] = (value, value.args if retained is None else retained)
        return cache[identity][1]

    def numeric_growth(value, depth=0):
        """Bound literal growth before constructors normalize retained powers.

        Symbolic powers stay compact: x**1000 is not assigned the cost of
        expanding a polynomial. Nested numeric powers and scaled targets do
        carry their potential coefficient bit cost.
        """
        charge(depth)
        kind = type(value)
        if kind in numbers:
            size = max(value.p.bit_length(), value.q.bit_length())
        elif kind in (Symbol, Dummy):
            size = 0
        elif kind is Pow:
            base, exp = children(value)
            size = numeric_growth(base, depth + 1)
            if type(exp) in numbers:
                size *= max(1, abs(exp.p))
            elif size and type(exp) not in (Symbol, Dummy):
                raise ValueError("coeff cannot bound a retained numeric exponent")
            else:
                numeric_growth(exp, depth + 1)
        else:
            size = sum(numeric_growth(child, depth + 1) for child in children(value))
        if size > 4096:
            raise ValueError("coeff normalization exceeds its coefficient bit limit")
        return size

    def build(owner, values):
        values = tuple(values)
        if len(values) == 1:
            # A retained y/y, 0/y or 0**(-1) is the coefficient itself;
            # do not normalize away that original single factor.
            return values[0]
        if sum(numeric_growth(value) for value in values) > 4096:
            raise ValueError("coeff normalization exceeds its coefficient bit limit")
        charge()
        return owner(*values)

    def factors(value):
        charge()
        args = children(value) if type(value) is Mul else (value,)
        # The pinned factor-set contract splits the leading numeric sign,
        # but never divides a coefficient: 6*x has no exact factor 2.
        if args:
            first = args[0]
            negative = ((type(first) in numbers and first.p < 0)
                        or (type(first) in (Float, _ExactDecimalFloat)
                            and first.is_negative is True))
            if negative and first != -1:
                args = (Integer(-1), -first, *args[1:])
        return set(args)

    charge()
    wanted = target
    if power != 1:
        if numeric_growth(target) * abs(power) > 4096:
            raise ValueError("coeff target power exceeds its coefficient bit limit")
        charge()
        wanted = Pow(target, Integer(power))
    wanted_factors = factors(wanted)
    terms = children(expression) if type(expression) is Add else (expression,)
    coefficients = []
    for term in terms:
        available = factors(term)
        if wanted_factors.issubset(available):
            # Repeated held commutative factors collapse in the upstream set
            # comparator. A residual may still contain the target internally.
            coefficients.append(build(Mul, available - wanted_factors))
    result = build(Add, coefficients)
    charge()
    return result
