"""Integral transforms for FrankenSymPy.

Implements Laplace, Fourier, Sine, Cosine, Hankel, and Mellin transforms
and their inverses.
"""

from __future__ import annotations
from typing import Any

from ..core import (
    Basic,
    Dummy,
    Expr,
    Function,
    I,
    Integer,
    Rational,
    Symbol,
    _native,
    _native_expr,
    _lift_native_result,
    _symbol_binding,
    _require_symbol,
    Pow,
    diff,
    expand,
    oo,
    pi,
    sympify,
)
from ..functions import cos, exp, sin, sqrt


class Transform(Expr):
    """Base class for unevaluated integral transforms."""

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        obj = object.__new__(cls)
        obj._args = tuple(sympify(a) for a in args)
        return obj

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass

    @property
    def args(self) -> tuple[Any, ...]:
        return getattr(self, "_args", ())

    def __repr__(self) -> str:
        args_str = ", ".join(str(a) for a in self.args)
        return f"{self.__class__.__name__}({args_str})"

    def __str__(self) -> str:
        return self.__repr__()

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return False
        return self.args == other.args

    def __hash__(self) -> int:
        return hash((self.__class__, self.args))

    def doit(self, **hints: Any) -> Any:
        raise NotImplementedError


class LaplaceTransform(Transform):
    """Unevaluated Laplace transform: L{f(t)}(s)."""

    def __new__(cls, f: Any, t: Any, s: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, f, t, s)

    def doit(self, **hints: Any) -> Any:
        f, t, s = self.args
        hints.setdefault("noconds", True)
        return laplace_transform(f, t, s, **hints)


class InverseLaplaceTransform(Transform):
    """Unevaluated inverse Laplace transform: L^-1{F(s)}(t)."""

    def __new__(cls, F: Any, s: Any, t: Any, plane: Any = None, **kwargs: Any) -> Any:
        return super().__new__(cls, F, s, t)

    def doit(self, **hints: Any) -> Any:
        F, s, t = self.args[:3]
        return inverse_laplace_transform(F, s, t, **hints)


class FourierTransform(Transform):
    """Unevaluated Fourier transform: F{f(x)}(k)."""

    def __new__(cls, f: Any, x: Any, k: Any, **kwargs: Any) -> Any:
        result = super().__new__(cls, f, x, k)
        # Unevaluated transforms remain structural expressions, preserving
        # exact scalar multiples without inventing native distribution nodes.
        result._struct_args = result._args
        return result

    @property
    def free_symbols(self):
        function, variable, frequency = self.args
        return (function.free_symbols - {variable}) | frequency.free_symbols

    def doit(self, **hints: Any) -> Any:
        f, x, k = self.args
        return fourier_transform(f, x, k, **hints)


# Surface arithmetic may retain this exact class as an opaque operand. It is
# deliberately absent from the native expression and function capabilities.
from ..core._opaque_arithmetic import _register_held_fourier

_register_held_fourier(FourierTransform, Transform.__dict__["__dict__"])


class InverseFourierTransform(Transform):
    """Unevaluated inverse Fourier transform: F^-1{F(k)}(x)."""

    def __new__(cls, F: Any, k: Any, x: Any, **kwargs: Any) -> Any:
        result = super().__new__(cls, F, k, x)
        result._struct_args = result._args
        return result

    @property
    def free_symbols(self):
        function, variable, coordinate = self.args
        return (function.free_symbols - {variable}) | coordinate.free_symbols

    def doit(self, **hints: Any) -> Any:
        F, k, x = self.args
        return inverse_fourier_transform(F, k, x, **hints)


_register_held_fourier(InverseFourierTransform, Transform.__dict__["__dict__"])


class SineTransform(Transform):
    """Unevaluated sine transform."""

    def __new__(cls, f: Any, t: Any, k: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, f, t, k)

    @property
    def free_symbols(self):
        function, variable, frequency = self.args
        return (function.free_symbols - {variable}) | frequency.free_symbols

    def doit(self, **hints: Any) -> Any:
        f, t, k = self.args
        return sine_transform(f, t, k, **hints)


class InverseSineTransform(Transform):
    """Unevaluated inverse sine transform."""

    def __new__(cls, F: Any, k: Any, t: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, F, k, t)

    @property
    def free_symbols(self):
        function, variable, frequency = self.args
        return (function.free_symbols - {variable}) | frequency.free_symbols

    def doit(self, **hints: Any) -> Any:
        F, k, t = self.args
        return inverse_sine_transform(F, k, t, **hints)


class CosineTransform(Transform):
    """Unevaluated cosine transform."""

    def __new__(cls, f: Any, t: Any, k: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, f, t, k)

    @property
    def free_symbols(self):
        function, variable, frequency = self.args
        return (function.free_symbols - {variable}) | frequency.free_symbols

    def doit(self, **hints: Any) -> Any:
        f, t, k = self.args
        return cosine_transform(f, t, k, **hints)


class InverseCosineTransform(Transform):
    """Unevaluated inverse cosine transform."""

    def __new__(cls, F: Any, k: Any, t: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, F, k, t)

    @property
    def free_symbols(self):
        function, variable, frequency = self.args
        return (function.free_symbols - {variable}) | frequency.free_symbols

    def doit(self, **hints: Any) -> Any:
        F, k, t = self.args
        return inverse_cosine_transform(F, k, t, **hints)


class HankelTransform(Transform):
    """Unevaluated Hankel transform."""

    def __new__(cls, f: Any, r: Any, k: Any, nu: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, f, r, k, nu)

    @property
    def free_symbols(self):
        function, variable, frequency, order = self.args
        return ((function.free_symbols - {variable}) | frequency.free_symbols
                | order.free_symbols)

    def doit(self, **hints: Any) -> Any:
        f, r, k, nu = self.args
        return hankel_transform(f, r, k, nu, **hints)


class InverseHankelTransform(Transform):
    """Unevaluated inverse Hankel transform."""

    def __new__(cls, F: Any, k: Any, r: Any, nu: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, F, k, r, nu)

    @property
    def free_symbols(self):
        function, variable, frequency, order = self.args
        return ((function.free_symbols - {variable}) | frequency.free_symbols
                | order.free_symbols)

    def doit(self, **hints: Any) -> Any:
        F, k, r, nu = self.args
        return inverse_hankel_transform(F, k, r, nu, **hints)


class IntegralTransformError(NotImplementedError):
    """A requested transform could not be evaluated with ``needeval=True``."""

    def __init__(self, transform, function, message):
        super().__init__(f"{transform} Transform could not be computed: {message}.")
        self.function = function


class MellinTransform(Transform):
    """Unevaluated Mellin transform."""

    def __new__(cls, f: Any, x: Any, s: Any, **kwargs: Any) -> Any:
        return super().__new__(cls, f, x, s)

    @property
    def function(self):
        return self.args[0]

    @property
    def function_variable(self):
        return self.args[1]

    @property
    def transform_variable(self):
        return self.args[2]

    @property
    def free_symbols(self):
        function, variable, transform_variable = self.args
        return (function.free_symbols - {variable}) | transform_variable.free_symbols

    def doit(self, **hints: Any) -> Any:
        f, x, s = self.args
        return mellin_transform(f, x, s, **hints)


class InverseMellinTransform(Transform):
    """Unevaluated inverse Mellin transform with its defining open strip."""

    _none_sentinel = Dummy("None")

    def __new__(cls, F: Any, s: Any, x: Any, a: Any = None,
                b: Any = None, **kwargs: Any) -> Any:
        # Keep the earlier tuple/keyword constructor while representing the
        # two endpoints in args, as required to reconstruct the transform.
        if "strip" in kwargs:
            if a is not None or b is not None:
                raise TypeError("Mellin strip was supplied more than once")
            a, b = _mellin_strip(kwargs["strip"])
        elif type(a) is tuple or type(a) is list:
            if b is not None:
                raise TypeError("Mellin strip was supplied more than once")
            a, b = _mellin_strip(a)
        return super().__new__(
            cls, F, s, x,
            cls._none_sentinel if a is None else a,
            cls._none_sentinel if b is None else b,
        )

    @property
    def fundamental_strip(self) -> tuple[Any, Any]:
        return tuple(
            None if bound is self._none_sentinel else bound
            for bound in self.args[3:5]
        )

    @property
    def free_symbols(self) -> set[Symbol]:
        F, s, x = self.args[:3]
        return (F.free_symbols - {s}) | x.free_symbols

    def doit(self, **hints: Any) -> Any:
        F, s, x = self.args[:3]
        return inverse_mellin_transform(F, s, x, self.fundamental_strip, **hints)



def _has_integral(e: Any) -> bool:
    """True when ``e`` still contains an unevaluated ``Integral``."""
    if type(e).__name__ == "Integral":
        return True
    return any(_has_integral(a) for a in getattr(e, "args", ()) or ())

def _laplace_abscissa(F: Any, s: Any) -> Any:
    """Convergence abscissa from the poles of F: the largest real part
    (upstream reports it as ``a`` in ``(F, a, cond)``); -oo when entire."""
    from .. import fraction
    from ..core import S as _S
    from ..functions import re
    from ..functions.elementary.miscellaneous import Max
    from ..polys import roots as _roots

    from ..polys import together

    _, den = fraction(together(F))
    if s not in den.free_symbols:
        return _S.NegativeInfinity
    try:
        rts = list(_roots(den, s))
    except Exception:
        rts = []
    if not rts:
        return Integer(0)
    parts = []
    for r in rts:
        v = re(r)
        if v not in parts:
            parts.append(v)
    try:
        return max(parts, key=float) if all(v.is_number for v in parts) else Max(*parts)
    except Exception:
        return Max(*parts)


class _UnknownStepSupport(Exception):
    """The source has no established lower activation bound on the time ray."""


def _heaviside_shift(f: Any, t: Any) -> Any:
    """Find the latest activation of lower step gates on the unilateral time ray."""
    from ..core import Mul
    from ..functions.special.delta_functions import Heaviside

    factors = f.args if isinstance(f, Mul) else (f,)
    steps = [factor for factor in factors
             if type(factor) is Heaviside and t in factor.args[0].free_symbols]
    if not steps:
        return None
    start = Integer(0)
    for step in steps:
        arg = step.args[0]
        slope = diff(arg, t)
        if t in slope.free_symbols or slope.is_positive is not True:
            raise _UnknownStepSupport
        intercept = arg.subs(t, 0)
        if expand(arg - (slope*t + intercept)) != 0:
            raise _UnknownStepSupport
        cut = -intercept/slope
        distance = cut - start
        if distance.is_positive is True:
            start = cut
        elif distance.is_nonpositive is not True:
            raise _UnknownStepSupport
    retained = {id(step) for step in steps}
    return start, Mul(*(factor for factor in factors if id(factor) not in retained))


def _laplace_table(expression, t, s, noconds):
    from ..core import Add
    from ..functions.special.delta_functions import DiracDelta, Heaviside
    from ..functions.elementary.miscellaneous import Max

    if isinstance(expression, Add) and expression.has(Heaviside):
        # Route each term through the public typed dispatch. In particular a
        # delayed ordinary tail and a delta derivative use different kernels.
        gated, rest = [], []
        for term in expression.args:
            (gated if term.has(Heaviside) else rest).append(term)
        if len(gated) > 64:
            raise ValueError("Laplace source exceeds 64 additive step terms")
        if rest:
            gated.append(Add(*rest, evaluate=False) if len(rest) > 1 else rest[0])
        pieces = [laplace_transform(term, t, s, noconds=noconds) for term in gated]
        if noconds:
            if any(type(piece) is LaplaceTransform for piece in pieces):
                raise _UnknownStepSupport
            return Add(*pieces)
        if any(type(value) is LaplaceTransform for value, _, _ in pieces):
            raise _UnknownStepSupport
        values, bounds, _ = zip(*pieces)
        # This intersection of half-planes is sufficient even when distinct
        # gated terms cancel. The checked regular kernel handles cancellations
        # exactly when it admits the complete source.
        finite_bounds = [bound for bound in bounds if bound != -oo]
        return Add(*values), Max(*finite_bounds) if finite_bounds else -oo, True

    shifted = _heaviside_shift(expression, t)
    if shifted is not None:
        if s in expression.free_symbols:
            raise ValueError("Laplace input must be independent of the transform variable")
        c, g = shifted
        if g.has(DiracDelta):
            raise _UnknownStepSupport
        body = g if c == 0 else expand(g.subs(t, t+c))
        inner = laplace_transform(body, t, s, noconds=noconds)
        multiplier = exp(-c*s) if c != 0 else Integer(1)
        if noconds:
            if type(inner) is LaplaceTransform:
                raise _UnknownStepSupport
            return multiplier*inner
        value, bound, condition = inner
        if type(value) is LaplaceTransform:
            raise _UnknownStepSupport
        return multiplier*value, bound, condition

    result = _native_expr(expression).laplace_table(_symbol_binding(t), _symbol_binding(s))
    result = _lift_native_result(result, expression, t, s)
    return result if noconds else (result, _laplace_abscissa(result, s), True)


def laplace_transform(expression: Any, t: Any, s: Any, noconds: bool = False, **kwargs: Any) -> Any:
    """Laplace transform L{f(t)}(s) = int_0^oo f(t) exp(-s*t) dt.

    As upstream, returns ``(F, a, cond)`` with the convergence abscissa
    ``a`` (Re(s) > a) unless ``noconds=True``. Polynomial-weighted
    rational-rate exponential and trigonometric terms use a checked native
    transform identity and an exact cancellation-aware convergence boundary.
    Polynomial-weighted Dirac delta derivatives of orders 0 through 32 accept
    nonconstant rational affine arguments. The lower limit at 0- includes
    impulses at zero. Pure impulse sums converge for every finite s.
    Affine lower steps clip their activation times to the unilateral time ray.
    For sums of separately transformed terms, the returned half-plane is sufficient.
    """
    expression = _original_transform_source(expression)
    t_sym = _require_symbol(t)
    s_sym = _require_symbol(s)
    try:
        raw = _native.polynomial_laplace_native(
            _native_expr(expression), _symbol_binding(t_sym), _symbol_binding(s_sym),
        )
    except NotImplementedError:
        result = LaplaceTransform(expression, t_sym, s_sym)
        return result if noconds else (result, Integer(0), True)
    if raw is None:
        try:
            return _laplace_table(expression, t_sym, s_sym, noconds)
        except _UnknownStepSupport:
            result = LaplaceTransform(expression, t_sym, s_sym)
            return result if noconds else (result, Integer(0), True)
    raw_transform, raw_abscissa = raw
    res = _lift_native_result(raw_transform, expression, t_sym, s_sym)
    if noconds:
        return res
    abscissa = (
        -oo if raw_abscissa is None
        else _lift_native_result(raw_abscissa, expression, t_sym, s_sym)
    )
    return (res, abscissa, True)


def _inverse_rational_term(term: Any, s: Any, t: Any) -> Any:
    """Inverse of one real partial fraction A/(s - r)**m or
    (A*s + B)/(quadratic) via the table; None otherwise."""
    from .. import fraction
    from ..core import sqrt as _sqrt
    from ..functions import exp as _exp, factorial as _fact
    from ..functions import cos as _cos, sin as _sin
    from ..polys.polytools import Poly as _Poly

    num, den = fraction(term)
    if s not in den.free_symbols:
        return None
    try:
        pn = _Poly(num, s)
        base, m = den, 1
        if isinstance(den, Pow) and isinstance(den.args[1], Integer):
            base, m = den.args[0], int(den.args[1])
        # A rational coefficient in the denominator (3*(s + 2)).
        k = Integer(1)
        if type(base).__name__ == "Mul":
            consts = [f for f in base.args if s not in f.free_symbols]
            others = [f for f in base.args if s in f.free_symbols]
            if len(others) == 1:
                k = _mul(consts)
                base = others[0]
                if isinstance(base, Pow) and isinstance(base.args[1], Integer):
                    base, m = base.args[0], m * int(base.args[1])
                    k = k ** 1
        pb = _Poly(base, s)
    except Exception:
        return None
    if pn.degree() < 0:
        return Integer(0)
    db = pb.degree()
    coeffs = pb.all_coeffs()
    lead = coeffs[0]
    if db == 1 and pn.degree() == 0:
        r = -coeffs[1] / lead
        A = num / (k * lead**m)
        return expand(A * t ** (m - 1) / _fact(m - 1) * _exp(r * t))
    if db == 2 and m == 1 and pn.degree() <= 1:
        b2, c2 = coeffs[1] / lead, coeffs[2] / lead
        p = b2 / 2
        w2 = expand(c2 - p**2)
        if not (w2.is_positive is True):
            return None
        w = _sqrt(w2)
        nc = pn.all_coeffs()
        A = nc[0] / (k * lead) if len(nc) == 2 else Integer(0)
        B = (nc[-1]) / (k * lead)
        damp = _exp(-p * t)
        return expand(damp * (A * _cos(w * t) + (B - A * p) / w * _sin(w * t)))
    return None


def _mul(xs: list) -> Any:
    out = Integer(1)
    for x_ in xs:
        out = out * x_
    return out


def _split_exp_shift(F: Any, s: Any) -> tuple:
    """``F = exp(-c*s) * G(s)`` -> (c, G) with c free of s (c may be 0)."""
    from ..core import Mul

    factors = list(F.args) if isinstance(F, Mul) else [F]
    c = Integer(0)
    rest = []
    for f in factors:
        if type(f).__name__ == "exp":
            arg = expand(f.args[0])
            lin = expand(arg / s)
            if s not in lin.free_symbols and expand(arg - lin * s) == 0:
                c = c - lin
                continue
        rest.append(f)
    return c, _mul(rest)


def _original_transform_source(expression: Any, *, name: str = "Laplace") -> Any:
    """Check retained surface owners without cloning native expression children."""
    if type(expression) is int and expression.bit_length() > 4096:
        raise ValueError(f"{name} coefficient exceeds 4096 bits")
    expression = sympify(expression)
    pending = [(expression, 0)]
    visited = 0
    while pending:
        node, depth = pending.pop()
        visited += 1
        if visited > 4096 or depth > 64:
            raise ValueError(f"{name} source exceeds its bounded envelope")
        _native_expr(node)  # Exact-class/override admission; borrows Basic._value.
        children = getattr(node, "_struct_args", None)
        if children is None:
            children = getattr(node, "_args", ())
        if children:
            if len(children) > 4096 - visited - len(pending):
                raise ValueError(f"{name} source exceeds its bounded envelope")
            pending.extend((child, depth + 1) for child in children)
    return expression


def inverse_laplace_transform(F: Any, s: Any, t: Any, plane: Any = None, noconds: bool = True, **kwargs: Any) -> Any:
    """Return a causal inverse with exact rational poles, impulses and time delays.

    Rational functions include polynomial parts as Dirac delta derivatives,
    using the unilateral lower-limit convention 0-. Finite sums of rational
    transforms with exact nonnegative rational delays shift both regular
    functions and impulse derivatives through checked native identities,
    including repeated linear and quadratic poles. Equal delays are combined
    before inversion. Original held sources and typed variables are preserved.
    Unsupported ordinary-function inverses remain unevaluated; operational
    failures propagate. Existing symbolic-coefficient tables remain available.
    """
    from ..functions.special.delta_functions import Heaviside

    F = _original_transform_source(F)
    s, t = _require_symbol(s), _require_symbol(t)
    try:
        raw = _native.inverse_rational_laplace_native(
            _native_expr(F), _symbol_binding(s), _symbol_binding(t),
        )
    except NotImplementedError:
        result = InverseLaplaceTransform(F, s, t, plane)
        return result if noconds else (result, True)
    if raw is not None:
        result = Integer(0)
        for raw_delay, raw_function, raw_impulses in raw:
            delay = _lift_native_result(raw_delay, F, s, t)
            function = _lift_native_result(raw_function, F, s, t)
            impulses = _lift_native_result(raw_impulses, F, s, t)
            causal = function * Heaviside(t - delay)
            # Preserve the existing pure rational surface. Shifted polynomial
            # powers stay compact after their checked native construction.
            # An impulse already has causal support. Multiplying it by the
            # discontinuous step at its support is not this distribution.
            result = result + impulses + (expand(causal) if delay == 0 else causal)
        return result if noconds else (result, True)
    return _inverse_laplace_table(F, s, t, plane, noconds, **kwargs)


def _inverse_laplace_table(F: Any, s: Any, t: Any, plane: Any = None, noconds: bool = True, **kwargs: Any) -> Any:
    """Inverse Laplace transform (causal): rational F through real partial
    fractions and the transform table, ``exp(-c*s)`` factors as time
    shifts, each term carrying ``Heaviside(t - c)`` as upstream returns."""
    from ..core import Add
    from ..functions.special.delta_functions import Heaviside
    from ..polys import apart

    F = sympify(F)
    s = Symbol(str(s)) if not isinstance(s, Symbol) else s
    t = Symbol(str(t)) if not isinstance(t, Symbol) else t

    total = Integer(0)
    ok = True
    for term in Add.make_args(expand(F)):
        c, G = _split_exp_shift(term, s)
        try:
            pieces = Add.make_args(apart(G, s))
        except Exception:
            pieces = (G,)
        for piece in pieces:
            f = _inverse_rational_term(piece, s, t)
            if f is None:
                ok = False
                break
            if c != 0:
                f = expand(f.subs(t, t - c))
            for part in Add.make_args(f):
                total = total + part * Heaviside(t - c)
        if not ok:
            break
    if ok:
        return total if noconds else (total, True)
    result = InverseLaplaceTransform(F, s, t, plane)
    return result if noconds else (result, True)


_FOURIER_ABSENT = object()


class _FourierSource:
    """Snapshot retained source slots without calling user argument hooks.

    Native-only regions remain borrowed. Retained Python argument tuples and
    exact numeric/function owners are compared against their native payload
    by the bridge before any catalog result is published.
    """

    def __init__(self, *sources):
        from ..core import (
            Add, Mul, _exact_surface_types, _require_closed_function_class,
            _surface_binding_key,
        )

        self.slots = []
        self.dictionaries = []
        self.functions = []
        self.arguments = []
        pending = [(source, 0) for source in sources]
        seen = set()
        count = 0
        while pending:
            node, depth = pending.pop()
            count += 1
            if count > 4096 or depth > 64:
                raise ValueError("Fourier source exceeds its bounded envelope")
            if id(node) in seen:
                continue
            seen.add(id(node))
            kind = type(node)
            mro = type.__dict__["__mro__"].__get__(kind)
            function = any(base is Function for base in mro)
            if function:
                _require_closed_function_class(kind)
                if not any(kind is previous for previous in self.functions):
                    self.functions.append(kind)
            elif not any(kind is builtin for builtin in _exact_surface_types()):
                raise NotImplementedError("Fourier transforms require exact built-in source owners")
            native = _native_expr(node)
            retained = []
            for name in ("_value", "_struct_args", "_surface_args"):
                value = self.retain(node, Basic, name)
                if name != "_value":
                    retained.append(value)
            arithmetic = any(kind is builtin for builtin in (Add, Mul, Pow))
            if arithmetic or function:
                retained.append(self.retain(node, Function if function else kind, "_args"))
                operator = type.__dict__["__name__"].__get__(kind)
                # A class-only record also protects a native-only built-in
                # node whose Python argument tuple has never been materialized.
                self.arguments.append((native, operator, None))
            elif any(base is Integer for base in mro):
                self.arguments.append((native, "Integer", None))
            elif any(base is Rational for base in mro):
                self.arguments.append((native, "Rational", None))
            groups = []
            for children in retained:
                if children is _FOURIER_ABSENT or children is None:
                    continue
                if type(children) is not tuple:
                    raise ValueError("Fourier source requires original argument tuples")
                if any(children is previous for previous in groups):
                    continue
                groups.append(children)
                if len(children) > 4096 - count - len(pending):
                    raise ValueError("Fourier retained source exceeds its node bound")
                pending.extend((child, depth + 1) for child in children)
                if arithmetic or function:
                    self.arguments.append((native, operator, children))
            if len(self.arguments) > 4096:
                raise ValueError("Fourier retained source exceeds its record bound")
            if kind is Symbol or kind is Dummy:
                facts = self.retain(node, Symbol, "_assumptions")
                if (type(facts) is not dict or len(facts) > 128
                        or any(type(key) is not str or len(key) > 256
                               or type(value) is not bool for key, value in facts.items())):
                    raise ValueError("Fourier source requires bounded exact symbol assumptions")
                self.dictionaries.append((facts, tuple(facts.items())))
                if facts.get("commutative") is False:
                    raise NotImplementedError("Fourier transforms require commuting scalar symbols")
                if kind is Dummy:
                    self.retain(node, Dummy, "_dummy_name")
                    self.retain(node, Dummy, "_dummy_number")
                if (not native.is_symbol
                        or _surface_binding_key(native.symbol_binding)
                        != _surface_binding_key(_symbol_binding(node))):
                    raise ValueError("Fourier symbol has inconsistent typed assumptions")
        self.unchanged()

    @staticmethod
    def slot(owner, name):
        from types import MemberDescriptorType

        descriptor = type.__dict__["__dict__"].__get__(owner).get(name)
        if (type(descriptor) is not MemberDescriptorType
                or descriptor.__objclass__ is not owner or descriptor.__name__ != name):
            raise TypeError("Fourier transforms require original source storage descriptors")
        return descriptor

    def retain(self, node, owner, name):
        slot = self.slot(owner, name)
        try:
            value = slot.__get__(node, owner)
        except AttributeError:
            value = _FOURIER_ABSENT
        self.slots.append((node, owner, name, slot, value))
        return value

    def records(self):
        values = [
            (native, operator, None if children is None
             else tuple(_native_expr(child) for child in children))
            for native, operator, children in self.arguments
        ]
        self.unchanged()
        return values

    def unchanged(self):
        from ..core import _require_closed_function_class

        for function in self.functions:
            _require_closed_function_class(function)
        for mapping, previous in self.dictionaries:
            if (len(mapping) != len(previous)
                    or any(key is not old_key or value is not old_value
                           for (key, value), (old_key, old_value)
                           in zip(mapping.items(), previous))):
                raise RuntimeError("Fourier source mutated during evaluation")
        for node, owner, name, slot, previous in self.slots:
            if self.slot(owner, name) is not slot:
                raise RuntimeError("Fourier source storage changed during evaluation")
            try:
                current = slot.__get__(node, owner)
            except AttributeError:
                current = _FOURIER_ABSENT
            if current is previous:
                continue
            # Lifting may refresh an interned Symbol's native handle, but its
            # complete immutable typed atom must remain equal.
            if (type(node) is Symbol and owner is Basic and name == "_value"
                    and type(current) is _native.Expr and type(previous) is _native.Expr
                    and current.is_symbol and previous.is_symbol and current == previous):
                continue
            raise RuntimeError("Fourier source mutated during evaluation")


def fourier_transform(expression: Any, x: Any, k: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Ordinary Fourier transform with kernel exp(-2*pi*I*x*k).

    A bounded exact native catalog supports rational quadratic Gaussians with
    negative leading coefficient and affine absolute-value exponentials with
    strictly positive rational decay, including translations, finite sums and
    rational amplitudes. Typed symbols and retained original sources cross a
    structured bridge. Unsupported inputs, including nonzero constants, stay
    unevaluated; no distributional answer is substituted for an ordinary
    integral. Resource failures remain terminal.

    With noconds=False, the supported bilateral-exponential frequency profiles
    retain the pinned oracle's sufficient condition. Other assumed-frequency
    condition profiles remain unevaluated. This is a bounded catalog, not a
    general compatibility or portable mathematical-certification claim.
    """
    return _ordinary_fourier_transform(expression, x, k, noconds, kwargs, inverse=False)


def _ordinary_fourier_transform(expression, x, k, noconds, options, *, inverse):
    """Shared retained-source boundary; native dispatch fixes the kernel sign."""
    from fractions import Fraction

    from ..core import Float

    if type(noconds) is not bool:
        raise TypeError("Fourier noconds must be an exact bool")
    if options:
        raise TypeError("unsupported Fourier transform options")
    # Do not invoke an arbitrary _sympy_ converter before source admission.
    if type(expression) is int:
        if expression.bit_length() > 4096:
            raise ValueError("Fourier coefficient exceeds 4096 bits")
        expression = Integer(expression)
    elif type(expression) is Fraction:
        if max(abs(expression.numerator).bit_length(), expression.denominator.bit_length()) > 4096:
            raise ValueError("Fourier coefficient exceeds 4096 bits")
        expression = Rational(expression.numerator, expression.denominator)
    elif type(expression) is float:
        expression = Float(expression)
    elif not any(base is Basic for base in type.__dict__["__mro__"].__get__(type(expression))):
        raise TypeError("Fourier transforms require exact built-in symbolic sources")
    x_sym, k_sym = _require_symbol(x), _require_symbol(k)
    snapshot = _FourierSource(expression, x_sym, k_sym)
    transform_type = InverseFourierTransform if inverse else FourierTransform

    def unevaluated():
        original = _native_expr(expression)
        if original.is_integer or original.is_rational:
            result = expression * transform_type(Integer(1), x_sym, k_sym)
        else:
            result = transform_type(expression, x_sym, k_sym)
        snapshot.unchanged()
        return result

    try:
        native_transform = (_native.inverse_fourier_l1_native if inverse
                            else _native.fourier_l1_native)
        native, bilateral = native_transform(
            _native_expr(expression), _symbol_binding(x_sym), _symbol_binding(k_sym),
            snapshot.records(),
        )
    except NotImplementedError:
        snapshot.unchanged()
        return unevaluated()
    snapshot.unchanged()
    if bilateral:
        from ..assumptions import Q, ask

        # Query retained declarations through the signed, typed boundary.
        # Legacy Symbol getters forward shell-only facts such as imaginary
        # or commutative to the narrower native predicate parser.
        declared_context = frozenset()
        if (ask(Q.real(k_sym), context=declared_context) is False
                or ask(Q.imaginary(k_sym), context=declared_context) is True):
            # This identity is on the real frequency axis. Nonreal frequencies
            # require a separate convergence strip, outside this bounded lane.
            return unevaluated()
    condition = True
    if bilateral and not noconds:
        # Executed SymPy 1.14 oracle: unspecified/real k gives k > 0, while
        # positive and negative k both give True. Do not promote that observed
        # subset to untested combinations of frequency assumptions.
        if (ask(Q.positive(k_sym), context=declared_context) is True
                or ask(Q.negative(k_sym), context=declared_context) is True):
            condition = True
        else:
            facts = _FourierSource.slot(Symbol, "_assumptions").__get__(k_sym, Symbol)
            if any(key not in ("real", "commutative") or value is not True
                   for key, value in facts.items()):
                return unevaluated()
            condition = k_sym > 0
    result = _lift_native_result(native, expression, x_sym, k_sym)
    snapshot.unchanged()
    return result if noconds else (result, condition)


def inverse_fourier_transform(F: Any, k: Any, x: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Ordinary inverse Fourier integral with kernel exp(+2*pi*I*k*x).

    The exact native Gaussian and bilateral-exponential catalog includes
    rational translations, scales and finite linear combinations. Source
    identity, real-axis premises, conditions and operational failures follow
    the forward transform boundary. Unsupported inputs remain structural
    InverseFourierTransform objects. This bounded integral catalog makes no
    distributional, general inversion, or portable certification claim.
    """
    return _ordinary_fourier_transform(F, k, x, noconds, kwargs, inverse=True)


def _half_line_transform(expression, variable, frequency, noconds, options, *, sine, inverse):
    """Shared retained-source boundary for the normalized real kernels."""
    from fractions import Fraction

    from ..core import Float
    from ..logic.boolalg import true

    # The Mellin boundary's method-owner check is common scalar admission;
    # reuse it instead of a separate list of trusted arithmetic overrides.
    _mellin_original_implementations()
    simplify_result = options.pop("simplify", True)
    needeval = options.pop("needeval", False)
    if (type(noconds) is not bool or type(simplify_result) is not bool
            or type(needeval) is not bool):
        raise TypeError("half-line transform hints must be exact bools")
    if options:
        raise TypeError("unsupported half-line transform options")
    if type(expression) is int:
        if expression.bit_length() > 4096:
            raise ValueError("half-line coefficient exceeds 4096 bits")
        expression = Integer(expression)
    elif type(expression) is Fraction:
        if max(abs(expression.numerator).bit_length(), expression.denominator.bit_length()) > 4096:
            raise ValueError("half-line coefficient exceeds 4096 bits")
        expression = Rational(expression.numerator, expression.denominator)
    elif type(expression) is float:
        expression = Float(expression)
    elif not any(base is Basic for base in type.__dict__["__mro__"].__get__(type(expression))):
        raise TypeError("half-line transforms require exact built-in symbolic sources")
    variable, frequency = _require_symbol(variable), _require_symbol(frequency)
    snapshot = _FourierSource(expression, variable, frequency)
    if sine:
        transform_type = InverseSineTransform if inverse else SineTransform
    else:
        transform_type = InverseCosineTransform if inverse else CosineTransform

    def unevaluated():
        _mellin_original_implementations()
        snapshot.unchanged()
        if needeval:
            raise IntegralTransformError(transform_type.__name__, expression, "needeval")
        return transform_type(expression, variable, frequency)

    if any(type(node) is Float for node, *_ in snapshot.slots):
        return unevaluated()

    try:
        native, requires_real = _native.half_line_transform_native(
            _native_expr(expression), _symbol_binding(variable), _symbol_binding(frequency),
            sine, snapshot.records(),
        )
    except NotImplementedError:
        return unevaluated()
    _mellin_original_implementations()
    snapshot.unchanged()
    if requires_real:
        from ..assumptions import Q, ask

        # The exact exponential identities hold on the real frequency axis;
        # an off-axis convergence strip is not inferred from a formal formula.
        context = frozenset()
        is_real = ask(Q.real(frequency), context=context)
        if (is_real is False
                or ask(Q.imaginary(frequency), context=context) is True):
            return unevaluated()
        # Dropping conditions may expose the real-axis formula for a formal
        # coordinate. With conditions requested, unknown reality cannot
        # become an unconditional assertion of convergence.
        if not noconds and is_real is not True:
            return unevaluated()
    result = _lift_native_result(native, expression, variable, frequency)
    if simplify_result:
        from ..simplify import simplify

        result = simplify(result)
    _mellin_original_implementations()
    snapshot.unchanged()
    return result if noconds else (result, true)


def sine_transform(f: Any, t: Any, k: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Compute sqrt(2/pi) * integral_0^oo f(t)*sin(k*t) dt.

    A bounded native catalog admits exact rational quadratic polynomial
    weights on exp(c-a*t), a>0, and odd linear weights on exp(c-a*t**2).
    Finite sums and bounded positive constant/radical scales compose these
    identities. Original held sources, typed symbols and declared assumptions
    are retained. With noconds=False, exponential outputs require an
    explicitly real frequency; an unknown frequency stays formal pending
    convergence-strip support. Gaussian outputs are entire. Unsupported
    sources stay unevaluated; operational failures propagate. This is a
    direct integral catalog, not a portable certificate.
    """
    return _half_line_transform(f, t, k, noconds, kwargs, sine=True, inverse=False)


def inverse_sine_transform(F: Any, k: Any, t: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Compute sqrt(2/pi) * integral_0^oo F(k)*sin(k*t) dk.

    The inverse uses the same normalization, kernel and bounded source
    catalog as the forward sine transform. No unrelated inversion or
    completeness claim is inferred from an evaluated integral.
    """
    return _half_line_transform(F, k, t, noconds, kwargs, sine=True, inverse=True)


def cosine_transform(f: Any, t: Any, k: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Compute sqrt(2/pi) * integral_0^oo f(t)*cos(k*t) dt.

    The native catalog admits exact rational quadratic polynomial weights on
    exp(c-a*t), a>0, and even quadratic weights on exp(c-a*t**2). Finite sums
    and bounded positive constant/radical scales retain the same original
    source and failure semantics as sine_transform.
    """
    return _half_line_transform(f, t, k, noconds, kwargs, sine=False, inverse=False)


def inverse_cosine_transform(F: Any, k: Any, t: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Compute sqrt(2/pi) * integral_0^oo F(k)*cos(k*t) dk.

    This shares the forward cosine catalog and its exact normalization.
    """
    return _half_line_transform(F, k, t, noconds, kwargs, sine=False, inverse=True)


def _radial_hankel_transform(expression, variable, frequency, order, noconds, options, *, inverse):
    """Retained-source boundary for exact polynomial radial Gaussians."""
    from fractions import Fraction

    from ..core import Float
    from ..logic.boolalg import true

    _mellin_original_implementations()
    simplify_result = options.pop("simplify", True)
    needeval = options.pop("needeval", False)
    if (type(noconds) is not bool or type(simplify_result) is not bool
            or type(needeval) is not bool):
        raise TypeError("Hankel transform hints must be exact bools")
    if options:
        raise TypeError("unsupported Hankel transform options")

    def scalar(value):
        if type(value) is int:
            if value.bit_length() > 4096:
                raise ValueError("Hankel scalar exceeds 4096 bits")
            return Integer(value)
        if type(value) is Fraction:
            if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > 4096:
                raise ValueError("Hankel scalar exceeds 4096 bits")
            return Rational(value.numerator, value.denominator)
        if type(value) is float:
            return Float(value)
        if not any(base is Basic for base in type.__dict__["__mro__"].__get__(type(value))):
            raise TypeError("Hankel transforms require exact built-in symbolic sources")
        return value

    expression, order = scalar(expression), scalar(order)
    variable, frequency = _require_symbol(variable), _require_symbol(frequency)
    snapshot = _FourierSource(expression, variable, frequency, order)
    transform_type = InverseHankelTransform if inverse else HankelTransform

    def unchanged():
        _mellin_original_implementations()
        if _HANKEL_NATIVE_TRANSFORM is None:
            raise NotImplementedError("the native Hankel transform catalog is unavailable")
        if getattr(_native, "hankel_transform_native", None) is not _HANKEL_NATIVE_TRANSFORM:
            raise NotImplementedError("Hankel transforms require the original native interface")
        for owner, record, mro in _HANKEL_OWNERS:
            current = _MELLIN_MRO.__get__(owner)
            if (not _owner_matches(owner, record) or len(current) != len(mro)
                    or any(a is not b for a, b in zip(current, mro))):
                raise NotImplementedError("Hankel transforms require original built-in classes")
        snapshot.unchanged()

    def unevaluated():
        unchanged()
        if needeval:
            raise IntegralTransformError(transform_type.__name__, expression, "needeval")
        result = transform_type(expression, variable, frequency, order)
        unchanged()
        return result

    unchanged()
    if any(type(node) is Float for node, *_ in snapshot.slots):
        return unevaluated()
    try:
        value = _HANKEL_NATIVE_TRANSFORM(
            _native_expr(expression), _symbol_binding(variable), _symbol_binding(frequency),
            _native_expr(order), snapshot.records(),
        )
    except NotImplementedError:
        return unevaluated()
    unchanged()
    # Native coefficient collection already normalizes the entire supported
    # formula exactly. The simplify hint does not require a second general
    # simplification pass, nor a reset of the transform's native work ledger.
    result = _lift_native_result(value, expression, variable, frequency, order)
    unchanged()
    return result if noconds else (result, true)


def hankel_transform(f: Any, r: Any, k: Any, nu: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Compute integral_0^oo f(r)*J_nu(k*r)*r dr.

    The exact native catalog admits finite rational sums and products that
    expand into r**(nu+2*m)*exp(-a*r**2), for positive rational a and integer
    0 <= nu,m <= 16. An independent coefficient checker re-reads the original
    source and verifies repeated parameter differentiation of the base
    Gaussian identity (DLMF 10.22.51). The resulting functions are entire in
    k. With noconds=False the result is (value, true); unsupported sources
    remain bare HankelTransform objects, or raise IntegralTransformError
    with needeval=True. Undefined sources and operational failures propagate.

    Original source owners, held arguments and typed symbols are retained.
    This bounded direct integral catalog is not a portable certificate or a
    general Hankel transform compatibility claim.
    """
    return _radial_hankel_transform(f, r, k, nu, noconds, kwargs, inverse=False)


def inverse_hankel_transform(F: Any, k: Any, r: Any, nu: Any, noconds: bool = True, **kwargs: Any) -> Any:
    """Compute integral_0^oo F(k)*J_nu(k*r)*k dk.

    The inverse uses the forward transform's same angular kernel, exact
    radial Gaussian polynomial catalog, source checks and conditions.
    Both directions compose exactly on this admitted family.
    """
    return _radial_hankel_transform(F, k, r, nu, noconds, kwargs, inverse=True)


from ..core import Add, AssocOp, Atom, AtomicExpr, Float, Half, Mul, NegativeOne, Number, One, Zero
from ..core._function_capabilities import _implementation, _owner_matches, _owner_record
from ..functions import gamma

_MELLIN_ABSENT = object()
_MELLIN_DICT = type.__dict__["__dict__"]
_MELLIN_MRO = type.__dict__["__mro__"]
_mellin_owner_classes = []
for _mellin_class in (Basic, Atom, AtomicExpr, Expr, Number, Rational, Integer,
                      Zero, One, NegativeOne, Half, Float, Symbol, Dummy, AssocOp,
                      Add, Mul, Pow, Transform, MellinTransform, exp, gamma):
    for _mellin_owner in _MELLIN_MRO.__get__(_mellin_class):
        if _mellin_owner is not object and not any(_mellin_owner is old for old in _mellin_owner_classes):
            _mellin_owner_classes.append(_mellin_owner)
_MELLIN_OWNERS = tuple((owner, _owner_record(owner), _MELLIN_MRO.__get__(owner))
                       for owner in _mellin_owner_classes)
_MELLIN_METADATA_NAMES = (
    "name", "p", "q", "free_symbols", "__str__", "__int__", "__index__",
    "_assumptions", "_dummy_name", "_dummy_number", "_dps", "_decimal",
)
_MELLIN_METADATA = tuple(
    (owner, name, _implementation(_MELLIN_DICT.__get__(owner).get(name, _MELLIN_ABSENT)))
    for owner, _, _ in _MELLIN_OWNERS for name in _MELLIN_METADATA_NAMES
)
_MELLIN_NATIVE_API = tuple(
    (name, getattr(_native, name)) for name in (
        "Expr", "SymbolBinding", "Add", "Mul", "Pow", "py_integer", "py_rational",
        "py_function", "py_eval_function", "py_pow",
    )
)
_MELLIN_NATIVE_TRANSFORM = _native.mellin_transform_native
# A missing optional native entry point must not break unrelated imports.
# Once present, the exact extension callable is pinned across every request.
_HANKEL_NATIVE_TRANSFORM = getattr(_native, "hankel_transform_native", None)
_HANKEL_OWNERS = tuple(
    (owner, _owner_record(owner), _MELLIN_MRO.__get__(owner))
    for owner in (HankelTransform, InverseHankelTransform)
)


def _mellin_original_implementations():
    """Check scalar hooks before typed binding or lifting can consult them."""
    for owner, record, mro in _MELLIN_OWNERS:
        current = _MELLIN_MRO.__get__(owner)
        if (not _owner_matches(owner, record) or len(current) != len(mro)
                or any(a is not b for a, b in zip(current, mro))):
            raise NotImplementedError("Mellin transforms require original built-in scalar classes")
    for owner, name, expected in _MELLIN_METADATA:
        actual = _implementation(_MELLIN_DICT.__get__(owner).get(name, _MELLIN_ABSENT))
        if len(actual) != len(expected) or any(a is not b for a, b in zip(actual, expected)):
            raise NotImplementedError("Mellin transforms require original scalar metadata")
    if any(getattr(_native, name) is not original for name, original in _MELLIN_NATIVE_API):
        raise NotImplementedError("Mellin transforms require original native scalar interfaces")


def mellin_transform(f: Any, x: Any, s: Any, noconds: bool = False, **kwargs: Any) -> Any:
    """Return a checked ordinary Mellin transform and its fundamental strip.

    The positive real integration axis admits exact rational multiples of
    ``x**a*exp(-b*x**p)`` and ``x**a*(A+B*x**p)**(-q)``. Here b, A, B, q are
    positive rationals, a is rational, and p is a nonzero integer with
    abs(p) <= 16. Original rational powers are bounded by 16 in magnitude;
    node/depth, scalar growth, and work limits also apply. Reciprocal powers
    are included. A native checker independently binds the source through
    logarithmic differentiation and its value at one before checking the
    gamma/beta formula and maximal open convergence strip.

    By default return ``(F, (lower, upper), true)`` with Python tuples and the
    symbolic BooleanTrue singleton. ``noconds=True`` returns F. Unsupported
    ordinary transforms remain bare MellinTransform objects; operational,
    undefined-source, and verifier failures propagate. Beta expressions may
    retain gamma products rather than the pinned oracle's trig reductions.
    No upstream runtime, numerical integration, or broad compatibility claim
    is involved.
    """
    from fractions import Fraction

    from ..core import Float
    from ..logic.boolalg import true

    _mellin_original_implementations()
    simplify_result = kwargs.pop("simplify", True)
    needeval = kwargs.pop("needeval", False)
    if (type(noconds) is not bool or type(simplify_result) is not bool
            or type(needeval) is not bool):
        raise TypeError("Mellin transform hints must be exact bools")
    if kwargs:
        raise TypeError("unsupported Mellin transform options")
    if type(f) is int:
        if f.bit_length() > 4096:
            raise ValueError("Mellin coefficient exceeds 4096 bits")
        f = Integer(f)
    elif type(f) is Fraction:
        if max(abs(f.numerator).bit_length(), f.denominator.bit_length()) > 4096:
            raise ValueError("Mellin coefficient exceeds 4096 bits")
        f = Rational(f.numerator, f.denominator)
    elif type(f) is float:
        f = Float(f)
    elif not any(base is Basic for base in type.__dict__["__mro__"].__get__(type(f))):
        raise TypeError("Mellin transforms require exact built-in symbolic sources")
    x, s = _mellin_symbol(x), _mellin_symbol(s)
    # The Fourier bridge's retained-owner guard is transform-independent:
    # it reads original slots, checks exact built-in capabilities and binds
    # every retained argument tuple to its borrowed native representation.
    snapshot = _FourierSource(f, x, s)
    try:
        raw, lower, upper = _MELLIN_NATIVE_TRANSFORM(
            _native_expr(f), _symbol_binding(x), _symbol_binding(s), snapshot.records(),
        )
    except NotImplementedError:
        _mellin_original_implementations()
        snapshot.unchanged()
        if needeval:
            raise IntegralTransformError("Mellin", f, "needeval") from None
        return MellinTransform(f, x, s)
    _mellin_original_implementations()
    snapshot.unchanged()
    result = _lift_native_result(raw, f, x, s)
    lower = _lift_native_result(lower, x, s)
    upper = _lift_native_result(upper, x, s)
    if simplify_result:
        from ..simplify import simplify

        result = simplify(result)
    _mellin_original_implementations()
    snapshot.unchanged()
    return result if noconds else (result, (lower, upper), true)


def _mellin_strip(strip: Any) -> tuple[Any, Any]:
    if strip is None:
        return None, None
    if not (type(strip) is tuple or type(strip) is list) or len(strip) != 2:
        raise TypeError("Mellin strip must contain exactly two endpoints")
    return strip[0], strip[1]


def _original_mellin_source(expression: Any) -> Any:
    """Admit retained built-ins without invoking arbitrary conversion hooks."""
    kind = type(expression)
    if kind is str:
        if len(expression) > 65_536:
            raise ValueError("Mellin source text exceeds its bounded envelope")
    elif kind is int:
        if expression.bit_length() > 4096:
            raise ValueError("Mellin coefficient exceeds 4096 bits")
    elif kind is bool or kind is float or kind is _native.Expr:
        pass
    elif any(base is Basic for base in type.__dict__["__mro__"].__get__(kind)):
        _native_expr(expression)  # Exact owner checks precede surface access.
    else:
        raise TypeError("Mellin transforms require a built-in symbolic source")
    return _original_transform_source(expression, name="Mellin")


def _mellin_symbol(value: Any) -> Symbol:
    kind = type(value)
    if kind is Symbol or kind is Dummy:
        return value
    if any(base is Symbol for base in type.__dict__["__mro__"].__get__(kind)):
        raise NotImplementedError("Mellin variables require built-in Symbol or Dummy owners")
    raise TypeError("Mellin transform variables must be Symbols")


def inverse_mellin_transform(F: Any, s: Any, x: Any, strip: Any = None,
                            noconds: bool = True, **kwargs: Any) -> Any:
    """Invert a proper rational transform on the specified open strip.

    The result is defined for positive real x, independently of x's declared
    assumptions. Exact rational and infinite strip endpoints select the
    bilateral support of each checked linear or quadratic pole family.
    Repeated poles retain their complete logarithmic polynomial. A pole in
    the open strip, including an original canceled denominator, is invalid.

    Unsupported expressions and unspecified endpoints remain unevaluated
    with their strip intact. Resource, domain and verification failures are
    terminal; they do not trigger a residue guess or a second algorithm.
    """
    F = _original_mellin_source(F)
    s, x = _mellin_symbol(s), _mellin_symbol(x)
    lower, upper = _mellin_strip(strip)
    lower = None if lower is None else _original_mellin_source(lower)
    upper = None if upper is None else _original_mellin_source(upper)
    if lower is None or upper is None:
        return InverseMellinTransform(F, s, x, lower, upper)
    try:
        raw = _native.inverse_rational_mellin_native(
            _native_expr(F), _symbol_binding(s), _symbol_binding(x),
            _native_expr(lower), _native_expr(upper),
        )
    except NotImplementedError:
        return InverseMellinTransform(F, s, x, lower, upper)
    result = _lift_native_result(raw, F, s, x)
    return result if noconds else (result, True)


__all__ = [
    "IntegralTransformError",
    "CosineTransform",
    "FourierTransform",
    "HankelTransform",
    "InverseCosineTransform",
    "InverseFourierTransform",
    "InverseHankelTransform",
    "InverseLaplaceTransform",
    "InverseMellinTransform",
    "InverseSineTransform",
    "LaplaceTransform",
    "MellinTransform",
    "SineTransform",
    "Transform",
    "cosine_transform",
    "fourier_transform",
    "hankel_transform",
    "inverse_cosine_transform",
    "inverse_fourier_transform",
    "inverse_hankel_transform",
    "inverse_laplace_transform",
    "inverse_mellin_transform",
    "inverse_sine_transform",
    "laplace_transform",
    "mellin_transform",
    "sine_transform",
]
