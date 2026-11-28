"""Exact number-field arithmetic with one selected root; SymPy 1.14 oracle cases."""

import pytest
import sympy as s
from sympy.polys import numberfields as nf
from sympy.polys.polyerrors import NotAlgebraic


NATIVE = hasattr(nf, "_RootField")
native_only = pytest.mark.skipif(not NATIVE, reason="FrankenSymPy source-admission contract")


def root(index=0, variable=None):
    x = s.Symbol("root_variable") if variable is None else variable
    return s.CRootOf(x**3 - x - 1, index)


@pytest.mark.parametrize("expression,coefficients", [
    (lambda a: a, [1, 0, -1, -1]),
    (lambda a: a + 1, [1, -3, 2, -1]),
    (lambda a: a*a, [1, -2, 1, -1]),
    (lambda a: 1/a, [1, 1, 0, -1]),
    (lambda a: 1/(a - 1), [1, -2, -3, -1]),
    (lambda a: (2*a*a + 3*a - 5)/(a*a + 1), [5, 38, 87, -113]),
    (lambda a: a**3 - a, [1, -1]),
    (lambda a: (a + 1)**-3, [1, 7, 12, -1]),
    (lambda a: s.Rational(2, 3)*a + s.Rational(5, 7), [9261, -19845, 10059, -3179]),
])
def test_rational_functions_of_one_root_have_primitive_minimal_polynomials(expression, coefficients):
    z = s.Symbol("result_variable")
    value = expression(root())
    result = s.minimal_polynomial(value, z)
    assert s.Poly(result, z).all_coeffs() == coefficients
    assert result.free_symbols == {z}
    assert s.minpoly(value, z) == result


def test_noncompositional_root_algorithm_preserves_the_upstream_exception_class():
    with pytest.raises(NotAlgebraic):
        s.minpoly(root() + 1, compose=False)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_real_and_complex_embeddings_share_the_irreducible_field_polynomial(index):
    z = s.Symbol("result_variable")
    result = s.minpoly(root(index) + 1, z, polys=True)
    assert type(result) is s.Poly
    assert result.gens[0] is z
    assert result.all_coeffs() == [1, -3, 2, -1]


def test_minimal_degree_can_drop_below_the_primitive_field_degree():
    x, z = s.symbols("x z")
    alpha = s.CRootOf(x**4 - 2, 1)
    assert s.Poly(s.minpoly(alpha**2, z), z).all_coeffs() == [1, 0, -2]
    assert s.Poly(s.minpoly(alpha**4, z), z).all_coeffs() == [1, -2]


def test_bound_generator_and_output_symbol_are_independent():
    x = s.Symbol("x", positive=True)
    alpha = root(variable=x)
    result = s.minpoly(alpha + 1, x, polys=True)
    assert result.gens[0] is x
    assert result.all_coeffs() == [1, -3, 2, -1]
    assert next(iter(result.as_expr().free_symbols)) is x


def test_same_root_with_renamed_bound_generator_is_one_primitive_element():
    x, y, z = s.symbols("x y z")
    first, second = root(variable=x), s.CRootOf(3*y**3 - 3*y - 3, 0)
    value = s.Add(first, second, evaluate=False)
    assert s.Poly(s.minpoly(value, z), z).all_coeffs() == [1, 0, -4, -8]


def test_nonmonic_defining_polynomial_keeps_exact_rational_field_coefficients():
    x, z = s.symbols("x z")
    alpha = s.CRootOf(2*x**3 + x + 1, 0)
    assert s.Poly(s.minpoly(alpha + 1, z), z).all_coeffs() == [2, -6, 7, -2]


def test_default_generator_and_held_exact_identity():
    alpha = root()
    value = s.Add(s.Pow(alpha, 3, evaluate=False), -alpha, evaluate=False)
    result = s.minpoly(value, polys=True)
    assert type(result) is s.PurePoly
    assert type(result.gens[0]) is s.Dummy
    assert result.all_coeffs() == [1, -1]


@native_only
@pytest.mark.parametrize("outer", ["identity", "zero_product", "zero_power", "cancellation"])
def test_original_algebraic_poles_survive_outer_shortcuts(outer):
    alpha = root()
    zero = s.Add(s.Pow(alpha, 3, evaluate=False), -alpha, -1, evaluate=False)
    invalid = s.Pow(zero, -1, evaluate=False)
    expression = {
        "identity": lambda: invalid,
        "zero_product": lambda: s.Mul(0, invalid, evaluate=False),
        "zero_power": lambda: s.Pow(invalid, 0, evaluate=False),
        "cancellation": lambda: s.Add(invalid, s.Mul(-1, invalid, evaluate=False), evaluate=False),
    }[outer]()
    with pytest.raises(ZeroDivisionError):
        s.minpoly(expression)


@native_only
def test_rational_zero_denominator_before_a_root_is_not_erased():
    invalid = s.Pow(s.Integer(0), -1, evaluate=False)
    value = s.Mul(0, invalid, root(), evaluate=False)
    with pytest.raises(ZeroDivisionError):
        s.minpoly(value)


@native_only
def test_distinct_embeddings_and_unadmitted_extensions_refuse():
    alpha = root()
    for value in (
        s.Add(alpha, root(1), evaluate=False),
        s.Add(alpha, s.sqrt(2), evaluate=False),
        s.Pow(alpha, s.Rational(1, 2), evaluate=False),
        s.Add(alpha, s.Symbol("parameter"), evaluate=False),
        s.Add(alpha, s.Float("0.25"), evaluate=False),
        s.sin(alpha),
    ):
        with pytest.raises(NotImplementedError):
            s.minpoly(value)


@native_only
def test_reducible_or_repeated_definitions_cannot_supply_a_field():
    x = s.Symbol("x")
    for polynomial in ((x*x - 2)*(x*x - 3), (x*x - 2)**2):
        forged = s.Function.__new__(s.CRootOf, polynomial, s.Integer(0), evaluate=False)
        with pytest.raises(NotImplementedError, match="irreducible"):
            s.minpoly(forged)


@native_only
def test_missing_modular_irreducibility_witness_does_not_become_minimality():
    # This irreducible biquadratic has no irreducible reduction modulo a prime.
    # Supporting it requires a different irreducibility certificate family.
    x = s.Symbol("x")
    alpha = s.CRootOf(x**4 - 10*x*x + 1, 0)
    with pytest.raises(NotImplementedError, match="irreducibility witness"):
        s.minpoly(alpha)


@native_only
def test_root_indices_and_degree_are_checked_before_field_construction():
    x = s.Symbol("x")
    for polynomial, index in ((x**3-x-1, -1), (x**3-x-1, 3), (x**17-x-1, 0)):
        forged = s.Function.__new__(s.CRootOf, polynomial, s.Integer(index), evaluate=False)
        with pytest.raises(ValueError):
            s.minpoly(forged)


@native_only
def test_same_named_user_functions_and_custom_roots_are_opaque():
    calls = []

    class CustomRoot(s.CRootOf):
        @property
        def args(self):
            calls.append("args")
            raise AssertionError("custom property must not run")

    fake = s.Function("CRootOf")(s.Symbol("x")**3 - 1, 0)
    for value in (fake, object.__new__(CustomRoot)):
        with pytest.raises(NotImplementedError):
            s.minpoly(value)
    assert calls == []


@native_only
def test_root_and_arithmetic_retained_payload_mismatches_refuse():
    alpha = root()
    alpha._args = (s.Symbol("x")**3 - 7, s.Integer(0))
    with pytest.raises(ValueError, match="arguments disagree"):
        s.minpoly(alpha)
    alpha = root()
    value = s.Add(alpha, 1, evaluate=False)
    value._args = (alpha, s.Integer(99))
    with pytest.raises(ValueError, match="arguments disagree"):
        s.minpoly(value)


@native_only
def test_source_mutation_during_native_minimality_check_is_terminal(monkeypatch):
    alpha = root()
    original = nf._checked_operator_polynomial

    def mutate(rows, work):
        result = original(rows, work)
        alpha._args = (s.Symbol("x")**3 - 7, s.Integer(0))
        return result

    monkeypatch.setattr(nf, "_checked_operator_polynomial", mutate)
    with pytest.raises(RuntimeError, match="source mutated"):
        s.minpoly(alpha)


@native_only
def test_source_class_cannot_change_after_admission(monkeypatch):
    alpha = root()
    original = nf._checked_operator_polynomial

    class ChangedRoot(s.CRootOf):
        __slots__ = ()

    def mutate(rows, work):
        result = original(rows, work)
        alpha.__class__ = ChangedRoot
        return result

    monkeypatch.setattr(nf, "_checked_operator_polynomial", mutate)
    with pytest.raises(RuntimeError, match="source class mutated"):
        s.minpoly(alpha)


@native_only
def test_verification_failures_and_work_limits_never_fall_back(monkeypatch):
    alpha = root()

    def refuse(rows, work):
        raise ValueError("independent minimality refusal")

    with monkeypatch.context() as patch:
        patch.setattr(nf, "_checked_operator_polynomial", refuse)
        with pytest.raises(ValueError, match="independent minimality refusal"):
            s.minpoly(alpha + 1)
    monkeypatch.setattr(nf, "_MAX_WORK", 3)
    with pytest.raises(ValueError, match="work limit"):
        s.minpoly(alpha)


@native_only
def test_oversized_powers_and_shared_native_trees_refuse():
    alpha = root()
    with pytest.raises(ValueError, match="power exceeds"):
        s.minpoly(s.Pow(alpha, 1025, evaluate=False))
    value = alpha
    for _ in range(12):
        value = s.Add(value, value, evaluate=False)
    with pytest.raises(ValueError, match="node"):
        s.minpoly(value)
