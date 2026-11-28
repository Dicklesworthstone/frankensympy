"""Complete coupled algebraic points without numerical embedding selection."""

from fractions import Fraction

import pytest
import sympy as s
from sympy.core import _native, _native_expr, _symbol_binding
from sympy.polys import rootoftools
from sympy.solvers.polysys import _complete_algebraic_indices


def dispatch(equations, variables, families=False):
    return _native.polynomial_system_solutions_native(
        [_native_expr(value) for value in equations],
        [_symbol_binding(value) for value in variables],
        families,
    )


def quintic(value):
    return value**5 - value + 1


def no_approximations(*args, **kwargs):
    raise AssertionError("complex solution coverage must not select embeddings numerically")


def root_atoms(value):
    pending, roots = [value], set()
    while pending:
        item = pending.pop()
        if type(item) is s.CRootOf:
            roots.add(item)
        else:
            pending.extend(item.args)
    return roots


def literals(values):
    return [Fraction(value.exact_numerator(), value.exact_denominator()) for value in values]


def add(left, right):
    result = [Fraction(0)] * max(len(left), len(right))
    for index, value in enumerate(left):
        result[index] += value
    for index, value in enumerate(right):
        result[index] += value
    return result


def multiply(left, right):
    result = [Fraction(0)] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            result[i+j] += a*b
    return result


def power(value, exponent):
    result = [Fraction(1)]
    for _ in range(exponent):
        result = multiply(result, value)
    return result


def assert_zero_modulo(value, modulus):
    """Small independent Fraction remainder, not the generator's polynomial API."""
    value = value[:]
    while len(value) >= len(modulus):
        shift = len(value) - len(modulus)
        leading = value[-1] / modulus[-1]
        for i, coefficient in enumerate(modulus):
            value[shift+i] -= leading*coefficient
        value.pop()
    assert not any(value)


def test_shape_keeps_all_five_coupled_embeddings_without_complex_approximation(monkeypatch):
    x, y = s.symbols("complex_shape_x complex_shape_y")
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    source = [x-y, quintic(y)]
    native = dispatch(source, [x, y])
    assert native.kind == "algebraic_shape"
    assert native.multiplicities == [1]  # A real-root receipt, not five complex counts.
    solutions = s.solve_poly_system(source, x, y)
    assert len(solutions) == len(set(solutions)) == 5
    assert [root.index for _, root in solutions] == list(range(5))
    assert all(first == second and type(first) is s.CRootOf for first, second in solutions)
    assert all(root.poly == s.PurePoly(quintic(y), y) for _, root in solutions)
    assert s.nonlinsolve(source, x, y) == s.FiniteSet(*solutions)


def test_nonlinear_coordinates_use_one_common_root_and_exact_coefficient_identities(monkeypatch):
    x, y = s.symbols("complex_nonlinear_x complex_nonlinear_y")
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    source = [x-y*y-1, quintic(y)]
    native = dispatch(source, [x, y])
    modulus = literals(native.eliminant)
    a, b = [literals(values) for values in native.coordinates]
    assert_zero_modulo(add(add(a, [-v for v in multiply(b, b)]), [-1]), modulus)
    assert_zero_modulo(add(add(power(b, 5), [-v for v in b]), [1]), modulus)
    solutions = s.solve_poly_system(source, x, y)
    assert len(solutions) == 5
    for first, root in solutions:
        assert first == root*root + 1
        assert root_atoms(first) == {root}
        assert not first.free_symbols and not root.free_symbols


def test_repeated_factors_return_distinct_roots_and_keep_rational_points(monkeypatch):
    x, y = s.symbols("complex_multiple_x complex_multiple_y")
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    source = [x-y, (y-2)*quintic(y)**2]
    native = dispatch(source, [x, y])
    assert native.kind == "algebraic_shape"
    assert native.multiplicities == [2, 1]
    solutions = s.solve_poly_system(source, x, y)
    assert len(solutions) == len(set(solutions)) == 6
    assert (s.Integer(2), s.Integer(2)) in solutions
    algebraic = [first for first, second in solutions if type(first) is s.CRootOf]
    assert sorted(root.index for root in algebraic) == list(range(5))
    assert all(first == second for first, second in solutions)


def test_no_real_roots_still_return_every_complex_point(monkeypatch):
    x, y = s.symbols("pure_complex_x pure_complex_y")
    # Eisenstein at 3; strictly positive on R and not an explicit binomial.
    polynomial = y**6 + 3*y*y + 3
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    source = [x-2*y-1, polynomial]
    native = dispatch(source, [x, y])
    assert native.kind == "algebraic_shape" and native.multiplicities == []
    solutions = s.solve_poly_system(source, x, y)
    assert len(solutions) == len(set(solutions)) == 6
    assert [root.index for _, root in solutions] == list(range(6))
    assert all(first == 2*root+1 for first, root in solutions)


def test_separating_form_keeps_all_ten_nonreal_fibers_and_original_equations(monkeypatch):
    x, y = s.symbols("complex_rur_x complex_rur_y")
    source = [quintic(x), y*y+1]
    native = dispatch(source, [x, y])
    assert native.kind == "algebraic_rur"
    assert len(native.eliminant) == 11
    modulus = literals(native.eliminant)
    a, b = [literals(values) for values in native.coordinates]
    assert_zero_modulo(add(add(power(a, 5), [-v for v in a]), [1]), modulus)
    assert_zero_modulo(add(multiply(b, b), [1]), modulus)
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    solutions = s.solve_poly_system(source, x, y)
    assert len(solutions) == len(set(solutions)) == 10
    for first, second in solutions:
        assert root_atoms(first) == root_atoms(second)
        assert len(root_atoms(first)) == 1
        assert not first.free_symbols and not second.free_symbols


def test_radicalization_preserves_all_distinct_complex_points(monkeypatch):
    x, y = s.symbols("complex_nilpotent_x complex_nilpotent_y")
    q = quintic(x)
    source = [q*q, q*y, y*y]
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    solutions = s.solve_poly_system(source, x, y)
    assert len(solutions) == len(set(solutions)) == 5
    assert all(second == 0 and type(first) is s.CRootOf for first, second in solutions)
    assert sorted(first.index for first, _ in solutions) == list(range(5))


def test_localized_sources_remove_excluded_points_without_losing_nonreal_roots(monkeypatch):
    x, y = s.symbols("complex_localized_x complex_localized_y")
    equation = s.Mul((x-1)*quintic(x), s.Pow(x-1, -1, evaluate=False), evaluate=False)
    source = [equation, y-x]
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    native = dispatch(source, [x, y], True)
    assert native.kind == "algebraic_rur"
    result = s.nonlinsolve(source, x, y)
    assert len(result) == 5
    assert all(first == second and first != 1 for first, second in result)
    assert len({frozenset(root_atoms(first)) for first, _ in result}) == 5


def test_typed_same_name_axes_and_reversed_coordinates_remain_distinct(monkeypatch):
    x = s.Dummy("complex_axis")
    y = s.Symbol("complex_axis", real=True)
    source = [x-2*y-1, quintic(y)]
    native = dispatch(source, [y, x])
    modulus = literals(native.eliminant)
    first, second = [literals(values) for values in native.coordinates]
    assert_zero_modulo(add(add(second, [-2*v for v in first]), [-1]), modulus)
    assert_zero_modulo(add(add(power(first, 5), [-v for v in first]), [1]), modulus)
    monkeypatch.setattr(rootoftools, "_approximate_factor_roots", no_approximations)
    solutions = s.solve_poly_system(source, y, x)
    assert len(solutions) == 5
    assert all(not coordinate.free_symbols for point in solutions for coordinate in point)
    assert all(root_atoms(a) == root_atoms(b) for a, b in solutions)


@pytest.mark.parametrize("exponent", [-1, 0])
def test_original_undefined_children_still_refuse_before_complex_dispatch(exponent):
    x, y = s.symbols("complex_domain_x complex_domain_y")
    hidden = s.Mul(0, s.Pow(0, exponent, evaluate=False), evaluate=False)
    source = [x-y, s.Add(quintic(y), hidden, evaluate=False)]
    for families in (False, True):
        with pytest.raises(ValueError):
            dispatch(source, [x, y], families)


def test_factor_product_and_nonreal_coprimality_are_checked_before_lifting(monkeypatch):
    x = s.Symbol("complex_factor_x")
    original = s.Poly((x*x+1)**2, x)
    factor = s.Poly(x*x+1, x)
    monkeypatch.setattr(s.Poly, "factor_list", lambda self: (s.Integer(1), [(factor, 1), (factor, 1)]))
    with pytest.raises(ValueError, match="non-coprime"):
        _complete_algebraic_indices(original, [])
    monkeypatch.setattr(s.Poly, "factor_list", lambda self: (s.Integer(1), [(factor, 1)]))
    with pytest.raises(ValueError, match="product"):
        _complete_algebraic_indices(original, [])


def test_real_subset_metadata_cannot_be_misread_as_complete_complex_multiplicities():
    x = s.Symbol("complex_multiplicity_x")
    with pytest.raises(ValueError, match="real-root multiplicities"):
        _complete_algebraic_indices(s.Poly(quintic(x), x), [1]*5)


def test_inconsistent_higher_degree_system_keeps_the_complete_empty_outcome():
    x, y = s.symbols("complex_empty_x complex_empty_y")
    source = [x-y, quintic(y), quintic(y)+1]
    native = dispatch(source, [x, y])
    assert native.kind == "finite" and native.solutions == []
    assert s.solve_poly_system(source, x, y) is None
    assert s.nonlinsolve(source, x, y) == s.EmptySet()


def test_failed_native_attempt_is_not_restarted_or_replaced_by_partial_roots(monkeypatch):
    x, y = s.symbols("complex_budget_x complex_budget_y")
    calls = []

    def exhausted(*args):
        calls.append(args)
        raise ValueError("complex RUR exhausted the original cumulative budget")

    monkeypatch.setattr(_native, "polynomial_system_solutions_native", exhausted)
    with pytest.raises(ValueError, match="original cumulative budget"):
        s.solve_poly_system([x-y, quintic(y)], x, y)
    assert len(calls) == 1
