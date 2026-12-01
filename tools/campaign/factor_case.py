"""Exact, receiver-owned ZZ factorization check for the frozen cyclotomic campaign case."""

import hashlib
import json
from math import isqrt

CASE_ID = "hero_factor_univariate_zz_cyclotomic"
SOURCE = [2, 0, 3, 0, 3, 0, 1]  # Dense coefficients in ascending powers of x0.
STRATEGIES = ("berlekamp_hensel_zassenhaus", "kronecker_divisor_search")


def _integer(sp, value):
    if not isinstance(value, sp.Rational) or value.q != 1:
        raise ValueError("expected an exact integer polynomial coefficient")
    return int(value.p)


def shell_observation(sp, x):
    expanded = sp.expand((x**2 + x + 1) * (x**2 - x + 1) * (x**2 + 2))
    poly = sp.Poly(expanded, x)
    unit, factors = poly.factor_list()
    return {
        "case_id": CASE_ID,
        "status": "completed",
        "source": [_integer(sp, c) for c in reversed(poly.all_coeffs())],
        "shell_candidate": {
            "unit": _integer(sp, unit),
            "factors": [{"coefficients": [_integer(sp, c) for c in reversed(f.all_coeffs())],
                         "multiplicity": m} for f, m in factors],
        },
    }


def _check_candidate(candidate):
    if (type(candidate) is not dict or candidate.keys() != {"unit", "factors"}
            or type(candidate["unit"]) is not int or candidate["unit"] != 1):
        raise ValueError("expected a monic ZZ product with unit one")
    factors = candidate["factors"]
    if type(factors) is not list or len(factors) != 3:
        raise ValueError("expected three irreducible quadratics")
    product = [1]
    for factor in factors:
        if (type(factor) is not dict or factor.keys() != {"coefficients", "multiplicity"}
                or type(factor["multiplicity"]) is not int or factor["multiplicity"] != 1):
            raise ValueError("expected a factor of multiplicity one")
        cs = factor["coefficients"]
        if (type(cs) is not list or len(cs) != 3 or cs[2] != 1
                or any(type(c) is not int or c.bit_length() > 16 for c in cs)):
            raise ValueError("expected bounded exact monic quadratic coefficients")
        # A monic quadratic over ZZ is reducible iff its discriminant is a nonnegative square.
        discriminant = cs[1]**2 - 4*cs[0]
        if discriminant >= 0 and isqrt(discriminant)**2 == discriminant:
            raise ValueError("submitted quadratic is reducible over ZZ")
        expanded = [0] * (len(product) + 2)
        for i, p in enumerate(product):
            for j, q in enumerate(cs):
                expanded[i + j] += p*q
        product = expanded
    if product != SOURCE:
        raise ValueError("factor product differs from the campaign polynomial")


def validate_case(case):
    if (case.get("case_id") != CASE_ID or case.get("status") != "completed"
            or type(case.get("source")) is not list or case["source"] != SOURCE
            or any(type(c) is not int for c in case["source"])):
        raise ValueError("factorization source differs from the campaign polynomial")
    _check_candidate(case["shell_candidate"])
    candidates = case["native_candidates"]
    if type(candidates) is not dict or set(candidates) != set(STRATEGIES):
        raise ValueError("missing native factorization strategy")
    for candidate in candidates.values():
        _check_candidate(candidate)


def digest(case):
    return hashlib.sha256(json.dumps(case, sort_keys=True).encode()).hexdigest()


def replay_property(prop):
    if (prop.get("property_id") != 4 or prop.get("name") != "factorization_portfolio_verification"
            or prop.get("status") != "passed" or prop.get("measured_from_case") != CASE_ID
            or prop.get("strategies") != list(STRATEGIES)):
        raise ValueError("expected a completed connected factorization property")
    case = prop["factor_case"]
    validate_case(case)
    if prop.get("test_output_digest") != digest(case):
        raise ValueError("factorization property digest differs from its candidates")
