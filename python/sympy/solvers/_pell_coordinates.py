"""Unimodular reduction of translated binary conics to a unit Pell equation."""

from math import isqrt


def _unit_vector(a, b, c, work):
    """Find Q(p,q) = +/-1, with either |p| or |q| at most 32.

    For each short coordinate solve the quadratic in the other one exactly.
    In particular an integral shear of arbitrary size costs one short trial.
    """
    if abs(a) == 1:
        return 1, 0
    if abs(c) == 1:
        return 0, 1
    disc = b*b - 4*a*c
    for short in range(1, 33):
        for leading, transpose in ((a, False), (c, True)):
            for sign in (1, -1):
                square = disc*short*short + 4*leading*sign
                work.charge(1 + abs(square).bit_length() + abs(leading).bit_length())
                if square < 0:
                    continue
                root = isqrt(square)
                if root*root != square:
                    continue
                for numerator in (-b*short+root, -b*short-root):
                    long, remainder = divmod(numerator, 2*leading)
                    if not remainder:
                        return (short, long) if transpose else (long, short)
    return None


def oblique_pell_form(values, work):
    """Return (D, norm, center, basis rows) for a checked integral bijection."""
    a, b, c, d, e, f = values
    disc = b*b - 4*a*c
    if disc <= 0 or isqrt(disc)**2 == disc:
        # Definite, parabolic and rationally split forms have separate solvers.
        return None
    work.charge(1 + sum(abs(n).bit_length() for n in values))
    x0, xr = divmod(2*c*d - b*e, disc)
    y0, yr = divmod(2*a*e - b*d, disc)
    if xr or yr:
        return None
    constant = f - (a*x0*x0 + b*x0*y0 + c*y0*y0)
    content = abs(constant)
    if not content or a % content or b % (2*content) or c % content:
        return None
    aa, half, cc = a//content, b//(2*content), c//content
    unit = _unit_vector(aa, 2*half, cc, work)
    if unit is None:
        return None
    p, q = unit
    # Rotate the polar covector of (p,q). Its pairing with (p,q) is zero,
    # and the determinant of the two columns is Q(p,q), hence a unit.
    r, s = -(half*p + cc*q), aa*p + half*q
    det = p*s - q*r
    radicand = half*half - aa*cc
    norm = -(constant//content)*det
    scale = content*det
    work.charge(1 + sum(abs(n).bit_length() for n in (p, q, r, s, radicand, x0, y0)))
    # Check all six coefficients of the original polynomial under the proposed
    # substitution (x,y)=(x0,y0)+(p,q)*u+(r,s)*v before publishing a family.
    if (abs(det) != 1 or a*p*p+b*p*q+c*q*q != scale
            or a*r*r+b*r*s+c*s*s != -scale*radicand
            or 2*a*p*r+b*(p*s+q*r)+2*c*q*s != 0
            or 2*a*x0 + b*y0 + d != 0 or b*x0 + 2*c*y0 + e != 0
            or a*x0*x0 + b*x0*y0 + c*y0*y0 + d*x0 + e*y0 + f != -scale*norm):
        raise ArithmeticError("diophantine: invalid integral Pell coordinate transformation")
    return radicand, norm, (x0, y0), ((p, r), (q, s))
