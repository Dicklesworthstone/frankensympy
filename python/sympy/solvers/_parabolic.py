"""Integral fibers of a rank-one binary quadratic, using integer arithmetic."""

from math import gcd, isqrt


def parabolic_fibers(coefficients, work):
    """Return primitive affine lines and polynomial families in the input axes.

    A rank-one integral quadratic part has the form h*(p*x+q*y)**2
    with coprime p,q. At a fixed L=p*x+q*y, the second equation is
    d*x+e*y=-h*L**2-f. If independent, Cramer's rule determines one
    rational point. Integrality depends only on L modulo the determinant,
    so scanning a complete residue system gives disjoint, complete families.
    """
    a, b, c, d, e, f = coefficients
    swapped = not a
    if swapped:
        a, c, d, e = c, a, e, d
    content = gcd(a, b, c, d, e, f) * (1 if a > 0 else -1)
    a, b, c, d, e, f = (v // content for v in (a, b, c, d, e, f))
    common = gcd(2*a, b)
    p, q = 2*a // common, b // common
    h, remainder = divmod(a, p*p)
    if remainder or 2*h*p*q != b or h*q*q != c:
        raise ArithmeticError("diophantine: rank-one quadratic reconstruction failed")
    det = p*e - q*d
    lines, families = [], []
    if not det:
        # Since (p,q) is primitive, (d,e) is an integer multiple of it.
        k = d // p
        if (k*p, k*q) != (d, e):
            raise ArithmeticError("diophantine: dependent linear coefficient mismatch")
        discriminant = k*k - 4*h*f
        if discriminant >= 0:
            root = isqrt(discriminant)
            if root*root == discriminant:
                for numerator in sorted({-k-root, -k+root}):
                    value, remainder = divmod(numerator, 2*h)
                    if not remainder:
                        lines.append((q, p, value) if swapped else (p, q, value))
        return lines, families

    # Fix the entire arithmetic envelope before constructing any result.
    # Also charge each residue and successful lift against the caller's ledger.
    height = max(abs(v).bit_length() for v in (p, q, h, d, e, f, det))
    if abs(det) > 65536:
        raise NotImplementedError("diophantine: parabolic residue period exceeds bounded work limit")
    for r in range(abs(det)):
        work.charge(8*height + 1)
        square = h*r*r + f
        x0, xr = divmod(q*square + e*r, det)
        y0, yr = divmod(-p*square - d*r, det)
        if xr or yr:
            continue
        # Substitute L = r - det*t into the two inverse coordinates.
        x = (x0, -2*q*h*r-e, q*h*det)
        y = (y0, 2*p*h*r+d, -p*h*det)
        work.charge(12*height + 1)
        if (tuple(p*u + q*v for u, v in zip(x, y)) != (r, -det, 0)
                or tuple(d*u + e*v for u, v in zip(x, y))
                != (-square, 2*h*r*det, -h*det*det)):
            raise ArithmeticError("diophantine: parabolic family reconstruction failed")
        families.append((y, x) if swapped else (x, y))
    return lines, families
