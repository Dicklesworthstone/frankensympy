"""Portable local uniqueness and refined coordinate witnesses for the 2×2 campaign."""

import base64
from fractions import Fraction
import hashlib

# This small box encloses the observed root of the transcendental system. Its
# uniqueness is a claim on this box only; the larger enclosure case stays separate.
LOCAL_DOMAIN = ((Fraction(6, 25), Fraction(1, 4)), (Fraction(93, 50), Fraction(47, 25)))
MAX_WIDTH = Fraction(1, 10**20)


def _exact(bounds):
    return tuple((Fraction(lo.p, lo.q), Fraction(hi.p, hi.q)) for lo, hi in bounds)


def _wire(bounds):
    return [[str(lo), str(hi)] for lo, hi in bounds]


def _witness(data):
    return {"base64": base64.b64encode(data).decode("ascii"),
            "sha256": hashlib.sha256(data).hexdigest()}


def _decode(witness):
    from sympy.utilities._root_certificate import _MAX_BYTES

    encoded = witness["base64"]
    if type(encoded) is not str or len(encoded) > 4 * ((_MAX_BYTES + 2) // 3):
        raise ValueError("root witness exceeds the transport limit")
    data = base64.b64decode(encoded, validate=True)
    if not data or len(data) > _MAX_BYTES or hashlib.sha256(data).hexdigest() != witness["sha256"]:
        raise ValueError("invalid root witness bytes or digest")
    return data


def _record(parent, refined, parent_bytes, refined_bytes, consumers, budget, *, include_errors=True):
    parent_domain = _exact(parent.domain)
    refined_domain = _exact(refined.domain)
    enclosure = _exact(refined.root_enclosure)
    if parent_domain != LOCAL_DOMAIN:
        raise ValueError("root proof is for a different local domain")
    for (a, b), (c, d), (lo, hi) in zip(parent_domain, refined_domain, enclosure, strict=True):
        if not (a <= c < d <= b and c <= lo <= hi <= d and hi - lo <= MAX_WIDTH):
            raise ValueError("refined root proof exceeds the local domain or target width")
    for candidate in consumers.values():
        for value, (lo, hi) in zip(candidate["root"], parent_domain, strict=True):
            if not lo <= Fraction.from_float(value) <= hi:
                raise ValueError("backend proposal lies outside the box with the unique root")
    record = {"claim": parent.claim, "domain": _wire(parent_domain), "max_width": str(MAX_WIDTH),
            "refined_domain": _wire(refined_domain), "root_enclosure": _wire(enclosure),
            "parent_witness": _witness(parent_bytes), "refined_witness": _witness(refined_bytes)}
    if include_errors:
        record["candidate_absolute_error_bounds"] = {
            name: _wire(refined.coordinate_error_bounds(candidate["root"], budget=budget))
            for name, candidate in consumers.items()
        }
    return record


def certify_local_root(program, consumers, precision, budget):
    parent = program.certify_root_box(LOCAL_DOMAIN, precision=precision, budget=budget)
    parent_bytes = parent.to_bytes(budget=budget)
    refined = program.refine_root_certificate(parent_bytes, max_width=MAX_WIDTH, budget=budget)
    return _record(parent, refined, parent_bytes, refined.to_bytes(budget=budget), consumers, budget)


def replay_local_root(program, submitted, consumers, budget):
    # Verify the received witnesses themselves; no candidate search or refinement
    # is run here. A checked child inside a parent with one root proves the same root.
    parent_bytes = _decode(submitted["parent_witness"])
    refined_bytes = _decode(submitted["refined_witness"])
    parent = program.replay_root_certificate(parent_bytes, budget=budget)
    refined = program.replay_root_certificate(refined_bytes, budget=budget)
    return _record(parent, refined, parent_bytes, refined_bytes, consumers, budget,
                   include_errors="candidate_absolute_error_bounds" in submitted)
