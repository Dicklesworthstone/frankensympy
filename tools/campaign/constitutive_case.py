"""Sparse constitutive campaign case with a supervised cubic law and held operands."""

import math

CASE_ID = "hero_constitutive_jacobian_4x4"
_PATTERN = ((0, 0), (0, 1), (1, 0), (1, 1), (1, 2), (2, 2), (2, 3), (3, 0), (3, 3))
_POINTS = ((1, 0, 0, 2), (2, -0.5, 0.25, 1))
_DIRECTION = (1, -1, 2, 0.5)
_ROW_EVIDENCE = ("verified_symbolic", "user_supplied", "verified_symbolic", "verified_symbolic")


def _check_values(values, expected, detail):
    for value, wanted in zip(values, expected, strict=True):
        if not math.isclose(value, wanted, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{detail}: {value} differs from {wanted}")


def _analytic_model(point):
    a, b, c, d = point
    residuals = (a*a+math.sin(b)-1, b*c-math.cos(c)+a**3, math.exp(c)+d**3-4, a*d-2+2*a)
    jacobian = ((2*a, math.cos(b), 0, 0), (3*a*a, c, b+math.sin(c), 0),
                (0, 0, math.exp(c), 3*d*d), (d+2, 0, 0, a))
    return residuals, jacobian


def _validate_fit(fit):
    point = fit["point"]
    if len(point) != 4 or any(not math.isfinite(x) for x in point):
        raise ValueError("invalid mixed constitutive fit point")
    if any(not lo < x < hi for x, (lo, hi) in zip(point, ((.60, .65), (.65, .70),
                                                          (.72, .77), (1.21, 1.26)))):
        raise ValueError("mixed fit left the expected solution neighborhood")
    residuals, jacobian = _analytic_model(point)
    gradient = [sum(v*r for v, r in zip(column, residuals)) for column in zip(*jacobian)]
    cost = sum(v*v for v in residuals) / 2
    gradient_norm = max(map(abs, gradient))
    _check_values(fit["residuals"], residuals, "mixed fit residual")
    _check_values([fit["gradient_norm"]], [gradient_norm], "mixed fit gradient")
    if fit["cost"] < 0 or not math.isclose(fit["cost"], cost, rel_tol=1e-8, abs_tol=1e-26):
        raise ValueError("mixed fit cost differs from its residuals")
    if (max(map(abs, residuals)) > 1e-8 or gradient_norm > 1.01e-10
            or not 0 <= fit["gradient_norm"] <= 1e-10 or fit["evidence"] != "approximate"
            or fit["backend"] != "hybrid_qr" or fit["termination"] != "gradient_tolerance"):
        raise ValueError("mixed fit failed its original-source stationarity check")
    effects = fit["callback_inputs"]
    if (type(fit["iterations"]) is not int or type(fit["evaluations"]) is not int
            or not 1 <= fit["iterations"] <= 32
            or not fit["iterations"] + 1 <= fit["evaluations"] <= 1 + 32*fit["iterations"]
            or len(effects) != fit["evaluations"] or effects[0] != _POINTS[0][0]
            or effects[-1] != point[0] or not all(map(math.isfinite, effects))):
        raise ValueError("mixed fit callback observations differ from its evaluations")


def validate_constitutive_case(case):
    if (case["case_id"] != CASE_ID or case["status"] != "completed"
            or (case["num_residuals"], case["num_vars"]) != (4, 4)
            or tuple(tuple(pair) for pair in case["jacobian_pattern"]) != _PATTERN
            or case["nnz"] != len(_PATTERN) or case["density"] != len(_PATTERN)/16):
        raise ValueError("wrong connected sparse Jacobian layout")
    mixed = "jacobian_row_evidence" in case
    if mixed and tuple(case["jacobian_row_evidence"]) != _ROW_EVIDENCE:
        raise ValueError("wrong constitutive Jacobian row evidence")
    if (not case["held_preserved"] or not case["immutable_snapshot_isolated"]
            or case["derivative_hook_calls"] < 1
            or case["numerical_callback_inputs"] != [point[0] for point in _POINTS]
            or case["evidence"] != "approximate_with_user_callbacks"
            or case["jacobian_evidence"] != ("mixed" if mixed else "user_supplied")):
        raise ValueError("wrong mixed-source capture or user-callback evidence")
    if "mixed_fit" in case:
        if not mixed:
            raise ValueError("mixed fit requires the recorded Jacobian row evidence")
        _validate_fit(case["mixed_fit"])
    proofs = case["builtin_derivative_receipts"]
    coordinates = [(row, column) for row in (0, 2) for column in range(4)]
    for proof, (row, column) in zip(proofs, coordinates, strict=True):
        receipt = proof["receipt"]
        if ((proof["row"], proof["column"]) != (row, column)
                or receipt["schema"] != "fsym.diff.receipt.v2"
                or receipt["variable"] != f"x{column}"):
            raise ValueError("missing or misbound built-in partial receipt")
    for sample, point in zip(case["observations"], _POINTS, strict=True):
        if tuple(sample["point"]) != point:
            raise ValueError("unexpected constitutive evaluation point")
        residuals, jacobian = _analytic_model(point)
        _check_values(sample["residuals"], residuals, "residual")
        _check_values(sample["jacobian_values"], [jacobian[r][c] for r, c in _PATTERN], "sparse partial")
        if mixed:
            product = [sum(v*w for v, w in zip(row, _DIRECTION)) for row in jacobian]
            columns = list(zip(*jacobian))
            cost = sum(v*v for v in residuals) / 2
            gradient = [sum(v*r for v, r in zip(col, residuals)) for col in columns]
            normal = [sum(v*w for v, w in zip(col, product)) for col in columns]
            _check_values([sample["least_squares_cost"]], [cost], "least-squares cost")
            _check_values(sample["least_squares_gradient"], gradient, "least-squares gradient")
            _check_values(sample["gauss_newton_product"], normal, "Gauss-Newton product")


def builtin_residuals(sp, axes):
    x0, x1, x2, x3 = axes
    return {0: x0**2 + sp.sin(x1) - 1, 2: sp.exp(x2) + x3**3 - 4}


def run_constitutive_case(sp, axes, *, verified_rows=True, fit=True):
    from sympy.core import diff_with_receipt, replay_diff_receipt, supervised_callback_session

    x0, x1, x2, x3 = axes
    derivative_calls = []
    value_calls = []

    class CustomKappa(sp.Function):
        nargs = 1

        def fdiff(self, argindex=1):
            if argindex != 1:
                raise ValueError("cubic law requires one argument")
            derivative_calls.append(argindex)
            return 3 * self.args[0]**2

    def cubic(value):
        value_calls.append(value)
        return value**3

    held = sp.Add(x0, x0, evaluate=False)
    opaque = CustomKappa(x0, evaluate=False)
    closed = builtin_residuals(sp, axes)
    sources = [
        closed[0],
        sp.Add(x1*x2, -sp.cos(x2), opaque, evaluate=False),
        closed[2],
        sp.Add(x0*x3, -2, held, evaluate=False),
    ]
    mutable = sp.SparseMatrix(sources)
    initial_generation = mutable.mutation_generation
    captured = mutable.as_immutable()
    mutable[0, 0] = 999
    isolated = (mutable[0, 0] == 999 and captured[0, 0] == sources[0]
                and mutable.mutation_generation == initial_generation + 1)
    held_preserved = held.args == (x0, x0) and any(child is held for child in captured[3, 0].args)
    if not isolated or not held_preserved or not any(child is opaque for child in captured[1, 0].args):
        raise ValueError("held or opaque source or snapshot identity was lost")

    with supervised_callback_session() as session:
        jacobian = captured.jacobian(axes)
        if not derivative_calls or not session.invocations:
            raise ValueError("custom derivative hook was not supervised")
    hook_count = len(derivative_calls)
    # Retain the shell Jacobian as an independent structural reference. New runs
    # supply only the custom row. Legacy replay reconstructs the explicit program.
    overrides = {1: [jacobian[1, column] for column in range(len(axes))]}
    program = sp.compile_hybrid_residual_system(
        captured, axes, jacobian=overrides if verified_rows else jacobian,
        callbacks={CustomKappa: cubic},
    )
    if tuple(sorted(jacobian.todok())) != _PATTERN or program.jacobian_pattern != _PATTERN:
        raise ValueError("sparse Jacobian coordinates differ from the analytic dependencies")

    # Rows zero and two are closed, differentiable sources. Replay each exact
    # built-in partial, including omitted zeros. The user hook in row one
    # cannot be admitted through this independent built-in proof lane.
    receipts = []
    for row in (0, 2):
        for column, axis in enumerate(axes):
            derivative, receipt = diff_with_receipt(captured[row, 0], axis)
            if (derivative != jacobian[row, column] or
                    not replay_diff_receipt(receipt, expression=captured[row, 0], variable=axis)):
                raise ValueError(f"built-in sparse partial ({row}, {column}) failed replay")
            receipts.append({"row": row, "column": column, "receipt": receipt})

    if (program.evidence != "approximate_with_user_callbacks" or
            program.jacobian_evidence != ("mixed" if verified_rows else "user_supplied")):
        raise ValueError("unexpected evidence class for the user hook")
    observations = []
    for point in _POINTS:
        with supervised_callback_session() as session:
            sample = program.linearize(*point, session=session)
            observed = {"point": list(point), "residuals": list(sample.residuals),
                        "jacobian_values": list(sample.jacobian_values)}
            if verified_rows:
                if sample.jacobian_row_evidence != _ROW_EVIDENCE:
                    raise ValueError("wrong constitutive linearization row evidence")
                cost, gradient = sample.least_squares_value_gradient(session=session)
                normal = sample.gauss_newton_product(_DIRECTION, session=session)
                observed.update(least_squares_cost=cost, least_squares_gradient=gradient,
                                gauss_newton_product=normal)
            if session.invocations != 1:
                raise ValueError("expected one invocation of the constitutive law")
        observations.append(observed)
    if value_calls != [point[0] for point in _POINTS] or len(derivative_calls) != hook_count:
        raise ValueError("unexpected extra or missing callbacks")

    rows, columns = jacobian.shape
    case = {
        "case_id": CASE_ID, "status": "completed",
        "num_residuals": rows, "num_vars": columns,
        "nnz": jacobian.nnz, "density": jacobian.nnz / (rows*columns),
        "held_preserved": held_preserved, "immutable_snapshot_isolated": isolated,
        "mutation_generation": mutable.mutation_generation,
        "residuals": [str(captured[row, 0]) for row in range(rows)],
        "jacobian_rows": [[str(jacobian[i, j]) for j in range(columns)] for i in range(rows)],
        "jacobian_pattern": [list(coordinate) for coordinate in program.jacobian_pattern],
        "builtin_derivative_receipts": receipts,
        "derivative_hook_calls": hook_count, "numerical_callback_inputs": list(value_calls),
        "evidence": program.evidence, "jacobian_evidence": program.jacobian_evidence,
        "observations": observations,
    }
    if verified_rows:
        case["jacobian_row_evidence"] = list(program.jacobian_row_evidence)
        if fit:
            before = len(value_calls)
            with supervised_callback_session() as session:
                candidate = program.solve_least_squares(_POINTS[0], gtol=1e-10, maxiter=32, session=session)
                if session.invocations != candidate.evaluations or len(derivative_calls) != hook_count:
                    raise ValueError("mixed fit did not use one constitutive-law call per observation")
            case["mixed_fit"] = {
                "point": list(candidate.point), "residuals": list(candidate.residuals),
                "cost": candidate.cost, "gradient_norm": candidate.gradient_norm,
                "evaluations": candidate.evaluations, "iterations": candidate.iterations,
                "termination": candidate.termination, "backend": candidate.backend,
                "evidence": candidate.evidence, "callback_inputs": value_calls[before:],
            }
    validate_constitutive_case(case)
    return case
