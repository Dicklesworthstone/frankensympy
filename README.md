# FrankenSymPy

**An in-progress memory-safe, proof-carrying, agent-native symbolic mathematics system—and an independently implemented drop-in replacement for named SymPy profiles.**

> [!IMPORTANT]
> **Current status: implementation in progress, pre-certification.** The repository now contains a substantial Rust implementation workspace (exact arithmetic, semantic term DAG, proof kernel, evidence system, polynomial/linear-algebra/calculus engines, portfolio runtime, conformance laboratory) with a Python compatibility shell slice and a live SymPy 1.14.0 differential oracle. It is **not** a certified SymPy replacement: no compatibility profile is certified, no performance win is demonstrated, and all `validated`/`certified` gates remain open. Capability status is tracked in [`registries/claims.toml`](registries/claims.toml).

The complete design is in [`COMPREHENSIVE_PLAN_FOR_FRANKENSYMPY.md`](COMPREHENSIVE_PLAN_FOR_FRANKENSYMPY.md).

---

## The idea

FrankenSymPy is intended to be much more than “SymPy rewritten in Rust.”

A genuine SymPy replacement has to preserve a surprisingly deep Python contract:

- user-defined subclasses of `Basic`, `Expr`, `Atom`, `Function`, and related classes;
- metaclasses, dynamic undefined-function classes, constructor hooks, and `_eval_*` overrides;
- `evaluate=False` and deliberately unevaluated forms;
- `args`, `func`, reconstruction, traversal, sorting, hashing, and exact class identity;
- assumptions contexts and tri-valued behavior;
- mutable compatibility objects;
- printers, pickles, warnings, exceptions, signatures, and module paths.

An opaque Rust `Expr` exposed through Python bindings cannot preserve all of that.

FrankenSymPy therefore uses a **dual-lane architecture**:

1. A real Python-compatible object shell preserves the selected SymPy profile.
2. Eligible expression regions lower into a deterministic native Rust kernel.
3. Arbitrary Python extensions remain valid as conservative opaque nodes.
4. Lowering and lifting are explicit, versioned, and receipt-producing.
5. Upstream SymPy is an isolated development oracle, never a hidden production fallback in a certified build.

---

## The seven architectural bets

### 1. Dual-lane compatibility

Python identity and extensibility stay in the Python shell. Exact algebra, canonical terms, proof search, certified numerics, and high-performance execution live in the native kernel.

### 2. Three separate graphs

FrankenSymPy does not force incompatible responsibilities into one expression tree:

- **Surface Object Graph:** exactly what the user constructed and Python can observe.
- **Semantic Term DAG:** immutable, typed, domain-aware native terms.
- **Derivation Evidence Graph:** transformations, assumptions, proofs, certificates, decisions, and receipts.

This preserves held forms and custom classes without sacrificing canonical native algebra.

### 3. Domain-explicit exactness

Every semantic operation names its exact domain, assumptions context, branch policy, coercions, and rule universe. Unknown facts remain unknown. Approximation is never smuggled into exact work.

### 4. Proof-carrying algorithm portfolios

Factorization, Gröbner bases, exact linear algebra, simplification, integration, solving, and other operations may race multiple strategies. Their outputs are candidates until a smaller independent verifier accepts the exact typed claim.

### 5. Deterministic resource sovereignty

All controlled work is intended to be owned by [asupersync](https://github.com/Dicklesworthstone/asupersync) regions, governed by multidimensional budgets, published through two-phase effects, cancel-correct, and replayable under declared determinism modes.

### 6. Agent-native symbolic state

Terms, contexts, claims, proofs, counterexamples, semantic patches, branches, checkpoints, and replay bundles receive stable structured identities. Agents do not have to parse pretty-printed strings or treat a chat transcript as mathematical state.

### 7. Recoverable computation fabric

Expensive work can eventually be checkpointed, persisted, distributed, indexed, repaired, and resumed—without allowing storage, workers, graph reachability, or RaptorQ decoding to define mathematical truth.

The non-negotiable rules are codified in [`docs/CONSTITUTION.md`](docs/CONSTITUTION.md).

---

## Intended leapfrog

| Dimension | FrankenSymPy target |
|---|---|
| Python compatibility | Certified against immutable SymPy profiles, including object-model behavior rather than API-name coverage |
| Native representation | Canonical, hash-consed, typed semantic DAG with stable content identity |
| Mathematical evidence | Kernel proofs, independently verified certificates, certified numeric enclosures, explicit heuristic/conditional outcomes |
| Algorithms | Condition-aware portfolios with asymmetric loss, safe baselines, protected verifier budgets, and deterministic replay |
| Resource control | Typed nested budgets for time, memory, expression growth, coefficient height, proof size, callbacks, persistence, and remote work |
| Cancellation | Request → drain → finalize semantics with no controlled orphan work |
| Agent interface | Versioned NDJSON/RPC, semantic patches, proof expansion, counterexample bundles, and proof-aware branches |
| Persistence | Optional computation ledger, verified cache, checkpoints, forensic replay, and crash recovery |
| Repair | Selective RaptorQ protection for valuable artifacts, followed by digest, schema, dependency, and mathematical verification |
| Monitoring | Conformal e-processes for operational drift and regression—not as mathematical proof |
| Numeric bridge | Verified residual/Jacobian/Hessian compilation into FrankenNumPy and FrankenSciPy workflows |
| Platforms | Pure Rust native core, Python shell, CLI/protocol service, and a declared WebAssembly subset |
| Dependencies | Minimal, memory-safe Rust dependency universe; no C/C++ CAS or arbitrary-precision FFI |
| Claims | Machine-readable status and same-commit evidence gates for compatibility, proof, safety, durability, and performance statements |

These are target properties. They become present-tense claims only after the gates in [`registries/claims.toml`](registries/claims.toml) pass.

---

## Compatibility model

The first provisional immutable target is:

```text
sympy-1.14.0-cpython
```

Pinned upstream source:

```text
16fa855354eb7bcabd3fe10993841e03b1382692
```

The project plans two Python distributions:

### `frankensympy`

A coexistable package for native APIs, result/evidence envelopes, explicit budgets, replay, workspaces, preview compatibility surfaces, and Franken-suite integrations.

### `frankensympy-dropin`

A separate distribution that owns the top-level `sympy` package and intentionally conflicts with upstream SymPy in one environment. It will be published as certified only for profiles that pass the entire release matrix.

A certified drop-in artifact must contain no hidden import or runtime fallback to upstream SymPy.

The full compatibility contract is in [`docs/COMPATIBILITY_CONTRACT.md`](docs/COMPATIBILITY_CONTRACT.md).

---

## Evidence is a first-class result

A native FrankenSymPy operation is designed to return one of:

```text
Accepted(value, claim, evidence, receipts)
Conditional(value, unresolved obligations)
HeuristicCandidate(value, diagnostics)
Inconclusive(explored methods, continuation)
Refused(reason)
Cancelled
TimedOut
ResourceExhausted
Unsupported
InternalFault
```

Planned evidence classes include:

- `KernelProved`;
- `CertificateVerified`;
- `ExactCrossChecked`;
- `CertifiedNumeric`;
- `OracleConformant`;
- `UserAsserted`;
- `HeuristicCandidate`.

They are deliberately non-interchangeable.

> RaptorQ restores candidate bytes. Digests establish expected content identity. Schema checks establish well-formedness. Mathematical verifiers establish evidence.

> An e-process may detect a suspicious stream of results, but it cannot prove an identity, certify a factorization, or establish solver completeness.

See [`docs/EVIDENCE_PROOFS_AND_REWRITES.md`](docs/EVIDENCE_PROOFS_AND_REWRITES.md) and [`registries/evidence_classes.toml`](registries/evidence_classes.toml).

---

## Exact roots and integrals through the native session

The root Rust library and `frankensympy` NDJSON command expose immutable
residual-system registration, exact residual/Jacobian box enclosures,
independently checked local root boxes, and portable root-witness export/replay.
The receiver checks its own typed sources, ordered variables and context before
recomputing a transported claim. Verification draws from a protected cumulative
budget, and source parsing retains original domain obligations such as
`0*(1/x)`.

`CertifyScalarRootBracket` also connects continuous scalar sign brackets to
Rust Session and NDJSON. The independent checker accepts existence evidence for
supported odd repeated roots, exact endpoint zeros and continuous Abs corners,
including `(x-1)^3` and `x+abs(x)/2`. Distinct `bracket:` handles grant
at-least-one-root evidence; uniqueness and complete enumeration remain separate
claims. `ExportScalarRootBracket`, `ReplayScalarRootBracket` and the chunked
artifact path bind the original source, complete interval, exact tolerance and
context before recomputing the check. Equal endpoint signs remain inconclusive,
and original poles cannot be hidden by narrowing a witness. See the
[scalar root session guide](docs/NATIVE_CERTIFICATION_SESSION.md#certify-a-flat-or-nonsmooth-scalar-root)
for requests, bounds and replay behavior.

`CompileLeastSquaresObjective` derives the exact loss `F = 1/2 * sum(r_i^2)`
from an admitted residual program, making existing objective evaluation,
Hessian-vector products, numerical minimization and stationary point
certification available for fitting. Original sources, coordinate order and
domain obligations are retained, along with the full residual curvature in the
Hessian. Inconsistent residuals such as `x-1` and `x-3` can have a fit at `x=2`
with objective value `1` and nonzero residuals. Compilation alone grants no
root, stationary point or minimum claim. See the
[least-squares Session guide](docs/NATIVE_CERTIFICATION_SESSION.md#derive-a-least-squares-objective-from-residuals)
for the request and independent verification boundaries.

Native hosts can pass their owning request's cancellation check to
`Session::certification_request_with_checkpoint`. Generation, protected
verification, and final publication admission observe the same check. Cancelled
work retains spent resources and resumable candidate-search progress; a fresh
request can resume it on the same ledger. Newly accepted results publish only
after the final successful checkpoint. The [session guide](docs/NATIVE_CERTIFICATION_SESSION.md#host-controlled-cooperative-cancellation)
shows the asupersync context adapter and the synchronous API's scope.

`CertifyIntegral` also computes a proper finite real definite integral from one
registered scalar source and one variable. Exact rational endpoints and a
positive absolute enclosure-width tolerance define the request. Adaptive
partitioning spends ordinary resources; an independent interval checker
uses the protected verifier pool before publishing `certified_numeric` evidence.
Smooth cells use C2 bounds; supported continuous absolute-value compositions
use checked Lipschitz bounds across corners. For example, `abs(x-1)` on `[0,3]`
can produce a certified enclosure of `5/2` without claiming a derivative at its corner.
Reversed limits negate the enclosure, while endpoint poles and unresolved
domains refuse. `ExportIntegralCertificate` and `ReplayIntegralCertificate`
bind the original source, axis, ordered bounds, tolerance and context, and
recompute the enclosure from the partition witness.

Automatic complete root isolation connects the existing exact subdivision search
to an independent coverage check. A session can find every nonsingular root in a
finite box, prove the box is root-free, or return an explicit inconclusive result.
Accepted roots receive individually exportable certificate handles; no initial
guesses or hand-written preconditioners are required.

Root searches can also advance in bounded batches. `BeginRootIsolationSearch`
freezes a problem, `AdvanceRootIsolationSearch` retains completed cells and the
unresolved frontier, and `InspectRootIsolationSearch` reports candidate-only
progress. `FinishRootIsolationSearch` independently verifies the complete
proposal before publishing any accepted roots. The native `RootIsolationSearch`
uses the same engine as one-shot search and preserves cumulative work across
yields and cancellation; `ReleaseRootIsolationSearch` frees a live search slot
without refunding its budget. `ExportRootIsolationSearch` saves a canonical
candidate checkpoint that a client can persist and restore in another process
with `RestoreRootIsolationSearch`. Restoration checks the expected source,
domain, options and context, reconstructs the frontier, and retains prior
intrinsic consumption plus new validation work. Restored progress remains a
candidate until protected complete-cover verification succeeds. Repeated
restores can exhaust the search's 256 MiB cumulative intrinsic allocation cap;
checkpoints do not authenticate a sender's full resource history or enlarge
the receiver's allowance.

An explicit host directory enables durable continuation:
`frankensympy --checkpoint-dir ./root-checkpoints` exposes
`SaveRootIsolationSearch` and `LoadRootIsolationSearch`. Exact content keys select
the saved snapshot, with bounded reads, canonical envelopes, dependency checks
and independent source-bound restoration. Optional
`SaveRepairableRootIsolationSearch` / `LoadRepairableRootIsolationSearch` store
up to 64 source symbols and 16 RaptorQ repair symbols, publishing the manifest
last. Recovery reports missing/corrupt chunks and checks the fully regenerated
manifest before mathematical restoration. Small repair examples require an
explicit allowance such as `--compute-steps 100000000`; the ordinary default
does not fund the codec. Both forms resume candidate state and still require
protected final verification.

`ExportRootIsolation` and `ReplayRootIsolation` transport the complete coverage
proof, including a proved empty root set. A fresh receiving process binds the
artifact to its own equations, typed coordinate order, context and requested
box, then independently verifies every root and exclusion before publishing
the complete result and its child certificate handles.

Root proofs, integral certificates and candidate checkpoints support bounded
chunked transfer up to 1 MiB through
`BeginArtifactExport`, `ReadArtifactChunk`, `BeginArtifactImport` and
`AppendArtifactChunk`. Chunks fit the existing 64 KiB NDJSON frame limit and
support exact retries. Root and integral replay operations ending in
`FromArtifact` check content integrity and run independent protected verification.
`RestoreRootIsolationSearchFromArtifact` checks a candidate prefix on ordinary
resources; its distinct artifact kind cannot authorize an accepted root claim.
`ReleaseArtifactTransfer` frees a transfer slot without resetting spent budgets.

See [Native certification sessions](docs/NATIVE_CERTIFICATION_SESSION.md) for a
complete CLI example, typed Rust APIs, budget controls and precise limits.
This is a bounded development interface; complete campaign and profile gates
remain open. The opt-in local file store does not yet provide a whole-session
snapshot, background repair service, or asynchronous cancellation endpoint.

### Certified integration from Python

`certified_integral` returns an immutable enclosure for a proper finite real
integral, with exact rational bounds and an independently checked error bound:

```python
from sympy import EvaluationBudget, Rational, Symbol, certified_integral

x = Symbol("x", real=True)
budget = EvaluationBudget(max_steps=100_000_000,
                          max_memory_bytes=512*1024*1024, max_allocations=1_000_000)
receipt = certified_integral(x**2, (x, 0, 1), budget=budget)
assert receipt.bounds == (Rational(1, 3), Rational(1, 3))
```

Exact input preparation, adaptive partitioning, independent verification and
publication share the supplied cumulative `EvaluationBudget`. Failed calls
retain spent work; omitting `budget` captures one private bounded ledger for
the whole call. Native arithmetic releases the GIL, allowing another Python
thread to call `budget.cancel()`. Exhaustion raises `EvaluationBudgetExceeded`
and cancellation raises `EvaluationCancelled`; neither publishes a partial
receipt. The Python ledger does not expose the native Session's protected
verifier reservation. Source capture and Python allocation overhead are outside
native-buffer accounting.

Integral receipts can be saved and independently verified in another process:

```python
from sympy import IntegralEnclosureReceipt

data = receipt.to_bytes(budget=budget)
restored = IntegralEnclosureReceipt.from_bytes(
    data, integrand=x**2, limits=(x, 0, 1), budget=budget,
)
assert restored.bounds == receipt.bounds
```

The receiver supplies its own exact source, typed variable, ordered endpoints
and tolerance. The shared native Session format is canonical and bounded at
1 MiB; exchange requires identical typed source and context. It stores a
partition witness, with no accepted flag or cached enclosure. Replay checks
every original source-domain obligation and recomputes the enclosure without
running the adaptive generator. Altered sources, unsupported assumptions,
incomplete partitions and an unproved requested width refuse. Native replay
releases the GIL and shares the same cumulative budget through publication.

### Reusable compiled derivative programs

Native sessions can retain independently checked residual or objective programs
for repeated approximate binary64 execution. Residual programs expose both
Jacobian-vector and transpose-Jacobian products. Objective programs expose value,
gradient, sparse Hessian and Hessian-vector evaluation. Compilation and execution
use cumulative budgets; independent admission uses protected verifier resources,
and every evaluation retains original source-domain checks. The
[session guide](docs/NATIVE_CERTIFICATION_SESSION.md) includes complete NDJSON
examples and the distinct numerical, symbolic and interval-proof contracts.

Compiled programs can also be exported and independently replayed in a fresh
session. The receiver registers its own expected source and coordinate order;
source, symbol-identity, context, derivative-proof and bytecode checks precede
publication of a new handle. Both residual and objective programs support
inline and chunked transfer, with cumulative budgets and protected verifier
resources. Numerical values remain approximate binary64. Stored acceptance
flags, cached values and shared execution plans are never imported as authority.

Both locally compiled and restored handles can drive numerical solvers directly
through the Session or NDJSON interface. `SolveCompiledResidualSystem` selects
FrankenNumPy Newton, either FrankenSciPy root backend, or sparse Newton;
`SolveCompiledLeastSquares` selects dense or sparse fitting; and
`MinimizeCompiledObjective` reuses the admitted gradient and Hessian for descent,
with an explicit sparse backend for up to 64 variables or the default dense
backend for up to 16 variables.
These operations spend ordinary cumulative resources and retain every original
source-domain check. Their outputs remain approximate proposals. Least-squares
stationarity can have nonzero residuals, and objective stationarity alone does
not prove a minimum. Backend failures never silently choose another algorithm.

`MinimizeAndCertifyCompiledObjective` connects descent to the independent
original-source stationary checker. The caller supplies exact positive box
radii and a verification precision. A numerical point and inverse Hessian only
propose a witness; protected verification must establish the local claim before
publication. The result reports a strict minimum, strict maximum, saddle, or
unclassified stationary point as justified by the checker. Failed verification
does not widen the requested box or publish a certificate.

### Objective derivatives and local stationary points

The native session also accepts `RegisterObjective`, `EncloseObjective`, and
`CertifyStationaryPoint`. It independently evaluates the original scalar
expression over an exact real box to enclose its value, gradient and Hessian.
A proposed stationary witness is accepted only after interval checking proves
existence and uniqueness in that box. Hessian checks distinguish strict local
minima, strict local maxima, saddles and an explicitly unclassified result.

`ExportStationaryCertificate` and `ReplayStationaryCertificate` transport the
typed source and untrusted witness. The receiver supplies its own expected
objective, coordinate order, box and context and recomputes the claim with
protected verification resources. Stationary certificates support the existing
chunked transfer interface. The [session guide](docs/NATIVE_CERTIFICATION_SESSION.md)
provides a complete two-variable example, Rust APIs and bounds. This local
stationary-point lane makes no global-optimality or complete-enumeration claim.

### Complete parameter families and implicit sensitivities

Native sessions can now register `F(x,p)=0` with separately ordered unknowns
and parameters through `RegisterParametricProblem`. `CertifyParametricRoot`
checks a proposed uniform witness, while `CertifyParametricCover` automatically
subdivides the parameter box and independently verifies every cell. Acceptance
proves exactly one nonsingular unknown root in the same declared unknown box
for **every** parameter in the full declared parameter box.

`EncloseParametricSensitivity` works from the accepted family and independently
recomputes exact interval bounds for `dx_i/dp_j`. Rows follow unknown order;
columns follow parameter order. For `x-p=0` on `x∈[-2,2]`, `p∈[-1,1]`, the
family's root enclosure is `[-1,1]` and its sensitivity is exactly `1`. Coupled
systems and adaptive covers retain the full parameter intervals and original
source domains. Search and checking use separate ordinary/protected allowances
on one cumulative session ledger, with atomic publication of accepted handles.

Rust callers use `ParametricProblem`, checked core family receipts and the
metered sensitivity functions. The [session guide](docs/NATIVE_CERTIFICATION_SESSION.md#certify-a-solution-for-every-parameter-and-bound-its-sensitivity)
contains complete NDJSON examples, including a family that requires adaptive
subdivision. This development interface supports up to sixteen total typed
coordinates and 1024 parameter cells; complete campaign and profile gates
remain open.

## Compiled sparse residuals (development API)

`compile_residual_system` exposes the checked sparse Jacobian and products with
it or its transpose, alongside the existing dense evaluation methods:

```python
from sympy import compile_residual_system, symbols

x, y, z = symbols("x y z")
system = compile_residual_system([x**2 + y, y*z, z**3 - 1], (x, y, z))

assert system.jacobian_pattern == ((0, 0), (0, 1), (1, 1), (1, 2), (2, 2))
residuals, entries = system.evaluate_sparse(2, 3, 4)
# residuals: [7.0, 12.0, 63.0]; entries: [4.0, 1.0, 4.0, 3.0, 48.0]

residuals, compressed = system.evaluate_compressed(2, 3, 4)
colors = system.jacobian_column_colors
assert [compressed[r][colors[c]] for r, c in system.jacobian_pattern] == entries

product = system.jacobian_vector_product([1, -2, 0.5], 2, 3, 4)
# [2.0, -6.5, 24.0], with one output per residual.
transposed = system.jacobian_transpose_vector_product([2, 3, -1], 2, 3, 4)
# [8.0, 14.0, -39.0], with one output per variable.
```

The pattern is immutable and remains stable when a structural derivative is
numerically zero. Directions follow the flat `system.variables` order, even
when ordinary arguments are nested; transpose weights follow captured residual
order. These methods avoid dense Jacobian output and retain every original
residual and stored-derivative domain check, including for zero directions or
weights. Rectangular and empty-axis systems preserve their declared shapes.

An optional reusable `EvaluationBudget` accounts for native source snapshots,
compilation, independent derivative-proof and bytecode admission, expression
evaluation, sparse products, and output storage. Pass the same `budget=` to
`compile_numeric`, `compile_residual_system`, or `compile_objective` and later
evaluation calls to keep their costs on one cumulative ledger. Compilation
releases the interpreter during native work and observes cooperative cancellation;
failure publishes no partial program and does not refund consumed work. An
omitted compilation budget uses one bounded private ledger. Python source
capture, bounded bridge structural preflight, and CPython allocation overhead
remain outside native accounting; Python compilation does not reserve a separate
verifier pool. Compiled storage
contains the original residual programs and only the nonzero derivative
programs. Differentiation visits the declared variables occurring in each
residual; independent verification checks every omitted source dependency and
establishes the other zero entries from its own typed-symbol traversal.
Numerical outputs are approximate binary64 values; checked symbolic derivatives
do not certify rounding error or a root. Saved residual programs retain the historical version-one Python envelope and
16 MiB limit. Export and replay now share the caller's cumulative budget;
loading independently binds the source and checks all retained proofs. Raw
canonical residual candidates are also admitted up to 1 MiB. Both forms must
satisfy the current aggregate source, operation and proof-work bounds.

Compiled residual and objective programs can also move between Python and native
Sessions through the shared, context-bound format:

```python
from sympy import (
    EvaluationBudget, compile_objective, compile_residual_system,
    load_portable_objective, load_portable_residual_system, symbols,
)

x, y = symbols("x y")
budget = EvaluationBudget()
source = [x**2 + y, x - y]
program = compile_residual_system(source, (x, y), budget=budget)
saved = program.to_portable_bytes(budget=budget)
restored = load_portable_residual_system(
    saved, residuals=source, args=(x, y), budget=budget,
)
assert restored.evaluate(2, 3, budget=budget) == ([7, -1], [[4, 1], [1, -1]])

objective = x**2 + x*y + 3*y**2
cost = compile_objective(objective, (x, y), budget=budget)
saved_cost = cost.to_portable_bytes(budget=budget)
loaded_cost = load_portable_objective(
    saved_cost, objective=objective, args=(x, y), budget=budget,
)
assert loaded_cost.hessian_vector_product([3, -2], 2, -1, budget=budget) == [4, -9]
```

The same UTF-8 bytes are the artifact payload for native
`ExportCompiledResidualSystem`/`ReplayCompiledResidualSystem` and
`ExportCompiledObjective`/`ReplayCompiledObjective`. Receivers supply the exact
original native source and ordered typed variables; replay checks context,
retained proofs, omitted derivatives and bytecode before publishing a program.
Python uses the default empty ambient context and preserves declared symbol
identities. The format is bounded to 1 MiB; encoding and replay share the supplied
budget with compilation and evaluation. Existing `to_bytes`,
`load_residual_system`, and `load_objective` formats remain available unchanged.
These artifacts carry checked derivative programs; numerical values remain
approximate, and root or stationary-point certificates are separate.

Saved Python programs and root proofs using the historical internal `abs`
spelling remain loadable against the original registered `Abs` expression.
The compatibility adapter first verifies the unchanged artifact against the
receiver's historical source encoding. It then upgrades only the function
tags in that accepted canonical export and independently checks the retained
evidence against the current source. Re-export uses canonical `Abs` tags.
Both program formats and standalone or compiled-program root-proof replay use
this path. Typed coordinates, held operands, ambient context and every other
source spelling remain exact; opaque functions named `abs` acquire no builtin
capability. Each phase retains consumed work and observes the same caller
budget and cancellation. No derivative proof is regenerated during migration.

The public compiler admits up to 256 variables and 4,096 residuals, with
65,536 source nodes, 65,536 stored bytecode operations, and 65,536 units of
row-local differentiation work. Each row contributes its source-node count
times its number of declared source dependencies (at least one). Unused axes
therefore do not multiply compilation work or allocate zero programs. Existing
per-expression, depth, literal, and supported-function limits still apply. Dense
`evaluate`, `jacobian`, and `evaluate_batch` explicitly require at most 65,536
Jacobian positions. Larger checked systems can use `evaluate_compressed` when
the number of residuals times `jacobian_color_count` fits the same 65,536-value
limit. Other available paths include `residuals`, `evaluate_sparse`, Jacobian
products, and the sparse least-squares backend. Dense requests exceeding
that limit refuse before converting numerical inputs or spending their budget.

For square systems, the analytic FrankenSciPy backend connects those checked
derivatives to the pinned nonlinear solver and NumPy linear solves:

```python
root_system = compile_residual_system([x**2 + y**2 - 5, x - y - 1], (x, y))
candidate = root_system.solve_candidate(
    [1.8, 0.8], backend="frankenscipy_analytic",
)
# candidate.root is approximately (2.0, 1.0); candidate.evidence is "approximate".

receipt = root_system.solve_certified(
    [1.8, 0.8], backend="frankenscipy_analytic",
)
# RootBoxReceipt from the independent original-source interval checker.
```

This bounded adapter admits 1 through 16 variables, uses at most 200 iterations,
and requires a final residual infinity norm at most `1e-10`. Its solver controls
are fixed; explicit `tol`, `maxiter` or `max_step_norm` overrides refuse. It checks
original residual and analytic derivative domains during initialization and
accepted updates. Armijo search requires a finite sum of squared residuals;
the bounded linear solve uses a dense matrix assembled from sparse entries.
Domain, linear-solver, budget and cancellation failures retain
their causes. Candidate generation and optional certification share a supplied
`EvaluationBudget`. The existing `frankenscipy` backend selects finite-difference
`fsolve`; `frankenscipy_analytic` selects the analytic nonlinear driver. A floating
candidate alone carries no root-existence, uniqueness or rounding guarantee.

### Resumable certified root isolation

Complete root isolation can yield after bounded cell transitions and save its
unfinished search. A restored search uses the same exact residual source,
ordered typed variables, domain and search options:

```python
from sympy import EvaluationBudget, Symbol, compile_residual_system

x = Symbol("x")
program = compile_residual_system([x**2 - 1], x)
budget = EvaluationBudget()
search = program.begin_root_isolation(
    [(-2, 2)], precision=16, max_leaves=64, budget=budget,
)
progress = search.advance(1)
saved = search.checkpoint()

resumed = program.restore_root_isolation(
    saved, [(-2, 2)], precision=16, max_leaves=64, budget=budget,
)
while not resumed.progress.ready_for_verification:
    resumed.advance(4)
receipt = resumed.finish()
assert receipt.root_count == 2
```

`advance` accepts 1 through 2,047 cell transitions. Its immutable progress
snapshot reports processed, pending, excluded and candidate-root counts;
those counts are search diagnostics. `finish` independently verifies the
complete original-source cover before returning a `RootIsolationReceipt`.
An unfinished or rejected search provides no accepted root count or absence
claim. Existing smooth-domain, boundary-root and nonsingular-root limitations
of complete isolation still apply.

One captured `EvaluationBudget` covers the live search's advances, checkpoint
exports and final verification. Save a checkpoint before cancellation or budget
exhaustion because saving also consumes that ledger. Canonical checkpoints are
bounded to 1 MiB and contain normalized candidate state, not Python objects or
accepted flags. Restore checks the receiver's source, domain, options and
context, reconstructs candidate progress, retains intrinsic consumed counters
and charges replay to the receiver's supplied budget. It does not authenticate
another process's resource ledger. A new process must recreate the expected
typed sources explicitly; identities are never inferred from printed names.

### Sparse nonlinear root solving

An explicit sparse backend admits approximate roots of square, overdetermined
and underdetermined systems with up to 256 variables while retaining the checked
sparse Jacobian throughout the solve:

```python
from sympy import compile_residual_system, symbols

variables = symbols("q0:24")
equations = [
    variable**2 - (index % 7 + 1)**2
    for index, variable in enumerate(variables)
]
system = compile_residual_system(equations, variables)
candidate = system.solve_candidate([2] * 24, backend="sparse", tol=1e-12)

# Each positive coordinate approximates index % 7 + 1.
assert candidate.residual_norm <= 1e-12
assert candidate.evidence == "approximate"
```

The native search uses column-scaled LSQR directions, bounded damping and
backtracking. Its numerical buffers scale with stored Jacobian entries and
vector lengths; it does not assemble a dense Jacobian or normal matrix.
Consistent rank-deficient systems are admitted, including unused coordinates.
An underdetermined result is one approximate point, without a uniqueness,
minimum-norm or complete-family claim. Coordinates absent from all residuals
retain their initial values.
Success requires a fresh evaluation of every original residual with infinity
norm at most `tol`. A small least-squares gradient, a small step or an exhausted
linear iteration cannot authorize a root candidate. Stationary points with
nonzero residuals therefore refuse instead of reporting convergence.

The route accepts 1..256 variables and 1..4096 residuals, at most 1,024 nonlinear
iterations, six damping strengths per iteration, 512 LSQR steps per strength
and 32 backtracking trials per direction. `max_step_norm` clips the proposed
step before backtracking. Initial source or derivative domain failures refuse;
invalid mathematical trial points can backtrack. Budget, cancellation and
allocation failures stop the search, and all attempts and final publication
share the supplied `EvaluationBudget`.

`nsolve(equations, variables, initial, backend="sparse")` exposes the same
approximate route with the usual scalar, matrix or `dict=True` output. Existing
backend defaults remain in place. Independent root certification still admits
at most 16 variables and grants a receipt only after original-source interval
verification; the larger sparse search does not extend that certificate claim.

### Sparse nonlinear least squares

The same checked residual program can fit rectangular, rank-deficient and
underdetermined systems through an explicitly selected sparse backend:

```python
from sympy import compile_residual_system, symbols

variables = symbols("p0:24")
targets = tuple(index % 7 for index in range(24))
residuals = [
    weight * (variable - target)
    for weight in (1, 2, 3)
    for variable, target in zip(variables, targets)
]
fit = compile_residual_system(residuals, variables)
candidate = fit.solve_least_squares([0] * 24, backend="sparse")

# candidate.point approximates targets; all 72 rows contribute to the cost.
# candidate.cost is half the sum of squared original residuals.
assert candidate.backend == "sparse_lsqr"
assert candidate.evidence == "approximate"
```

The numerical search uses column-scaled, damped Gauss–Newton steps from bounded
LSQR iterations and Armijo backtracking. It operates directly on checked sparse
Jacobian entries; its solve buffers grow with the stored nonzeros and row/column
counts, without assembling a dense Jacobian, QR factorization or normal matrix.
Every original residual and derivative domain is checked again at trial points.
Invalid numerical trials backtrack, while budget, cancellation and allocation
failures stop the operation. One supplied `EvaluationBudget` spans all attempts,
rejected trials and final publication.

The solver admits 1..256 variables and 1..4096 residuals together, subject to
the source, dependency-work and stored-operation bounds above. A 4,096-by-256
system with one nonzero derivative per row stores 4,096 derivative programs;
its 1,048,576 possible Jacobian positions do not become compiled zero programs.
The default `backend="dense"` retains the existing 1..16-variable FrankenNumPy
QR route. Sparse selection does not silently relax admission or switch backends.

Success requires a fresh original cost gradient `J.T @ residuals` whose infinity
norm is at most `gtol` (default `1e-10`). A small step, unchanged cost or exhausted
inner iteration alone cannot succeed. The result reports all residuals, cost,
gradient norm and evaluation counts. It is an approximate stationary candidate,
which can have nonzero residuals or be a maximum or saddle; no minimum, root,
uniqueness or minimum-norm claim is made. Controls are bounded by 1,024 nonlinear
iterations, six damping strengths per iteration, 512 LSQR steps per strength and
32 line-search trials per direction.

### Reuse a model with fixed parameters

Sparse roots and least-squares fits can now keep a suffix of the declared
coordinates fixed. The unknown-prefix length comes from the initial point,
independently of the number of residuals:

```python
from sympy import compile_residual_system, symbols

x, p = symbols("x p")
model = compile_residual_system([x - p, x - 3*p], (x, p))
fit = model.solve_parametric_least_squares(0, [2])
# fit.point is approximately (4,); the fixed p=2 is never optimized.
# fit.residuals is approximately (2, -2), and fit.cost is approximately 4.
assert fit.parameter_values == (2.0,)
assert fit.unknown_variables == (x,)
assert fit.parameters == (p,)

# Reuse the same immutable source and derivative programs at another p.
next_fit = model.solve_parametric_least_squares(0, [5])
```

Use `solve_parametric_candidate(initial_unknowns, parameters, backend="sparse")`
for roots of square, overdetermined or underdetermined systems. It requires
every original residual to meet the root tolerance. Parametric least squares
instead requires stationarity of the full residual cost with respect to the
unknown coordinates; a parameter-only residual still contributes to that cost.
Both groups must be nonempty, with at most 256 total declared coordinates and
4,096 residuals. Every original derivative domain is checked before parameter
columns are excluded from the linear model. There is no substitution,
recompilation, minimum-norm or uniform parameter-family claim. The default
parametric root backend retains the existing square FrankenNumPy route.

### Fit within coordinate bounds

`solve_bounded_least_squares` keeps all trial points inside an explicit box,
including fixed coordinates and unbounded endpoints:

```python
from sympy import Symbol, compile_residual_system

x = Symbol("bounded_value")
model = compile_residual_system([x - 2], x)
fit = model.solve_bounded_least_squares(0, [(0, 1)])
assert fit.point == (1.0,)
assert fit.bounds == ((0.0, 1.0),)
assert fit.gradient == (-1.0,)
assert fit.projected_gradient == (0.0,)
assert fit.gradient_norm == 1.0
assert fit.projected_gradient_norm == 0.0
assert fit.termination == "projected_gradient_tolerance"
```

Bounds follow the original flat variable order. `None` denotes an unbounded
endpoint, and equal finite endpoints fix a coordinate. An infeasible initial
point refuses explicitly. Bounds and inputs are converted to binary64; the
immutable candidate retains the actual bounds, typed variables and original
compiled system. The sparse route supports 1–256 variables and 1–4,096 residuals,
including rank-deficient systems. It uses masked LSQR directions, projected
Armijo trials and a projected-gradient direction when the linear models cannot
produce an accepted step, without constructing a dense Jacobian or normal matrix.

Before returning an approximate candidate, the solver reevaluates the original
residuals and their derivatives, including derivatives along fixed coordinates.
The candidate exposes the full cost gradient `J.transpose() * residuals` and the
bound-projected gradient as immutable tuples in the declared variable order.
The projection sets a component to zero if its coordinate is fixed or its
descent direction points outside the box at an active bound. Both vectors have
infinity norms, and the projected norm controls termination.
One supplied `EvaluationBudget`, or one private
bounded ledger when omitted, covers preparation, rejected trials and publication.

### Certified objectives for nonlinear fits

A residual system can also produce a checked scalar objective directly from its
captured source. This connects inconsistent observations to the existing local
minimum and box-optimization methods:

```python
from sympy import Symbol, compile_residual_system

x = Symbol("fitted_value")
observations = compile_residual_system([x - 1, x - 3], x)
objective = observations.least_squares_objective()
assert objective.evaluate(2) == (1.0, [0.0], [[2.0]])
minimum = objective.minimize_certified(0)
assert minimum.kind == "strict_minimum"
# The minimum occurs at x=2 with cost=1; the residuals are still +1 and -1.
```

The exact objective is `1/2 * sum(residual**2)`. Every original ordered row is
retained, including duplicate rows, constant errors and held operations with
domain restrictions. The checked Hessian includes residual second derivatives
as well as `J.T @ J`. For example, the residual `x**2 - 1` has objective curvature
`-2` at zero: this stationary point is a maximum, and `minimize_certified` cannot
publish it as a minimum.

The derived objective preserves argument nesting, exact typed coordinates,
captured assumptions and the approximate-only status of Float source literals.
It supports the existing objective evaluation, Hessian products, transport,
enclosure and optimization interfaces. Its complete held source must fit the
existing objective bounds of 256 nodes, depth 16 and 64 variables; exact box
certification remains limited to 16 variables. A supplied `budget=` covers
composition and independent derivative admission cumulatively and can be reused
for subsequent evaluation or certification. A proved local minimum of squared
error does not assert that the original equations have a common root.

### One budget from compilation through saved-program replay

The three Python compilers accept a keyword-only `budget=`. Residual export
and replay also accept that same caller-owned `EvaluationBudget`:

```python
from sympy import (
    EvaluationBudget, compile_residual_system, load_residual_system, symbols,
)

x, y = symbols("x y")
source = [x**2 + y - 5, x - y - 1]
budget = EvaluationBudget(
    max_steps=10_000_000,
    max_memory_bytes=10_000_000,
    max_allocations=1_000_000,
)
program = compile_residual_system(source, (x, y), budget=budget)
saved = program.to_bytes(budget=budget)
restored = load_residual_system(
    saved, residuals=source, args=(x, y), budget=budget,
)
values, jacobian = restored.evaluate(2, 1, budget=budget)
# values == [0.0, 0.0]; jacobian == [[4.0, 1.0], [1.0, -1.0]]
```

Native source copies, generation, independent admission, encoding, bounded
decoding and later evaluation consume one cumulative ledger. Failure retains
spent resources; cancellation is cooperative and no incomplete program is
published. Python source capture, bounded bridge structural preflight and
CPython overhead retain their documented accounting exclusions. Pass the
ledger explicitly to each operation; the immutable program never resets it.

Ordinary residual exports and imports preserve the historical 16 MiB envelope;
existing saved bytes remain stable. The loader also admits raw canonical
residual candidates up to 1 MiB, while ordinary re-export uses the historical
format. Context-bound Session exchange uses the explicit `to_portable_bytes`
and `load_portable_residual_system` APIs above. Resource limits can refuse a
file below its byte cap. Replay requires the receiver's expected exact source
and typed coordinate order, then independently checks all retained proofs and
bytecode. Saved acceptance flags and Python callbacks carry no proof authority.

---

## Complete real Lambert-W equations (development API)

`solveset(..., domain=S.Reals)` now returns every real solution of bounded
mixed affine/exponential equations, including both real Lambert-W branches:

```python
from sympy import Eq, FiniteSet, LambertW, Rational, S, Symbol, exp, solveset

x = Symbol("x")
q = -Rational(1, 4)
assert solveset(Eq(x*exp(x), q), x, S.Reals) == FiniteSet(
    LambertW(q), LambertW(q, -1)
)
assert solveset(exp(x)-3*x, x, S.Reals) == FiniteSet(
    -LambertW(-Rational(1, 3)), -LambertW(-Rational(1, 3), -1)
)
assert solveset(exp(x)-x-1, x, S.Reals) == FiniteSet(0)
assert solveset(x*exp(x)+1, x, S.Reals) == S.EmptySet
```

The supported normal form is
`A*x + B + (C*x + D)*exp(E*x + F)`, with exact rational coefficients,
nonzero `E`, and exactly one nonzero coefficient among `A` and `C`.
The sparse candidate generator is separate from the independent core verifier.
The verifier replays the complete original expression with a dense formal
polynomial, checks every coefficient and exponential argument, and establishes
the complete real branch count using exact comparisons or certified exponential
bounds. Zero Lambert arguments have one finite root; the branch point has one
distinct double root; arguments below the real minimum have no real roots.

This first slice admits globally defined real sources with one typed coordinate,
rational arithmetic, bounded integer powers, and the supported exponential.
Original reciprocal domains and undefined held operands cannot be erased by
cancellation. Each phase is bounded to 1024 source nodes, depth32, 4096-bit
input coefficients, 4 million logical steps, and 64 MiB cumulative charged
storage. Native callers may supply separate generator and verifier meters;
public supervised requests share their cumulative callback allowance across
both phases and publication. Admitted errors never return a partial root set.

Restricted real domains use exact membership where available and retain an
explicit intersection when ordering a Lambert value remains undecidable.
`LambertW(z, -1)` retains its branch in differentiation; exact branch-point
and zero values are also supported. This is a bounded development extension:
the pinned upstream `solveset` often leaves these same equations conditional,
and this addition does not establish a complex-domain completeness or drop-in
compatibility claim.

### Numerical values on both real branches

The returned Lambert-W expressions also support real numerical evaluation:

```python
LambertW(1).evalf(30)                   # approximately 0.567143290409783...
LambertW(-Rational(1, 4), -1).evalf(30) # approximately -2.15329236411035...
```

Native real-ball evaluation encloses the complete input interval on branch 0
or branch -1, using certified residual and derivative bounds. Principal values
near zero retain relative accuracy, and the lower branch is evaluated directly
for small negative arguments. Exact branch-point values fold to -1.

The finite real domains are `[-1/e, ∞)` for branch 0 and `[-1/e, 0)` for
branch -1. An input ball crossing a domain boundary refuses; the lower branch
at zero is nonfinite. The native working ceiling is 128 decimal digits with
4096-bit rational inputs and cumulative work/allocation limits. Decimal
`.evalf()` calls need guard digits, so their output-precision ceiling can be
lower. Other complex branches remain outside this numerical lane.

### Compiled values, Jacobians, and Hessians

The native numerical source boundary admits the exact built-in `LambertW`
class on the two fixed real branches. It connects the existing inverse kernel
to `compile_numeric`, `lambdify(..., modules="frankensympy")`, compiled
residual systems and scalar objectives:

```python
from sympy import (
    LambertW, Symbol, compile_numeric, compile_objective,
    compile_residual_system, enclose_objective,
)

x = Symbol("x")
principal = LambertW(x, evaluate=False)
lower = LambertW(x, -1, evaluate=False)

value = compile_numeric(x, lower)(-0.25)  # approximately -2.15329236411035
system = compile_residual_system(principal, x)
assert system.evaluate(0) == ([0.0], [[1.0]])

objective = compile_objective(principal, x)
assert objective.evaluate(0) == (0.0, [1.0], [[-2.0]])

bounds = enclose_objective(principal, x, [(0, 0)])
assert bounds.value == (0, 0)
assert bounds.gradient == ((1, 1),)
assert bounds.hessian == (((-2, -2),),)
```

One argument selects branch zero; an explicit branch must be an original
integer literal `0` or `-1`. Symbolic, floating-point and held arithmetic
branch selectors refuse. Unknown classes, replaced hooks and private
derivative tags cannot acquire built-in authority.

Compiled values and derivatives are approximate binary64 outputs. Incoming
floats retain their exact dyadic value for real-domain admission: the rounded
float `-1.0 / math.e` lies slightly below the true branch point and is refused,
rather than clamped. Stable derivative operations preserve the principal
branch's analytic zero values and avoid unnecessary intermediate overflow on
the lower branch. Independent proof and opcode checks retain the chosen branch
through sparse Jacobian/Hessian products and saved-program replay.

The separate original-source interval checker supplies whole-box C1 and C2
enclosures. It checks the argument before applying any outer chain factor,
requires strict separation from the derivative singularity at `-1/e`, and
retains the lower branch's exclusion of zero. These checks also compose with
the existing root-box, stationary-point, quadrature and scalar-bracket
verification paths. A finite value, sampled derivative or compiled program
alone does not establish those claims. Inconclusive domain or resource bounds
remain explicit refusals.

Bounded nonlinear consumers distinguish a proved Lambert-W domain error from
an inconclusive inverse computation. Sparse Newton, dense/sparse least squares
and dense/sparse objective minimization shorten a trial step that crosses the
selected real branch domain. Invalid initial or final points still refuse.
For example, the full first Newton step in this request lies below `-1/e`,
but backtracking can recover the root:

```python
from sympy import LambertW, Rational, Symbol, compile_residual_system, nsolve

x = Symbol("lambert_trial")
source = LambertW(x) + Rational(1, 2)
program = compile_residual_system(source, x)
candidate = program.solve_candidate(1, backend="sparse")
root = nsolve(source, x, 1, backend="sparse")
# Both coordinates are approximately -0.5 * exp(-0.5).
```

Only the native `OutsideRealDomain` category permits a rejected Lambert trial.
Failure to separate an argument from the branch point, unsupported work
envelopes and other inconclusive inverse failures remain terminal. Python
preserves these as `RuntimeError`, while budget and cancellation failures keep
their specific exception classes. Rejected trials consume the same caller
ledger. These results remain approximate candidates. The pinned analytic
FrankenSciPy driver has no domain-rejection channel and retains its terminal
refusal for an invalid trial; selecting it never silently switches algorithms.

All inverse, derivative and publication stages share the supplied cumulative
budget. The original-source checker also retains its intrinsic total ceilings
across repeated Lambert-W nodes. The ordinary math backend, default scalar
`nsolve` admission and opaque hybrid callback compilers remain outside this
bounded native integration. See
`artifacts/audit/2026-11-24-lambert-pipeline-progress.json` for the exact
execution evidence and outstanding extension/workspace gates; no full
compatibility profile is certified.

## Bracketed scalar roots (development API)

Scalar `nsolve` has a derivative-free bisection route for a known finite real
bracket. It can handle a starting interval even when Newton iteration encounters
a zero derivative or cycles between guesses:

```python
from sympy import Symbol, nsolve

x = Symbol("x")
root = nsolve(x**3 - 2*x + 2, x, (-2, 0), solver="bisect")
# Approximately -1.7692923542386.
```

Pass a built-in pair of increasing bounds. Both original endpoint residuals
must be finite, and their signs must differ unless an endpoint evaluates to
zero. Every new evaluation stays inside the bracket. The solver returns only
when the numerical residual is zero, or both its magnitude and the enclosing
interval radius meet `tol`. A small interval around a pole is insufficient.
`maxiter` bounds the work; `dict=True` returns the typed coordinate mapping.

With an `EvaluationBudget`, compilation, residual evaluation and bisection work
consume the same cumulative ledger. Cancellation and resource exhaustion stop
the request without switching numerical backends. This scalar route does not
differentiate the source or accept systems; default and explicit
`solver="newton"` calls retain the existing Newton path.

The returned `Float` is an approximate binary64 candidate. Use
`nsolve_certified` for its independently checked unique nonsingular root claim,
or `certified_root_bracket` below for checked scalar existence from continuity
and exact signs. This development route deliberately accepts an exactly evaluated
right-endpoint root, where the pinned SymPy 1.14 bisection wrapper can instead
raise. Its new regression suite is registered for actual-extension CI; a full
compatibility profile is not certified.

## Certified scalar root brackets (development API)

`certified_root_bracket` returns independently checked evidence that a closed
interval contains at least one root of the original scalar expression. It
uses exact rational endpoints and certified signs, so odd repeated roots and
supported continuous `Abs` corners need no nonzero derivative:

```python
from sympy import Abs, Rational, Symbol, certified_root_bracket

x = Symbol("x", real=True)
multiple = certified_root_bracket((x - 1)**3, (x, 0, 2))
assert multiple.bounds == (1, 1)

corner = certified_root_bracket(
    Abs(3*x - 1) + 2*(3*x - 1), (x, -1, 1),
    tolerance=Rational(1, 10**6),
)
# corner.bounds enclose 1/3 with width at most 1/10**6.
# corner.midpoint is within corner.error_bound of at least one root.
```

The immutable `ScalarRootBracketReceipt` retains the original expression,
typed variable, original interval, exact tolerance, narrowed root bounds and
independently recomputed endpoint-value enclosures. Its claim is existence
only: it does not establish uniqueness, multiplicity or complete enumeration.
It cannot substitute for `RootBoxReceipt`.

Native scalar root brackets and proper quadrature also admit finite closed-domain
values of `sqrt`, positive literal rational powers, `asin`/`acos`, and `acosh`.
For example, `sqrt(x)` on `[0, 1]` admits the exact endpoint root `0` and an
integral enclosure containing `2/3`. On cells with unbounded derivatives,
quadrature uses only a value-range bound; derivative and uniqueness claims
retain their existing smoothness requirements. Original poles, negative
square-root arguments and unstable Piecewise guards remain refusals. The
[implementation and validation record](artifacts/audit/2026-11-24-continuous-value-certificates-progress.json)
states the currently unexecuted native checks.

Receipts can be saved and independently replayed against a receiver-owned
statement without repeating the bracket search:

```python
from sympy import ScalarRootBracketReceipt

encoded = multiple.to_bytes()
restored = ScalarRootBracketReceipt.from_bytes(
    encoded, expression=(x - 1)**3, limits=(x, 0, 2),
)
assert restored.bounds == (1, 1)
```

The canonical version-1 format is shared with native Sessions and admits
exact built-in `bytes` through 1 MiB. Replay binds the original held source,
typed variable, complete original interval, exact tolerance and default
ambient context before accepting a witness. Stored endpoint values or
acceptance flags carry no authority. Export and replay each accept one
cumulative `EvaluationBudget` through `budget=`, including preparation,
verification and the final publication check. Declared symbol assumptions
remain part of the typed statement; nondefault ambient contexts are not
accepted by this Python entry point.

The checker proves continuity over the **entire original requested interval**.
A narrowed witness cannot hide a pole elsewhere, and an interval that merely
straddles zero is never treated as an exactly zero function value. Unknown
signs, unstable Piecewise guards and unsupported original domains refuse.
Even-multiplicity interior roots without a sign change are not generally
discoverable; a proved exact endpoint root is accepted.

Endpoints and tolerance admit exact integers, rationals and
`fractions.Fraction`, with 4096-bit input bounds. Precision ranges from 8
through 128 digits and `max_bisections` from 0 through 1024. Separate optional
`budget` and `verification_budget` arguments accept cumulative
`EvaluationBudget` objects; passing the same object shares one allowance.
Each omitted phase budget is captured once before exact preparation, which
consumes the generation ledger. Both phase budgets are checked after public
receipt construction.
Budget exhaustion and cancellation remain typed terminal errors, including
the publication boundary. The feature and its native/public regression gates
remain part of the implemented, uncertified development scope.

## Compiled scalar objectives (development API)

The checked-out Python shell and native extension expose `compile_objective`
for scalar values, gradients, sparse Hessians, and Hessian-vector products:

```python
from sympy import compile_objective, symbols

x, y = symbols("x y")
objective = compile_objective((1 - x)**2 + 100*(y - x**2)**2, (x, y))

value, gradient, hessian = objective.evaluate(-1.2, 1.0)
# Approximately: 24.2, [-215.6, -88.0], [[1330.0, 480.0], [480.0, 200.0]]

pattern = objective.hessian_pattern  # ((0, 0), (0, 1), (1, 0), (1, 1))
value, gradient, entries = objective.evaluate_sparse(-1.2, 1.0)
# entries follow pattern; this call does not allocate a dense Hessian.

product = objective.hessian_vector_product([2.0, -3.0], -1.2, 1.0)
# Approximately [1220.0, 360.0], computed directly from sparse entries.

self_power = compile_objective(x**x, (x,))
value, gradient, hessian = self_power.evaluate(2.0)
```

Both differentiation stages are independently checked, including omitted zeros,
both mixed-partial orders, and the compiled instructions actually evaluated.
Arguments retain typed `Symbol`/`Dummy` identity; directions follow the flat
`objective.variables` order. Nonliteral powers such as `x**x` and `x**y` require
a strictly positive base, even if an exponent happens to be integral at one
point. Original-source and derivative-domain failures, nonfinite arithmetic,
invalid dimensions, and unsupported functions raise errors before publishing
results.

These bounded synchronous programs admit at most 64 variables, 256 source
expression nodes, and source depth 16, with additional derivative/proof-growth
limits. Numerical results are approximate finite-real binary64 values. Formal
derivative checks do not establish interval error bounds, convexity, global
smoothness, or supervised cancellation; the complete campaign and compatibility
gates remain open.

Checked objectives also feed a bounded local minimization consumer:

```python
candidate = objective.minimize([-1.2, 1.0], gtol=1e-10, maxiter=64)
# candidate.point is approximately (1.0, 1.0).
# candidate.value and candidate.gradient are evaluated again at that point.
assert candidate.evidence == "approximate"

# The explicit sparse backend supports up to 64 variables and keeps the
# checked Hessian sparse through every conjugate-gradient linearization.
sparse_candidate = objective.minimize([-1.2, 1.0], backend="sparse")
assert sparse_candidate.backend == "sparse_newton_cg"

receipt = objective.minimize_certified([-1.2, 1.0])
assert receipt.kind == "strict_minimum"
```

The default numerical search uses the pinned FrankenNumPy linear solver and
admits 1 through 16 variables. The explicit `backend="sparse"` uses native,
bounded preconditioned conjugate gradients on the ordered sparse Hessian and
admits 1 through 64 variables, without forming a dense Hessian. Both retain
coordinate scaling, explicit diagonal regularization, bounded Armijo
backtracking and a limit of 1024 outer iterations. A truncated inner solve only
proposes a descent direction; success requires a freshly evaluated original
gradient. Neither backend silently selects another solver.
Domain-invalid trial points are rejected; cancellation, allocation and budget
failures remain terminal. A caller's `EvaluationBudget` is cumulative across
rejected trials, linear work and final publication. Sparse inner iterations
also observe cooperative cancellation between products.

Large objectives can require an explicit `EvaluationBudget` during
`compile_objective(..., budget=budget)`. Choose adequate compute, memory and
allocation limits for that source. Supporting 64 variables in the sparse
solver does not enlarge default compilation or execution allowances; passing
the same budget to compilation and minimization keeps their costs cumulative.
Its memory allowance tracks cumulative byte charges, including proof work,
and does not reserve physical RAM.

An approximate candidate establishes only a small floating gradient; an initial
maximum or saddle can also be stationary. `minimize_certified` separately checks
the original exact source, the full proposed box, root contraction and sufficient
positive curvature. It returns only a verified strict local minimum, with no
global-optimum claim. Unsupported or inconclusive certification returns no
partial receipt, and one budget spans both numerical search and verification.

---

## Principal inverse functions (development API)

Native scalar programs, checked residual/Jacobian programs and checked
objective/Hessian programs support `asin`, `acos`, `atan`, `asinh`, `acosh` and
`atanh`, including sparse
products and saved-program replay. The independent original-source interval
checker also supports all six functions through its first- and second-order
rules, so they compose into root-box and stationary-point certificates:

```python
from sympy import Rational, Symbol, asin, enclose_objective, certify_stationary_point

x = Symbol("x")
source = asin(Rational(3, 5) + 2*x + 3*x**2)
enclosure = enclose_objective(source, x, [(0, 0)])
# The gradient contains 5/2 and the Hessian contains 195/16.

minimum = certify_stationary_point(
    asin(x)**2, x, [(Rational(-1, 20), Rational(1, 20))],
)
assert minimum.kind == "strict_minimum"
```

The Rust `RealBall::asin` and `RealBall::acos` value operations enclose the
principal real functions on the complete closed domain `[-1, 1]`. They evaluate
monotone endpoints with exact rational interval operations, certified square
roots and arctangents; floating approximations do not supply interval bounds.
The value APIs admit endpoints, while residual and objective certification
require the complete argument interval strictly inside `(-1, 1)` to establish
C1/C2 regularity. Held zero products and powers retain those obligations.
No outside point is rounded or clipped into the domain. Stable Piecewise
selection remains lazy for inactive values, and exact work shares the caller's
cumulative resource and cancellation budget.

Inverse hyperbolic values use certified square roots and logarithms with exact
rational endpoints. Their real-domain requirements are:

| Function | Scalar/interval values | Whole-box first/second derivatives |
| --- | --- | --- |
| `asinh` | All finite real inputs | Any bounded real argument interval |
| `acosh` | `[1, +infinity)` | Complete argument interval strictly above `1` |
| `atanh` | `(-1, 1)` | Complete argument interval strictly inside `(-1, 1)` |

For example, `enclose_objective(asinh(Rational(3, 4) + 2*x + 3*x**2),
x, [(0, 0)])` encloses the value `log(2)`, gradient `8/5` and Hessian `408/125`.
The symbolic `acosh` derivative keeps `sqrt(u - 1)` and `sqrt(u + 1)` separate
to preserve its principal complex branch; the certified numerical lane above
remains real. Saved programs replay the source and derivative checks, and
undefined user functions with the same names do not acquire native capability.

---

## Complete polynomial roots in checked complex disks (development API)

`certified_polynomial_roots` encloses every simple complex root of an exact
rational polynomial of degree 1 through 32. Coefficients follow the descending
order of `Poly.all_coeffs()`. The native generator uses floating proposals and
exact rational refinement; an independent core checker proves that each disk
contains exactly one root, that all disks are disjoint, and that their count
equals the original degree.

```python
from fractions import Fraction
from sympy import certified_polynomial_roots, verify_polynomial_root_disks

roots = certified_polynomial_roots(
    [1, 0, 0, 0, -1, 1], tolerance=Fraction(1, 10**30),  # x**5 - x + 1
)
assert roots.degree == len(roots.disks) == 5
for real_center, imaginary_center, radius in roots.disks:
    assert 0 < radius <= roots.absolute_tolerance

replayed = verify_polynomial_root_disks(
    roots.coefficients, roots.disks, tolerance=Fraction(1, 10**30),
)
assert replayed.disks == roots.disks
```

Every center and radius is rational. The radius bounds Euclidean distance to
the unique enclosed root; there is no decimal component-rounding or `CRootOf`
index claim. Replay admits degree 1 through 64 and runs no candidate generator.
Repeated roots, failed refinement, unsupported input heights and exhausted
budgets return no partial accepted set. Iteration is bounded at 1 through 1024
sweeps, with a default of 128. Both public paths share a caller-owned
`EvaluationBudget` across exact input preparation and native work; cancellation
and resource exhaustion retain their operational exception types.

## Certified rational and exponential improper integrals (development API)

`certified_improper_integral` provides exact error bounds for convergent rational
and rationally weighted exponential integrals over one or both infinite tails,
including Gaussian integrals and sources whose primitive is outside the
existing exact elementary integration lane.

```python
from fractions import Fraction
from sympy import Symbol, certified_improper_integral, exp, oo

x = Symbol("tail_x", real=True)
tail = certified_improper_integral(
    1 / (1 + x**4), (x, 0, oo), tolerance=Fraction(1, 10000),
)
lower, upper = tail.bounds
assert upper - lower <= tail.absolute_tolerance
assert tail.midpoint - tail.error_bound == lower
assert tail.midpoint + tail.error_bound == upper

whole_line = certified_improper_integral(1 / (1 + x*x), (x, -oo, oo))
assert whole_line.piece_count == 2

gaussian = certified_improper_integral(
    exp(-x*x), (x, -oo, oo), tolerance=Fraction(1, 1000), precision=16,
)
moment = certified_improper_integral(
    x**2 * exp(-x), (x, 0, oo), tolerance=Fraction(1, 1000), precision=16,
)
assert moment.bounds[0] <= 2 <= moment.bounds[1]
```

Rational sources use exact rational coefficients, the single declared
variable, addition, multiplication and literal integer powers, with numerator
and denominator degree at most 32. A reciprocal substitution turns each
infinite rational tail into a finite interval. A separate proof-kernel checker
verifies the exact transformation and quadratic-or-faster decay, and the
ordinary quadrature checker independently encloses every transformed cell.

The exponential family has one closed built-in factor `R(x)*exp(G(x))`.
Its rational amplitude `R` has the same degree bounds, and `G` is a
rational-coefficient polynomial of degree at most eight. Each infinite
direction must establish exponential decay. A bounded search proposes a
finite cutoff, then an independent checker translates the exact source and
proves a rational bound on the omitted tail using polynomial moments and
an exponential majorant. The original integrand is independently integrated
over the finite prefix. The requested tolerance is divided among every
prefix and tail; its full enclosure width is at most that tolerance, and
the midpoint error is at most half that width.

Original reciprocal guards are checked before accepting any cancellation.
This includes guards in both the amplitude and exponent of an exponential source.
Interior poles and undefined finite endpoints are refused, including poles in
held zero products or outer zero powers. Whole-line integrals require both tails
to converge separately. Reversed endpoints negate the enclosure. This API does
not interpret a divergent integral as a Cauchy principal value or handle
integrable finite-endpoint singularities. Its immutable improper receipt is
distinct from a proper-integral receipt and currently remains in-process.

Precision is bounded at 8 through 128 digits; `max_intervals` is bounded at
1 through 1024 **per tail** (the finite prefix for an exponential source).
Preparation, original source checks, cutoff search, proposal and
independent verification consume the same cumulative `EvaluationBudget`.

## Min/Max numerical programs and exact real constraints (development API)

Closed built-in `Min` and `Max` expressions now reach `compile_numeric`,
`lambdify` with the math or native backend, checked residual/Jacobian programs,
and scalar objective/Hessian programs. Nonempty variadic operands and nested
clamps use direct extrema operations, avoiding overflow from algebraic rewrites:

```python
from sympy import Max, Min, Symbol, compile_numeric, compile_objective

x = Symbol("x", real=True)
clamp = Min(Max(x, 0, evaluate=False), 1, evaluate=False)
value = compile_numeric(x, clamp)
assert [value(t) for t in (-2, 0, 0.25, 1, 3)] == [0, 0, 0.25, 1, 1]

objective = compile_objective(Max(x, 0, evaluate=False), x)
assert objective.evaluate(2) == (2.0, [1.0], [[0.0]])
```

Native value programs accept equal winning operands. Derivative programs require a
unique strict winner at every original extremum, including nested losing
operands. Ties between losing operands are harmless when another operand wins
strictly. This conservative source check survives held zero products, zeroth
powers, sparse zeros, and zero direction vectors. Every operand retains its
domain, and native finite evaluation rejects nonfinite values even when another
operand wins. Public symbolic differentiation is unchanged.

The independent original-source C1/C2 enclosure checkers require a strict
winner over the complete declared box. Root and stationary-point certificates
can therefore use smooth extrema branches. Continuous and Lipschitz value
checkers also support branch switches for global box optimization and proper
finite integration, without issuing a gradient or Hessian claim at a kink.
Saved and portable programs preserve exact comparison operands and independently
check both derivative stages on readmission. Floating-point branch decisions
do not replace the exact interval checks used by certification.

Exact real `solveset`, `solve_univariate_inequality`, and
`reduce_inequalities` also admit bounded rational expressions containing
`Abs`, `Min`, and `Max`:

```python
from sympy import Eq, Interval, Max, Min, S, Symbol, oo, solveset

x = Symbol("x", real=True)
assert solveset(Eq(Max(x, 0), 0), x, domain=S.Reals) == Interval(-oo, 0)
assert solveset(Eq(Min(x, 1), 1), x, domain=S.Reals) == Interval(1, oo)
```

The exact solver permits at most four distinct case functions sharing at most
16 complete branch assignments. It assigns ties to the first winning operand,
checks every comparator against the original ordered sources, and passes each
complete rational branch to the independent native constraint checker. Original
poles remain excluded even under losing operands, singleton extrema, or held
arithmetic identities. Unsupported closed forms retain their original
`ConditionSet`; exhausted work bounds and failed branches raise rather than
publishing an incomplete solution set.

These are bounded development features, not a SymPy compatibility-profile or
campaign certification. The current executable validation and remaining gates
are recorded in
[the extrema progress audit](artifacts/audit/2026-12-13-extrema-progress.json).

---

## Absolute-value numerical programs and smooth certificates (development API)

`compile_residual_system` and `compile_objective` support real `Abs` branches,
including nested expressions and nonlinear arguments. Checked Jacobians,
Hessians and their vector products retain the argument's sign and every chain
term. The private numerical derivative operations use exact `-1`, `1` and `0`
on their admitted branches, including finite subnormal and very large inputs.
Saved and portable programs independently replay both derivative stages.

```python
from sympy import Abs, Symbol, compile_objective, compile_residual_system

x = Symbol("x")
residual = compile_residual_system(Abs(x) - 2, x)
assert residual.evaluate(-3) == ([1.0], [[-1.0]])

objective = compile_objective((Abs(x) - 2)**2, x)
assert objective.evaluate(-3) == (1.0, [-2.0], [[2.0]])
minimum = objective.minimize_certified(-3)
assert minimum.kind == "strict_minimum"
assert minimum.stationary_enclosure == ((-2, -2),)
```

Scalar `Abs(0)` remains defined, but derivative programs reject a zero argument
at any original `Abs` node. This check survives held zero products, zeroth
powers and zero direction or weight vectors. It conservatively also applies
to a composition such as held `Abs(x**2)` at zero. Public symbolic derivative
forms are unchanged. Numerical proposals can now reach `nsolve_certified` and
`minimize_certified` on smooth branches; their evidence still comes from the
independent original-source checkers below.

Ordinary scalar `nsolve` also selects these checked derivatives for bounded
closed expressions involving `Abs`, `sinc`, `tanh` or `coth`. For example,
`nsolve(Abs(x) - 2, x, -3)` returns the approximate root `-2`. Residual values
retain the existing math arithmetic, and an exactly zero residual still
terminates before evaluating its derivative. A nonroot cusp remains a domain
refusal. The selection keeps ordinary expressions, Piecewise, math-only
functions and expressions beyond its size or exact-integer limits on the
existing symbolic scalar path. Compiler, proof, budget and cancellation
failures propagate directly. This produces numerical candidates; use the
certification APIs for mathematical receipts.

The original-source residual/Jacobian and objective/Hessian checkers support
`Abs` when the complete argument enclosure lies strictly above or strictly
below zero. They prove the branch from exact rational interval bounds, then
propagate its sign through every first and second derivative. This also lets
absolute-value expressions participate in root-box and stationary-point
certificates on smooth boxes:

```python
from sympy import Abs, Symbol, certify_root_box, enclose_objective

x = Symbol("x")
enclosure = enclose_objective(Abs(x), x, [(1, 3)])
assert enclosure.gradient == ((1, 1),)
assert enclosure.hessian == (((0, 0),),)

root = certify_root_box(Abs(x) - 2, x, [(1, 3)])
# The checked root is unique in this declared box.
```

A box touching or crossing the argument's zero remains unsupported by these
C1/C2 checks. Held zero products and zeroth powers do not erase that condition
or an original source pole. These derivative receipts establish smooth-branch
claims. Source replay retains the actual Python `Abs` capability and typed
coordinates; an undefined function named `abs` does not acquire that capability.

### Global optimization at absolute-value corners

`optimize_box_certified` admits continuous absolute-value compositions across
zero. It proves a global minimum or maximum value interval on the complete
declared box and an objective-value error bound for the returned feasible
point. This supports weighted absolute losses, nested `Abs`, and smooth outer
functions such as `exp(Abs(x))` and `1/(1 + Abs(x))`:

```python
from sympy import Abs, Rational, Symbol, optimize_box_certified

x, y = Symbol("x"), Symbol("y")
minimum = optimize_box_certified(Abs(x) + 2*Abs(y), (x, y), [(-1, 1), (-1, 1)])
assert minimum.point == (0, 0)
assert minimum.value == (0, 0)
assert minimum.gap == 0

shifted = optimize_box_certified(
    Abs(x - Rational(1, 3)), x, [(-1, 1)], tolerance=Rational(1, 1024),
)
assert shifted.value[0] <= 0 <= shifted.value[1]
assert shifted.gap <= Rational(1, 1024)
```

An independent checker rebuilds the complete dyadic partition, reevaluates
every original-source cell and the exact feasible point, and verifies the
requested gap. Smooth cells retain second-order Taylor bounds. At an `Abs`
corner a separate evaluator supplies interval values and bounds on coordinate
slopes; integrating those bounds controls value changes and monotonicity.
These slopes never enter Jacobian, Hessian, root or stationary-point receipts.
The direct function requires no numerical derivative compilation, and compiled
objectives expose the same operation through `program.optimize_box_certified`.

The gap concerns objective values. Coordinate accuracy, uniqueness and a
complete optimizer set require separate claims. Ordinary source domains stay
in force: poles behind held zero factors are checked, and a zeroth power whose
original base can be zero still refuses. Singular endpoints such as
`sqrt(Abs(x))` at zero and unresolved Piecewise seams remain outside this
bounded slice. Search, independent replay, checkpoint restoration and final
publication retain cumulative work and cancellation; exhausting a leaf or
resource limit produces no partial certificate.

### Resumable global box optimization

Global searches can yield after bounded bisections, save candidate progress,
and resume against the receiver's exact expected statement:

```python
from sympy import Rational, Symbol, compile_objective

x = Symbol("x")
program = compile_objective((x**2 - 2)**2, x)
search = program.begin_box_optimization(
    [(-2, 2)], tolerance=Rational(1, 1000), precision=16, max_leaves=256,
)
search.advance(3)
saved = search.checkpoint()

resumed = program.restore_box_optimization(
    saved, [(-2, 2)], tolerance=Rational(1, 1000), precision=16,
    max_leaves=256, budget=search.budget,
)
while not resumed.progress.ready_for_verification:
    resumed.advance(4)
receipt = resumed.finish()
assert receipt.value[0] <= 0 <= receipt.value[1]
assert receipt.gap <= Rational(1, 1000)
```

The direct-source `begin_box_optimization(objective, args, box, ...)` and
`restore_box_optimization(data, *, objective, args, box, ...)` functions use
the same continuation without symbolic derivative compilation. They retain
the existing supported continuous `Abs` corners and original-domain checks.

`advance(max_splits)` accepts 1 through 1024 bisections. Immutable
`BoxOptimizationProgress` reports candidate status, leaf/split counts and
evaluation count. A ready candidate still supplies no accepted global bound:
`finish()` reconstructs the complete cover, reevaluates original-source cell
bounds and the feasible point, and checks the requested objective-value gap.
It returns the existing `BoxOptimizationReceipt`, without a uniqueness or
coordinate-error claim. Repeated finishes repeat verification and spend work.

One caller or private `EvaluationBudget` stays attached to the handle across
preparation, advances, serialization and verification. A failed native
transition is terminal and cannot export a new checkpoint; save before
cancelling or exhausting its allowance. Reading progress remains possible.
An already-ready advance can report existing progress without consuming work,
but cancellation still refuses it.

Canonical checkpoints share the native Session format and are bounded to
1 MiB. Restore requires the same original source, ordered typed variables,
exact box, optimization direction, positive rational tolerance, precision,
leaf limit and context. It reconstructs and reevaluates the saved frontier,
retains intrinsic counters and charges the receiving ledger. Stored bytes
contain no accepted flags, trusted objective bounds or Python execution state;
they do not authenticate another process's resource history. The existing
limits of 1..16 variables, 8..128 digits and 1..1024 leaves remain in force.

---

## Inverse-function endpoint series (development API)

`series` and `limit` support one-sided square-root expansions of `asin` and
`acos` at both endpoints `-1` and `1`, and of `acosh` at `1`. The argument
must follow a provably real local path. Principal complex values outside
the real-valued interval are retained:

```python
from sympy import acos, acosh, limit, series, sqrt, symbols

x = symbols("x")
assert limit(acos(1 - x)/sqrt(x), x, 0, dir="+") == sqrt(2)
assert limit(acosh(1 + x)/sqrt(x), x, 0, dir="+") == sqrt(2)
expansion = series(acos(1 - x), x, 0, 3)
# sqrt(2)*sqrt(x) + sqrt(2)*x**(3/2)/12
#     + 3*sqrt(2)*x**(5/2)/160 + O(x**3)
```

Exact half-angle identities feed the existing fractional-power series
engine. This covers tangential, shifted and nested approaches, including
normalized limits and limits after subtracting leading terms. The complete
original source is checked before rewriting: held poles, unresolved signs,
possibly zero leading parameters and complex approach paths refuse. Other
singular inverse-function endpoints remain outside this slice. These are
formal local expansions, without a convergence certificate or a completed
calculus compatibility profile.

## Exact quartic radicals (development API)

The native rational-polynomial solver supports bounded general quartics through
Ferrari's construction, alongside its linear, quadratic, binomial, biquadratic
and cubic cases. Existing `roots`, `Poly.roots`, equation-solving and matrix
eigenvalue consumers reach this lane:

```python
from sympy import Symbol, roots

x = Symbol("x")
solutions = roots(x**4 + x + 1, x)
assert len(solutions) == 4
assert sum(solutions.values()) == 4
```

The generator proposes two quadratic factors. A separate bounded checker
verifies the auxiliary cubic roots and reconstructs all five original quartic
coefficients using exact rational arithmetic before constructing every quadratic
branch. Repeated factors retain their original multiplicities; rational equations
exclude original denominator poles. Numerical observations supply display
ordering, never acceptance. Oversized or undecidable exact checks refuse.
This publication guard is not a portable proof-kernel certificate, and literal
radical form or ordering parity with upstream is not claimed.

Scalar constant-coefficient and Cauchy-Euler ODE helpers preserve exact complex
exponential or power bases when a nested radical's real and imaginary parts
are unresolved. Real trigonometric pairs require an established nonzero
imaginary part and a matching conjugate root with the same multiplicity.
Euler powers and logarithms share a branch away from zero, including the real
positive axis; no solution family is extended across that singularity.

---

## Checked scalar ODE forcing (development API)

The native `dsolve_const_coeff_second_order_nonhomogeneous(a, b, c, f, x)`
helper solves `a*y'' + b*y' + c*y = f(x)` for bounded rational polynomial
forcing multiplied by exponentials and sine/cosine modes, including resonance:

```python
from sympy import Symbol, dsolve_const_coeff_second_order_nonhomogeneous, exp

x = Symbol("x")
y = dsolve_const_coeff_second_order_nonhomogeneous(1, -2, 1, x*exp(x), x)
# Equivalent to exp(x)*(C1 + (C2 - C1)*x + x**3/6).
```

New forcing cases use a checked companion system and return an expression
whose constants parameterize `y(0)` and `y'(0)`. The helper retains the
established constant convention for its earlier simple forcing cases. Generic
`dsolve` continues to use its existing undetermined-coefficients and
variation-of-parameters dispatch.

The source reader admits rational polynomials of degree at most sixteen and
rational exponential rates and trigonometric frequencies. The forcing closure
and two physical coordinates must fit the existing eight-dimensional system
bound: a lone exponential mode supports polynomial degree at most five, and a
lone oscillatory mode at most two. Combined modes share that allowance; work
budgets and output verification bounds can refuse smaller inputs. Original
poles, foreign typed coordinates, unknown functions, nonlinear phases and
products of two oscillatory factors refuse explicitly. For example, the
current engine reports compute-budget exhaustion for
`y'' - 4*y' + 13*y = x*exp(2*x)*sin(3*x)` even though its six-state
realization fits the dimension bound; that refusal has its own regression.

The system verifier checks the coefficient realization and initial values.
An independent scalar residual check then differentiates the returned answer
against the complete original forcing. Exact rational work, separate
cumulative generation/verification budgets and cancellation checkpoints are
available through Rust's `ode::forcing::metered_second_order`. No numerical
sampling establishes the identity, and these checked expressions are not
portable proof certificates or a general ODE-domain completeness claim.

---

## Exact finite binomial moments (development API)

`summation` and `Sum.doit` support the full finite family
`p(k)*binomial(n, k)*a**k*b**(n-k)` over `k = 0..n`, with a polynomial
weight over the rationals, exact rational `a, b`, and a literal nonnegative
integer `n`. The formula avoids the legacy direct-summation limit:

```python
from sympy import Rational, Symbol, binomial, summation

k = Symbol("k", integer=True)
n = 3000
assert summation(binomial(n, k), (k, 0, n)) == 2**n
assert summation(k**2*binomial(n, k), (k, 0, n)) == n*(n + 1)*2**(n - 2)

mass = binomial(n, k)*Rational(1, 3)**k*Rational(2, 3)**(n - k)
assert summation(mass, (k, 0, n)) == 1
assert summation(k*mass, (k, 0, n)) == 1000
```

Generation converts the weight to falling factorials by forward differences
and evaluates consecutive binomial moments. The checker independently proves
the original weight's grammar and degree, classifies the original exponential
factors, and verifies the polynomial identity at enough exact rational points.
It then evaluates each finite binomial-theorem moment separately and compares
the claimed final value. Terms whose falling-factorial degree exceeds `n`
vanish before any powers are formed, including alternating and zero-base cases.

The new checked formula admits `n <= 65536`, polynomial degree at most 32,
and bounded exact scalar growth. One cumulative 20M-step / 128MiB logical
allocation ledger covers source admission, generation, checking and publication.
Original held children remain domain obligations; opaque applications stay
held, and active supervised callback requests refuse the new formula.

Only an exact full-range, single-factor binomial candidate enters this lane.
Existing short partial-range sums and other binomial shapes keep their legacy
dispatch without acquiring a new receipt claim. Once a candidate enters the
checked lane, unsupported grammar, resource failure and cancellation cannot
restart a folded fallback. Symbolic upper-bound formulas and portable proof
objects are outside this slice.

## Quadratic rational telescoping (development API)

The existing `summation` and `Sum.doit` entry points now admit rational
telescopes whose denominators factor into rational linear and irreducible
quadratic factors. Repeated factors, linear quadratic numerators, fractional
offsets, mixed factor families and missing intermediate integer shifts are
supported within the bounded exact-arithmetic lane:

```python
from sympy import Symbol, Sum, oo, summation

k = Symbol("k", integer=True)
g = (3*k + 2)/(k*k + k + 1)**2
summation(g - g.subs(k, k + 3), (k, 0, oo))  # 1199/441
Sum(1/(k*k + 1) - 1/((k + 1)**2 + 1), (k, 0, oo)).doit()  # 1
```

Partial fractions are grouped by exact integer-shift orbits with polynomial
residues. An independent proof-kernel checker reconstructs both complete
denominators, proves that proposed quadratic factors have no rational roots,
checks the rational difference identity, and evaluates the exact endpoints.
Original removable integer poles remain domain obligations. Finite reversed
and empty ranges retain the existing summation convention; infinite sums
require a finite rational endpoint limit.

Input degree is at most 32, output degree at most 128, and an orbit spans at
most 64 integer shifts. Nonzero discrete residues, unsupported factors and
resource failures do not produce partial answers. This expands rational
telescoping; it does not add special-function formulas for arbitrary
non-telescoping rational series.

---

## Gaussian error functions (development API)

The native numerical compiler supports `erf` and `erfc` through
`compile_numeric`, native `lambdify`, checked residual/Jacobian programs,
checked objective/Hessian programs, and supervised hybrid composition.
Complementary tails are evaluated directly, so a tiny positive `erfc(x)`
does not disappear merely because the binary64 value of `erf(x)` rounds
to one.

Original-source interval evaluation independently supports both functions,
their complete first and second derivatives, root-box checks, and local
stationary-point checks:

```python
from sympy import Symbol, compile_numeric, enclose_objective, erfc

x = Symbol("x")
numeric_tail = compile_numeric(x, erfc(x))
# numeric_tail(20.0) is approximately 5.3958656116079e-176.

bounds = enclose_objective(erfc(x), x, [(20, 20)], precision=24)
lower, upper = bounds.value
assert 0 < lower <= upper
assert bounds.gradient[0][1] < 0
assert bounds.hessian[0][0][0] > 0
```

Binary64 results remain approximate. Certified bounds use exact rational
series or continued-fraction inequalities with outward rounding and an exact
final width check. Positive complementary tails through `x=32` retain
relative precision; larger positive arguments use a rigorous absolute
saturation enclosure. Tiny nonzero `erf` arguments retain relative accuracy.
The direct `RealBall` methods accept up to 256 requested decimal digits;
source-certification APIs retain their own precision and work limits.

Checked derivatives preserve typed coordinates and all original domain
obligations, including reciprocals hidden by held zero arithmetic. Work
charges accumulate on the caller's ledger, and failed or cancelled evaluation
does not publish partial output buffers or certificates.

---

## Stable inverse-function derivatives (development API)

Newly compiled `atan` and `asinh` residual/Jacobian and
objective/gradient/Hessian programs use scaled first and second derivative
formulas. They retain representable slopes when squaring a large finite
argument would overflow, and retain representable curvatures when an
intermediate inverse power would otherwise round to zero:

```python
from sympy import Symbol, asinh, atan, compile_objective

x = Symbol("x")
_, gradient, hessian = compile_objective(atan(x), x).evaluate(1e100)
# gradient is approximately [1e-200]; hessian is approximately [[-2e-300]].

_, gradient, hessian = compile_objective(asinh(x), x).evaluate(1e120)
# gradient is approximately [1e-120]; hessian is approximately [[-1e-240]].
```

The same derivatives serve Jacobian and Hessian vector products. Independent
derivative checks and source/opcode replay validate the exact derivative
recipes, including both chain-rule terms for a nonlinear inner expression.
Public symbolic derivative forms and original-source domain obligations
remain unchanged. Historical artifacts replay their original proofs and
bytecode; recompile a source to use the new numerical formulas.

These are approximate binary64 evaluations. A derivative smaller than the
representable range may still round to zero, and other intermediates in a
composite expression may still overflow or underflow. Original-source
rational-ball certification remains a separate check.

Scalar `nsolve` also selects these checked slopes for its bounded native
derivative subset containing `atan` or `asinh`, including with an
`EvaluationBudget`. For example, `nsolve(asinh(x) - 461, x, 1e200)` can
iterate without overflowing the square of its finite initial argument.
Source admission, held-domain checks, large exact-integer handling, and
terminal cancellation/resource errors retain their existing behavior.
The returned root remains an approximate numerical candidate.

---

## Entire sinc evaluation (development API)

The unnormalized `sinc(x) = sin(x)/x`, extended by `sinc(0) = 1`, now
works with `compile_numeric`, math and native `lambdify`, checked
residual/Jacobian programs, and checked objective/gradient/Hessian programs.
Generated numerical derivatives use the analytic values at the origin:
`sinc'(0) = 0` and `sinc''(0) = -1/3`. Bounded Taylor evaluation retains
tiny nonzero first derivatives and avoids cancellation near zero.

```python
from sympy import Rational, Symbol, compile_objective, sinc

x = Symbol("x")
objective = compile_objective(sinc(x), x)
value, gradient, hessian = objective.evaluate(0.0)
# (1.0, [0.0], [[-1/3]]) up to binary64 rounding.

receipt = objective.certify_stationary_point([(Rational(-1, 4), Rational(1, 4))])
assert receipt.kind == "strict_maximum"
```

Original-source rational-ball evaluation independently encloses the value,
gradient, and Hessian, including on intervals crossing zero. It uses
outward-rounded series or certified trigonometric identities, with the
global derivative bounds from `sinc(x) = integral_0^1 cos(t*x) dt` to cover
the entire input interval. The direct `RealBall.sinc` precision ceiling is
256 decimal digits; existing source, work, and trigonometric range limits
still apply. Wide intervals may produce coarse bounds and fail to certify
a stationary point.

Binary64 evaluation remains approximate. Original argument poles, such as
`sinc(1/x)` at zero, remain domain errors. Public symbolic differentiation
retains its existing quotient expression; stable origin derivatives are
provided by compiling the original `sinc` source into a residual or objective
program. Artifact replay checks the new operations against their original
sources, and evaluation charges the caller's cumulative work budget.

---

## First-order linear PDE families (development API)

`pdsolve` now connects the Python shell to a native characteristic solver for

```text
a*u_x + b*u_y + c*u = f(x, y)
```

where `a`, `b`, and `c` are exact rational constants, at least one derivative
coefficient is nonzero. The forcing is a sum of up to sixteen modes of the
form `exp(E)*(P*cos(T) + Q*sin(T))`: `E` and `T` are rational affine forms,
and `P,Q` are rational polynomials of total degree at most 16. Plain
polynomial, exponential and trigonometric forcing are included. For example:

```python
from sympy import Eq, Function, Symbol, cos, diff, exp, pdsolve

x, y = Symbol("x"), Symbol("y")
u = Function("u")(x, y)
solution = pdsolve(Eq(diff(u, x) + diff(u, y) + u, x), u)
# A family equivalent to Eq(u, exp(-x)*F(y - x) + x - 1).

resonant = pdsolve(
    Eq(diff(u, x) + diff(u, y) + 2*u, exp(-x-y)*cos(x-y)), u,
)
# Eq(u, exp(-2*x)*F(y-x) + x*exp(-x-y)*cos(x-y)).
```

The generator constructs affine characteristic coordinates `s,t` and an
elementary particular solution `q`. It solves each cosine/sine amplitude
pair with exact rational arithmetic. When both the effective reaction and
frequency vanish, characteristic integration handles the resonant mode.
Separate scalar coefficient recurrences check both channels of the original
residual, the identities `D(s)=1` and `D(t)=0`, and a nonzero coordinate
determinant before publishing `exp(-c*s)*F(t) + q`. Here
`D = a*d/dx + b*d/dy`, and `F` is an arbitrary differentiable function.
The native result explicitly reports `VerifiedSolutionFamily`.

The shell retains the original dependent-function owner and typed
`Symbol`/`Dummy` coordinates, including same-name coordinates with distinct
identities. `solvefun=Function("Phi")` supplies an ordinary unary arbitrary
function. Original source storage is checked before cancellation and again
after native evaluation and result construction. Nonlinear equations, variable
coefficients, higher derivatives, custom hooks, inexact coefficients and
original coordinate reciprocals are refused by this lane. Elementary phases
must be rational affine expressions; products of trigonometric factors and
powers of elementary factors are outside this bounded grammar. These checks
apply to held original expressions before zero factors or cancellation can
remove a source obligation. The native constant `E`, including freshly lifted
`exp(1)`, is admitted by its exact native type and value.

The native API uses bounded exact arithmetic and cumulative cancellation/work
accounting. This development API does not impose initial or boundary
conditions, cover other PDE classes, establish a complete compatibility
profile, or provide a portable proof-kernel/runtime-reservation receipt.

---

## Exact elementary ranges and extrema (development API)

The Python `function_range`, `minimum`, and `maximum` APIs compose the checked
rational-function image engine with supported elementary maps. This includes
`exp`, `log`, principal rational powers on their admitted real branch,
`asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`,
`asech`, and `Abs`. Rational scaling and translation may wrap the result.

```python
from sympy import Interval, S, Symbol, acos, exp, function_range, maximum

x = Symbol("x")
function_range(exp(1/x), x, S.Reals)
# Union(Interval.open(0, 1), Interval.open(1, oo))
function_range(acos(x), x, Interval.Lopen(-1, 1))
# Interval.Ropen(0, pi)
maximum(2 - 3*exp(x), x, S.Reals)
# 2: the supremum need not be attained.
```

The engine restricts the complete inner image to the outer function's real
branch before mapping its endpoints. It preserves original held poles,
singleton images, unattained asymptotes, and open or closed endpoints.
Absolute value and `cosh` fold and merge the exact algebraic input image
before evaluating endpoints. Transcendental values are never ordered by
floating samples. A defined negative principal fractional power is not
silently treated as a real odd root.

Domains may be exact real intervals, finite sets, unions, intersections, or
complements of those sets, including disconnected and unbounded sets. Finite
boundaries must be rational or genuine real `CRootOf` values. The rational
`stationary_points` and `imageset` lanes accept the same compound domains.
This lets the result of `continuous_domain` feed directly into range and
extremum calculations:

```python
from sympy import Complement, FiniteSet, Interval, exp

punctured = Complement(Interval(0, 2), FiniteSet(1))
function_range(x**2, x, punctured)
# Union(Interval.Ropen(0, 1), Interval.Lopen(1, 4))
function_range(exp(x), x, punctured)
# Union(Interval.Ropen(1, exp(1)), Interval.Lopen(exp(1), exp(2)))
```

The domain tree becomes one exact partition of points and open gaps, which is
intersected with the original source's definedness before any image is
published. All components share one work ledger and complete native sign
charts. A point removed from the source cannot be restored by a union in the
requested domain; an isolated point can restore an attained value only when
the source is defined there.

This bounded lane accepts one elementary function of one rational expression;
it refuses correlated sums such as `exp(x) + x`, nested elementary functions,
unsupported domain leaves, and exhausted exact checks. It is a shell
composition over existing checked native results, with intrinsic resource
bounds; it does not supply a new portable range certificate or close the full
SymPy compatibility profile.

---

## Custom functions in residual systems (development API)

Ordinary arithmetic retains the actual Python function applications, including
distinct classes with the same printed name. Dense and sparse matrices preserve
those objects through copies, immutable snapshots, mutation, elementary
arithmetic, and Jacobian construction. A supervised symbolic derivative hook can supply
the Jacobian used by an explicit numerical callback program:

```python
from sympy import Function, SparseMatrix, Symbol, compile_hybrid_residual_system

class ConstitutiveLaw(Function):
    nargs = 1

    def fdiff(self, argindex=1):
        return 2*self.args[0]

x = Symbol("x")
residuals = SparseMatrix([ConstitutiveLaw(x) - 4])
snapshot = residuals.as_immutable()
jacobian = snapshot.jacobian([x])
program = compile_hybrid_residual_system(
    snapshot, [x], jacobian=jacobian,
    callbacks={ConstitutiveLaw: lambda value: value*value},
)

assert program.jacobian_pattern == ((0, 0),)
assert program.evaluate_sparse(3.0) == ([5.0], [6.0])
assert program.jacobian_vector_product([2.0], 3.0) == [12.0]
assert program.jacobian_transpose_vector_product([0.5], 3.0) == [3.0]

residuals[0] = 999                 # The compiled snapshot is unchanged.
root = program.solve([3.0])       # Matrix([[2.0]]) to numerical tolerance.
assert abs(float(root[0, 0]) - 2.0) < 1e-10
```

The supplied Jacobian is a user assertion. Its callback values and root remain
approximate; this path does not issue a native derivative proof or a root-box
certificate. Sparse evaluation returns derivative values in the immutable
`jacobian_pattern` order; products avoid dense numerical Jacobian output.
Only original canonical integer-zero derivative atoms are omitted. Float zeros,
held expressions and callbacks remain stored, even when they evaluate to zero.
Every residual and stored derivative runs in captured occurrence order before
a product is reduced, including with zero direction or weights. A shared
`EvaluationBudget` and `SupervisedCallbackSession` cover the full request;
completed callback effects remain observable if a later operation fails.
Compilation and existing dense APIs retain their original admission limits.

For systems made of independent equation blocks, pass
`linear_solver="block_qr"` to `program.solve`. The solver partitions the
stored derivative pattern after fixing any parameters, then applies pivoted
QR to each connected block. A 64-equation diagonal system needs 64 scalar
factorizations and can run above the combined dense-output limit. All source
and derivative callbacks still run in their original order. A single line
search checks each proposed update against the complete residual vector.

The same compiled graph can solve repeatedly with selected parameters fixed.
Use an exact built-in dict whose keys are the captured typed `Symbol` or
`Dummy` identities and whose values are finite reals:

```python
from sympy import Add, Dummy, Function, Symbol, compile_hybrid_residual_system

x, y = Symbol("x"), Symbol("y")
gain, offset = Symbol("gain"), Dummy("offset")

class LinearLaw(Function):
    nargs = 2

parameterized = compile_hybrid_residual_system(
    [Add(LinearLaw(x, gain, evaluate=False), y, -offset, evaluate=False), x - y],
    (gain, x, offset, y),              # Fixed coordinates need not be last.
    jacobian=[[x, gain, -1, 1], [0, 1, 0, -1]],
    callbacks={LinearLaw: lambda value, coefficient: coefficient * value},
)
first = parameterized.solve([0, 0], parameters={gain: 2, offset: 6})
second = parameterized.solve([0, 0], parameters={offset: 12, gain: 3})
assert all(abs(float(first[i, 0]) - 2) < 1e-10 for i in range(2))
assert all(abs(float(second[i, 0]) - 3) < 1e-10 for i in range(2))
```

Here positions 0 and 2 are fixed, while the initial vector and returned column
Matrix follow the remaining coordinates `(x, y)` in original order. Mapping
order does not affect coordinate order. Parameter values are captured before
callbacks run; changing the caller's dict during a solve does not change that
request. At least one unknown must remain, and the existing square or
overdetermined solve requirements apply to those unknowns.

Every residual evaluation retains the complete original source. When a Jacobian
is requested, all original derivative columns run before selecting the unknown
columns, including fixed-parameter domains and callbacks. The existing exact
zero binary64 residual exit can precede derivative evaluation. The supplied
Jacobian and returned roots remain approximate, without derivative proofs or
root certificates; the same session and budget span each complete solve.

Exact built-in `Piecewise` expressions can retain custom callback branches and
conditions. The hybrid compiler evaluates conditions in stored order, preserves
short-circuit `And`/`Or`/`Not` behavior, and executes only the selected branch.
An inactive callback or invalid numerical domain is never evaluated. Use held
`Add`/`Mul`/`Pow` when composing an opaque Piecewise with other expressions;
closed native algorithms continue to require a closed source.

```python
from sympy import Piecewise, compile_numeric_hybrid

law = compile_numeric_hybrid(
    x,
    Piecewise((ConstitutiveLaw(x, evaluate=False), x > 0),
              (0, True), evaluate=False),
    callbacks={ConstitutiveLaw: lambda value: value*value},
)
assert law(3) == 9.0
assert law(-3) == 0.0            # The callback is not invoked.
```

Every branch is checked during capture, including unreachable branches; this
does not execute its callbacks. Missing matches raise an error. Solver trials
may backtrack after a native domain failure only if the trial has not executed
a callback; a failure after an effect remains terminal.

Sum, product, power, and supported built-in chain rules compose
around retained applications. An unknown custom derivative stays a formal
`Derivative` of the original object; unresolved custom compositions do not yet
expand into every upstream `Subs` representation.

Sparse snapshots use `ImmutableSparseMatrix`; subsequent changes to the source
or a mutable copy do not change the captured cells. Stored-coordinate algebra,
transpose, and Jacobian construction preserve sparse storage. Numerical APIs
still apply their bounded output limits before materializing result arrays.
Closed native matrix algorithms continue to refuse opaque cells. Immutable
dense and sparse snapshots use a common coordinate hash for equal values; this
is an internal consistency contract, not a claim of exact upstream hash parity.

Retained applications also participate in exact replacement, bounded algebraic
substitution, arithmetic expansion, and conservative simplification. Polynomial
and rational transformations can use the existing native algorithms while
keeping the actual application objects:

```python
from sympy import cancel, expand, factor, factor_list, together

law = ConstitutiveLaw(x)
expanded = expand((law + 1)**2)             # law**2 + 2*law + 1
factored = factor(law**2 - 1)               # (law - 1)*(law + 1)
scale, factors = factor_list(law**2 - 1)    # (1, [(law - 1, 1), (law + 1, 1)])
reduced = cancel((law**2 - 1)/(law + 1))     # law - 1
combined = together(1/law + 1/(law + 1))    # (2*law + 1)/(law*(law + 1))
assert (x + 1).xreplace({x: law}) == law + 1
```

Function applications become formal generators only inside one transformation;
the returned graph contains the original objects. Exact coefficient checks
validate factor products and division reconstruction before publication. The
bounded polynomial lane admits rational coefficients, up to eight generators,
degree 32, 4096 terms and 4096-bit coefficients, with additional work and native
algorithm limits. Explicit generators must be independent of any remaining
function coefficients. Noninteger powers, custom factor hooks, and deep or
`fraction=False` transformation by `together` refuse in this lane. These APIs do
not issue a portable proof for arbitrary Python functions or preserve the
number of later numerical callback occurrences across algebraic rewrites.

Native admission also checks that built-in function classes and their relevant
implementations still match their captured capabilities. Changing a built-in
hook revokes new closed compilation of affected expressions; restoring it
permits admission again. Existing immutable programs keep their captured native
semantics. Changing inherited Function equality, hashing or commutativity
prevents arithmetic from merging applications under an obsolete identity rule.
These checks are process-local contracts, not a sandbox for arbitrary changes
to Python module globals.

Opaque expressions have no usable native mirror. Closed numerical compilers,
verified native algorithms, and unsupported matrix algorithms refuse them.
Explicit custom commutativity or equality/hash protocols require their own
supported algebra. Arithmetic graphs and formal differentiation are bounded; arbitrary non-cooperative
Python hooks retain the existing supervised-boundary limitations.

## Rectangular exact LU decomposition (development API)

`LUdecomposition()` supports square, tall, wide, singular, and empty matrices
over exact rational and Gaussian-rational entries. Dense and sparse mutable
and immutable matrices preserve their factor classes. Its third return value
is the ordered row-swap list used by the SymPy interface:

```python
from sympy import I, Matrix, SparseMatrix

A = SparseMatrix([[0, I], [1, 0], [2, 3]])
L, U, swaps = A.LUdecomposition(rankcheck=True)
assert L.shape == (3, 3) and U.shape == (3, 2)
assert swaps == [[0, 1]]

# The native convenience alias retains its permutation-matrix contract.
P, L, U = A.lu()
assert L*U == P*A
```

The native generator proposes factors, swaps, and pivot columns. An independent
reference pass reads the original entries, reconstructs the permutation from
the swaps, checks `P*A = L*U`, and establishes unit lower-triangular `L` and the
complete echelon structure of `U`. Skipped zero columns and dependent rows do
not invent pivots. `rankcheck=True` rejects rank below the smaller input axis;
zero-area matrices have their full possible rank of zero.

The checked complex and rectangular lane admits at most 32 rows and columns,
4096-bit rational components, and the existing cumulative Gaussian work and
allocation limits. Defined held inputs retain their original source checks;
hidden poles, source mutation, and exhausted requests cannot publish factors.
Custom pivot callbacks require a separate supervised override lane. Existing
standalone literal-rational square calls retain their larger native envelope
when `rankcheck` is false. These are development APIs with same-crate reference
checks; no compatibility profile is certified by this addition.

## Formal matrix inverses (development API)

Square `MatrixSymbol` expressions support `Inverse`, `.I`, `.inverse()`,
`.inv()` and negative integer powers. Products reverse matrix-factor order
under inversion, adjacent inverse pairs cancel, and transpose preserves the
noncommutative order. Held `MatPow(A, -1)` remains a `MatPow` until evaluated;
`Inverse(A)` retains its public class and reconstruction arguments.

```python
from sympy import Identity, Matrix, MatrixSymbol

A, B = MatrixSymbol("A", 2, 2), MatrixSymbol("B", 2, 2)
assert (A*B).I == B.I*A.I
assert A*A.I == Identity(2)
assert A.I.T == A.T.I
values = Matrix([[1, 2], [3, 4]])
assert (A**-2).subs(A, values).doit() == values**-2
```

Substitution into an inverse or negative power reaches the existing exact
explicit-matrix algorithms. Symbolic inverse entries and `as_explicit()` use
a bounded cofactor expansion with a division-free determinant; they do not
choose an unproved nonzero symbolic pivot. Expansion requires a concrete
dimension of at most eight and sufficient operation budget. Symbolic
dimensions retain indexed expressions. A square product with rectangular
factors keeps its formal inverse instead of inverting each factor.

Formal constructor simplifications follow the pinned SymPy behavior and do
not certify invertibility. Evaluating or materializing a retained explicit
singular inverse raises `NonInvertibleMatrixError`. Source snapshots, original
class checks and cumulative expansion limits remain in force; this does not
complete the broader symbolic-matrix compatibility profile.

## Exact integer matrix powers (development API)

Dense and sparse mutable and immutable matrices support checked integer powers
over exact Gaussian-rational entries. Negative powers use a verified two-sided
inverse; zero powers still admit every original source cell before returning
the identity:

```python
from sympy import I, Integer, SparseMatrix

A = SparseMatrix([[1, I], [0, 1]])
assert A**7 == SparseMatrix([[1, 7*I], [0, 1]])
assert A**-3 == SparseMatrix([[1, -3*I], [0, 1]])
assert A**Integer(0) == SparseMatrix.eye(2)
assert A**1 is A
```

The checked lane admits built-in Python integers and literal SymPy integers
in the signed 64-bit range, with at most 32 rows and columns, 4096-bit
input/output rational components and 8192-bit intermediate components. One
cumulative native allowance covers admission, inversion, generation, independent
replay and publication: 20 million charged steps and 256 MiB of logical
allocation. An active supervised callback request also spans source/exponent
capture and public result construction. Exhaustion, cancellation, source
mutation, hidden poles and noninvertible negative powers refuse without
returning a partial matrix.

Generation and verification use opposite binary-exponent scan directions and
different matrix multiplication loops. Sparse sources enter a bounded dense
native view only after admission, then return their original sparse class;
this lane does not provide powers of large sparse matrices. Standalone dense
symbolic powers and the existing large literal-rational route remain separately
selected. Fractional powers and arbitrary exponent coercion hooks are outside
this integer API. No portable matrix-power certificate is exported.

## Exact Hermitian LDL and Cholesky (development API)

Dense and sparse matrices with rational real and imaginary components support
positive-definite Hermitian factorization. `LDLdecomposition()` returns unit
lower-triangular `L` and positive diagonal `D` with `A=L*D*L.H`; `cholesky()`
returns the lower-triangular factor with positive real diagonal. Both preserve
the input's dense/sparse and mutable/immutable class:

```python
from sympy import I, SparseMatrix

A = SparseMatrix([[2, 2 - 2*I], [2 + 2*I, 7]])
L, D = A.LDLdecomposition()
assert L == SparseMatrix([[1, 0], [1 + I, 1]])
assert D == SparseMatrix([[2, 0], [0, 3]])
C = A.cholesky()
# C = [[sqrt(2), 0], [(1 + I)*sqrt(2), sqrt(3)]]; C*C.H reconstructs A.
```

The native checker verifies the original matrix, every reconstruction
coefficient, positive pivots, and each Cholesky square-root branch. The checked
lane admits dimension 32 and 4096-bit rational components, subject to cumulative
work and storage limits. Non-Hermitian, singular, and indefinite inputs refuse
in this lane. Empty matrices retain their shapes.

Standalone dense `hermitian=False` calls retain their established transpose
factorization route; the sparse checked route requires `hermitian=True`.
These features remain `implemented_uncertified`; compatibility-profile gates
remain open.

### LDL and Cholesky system solves

`LDLsolve(B)` and `cholesky_solve(B)` solve full-column-rank square or tall
systems over exact rational real and imaginary components. For a tall system
they return the unique Hermitian least-squares solution, even when the original
equations are inconsistent. Dense and sparse, mutable and immutable coefficient
matrices all preserve their own class in the result, independently of the RHS
class; multiple RHS columns are supported.

```python
from sympy import I, Matrix, Rational, SparseMatrix

A = SparseMatrix([[1], [2*I]])
B = Matrix([1, 0])
assert A.LDLsolve(B) == SparseMatrix([[Rational(1, 5)]])
assert A.cholesky_solve(B) == SparseMatrix([[Rational(1, 5)]])
```

These solve methods use the existing independent original-source rank and
normal-residual checks. Square coefficients can be indefinite or
non-Hermitian; the positive-definite factorization restriction above applies
to the factor-returning APIs. Underdetermined and rank-deficient systems
refuse, including a deficient system with zero RHS columns. Closed complex
sources and active callback requests use the bounded 32-axis Q(i) lane with
cumulative work, source-owner and cancellation checks. Standalone literal
rational sparse systems retain their sparse checker and larger envelope.

## Exact complex determinants through checked LU (development API)

Dense and sparse `det()` now use checked LU for closed Gaussian-rational
matrices through dimension32, removing the previous dimension8 cofactor
expansion restriction for this exact domain:

```python
from sympy import I, eye

A = (1 + I)*eye(9)
assert A.det() == 16 + 16*I
```

The determinant follows from the independently checked permutation and unit
lower-triangular factors: the signed product of `U`'s diagonal entries.
Rank deficiency yields zero only after complete original-source admission and
the reconstruction check. The empty determinant is one. Original source,
factor generation, checking, multiplication, and scalar publication share the
same cumulative work ledger. The checker uses exact permutation row selection
and skips zero products only after all original and candidate entries have
been admitted; it still checks every reconstruction coefficient.

Standalone literal-rational inputs retain the existing fraction-free Bareiss
path, and symbolic inputs retain the bounded symbolic path. A defined held
singleton determinant retains its original Python cell after native checking.
The checked Q(i) path keeps the 32-axis, 4096-bit component, 20-million-step,
and 256-MiB charged-storage limits; it does not imply that every input within
the dimension limit fits the arithmetic-growth budget.

## Exact complex QR decomposition (development API)

Dense and sparse `Matrix.QRdecomposition()` and their `qr()` aliases admit
bounded exact Gaussian-rational entries: rational real and imaginary
components, including defined held expressions in that domain. Mutable and
immutable factors preserve the source matrix class.

```python
from sympy import I, Matrix

A = Matrix([[1, 1 + I], [I, 2]])
Q, R = A.QRdecomposition()
# Exact factors satisfy A = Q*R and Q.H*Q = eye(2).
```

`SparseMatrix` and `ImmutableSparseMatrix` use the same checked factorization.
Their original stored coordinates and retained scalar owners are admitted
before forming a bounded dense native view; both returned factors are sparse.
For example, `SparseMatrix([[1], [I]]).QRdecomposition()` returns the normalized
column `[[sqrt(2)/2], [I*sqrt(2)/2]]` and `[[sqrt(2)]]`. This route supports at
most 32 rows and columns, including rational sparse inputs; it makes no sparse
scaling claim. Source conversion and sparse publication share the active
request and are checked for replacement, mutation and cancellation.

The complex route uses the Hermitian inner product. In particular, the nonzero
column `Matrix([1, I])` has squared norm 2 and is retained. Tall, wide and
rank-deficient sources return thin factors with one basis column per independent
source column; zero and dependent columns remain represented in `R`. Empty
and rank-zero inputs preserve their original row and column dimensions.

A native proposal is checked against the complete original source by exact
reconstruction, the full Hermitian Gram matrix and an ordered unit pivot minor.
A separate positive-scalar checker validates every normalization scale by exact
squaring. These synchronous checks provide same-crate reference evidence;
they do not export a portable proof-kernel certificate or certify a compatibility
profile.

Source interpretation, factor generation, checking and normalized publication
share cumulative resource limits and the active supervised callback request.
The complex lane admits at most 32 rows and columns and 4096-bit original
and unnormalized rational components. Normalized expressions have separate
finite-grammar and coefficient-size checks. An intrinsic 20-million-step and
256-MiB logical allocation envelope applies throughout; conservative charges
can refuse an otherwise valid input before normalization completes. Excessive intermediate growth, cancellation, undefined
original cells and unsupported symbolic or floating inputs fail explicitly.
Retained Python source mutations cannot publish stale factors. Actual-extension
and native regression suites cover these contracts; execution status is recorded
in `artifacts/audit/2026-11-22-complex-qr-progress.json`.

### Hermitian Gram-Schmidt

`GramSchmidt(vectors, orthonormal=False)` uses conjugate-first Hermitian
projections and keeps intermediate vectors unnormalized until all projections
finish. Nonzero complex columns such as `Matrix([1, I])` are retained;
proved zero or dependent inputs raise `ValueError`.

```python
from sympy import GramSchmidt, I, Matrix

basis = GramSchmidt([Matrix([1, I]), Matrix([1, -I])], orthonormal=True)
```

Symbolic and floating-point inputs remain supported. Undecided symbolic norms
and source-domain conditions remain formal, without a generic rank certificate.
Known undefined original entries are rejected before simplification.
Matrix inputs flatten column by column, the first input selects row or column
output orientation, and results are fresh mutable dense matrices. Different
vector lengths raise `ShapeError`. The new focused suite contains 21 tests;
actual-extension execution remains subject to the build limitations recorded in
`artifacts/audit/2026-11-22-gram-schmidt-progress.json`.

## Exact integer linear algebra (development API)

The bounded integer lane computes Smith forms and complete integer solutions
with independent proof-kernel acceptance:

```python
from sympy import Matrix
from sympy.matrices.normalforms import smith_normal_form

assert smith_normal_form(Matrix([[4, 6], [3, 9]])) == Matrix([[1, 0], [0, 18]])

A = Matrix([[2, 4]])
P, K = A.solve_integer(Matrix([[6]]))
assert P == Matrix([[3], [0]])
assert K == Matrix([[-2], [1]])
# Every integer solution is P + K*T, with an arbitrary integer parameter T.
assert A.solve_integer(Matrix([[1]])) is None
```

`A.smith_normal_decomposition()` returns `(D, U, V)` with `D = U*A*V`.
Acceptance proves both transformations have integer inverses and that the
positive invariant factors divide their successors. Integer solving checks
divisibility in the transformed right-hand side and returns a complete primitive
kernel, or checked inconsistency. Multiple RHS columns and all four built-in
dense/sparse mutable/immutable classes are supported; decomposition and solve
outputs preserve the coefficient matrix's class.

Each dimension is bounded by 64 and original coefficients by 4096 bits, with
separate cumulative generation and verification limits. These bounds may still
refuse difficult inputs. See [integer normal forms and systems](docs/INTEGER_NORMAL_FORMS.md)
for the exact contracts, examples, failure semantics, and retained evidence.
The broad WS10/WS19 and compatibility-profile gates remain open.

### Modular linear systems

Native Rust `Matrix` and `SparseMatrix` provide `solve_mod(rhs, modulus)` for
complete finite solution families of `A*X = B (mod m)`, including rectangular
systems, composite moduli and multiple right-hand sides:

```rust
use fsym_core::{BigInt, Expr};
use fsym_matrices::Matrix;

let a = Matrix::new(1, 1, vec![Expr::from_i64(2)]).unwrap();
let b = Matrix::new(1, 1, vec![Expr::from_i64(2)]).unwrap();
let solution = a.solve_mod(&b, &BigInt::from(6)).unwrap();
assert!(solution.is_consistent());
assert!(!solution.is_unique());
assert_eq!(solution.periods().unwrap(), &[BigInt::from(2)]);
// P = [1], K = [3]: x = 1 + 3*T (mod 6), with T in {0, 1}.
```

The independently checked result exposes `particular()`, `generators()` and
`periods()`. All solutions are `X = P + K*T (mod m)`, with each `T[i,j]`
independently ranging from zero through `periods[i] - 1`. Checked inconsistency
returns a receipt with `is_consistent() == false` and absent family fields.
The bounded native API admits moduli at least two, dimensions through 64 and
original entries/moduli through 4096 bits; separate cumulative generation and
verification budgets remain available through `metered_solve_mod`. The result
makes no field-rank claim over a composite residue ring. See the
[native implementation and validation record](artifacts/audit/2026-11-24-modular-linear-system-progress.json).

The FrankenSymPy Python extension exposes `A.solve_mod(B, m)` on `Matrix`,
`ImmutableDenseMatrix`, `SparseMatrix`, and `ImmutableSparseMatrix`, including
mixed dense/sparse operands. Both result matrices preserve A's exact built-in
class; the periods are a tuple of exact `Integer` values:

```python
from sympy import Matrix

P, K, periods = Matrix([[2]]).solve_mod(Matrix([[2]]), 6)
# P = Matrix([[1]]), K = Matrix([[3]]), periods = (Integer(2),)
# x = 1 + 3*T (mod 6), T in {0, 1}: exactly the residues 1 and 4.
```

The return value is `(P, K, periods)`, with independent bounded parameters for
every RHS column. `None` means independently checked inconsistency; nonunique
families are successful results. Unsupported domains, changed inputs,
exhausted work and cancellation raise instead of returning `None`. The same
64-axis and 4096-bit source/modulus bounds apply. Shared source-publication
checks also protect integer solves, modular inverses, and Smith/Hermite forms
against changes during ownership callbacks, scalar-class swaps, and error
printing. This is a native extension, not a SymPy compatibility-profile claim.
The [Python implementation and validation record](artifacts/audit/2026-11-24-python-modular-solve-progress.json)
distinguishes executed syntax checks from unexecuted native runtime tests.

## Exact complex dense linear solves (development API)

Dense `Matrix.solve()`, `LUsolve()` and `inv()` accept bounded exact complex
coefficients of the form `a + b*I`, with rational `a` and `b`. The result stays
exact, including imaginary pivots and multiple right-hand sides:

```python
from sympy import I, Matrix

A = Matrix([[I, 1], [0, 1]])
B = Matrix([[1 + I], [2]])
assert A.solve(B) == Matrix([[1 + I], [2]])
assert A.LUsolve(B) == Matrix([[1 + I], [2]])
assert A.inv() == Matrix([[-I, I], [0, 1]])
```

Consistent tall systems are supported when the solution is unique. A separate
exact checker reads the original coefficient matrix, right-hand side and
proposed result, then checks a left inverse `L*A == I`, the product `X == L*B`,
and the complete original residual `A*X == B`. This establishes both uniqueness
and existence; an inconsistent system cannot return its least-squares
projection. Inverse acceptance checks both multiplication orders.

Dense `solve()` and `inv()` preserve the coefficient matrix class. `LUsolve()`
retains the right-hand side's built-in dense or sparse class for both square
and rectangular systems. Existing literal-rational subclass operations retain their construction
hooks, with original sources checked again before publication. Held arithmetic
is admitted from its original expression graph, so hidden undefined children
cannot disappear through zero multiplication or cancellation.

The complex lane bounds every matrix axis by 32 and source/output rational
components by 4096 bits. Generation and independent checking share a cumulative
20-million-step, 256-MiB logical-allocation envelope; supervised callback
requests also consume their caller's ledger. Cancellation and resource failures
are terminal. Ordinary literal-rational calls retain their existing larger
bounds, and symbolic inverse selection retains its existing path.

This is synchronous in-process reference checking. It does not issue a new
portable certificate or reserve protected verifier resources, and the broad
matrix compatibility profile remains open.

## Exact systems with polynomial right-hand sides (development API)

`solve()` and `LUsolve()` accept polynomial right-hand sides when the coefficient
matrix has exact rational or Gaussian-rational entries. This includes nonlinear
polynomials, multiple variables, several RHS columns and consistent tall systems:

```python
from sympy import Matrix, SparseMatrix, symbols

x, y = symbols("x y")
A = Matrix([[1, 2], [0, 1]])
B = Matrix([[x**2 + 2*y, x*y + 2], [y, 1]])
X = A.LUsolve(B)
# X is Matrix([[x**2, x*y], [y, 1]]).

tall = SparseMatrix([[1, 0], [0, 1], [1, 1]])
rhs = Matrix([x**2, y, x**2 + y])
result = tall.LUsolve(rhs)
# result is Matrix([[x**2], [y]]).
```

The native solver operates on exact polynomial coefficient maps. A separate
coefficient-by-coefficient checker rereads the original sources and checks
`L*A == I`, `X == L*B` and `A*X == B`. A residual that vanishes at a few sampled
points is insufficient. These two unique-solution APIs refuse inconsistent
systems and systems without a unique solution.

`gauss_jordan_solve()` also handles rank-deficient coefficient matrices with
polynomial RHS data. It returns a complete affine family, with one independent
parameter per free coordinate and RHS column:

```python
from sympy import I, Matrix, symbols

t = symbols("t")
A = Matrix([[1, I], [2, 2*I]])
B = Matrix([t**2, 2*t**2])
X, parameters, free_columns = A.gauss_jordan_solve(B, freevar=True)
# free_columns == [1]; writing tau = parameters[0, 0],
# X is Matrix([[t**2 - I*tau], [tau]]).
```

The checker establishes invertible row equivalence, the full original
coefficient identities `A*P == B` and `A*K == 0`, and an identity block in the
kernel's free coordinates. Thus `X = P + K*T` includes every solution for every
assignment of the original source parameters. Generated `tau` names skip
original coordinate names, including coordinates retained in held expressions
whose coefficients cancel. All four built-in dense/sparse mutable/immutable
matrix classes retain the coefficient matrix's class for both returned matrices.

A nonzero constant consistency obstruction raises `ValueError` for a proved
inconsistency. A nonconstant obstruction raises `NotImplementedError`: for
example, `0 = t` can become consistent at `t = 0`, so a symbolic nonidentity
does not establish that every specialization has an empty solution set.

`linsolve((A, b), x, y, ...)` connects the same checked family to explicitly
supplied variables. It supports built-in dense/sparse mutable/immutable matrix
pairs, and one RHS supplied as either a column or row vector:

```python
from sympy import I, Matrix, linsolve, symbols

x, y, t = symbols("x y t")
A = Matrix([[I, 1], [2*I, 2]])
b = Matrix([[t**2, 2*t**2]])       # original row-vector RHS
family = linsolve((A, b), x, y)
# FiniteSet((-I*t**2 + I*y, y)); y is the actual supplied free Symbol.
```

The native renderer inserts the checked free-column coordinates directly into
the particular-plus-kernel family. It does not generate temporary parameters
and substitute Python expressions afterward. Original matrix owners, coordinate
containers, Symbol/Dummy declarations and RHS owners remain bound through
construction of the final `FiniteSet`. Row-vector interpretation occurs inside
the native generator and independent checker without invoking public transpose
methods. Same-spelling symbols with different typed identities remain distinct.

The supplied unknown identities must be disjoint from every original RHS
coordinate, including a coordinate hidden in a held term that later cancels.
Overlapping identities raise `NotImplementedError`; this bounded adapter does
not reinterpret an input parameter as an unknown. A checked constant
contradiction returns `EmptySet`, while parameter-dependent consistency
conditions raise `NotImplementedError`. Symbol assumptions remain part of
identity; this linear family does not impose additional inequality constraints
on its free coordinates.

This adapter requires a matrix pair and explicit ordered Symbol/Dummy variables.
It admits at most 32 unknowns with 4096 UTF-8 bytes per native coordinate name.
Its closed Python result lift retains the existing limit of 4096 nodes and
depth 64 per polynomial scalar. Both this lift and the native solve debit an
active cumulative request through final source and owner checks.

Both dense and sparse built-in matrix classes are supported. `LUsolve()` keeps
the RHS class. Dense `solve()` keeps the coefficient class; mutable sparse
`solve()` uses the RHS class, and immutable sparse `solve()` keeps its own class.
The existing sparse `solve()` restriction to square systems still applies;
use `LUsolve()` for consistent tall sparse systems. Sparse inputs are admitted
before a bounded dense view, so this polynomial lane makes no sparse scaling claim.

The polynomial lane admits at most 32 rows, unknowns and RHS columns, eight
typed symbol identities, total degree 64, 256 terms per cell and 16,384 terms
per matrix. Coefficients stay in Q(i), with 4096-bit input/output components
and bounded intermediate growth. The native solve shares its existing
20-million-step and 256-MiB logical-allocation envelope through generation,
reference checking and publication; active requests retain cumulative accounting.

Same-name symbols with different declarations and distinct Dummies remain
distinct coordinates. Original retained cells, symbol declarations, Dummy
identities and storage owners are checked through publication. Held symbolic
denominators, unresolved symbolic zeroth powers, undefined children, floating
inputs and noncommuting or infinite declared symbols are explicitly refused.
General symbolic coefficient matrices remain outside this slice. The result
is checked by an in-process reference algorithm;
it does not establish a portable proof certificate or close the matrix profile.

## Exact sparse linear algebra (development API)

### Sparse selection and block assembly

Sparse `row()`, `col()`, `extract()`, and two-dimensional slicing work from
stored coordinates. They preserve reversed, stepped and repeated selections
without scanning the implicit rectangle. Nonmutating `row_join()`,
`col_join()`, `row_insert()`, `col_insert()`, `hstack()` and `vstack()`
use the same sparse assembly path, so selected and assembled matrices can feed
the checked sparse solvers directly:

```python
from sympy import SparseMatrix

n = 600
A = SparseMatrix(n, n, {(i, i): 1 for i in range(n)})
B = SparseMatrix(n, 1, {(0, 0): 2, (n - 1, 0): 3})
augmented = SparseMatrix.hstack(A, B)

coefficients = augmented[:, :-1]
rhs = augmented[:, -1]
assert type(coefficients) is SparseMatrix
assert coefficients.LUsolve(rhs).todok() == B.todok()
```

Selections, joins and insertions retain the source sparse class and the
original held/custom scalar objects. Multi-input stacks follow the first
input's matrix class; a single-input stack returns that input unchanged.
Mixed sparse/dense assembly therefore stays sparse when the first input is
sparse. Native-only blocks remain native-only without reconstructing Python
function owners.

The output bound applies to stored entries, not the implicit matrix area;
assembly also bounds aggregate input work.
Repeated selections that exceed the stored-entry limit are refused before
building the result. Explicit selector lists and flat slices (which return
Python lists) are also bounded. Dense-first stacks still have to fit the
dense output limit. Effectful selectors and insertion positions are checked
against the original sources before publication.

### Checked sparse rank and linear solves

Exact rational sparse matrices now support checked `rank()`, `nullspace()` and
`columnspace()` without constructing a dense intermediate. This includes
rectangular and singular matrices whose implicit area exceeds the dense matrix
storage limit:

```python
from sympy import SparseMatrix

entries = {(i, i): 1 for i in range(600)}
entries[0, 600] = 2
A = SparseMatrix(600, 601, entries)

assert A.rank() == 600
basis = A.nullspace()
assert len(basis) == 1
assert basis[0].todok() == {(0, 0): -2, (600, 0): 1}
assert (A * basis[0]).nnz == 0
assert len(A.columnspace()) == 600
```

The native generator records invertible exact row operations. A separate
proof-kernel checker replays them using a different sparse representation and
checks the complete reduced form and rank. Nullspace publication also checks
the original matrix residuals and every free coordinate. Native Rust callers
can retain the source, witness and receipt through
`SparseMatrix::rref_checked_with_meters`, with separate generator and verifier
meters; ordinary metered methods use one cumulative ledger.

This lane admits up to 8192 rows or columns, 262144 stored entries, and 8192-bit
coefficient components, with additional limits on intermediate fill, arithmetic,
allocation and total basis output. Resource and cancellation refusals are
terminal. Opaque entries and custom zero/simplification callbacks do not enter
the exact rational lane. Mutable and immutable sparse nullspace/column-space
vectors retain their source class. For rational input, public `rref()` follows
the pinned SymPy behavior and returns a mutable dense **final result**; a result
whose area exceeds the dense storage limit is refused even when sparse rank and
nullspace remain available. These operations do not certify the full matrix
compatibility profile.

For consistent tall systems, `LUsolve()` uses checked sparse augmented row
reduction and independently checks the original `A*X == B` equations for every
right-hand side. It requires full column rank, including when the RHS has no
columns, and refuses inconsistent or nonunique systems. The result retains the
right-hand side's mutable/immutable and dense/sparse class:

```python
from sympy import ImmutableMatrix, SparseMatrix

A = SparseMatrix([[1, 0], [0, 1], [1, 1]])
B = ImmutableMatrix([[2, 7], [3, 8], [5, 15]])
X = A.LUsolve(B)
assert type(X) is ImmutableMatrix
assert X == ImmutableMatrix([[2, 7], [3, 8]])
```

The default public `SparseMatrix.solve()` keeps the pinned square-only contract;
use `LUsolve()` for this tall exact rational case. The augmented column count
and intermediate fill must fit the same sparse bounds. Both original matrices
are checked before and after native execution, and checked results are
published through original storage descriptors rather than replaceable Python
constructors.

### Exact complex sparse unique solves

Built-in sparse matrices also admit original-source exact Q(i) square
`solve()` and `inv()`, plus consistent tall `LUsolve()` systems. Rational
coefficients with a complex right-hand side use the same bounded checked
route:

```python
from sympy import I, Matrix, SparseMatrix

A = SparseMatrix([[1], [I]])
B = Matrix([[2 - I], [1 + 2*I]])
X = A.LUsolve(B)
assert X == Matrix([[2 - I]])
assert A*X == B
```

The native checker establishes a left inverse, the proposed solution and
every original equation. Inconsistent and rank-deficient systems refuse,
including empty right-hand sides that do not establish uniqueness. Sparse
`solve()` remains square-only. The complex route admits at most 32 rows and
columns and 4096-bit rational components, subject to existing intermediate
growth limits. Original sparse storage is checked before a bounded dense
native view is formed. Large literal-rational sparse solves retain the
separate sparse algorithm and its larger bounds.

Complex sparse `LUsolve()` preserves the RHS class. Complex square
`solve()` returns the RHS class for mutable sparse coefficients and immutable
sparse output for immutable sparse coefficients; `inv()` preserves the
coefficient class and checks both inverse identities. Source and scalar
mutation, replaced conversion interfaces, cumulative request exhaustion and
cancellation prevent publication. Symbolic inverse inputs retain their
existing separately selected symbolic path.

### Exact sparse least squares

`SparseMatrix.solve_least_squares(B)` also handles inconsistent tall rational
systems, minimizing the sum of squared residuals for each right-hand side.
Generation forms sparse normal equations; acceptance independently replays a
full-column-rank witness for the original coefficient matrix and checks the
original equations `A.T * (A * X - B) == 0` exactly. The coefficient matrix,
normal matrix and residual checking remain sparse.

```python
from sympy import Matrix, Rational, SparseMatrix

A = SparseMatrix([[1, 0], [0, 1], [1, 1]])
B = Matrix([[1], [2], [4]])
X = A.solve_least_squares(B)
assert X == Matrix([[Rational(4, 3)], [Rational(7, 3)]])
```

The public default is `method="LDL"`; `"CH"` uses the same checked exact
rational lane. Full column rank is required even for an empty right-hand side.
Underdetermined or rank-deficient systems and unsupported methods refuse
explicitly in this unique-solution lane. Mutable sparse coefficients preserve the RHS matrix
class; immutable sparse coefficients return an immutable sparse result.
Sparse fill, coefficient growth, cumulative work and allocation limits remain
enforced through generation and verification.

Native callers can retain `VerifiedSparseLeastSquares`, including its original
RHS and source-bound rank evidence, or use separate
`generate_sparse_least_squares_candidate` and
`verify_sparse_least_squares_candidate` calls with separate meters. The combined
least-squares result is immutable in-process evidence; its rank witness uses
the existing portable RREF checker.

### Sparse complex pseudoinverses and least-squares families

Sparse matrices with exact Gaussian-rational entries also support `pinv()`,
`pinv_solve()` and `solve_least_squares()`. These operations admit the complete
original sources before using the existing bounded complex matrix checker.
That lane supports at most 32 rows and columns and converts admitted sparse
inputs to a dense native view; it makes no large-sparse scaling claim. Literal
rational sources retain the separate sparse algorithms described above.

```python
from sympy import I, Matrix, Rational, SparseMatrix, zeros

A = SparseMatrix([[1], [2*I]])
X = A.solve_least_squares(Matrix([1, 0]))
assert X == Matrix([[Rational(1, 5)]])
assert A.H * (A * X - Matrix([1, 0])) == zeros(1, 1)

B = SparseMatrix([[1, I]])
assert B.pinv() == SparseMatrix([[Rational(1, 2)], [-I/2]])
minimum = B.pinv_solve(Matrix([1]), zeros(2, 1))
assert minimum == Matrix([[Rational(1, 2)], [-I/2]])
family = B.pinv_solve(Matrix([1]))  # minimum + checked kernel projector * W
```

The native checker verifies all four Hermitian Penrose identities for a
pseudoinverse. Complete least-squares families retain the independently checked
minimum-norm particular and full kernel projector, including deficient-rank
systems. Omitting the parameter matrix creates fresh typed parameters; an exact
zero parameter matrix selects the minimum-norm result. Complex `pinv()` retains
the original sparse class, and family results follow the existing matrix-class
promotion rules.

For complex coefficients, `CH` and `LDL` use Hermitian normal equations. This
corrects the pinned upstream sparse transpose-only result on cases such as the
first example; that deliberate mathematical correction is not an upstream
compatibility claim. `method="PINV"` exposes the complete family as a local
extension. Original hidden poles, changed sources, unsupported scalar hooks,
budget exhaustion and cancellation refuse without publishing a result.

### Exact complex row reduction and affine systems

Dense and sparse matrices with closed exact Gaussian-rational entries now
support checked `rref()`, `rank()`, `nullspace()` and complete
`gauss_jordan_solve()` families. Rational real and imaginary parts stay exact,
including tiny nonzero imaginary pivots. Multiple right-hand sides share one
reduction; an inconsistent column rejects the entire solve.

```python
from sympy import I, Matrix

A = Matrix([[I, 1, 0], [2*I, 2, 0]])
reduced, pivots = A.rref()
assert reduced == Matrix([[1, -I, 0], [0, 0, 0]])
assert pivots == (0,) and A.rank() == 1
assert A.nullspace() == [Matrix([I, 1, 0]), Matrix([0, 0, 1])]

solution, parameters, free = A.gauss_jordan_solve(Matrix([1, 2]), freevar=True)
assert free == [1, 2] and parameters.shape == (2, 1)
# Every solution is [-I + I*tau0, tau0, tau1].T.
```

An independent exact checker verifies the row transform and both inverse
products, canonical pivot columns, original residuals and the identity block
on free coordinates. A residual-only check cannot substitute for this
completeness evidence. Native callers can retain untrusted
`GaussianRrefCandidate` / `GaussianAffineCandidate` values for independent
verification, or accepted `VerifiedGaussianAffineSolution` parts.

Complex results preserve the coefficient matrix's dense/sparse and
mutable/immutable class, including every basis vector and parameter matrix.
The established literal-rational sparse RREF still returns a mutable dense
matrix. Ordinary symbolic/Float reduction keeps its existing path; admitted
exact errors never trigger a fallback. Custom complex subclasses and
zero-testing callbacks require a supervised override lane.

The complex path bounds rows, unknown columns and RHS columns separately at
32, with 4096-bit rational components and the existing cumulative work/storage
limits. Original held poles remain errors even behind zero multiplication or
zeroth powers. Active callback cancellation and budgets cover source admission,
elimination, checking, rendering and publication. These are bounded implemented
development operations; they do not close a compatibility profile.

### Singular-value shape and exact ordering

`singular_values()` includes one entry per column, padding the smaller Gram
spectrum with the missing zero singular values for wide matrices. For example,
`Matrix([[1, 0]]).singular_values()` returns `[1, 0]`, and its
`condition_number()` is `zoo`. Rational Gram eigenvalues are ordered exactly
before square roots, avoiding binary64 ties and overflow while preserving
the existing checked algebraic-root ordering. Empty matrices have condition
number zero; nonempty all-zero matrices yield `nan`. Spectrum-list size stays
within the existing matrix entry limit, including sparse zero-area inputs.

### Complete exact affine solution families

For literal rational entries, dense and sparse `gauss_jordan_solve()` use one
checked sparse elimination for all right-hand sides. Consistent singular and underdetermined systems
return the complete family of solutions, including every free variable.
The solution and parameter matrices retain the coefficient matrix's
mutable/immutable and dense/sparse class:

```python
from sympy import Matrix, SparseMatrix

A = SparseMatrix([[1, 2, 0], [2, 4, 0]])
B = Matrix([[3, 5], [6, 10]])
solution, parameters, free_columns = A.gauss_jordan_solve(B, freevar=True)

assert type(solution) is SparseMatrix
assert type(parameters) is SparseMatrix
assert parameters.shape == (2, 2)
assert free_columns == [1, 2]
# parameters = [[tau0, tau1], [tau2, tau3]]
# solution = [[3 - 2*tau0, 5 - 2*tau1],
#             [tau0,       tau1],
#             [tau2,       tau3]]
```

Native Rust callers can retain the verified rational parts through
`SparseMatrix::solve_affine()`: a particular solution `P`, a complete
nullspace basis `N`, and ascending free-column indices. Every solution is
`X = P + N*T`, with one parameter per free variable and RHS column.
A dependency-separated proof-kernel checker replays the augmented row
operations and independently checks the original `A*P == B`, `A*N == 0`,
rank, and free-coordinate identities. Inconsistent systems have a checked
contradiction; the public method raises `ValueError`.

The native parameter renderer constructs plain `tau0`, `tau1`, ... symbols
in row-major parameter order under the same cumulative work ledger. Source
admission, generation, verification, lifting and publication stay bounded.
Python validates the original source snapshots and canonical parameter
identities and publishes results through captured storage descriptors.
Neither replaceable constructors nor Python scalar arithmetic build the
accepted solution.

This exact rational lane replaces the old dense affine method's 128-dimension
restriction; dense input and final output still obey the dense storage limit.
Sparse elimination does not expand the implicit dense area. The augmented
system has at most 8192 rows and 8192 columns. Symbolic rendering allows at
most 262144 parameters, one million pre-combination terms, and 262144 stored
entries across the solution and parameter matrices together; coefficient,
fill, work and allocation limits can refuse earlier. Resource or cancellation
errors remain terminal.

`freevar` must be an actual `bool`. The Python method retains its explicit
refusal of zero RHS columns when unknowns remain; native `solve_affine()`
also represents that empty matrix equation and its coefficient kernel.
Symbolic coefficients, approximate values, custom matrix subclasses and
custom arithmetic hooks are outside this lane. The
[native execution record](artifacts/audit/2026-11-10-sparse-affine-native-validation.json)
records 73 passing sparse native tests at `f22cc5a`, including all 18
complete-family verifier tests and 14 native affine tests that were previously
pending. Actual Python execution of the new affine extension remains pending;
the earlier 174 passing source-scoped cases predate that feature. These
bounded results do not certify a full compatibility profile.

### Sparse top-level linear systems

Exact rational matrix inputs to `linsolve()` and `solve_linear_system()` now
use the checked sparse affine engine. Both `(A, b)` pairs and augmented
`[A | b]` matrices retain sparse storage through solving; the pair route no
longer converts `A` to a dense matrix or assembles a dense augmented matrix.
The former 128-row/variable restriction is replaced by the same sparse
dimension, fill, coefficient and work bounds.

```python
from sympy import Dummy, ImmutableMatrix, SparseMatrix, Symbol, linsolve
from sympy import solve_linear_system

x = Symbol("x", real=True)
y, z = Dummy("free"), Dummy("free")
A = SparseMatrix([[1, 2, 3], [2, 4, 6]])
b = ImmutableMatrix([1, 2])

answer = next(iter(linsolve((A, b), x, y, z)))
assert answer[1] is y
assert answer[2] is z
# answer is the complete family (1 - 2*y - 3*z, y, z).

augmented = SparseMatrix([[1, 2, 3, 1], [2, 4, 6, 2]])
assignments = solve_linear_system(augmented, x, y, z)
# assignments contains the pivot assignment for x; y and z stay free.
```

The native renderer retains the exact supplied free-coordinate identities,
including assumptions and distinct same-name `Dummy` objects. Valid
reconstructed `Dummy` copies remain the caller-owned free coordinates without
replacing the existing registry owner. Omitting coordinates selects canonical
`tau0`, `tau1`, ... parameters. Native pair and augmented entry points admit
the entire ordered coordinate list, including pivot or otherwise unused
coordinates, before solving.

The public matrix routes accept the four built-in dense/sparse,
mutable/immutable matrix classes. They support a single RHS, including the
existing row-vector RHS convention. `linsolve()` returns a `FiniteSet` of one
symbolic tuple, or `EmptySet` for inconsistency; `solve_linear_system()`
returns pivot assignments only, or `None` for inconsistency. Original matrix
storage, typed coordinates, scalar/result interfaces and parameter ownership
are checked around native work and publication. Accepted exact families are
lifted without Python scalar arithmetic or replaceable constructors.

The augmented system remains bounded by 8192 rows and 8192 columns, with
additional stored-entry, output, coefficient and cumulative resource limits.
Supplied coordinate names are limited to 4096 UTF-8 bytes each and one MiB in
total. Exact duplicate coordinates, nonsymbol coordinates and unsupported
custom classes refuse explicitly. Sparse storage does not remove the final
tuple/set output limits.

Equation-list coefficient extraction retains its existing implementation.
The existing generic symbolic-coefficient route remains available when exact
rational admission declines before native solving; an error after entering
the exact engine is terminal. This does not add generic symbolic-parameter
completeness or a compatibility-profile certification.
[The integration record](artifacts/audit/2026-11-10-sparse-linear-system-integration.json)
separates the executed earlier native baseline from the new named-coordinate
and public regression suites, whose execution remains pending after executor
loss.

## Exact algebraic minimal polynomials (development API)

`minpoly()` and `minimal_polynomial()` accept rational constants, rational
square roots, `I`, sums, products, integer powers and reciprocals in an exact
multiquadratic field over QQ. Dependent square classes are reduced exactly,
including the principal-root phases of negative radicands. The multiplication
operator is passed to the native matrix minimal-polynomial checker, which
checks annihilation and the independence of all lower powers.

```python
from sympy import I, Rational, minpoly, sqrt, symbols

x = symbols("x")
assert minpoly(Rational(2, 3), x) == 3*x - 2
assert minpoly(sqrt(2) + sqrt(3), x) == x**4 - 10*x**2 + 1
assert minpoly(1/(sqrt(2) + sqrt(3)), x) == x**4 - 10*x**2 + 1
assert minpoly(sqrt(2) + I, x) == x**4 - 2*x**2 + 9
```

The default result is a primitive polynomial expression with positive leading
coefficient. `polys=True` returns a `Poly` for an explicit typed generator, or
a `PurePoly` with a fresh `Dummy` when the generator is omitted. Generator
identity and assumptions are retained. Both Boolean `compose` options use the
same checked field algorithm for multiquadratic inputs; the supported domain
forms are `None` and `"QQ"`.

This lane admits four independent square classes, giving degree at most 16,
with bounded source size, integer powers, coefficient height and total work.
Original held operands are checked before algebraic cancellation, including
undefined denominators under zero products or zero powers. Irrational nested
radicals, approximate inputs and custom scalar hooks refuse explicitly.

Rational expressions in one selected `CRootOf` are also supported through
degree 16. This includes reciprocals and integer powers, real or complex root
indices, and cases where the result has smaller degree than the defining
field:

```python
from sympy import CRootOf, minpoly, symbols

t, z = symbols("t z")
alpha = CRootOf(t**3 - t - 1, 0)
assert minpoly(alpha + 1, z) == z**3 - 3*z**2 + 2*z - 1
assert minpoly(1/(alpha - 1), z) == z**3 - 2*z**2 - 3*z - 1
assert minpoly(alpha**3 - alpha, z) == z - 1
```

The defining polynomial needs a separately checked irreducibility witness.
Exact arithmetic then runs in its quotient field, with extended Euclid for
reciprocals and the native multiplication-operator checker for minimality.
Equivalent definitions with renamed bound generators or scaled coefficients
reuse the checked field. Distinct selected roots, mixed root/radical
extensions, and irreducible polynomials without an available modular witness
refuse. Indexed-root inputs require the default `compose=True`;
`compose=False` raises `NotAlgebraic`, as in the pinned SymPy behavior.
Source size, degree, coefficient height and work remain bounded. These are
implemented exact arithmetic slices; the broad number-field and compatibility
profiles remain open.

## Exact polynomial coefficient queries (development API)

`Poly` and `PurePoly` expose exact QQ/ZZ coefficient maps through `terms`,
`monoms`, `coeffs`, `LC`, `EC`, `TC`, `nth`, and `coeff_monomial`.
Ordered queries accept `lex`, `grlex`, and `grevlex` in the declared generator
order. Unused axes and typed Symbol/Dummy identities remain part of the ring.

```python
from sympy import Poly, symbols
x, y = symbols("x y")
p = Poly(2*x**2*y + 3*x*y**4 + 5*y + 7, x, y, domain="QQ")
assert p.coeffs() == [2, 3, 5, 7]
assert p.LC(order="grlex") == 3
assert p.nth(2, 1) == p.coeff_monomial(x**2*y) == 2
assert p.coeff_monomial((2, 2)) == 0
```

`TC()` is the constant coefficient; `EC(order=...)` is the coefficient of
the last nonzero ordered term. Zero polynomials retain `coeffs() == [0]`.
`all_coeffs()` includes missing univariate coefficients and refuses multivariate
input. The checked map admits up to eight generators, 4096 terms, total degree
256, 4096-bit coefficients, and original sources of 4096 nodes/depth 64.
Declared ZZ rejects fractional coefficients. Original source admission and
independent coefficient replay precede extraction; budget/cancellation failures
are terminal and active callback requests share native work cumulatively.
Existing prime-field and generic/parameter coefficient surfaces retain their
separate dispatch and rendering; they do not acquire the QQ/ZZ map's checks.

## Exact partial polynomial evaluation (development API)

`Poly.eval` and `PurePoly.eval` perform checked exact partial evaluation over
`ZZ` and `QQ`. A partial result keeps its polynomial class, coefficient domain
and remaining typed generators in their original order, including unused
generators of a zero or constant result. Assigning every generator returns an
exact scalar:

```python
from sympy import Poly, QQ, Rational, symbols

x, y = symbols("x y")
polynomial = Poly(x*y + x + y, x, y, domain=QQ)
assert polynomial.eval(2) == Poly(3*y + 2, y, domain=QQ)
assert polynomial.eval(y, 3) == Poly(4*x + 3, x, domain=QQ)
assert polynomial.eval([2, 3]) == 11
assert polynomial.eval({x: 2, y: 3}) == 11
assert polynomial.eval({}) is polynomial

promoted = Poly(x*y, x, y, domain="ZZ").eval(Rational(1, 2))
assert promoted == Poly(y/2, y, domain=QQ)
```

The API also accepts positive or negative coordinate indices. Indices in an
ordered mapping refer to the generators still present after earlier entries.
Fractional assignments promote `ZZ` to `QQ`; `auto=False` refuses that
promotion. The complete original source and all values are admitted even
when an assignment later makes the result zero.

The native generator projects sparse monomials, while a separate verifier
reconstructs every resulting coefficient by repeated multiplication and
checks the remaining ring. Native requests have cumulative generation and
verification meters, cancellation checkpoints and bounded input sizes.
Existing scalar symbolic and floating-point substitutions retain their
preselected shell behavior; they do not receive this exact coefficient-map
verification. An exact-lane failure never retries through that shell route.

---

## Prime-field polynomials (development API)

The Python shell exposes checked sparse polynomial arithmetic over `GF(p)`
with one to eight ordered generators. Construction, addition, subtraction,
multiplication, powers, monic normalization, mixed partial derivatives, and
division retain the field and exact symbol identities:

```python
from sympy import Poly, reduced, symbols

x, y = symbols("x y")
f = Poly(x**2 + x*y + 2*y, x, y, modulus=5)
g = Poly(x + y, x, y, modulus=5)
q, r = f.div(g)
assert q*g + r == f
assert f.diff(x, y) == Poly(1, x, y, modulus=5)

quotients, remainder = reduced(
    f, [g, Poly(y, x, y, modulus=5)], order="grevlex")
assert quotients[0]*g + quotients[1]*Poly(y, x, y, modulus=5) + remainder == f
```

`terms`, `monoms`, and `coeffs` support `lex`, `grlex`, and `grevlex` order.
`reduced` returns a quotient for every supplied divisor and independently
checks reconstruction and complete remainder reduction. Ordered division by
an arbitrary list does not claim a unique normal form or a Gröbner basis.

`Poly.gcd` and `Poly.lcm` compute complete multivariate results over the
declared prime field. The same operations are available on `PurePoly` and
through module functions; nonzero results are monic in the declared generator
order, including when the inputs have different nonzero scalar factors:

```python
from sympy import gcd, lcm

h = x + y
left = Poly(2*h**2*(x + 1), x, y, modulus=5)
right = Poly(3*h*(y + 1), x, y, modulus=5)
assert left.gcd(right) == Poly(h, x, y, modulus=5)
assert left.lcm(right) == Poly(h**2*(x + 1)*(y + 1), x, y, modulus=5)
assert gcd(left, right) == left.gcd(right)
assert lcm(left, right) == left.lcm(right)
```

Two nonconstant inputs use complete checked ideal-intersection evidence and
independent coefficient identities. This needs one auxiliary variable, so
these requests admit up to seven declared generators. Zero or scalar inputs
retain the eight-generator bound. A zero operand gives zero LCM and the monic
other operand as GCD; both results are zero when both operands are zero.
Original typed generators, field characteristic, and the `symmetric` lifting
policy are retained. Exhausted or incomplete work returns no partial result.

`Poly.sqf_list()` and `Poly.sqf_part()` also support several generators over
`GF(p)`, including inseparable polynomials whose every partial derivative
vanishes. Multiplicities survive recursive Frobenius descent:

```python
f = Poly((x + y + 1)**9*(y + 1)**3, x, y, modulus=3)
assert f.sqf_list() == (1, [
    (Poly(y + 1, x, y, modulus=3), 3),
    (Poly(x + y + 1, x, y, modulus=3), 9),
])
assert f.sqf_part() == Poly((x + y + 1)*(y + 1), x, y, modulus=3)
```

The same operations work with `PurePoly` and the module functions `sqf_list`,
`sqf_part`, and `sqf` when an explicit prime field is supplied. Groups are monic,
pairwise coprime, and ordered by increasing multiplicity; a group can contain
several irreducible factors. Independent reconstruction and complete derivative
GCD checks establish the multiplicities and square-free part.

The existing prime limit 65521, degree limit 64, and 4096-term limit apply.
Nested GCDs retain their auxiliary-variable limits, so general nontrivial
requests admit at most seven declared generators. Original generator
identities, order, coefficient-lifting policy, and source-domain checks are
retained. The public multivariate square-free route currently refuses active
supervised callback requests.

`Poly.resultant()` and `Poly.discriminant()` eliminate the first declared
generator over `GF(p)` while retaining a polynomial in the remaining typed
generators. `PurePoly` retains its class, unused coefficient axes survive,
and the original symmetric or unsigned coefficient policy is preserved:

```python
from sympy import Poly, symbols

x, a, b, c = symbols("x a b c")
f = Poly(a*x**2 + b*x + c, x, a, b, c, modulus=5)
assert f.discriminant() == Poly(b**2 + a*c, a, b, c, modulus=5)
assert f.resultant(Poly(x + 1, x, a, b, c, modulus=5)) == Poly(
    a - b + c, a, b, c, modulus=5)
```

The module functions `resultant` and `discriminant` also accept expressions
with an explicit modulus or `domain="GF(p)"`; `polys=False` returns an
expression and `polys=True` preserves the remaining polynomial ring. A
univariate result stays scalar. Retained `Poly` operands currently require
the same complete ordered ring. The bounded native lane admits at most eight
Sylvester rows, so multivariate discriminants have primary degree at most
four, together with the existing eight-axis, degree-64 and 4096-term bounds.
Each complete generation and verification phase has a cumulative 20M-step
and 128MiB logical-allocation budget. Active supervised callbacks refuse.

Generation uses a division-free determinant recurrence; a separate checker
rebuilds the Sylvester matrix from the original polynomials and evaluates
signed permutation products. Discriminants retain the formal derivative
degree in small characteristic and verify the exact leading-coefficient
product identity. This implements the universal polynomial invariant even
where SymPy 1.14.0 raises division errors. The public tests separately record
those observed oracle divergences and its odd-degree reversal-sign defect;
they do not establish complete profile compatibility or portable proofs.

`Poly.eval` supports exact integer values in multivariate prime-field rings.
Partial evaluation returns a `Poly` over the same field with the remaining
generators in their original order; complete evaluation returns the integer
residue representative under the original `symmetric` policy. It accepts a
single value for the first coordinate, an explicit generator/value pair, a
sequence of leading-coordinate values, or an ordered mapping:

```python
x, y, z = symbols("x y z")
polynomial = Poly(x**2*y + 3*y*z + 4, x, y, z, modulus=5)
assert polynomial.eval(x, 2) == Poly(-2*y*z - y - 1, y, z, modulus=5)
assert polynomial.eval([2, 3]) == Poly(-z + 1, z, modulus=5)
assert polynomial.eval({x: 2, y: 3, z: 4}) == 2
assert polynomial.eval({}) is polynomial
```

The native generator and independent coefficient checker bind every assigned
value and remaining typed coordinate. A complete request shares cumulative
generation and verification budgets. Nonintegral, approximate, or custom
values refuse without changing the field; even a no-op or zero result retains
original-source admission.

`groebner` also constructs a complete reduced basis over the requested prime
field. It supports all three monomial orders, checked `reduce` and `contains`,
`is_zero_dimensional`, and expression or `Poly` output. The coefficient field
is part of the mathematical request: the same generators can define a proper
ideal in one characteristic and the unit ideal over the rationals.

```python
from sympy import groebner

basis = groebner([x**2 + 1, x + 1], x, modulus=2)
assert basis.exprs == [x + 1]
assert basis.contains(x**2 + 1)
assert not basis.contains(1)
assert basis.reduce(x**3) == ([x**2 + x + 1], 1)
assert groebner([x**2 + 1, x + 1], x, domain="QQ").exprs == [1]
```

The native checker establishes both ideal inclusions, monic reducedness, and
every S-pair's required leading-product bound. It validates the current basis
before a reduction or membership answer. Retained `Poly` inputs are checked
in their own declared typed rings before promotion to the common ring, and
original sources are admitted before zero or unit ideal shortcuts.

Prime-field bases support four checked ideal operations:

- `eliminate(*generators)` removes any distinct subset of the original typed
  coordinates and preserves the order of the remaining coordinates.
- `intersection(other)` computes the complete intersection of two ideals in
  the same prime field and typed polynomial ring.
- `saturate(polynomial)` computes the principal saturation
  `I:polynomial**infinity`, retaining multiplicity in the remaining factors.
- `quotient(other)` computes the finite ideal quotient `I:J`, requiring the
  product with every divisor generator to lie in `I`. It removes only the
  finite multiplicity present in the divisor ideal.

All four return complete reduced bases in lexicographic order and retain the
left operand's coefficient lift and expression/`Poly` output policy. They
use independently accepted complete ambient bases. Elimination, intersection
and saturation check the complete projected subset. Finite quotients check
every principal intersection, every exact coefficient-level cancellation and
every intersection combining the divisor constraints; a list of valid members
alone would not establish completeness.

```python
curve = groebner([x*y - 1, y**2 - x], x, y, modulus=5)
assert curve.eliminate(x).exprs == [y**3 - 1]

first = groebner([x], x, y, modulus=5)
second = groebner([y], y, x, modulus=5)
assert first.intersection(second).exprs == [x*y]

nonreduced = groebner([x**2*y**2], x, y, modulus=2)
assert nonreduced.saturate(x).exprs == [y**2]

numerator = groebner([x**3*y], x, y, modulus=5)
divisor = groebner([x], x, y, modulus=5)
assert numerator.quotient(divisor).exprs == [x**2*y]

numerator = groebner([x**2, y**2], x, y, modulus=5)
divisor = groebner([x, y], y, x, modulus=5)
assert numerator.quotient(divisor).exprs == [x**2, x*y, y**2]
```

These operations act on polynomial ideals, preserving characteristic and
nilpotent multiplicity. They do not replace an ideal with its set of rational
points over the finite field. Eliminating every variable returns an explicit
constant-field basis with `gens == ()`: for example,
`groebner([x**2 + 1], x, modulus=3).eliminate(x)` is the zero ideal even though
the original polynomial has no roots in GF(3). Constant-field results support
membership, reduction and further ideal operations.

Finite-dimensional prime-field quotients also support `fglm(order)`,
`quotient_basis()`, and `multiplication_matrix(element)`. FGLM converts among
`lex`, `grlex`, and `grevlex` through exact modular linear algebra; both ideal
inclusions and every target S-pair are checked before publication. The complete
standard-monomial basis and every multiplication-matrix column are checked
independently. Repeated roots and nilpotent directions remain present:

```python
from sympy import Matrix

graded = groebner([x*y - 1, y**2 - x], x, y, modulus=3, order="grevlex")
lex = graded.fglm("lex")
assert lex.exprs == [x - y**2, y**3 - 1]
assert lex.quotient_basis() == (1, y, y**2)
assert lex.multiplication_matrix(y) == Matrix([
    [0, 0, 1],
    [1, 0, 0],
    [0, 1, 0],
])
```

Here `y**3 - 1 == (y - 1)**3` in characteristic three: the quotient has
dimension three even though there is only one distinct root. Matrices use
integer residue representatives under the basis's `symmetric` policy; ordinary
`Matrix` arithmetic must subsequently be reduced modulo `p` to retain that
field interpretation. Quotient dimension is bounded by 64. The unit ideal
returns an empty monomial basis and a 0-by-0 matrix; the explicit constant
field's zero ideal returns `(1,)`. Positive-dimensional quotients refuse
order changes or finite operator construction. A same-order `fglm` request
checks the current source and returns the original object, including for
positive-dimensional ideals.

Prime-field quotients also support `invert(element)` and
`minimal_polynomial(element, gen)` (alias `minpoly`). These operations admit
positive-dimensional ideals. Inversion checks the complete augmented ideal
`I + <element>`; its Bezout cofactors supply an inverse, which is independently
checked and reduced in the declared order. A proved nonunit raises
`NotInvertible`; resource or verification failures remain distinct errors.

Minimal polynomials compute the complete elimination ideal
`<I, gen - element>` intersected with `GF(p)[gen]`. The result is its monic
generator, retaining inseparability and nilpotent multiplicity. `None` proves
that no nonzero polynomial annihilates the element. The output variable must
be a distinct typed `Symbol` or `Dummy`; omitting it creates a fresh `Dummy`.
The unit ideal has inverse representative zero and minimal polynomial one.

```python
t = symbols("t")
curve = groebner([x*y - 1], x, y, modulus=5)
assert curve.invert(x) == y
assert curve.minimal_polynomial(x, t) is None

nilpotent = groebner([x**3], x, y, modulus=5)
assert nilpotent.invert(1 - x) == 1 + x + x**2
assert nilpotent.minpoly(x, t) == t**3
```

Both operations retain the original prime, exact typed sources and coefficient
lift policy through native verification and public output. They admit at most
31 original ideal generators. Inversion supports eight variables; minimal
polynomials support seven, leaving one auxiliary coordinate for the output
variable. The element in a minimal-polynomial request has at most 4095 terms
to leave room for `gen - element`. Degree and intermediate sparse-work bounds
still apply; there is no finite-point sampling or rational-domain retry.

`syzygies()` returns a complete generating set of polynomial relations on the
current ordered expressions. Each tuple `(a_1, ..., a_m)` satisfies
`sum(a_i * exprs[i]) == 0` over the retained field. Zero, duplicate and scaled
input positions remain distinct coordinates. For example:

```python
coordinate_ideal = groebner([x, y], x, y, modulus=5)
assert coordinate_ideal.syzygies() == [(y, -x)]
```

The implementation composes the complete checked Groebner transformation
matrices and every strict S-pair relation. A separate coefficient checker
requires all resulting nonzero rows in order and independently checks their
zero dot products. A handful of valid relations is insufficient evidence of
completeness. The result need not be a minimal generating set or a reduced
module basis. There are at most 32 original polynomials and 16384 output
polynomial cells; cumulative work bounds cover the entire request and lift.

Intersection and saturation introduce one auxiliary variable, which counts
toward the eight-variable bound. Their constructed inputs count toward the
32-polynomial limit, so intersection admits at most 32 combined generators
and saturation admits at most 31 original generators. A finite quotient admits
at most 32 generators per operand; any nonzero divisor requires at most seven
original variables and 31 numerator generators. An empty or all-zero divisor
ideal yields the unit ideal after both original source lists pass admission,
including unused declared polynomial coordinates. Intermediate intersections
remain bounded by 32 combined generators. The degree bound applies after the
auxiliary construction.

The lane admits primes through 65521, total degree at most 64, up to 4096 sparse
terms, and at most 32 basis polynomials or ordered divisors. Original source expressions and
coefficient growth have additional bounds. Source admission, generation,
verification, and lifting use cumulative budgets; an exhausted or rejected
request cannot restart over the rationals. Multivariate irreducible factorization,
resultants, and composition remain unsupported. Existing
univariate prime-field operations remain available. These are bounded
in-process checked operations, not a certified compatibility profile or
portable proof-kernel certificates.

## Ordinary Fourier transforms (development API)

`fourier_transform(f, x, k)` uses the documented cycles-per-unit kernel
`exp(-2*pi*I*k*x)`. Its bounded native catalog admits exact rational quadratic
Gaussians `P(x)*exp(-a*x**2 + b*x + c)` with `a > 0` and a rational
polynomial weight `P` of degree at most 16, and affine absolute-value
exponentials `exp(c - a*Abs(b*x + d))` with `a > 0` and `b != 0`, together
with finite sums and rational amplitudes. For example:

```python
from sympy import Abs, exp, fourier_transform, symbols

x, k = symbols("x k", real=True)
gaussian = fourier_transform(exp(-x**2), x, k)
# Mathematically: sqrt(pi) * exp(-pi**2 * k**2)
bilateral = fourier_transform(exp(-Abs(x)), x, k)
# Mathematically: 2 / (1 + 4*pi**2 * k**2)
weighted = fourier_transform(x**2 * exp(-x**2), x, k)
# Mathematically: sqrt(pi) * (1/2 - pi**2*k**2) * exp(-pi**2*k**2)
```

Polynomial weights are also admitted by `inverse_fourier_transform` with
the corresponding positive-sign kernel. The generator builds Gaussian
moments recursively; a separate finite pairing formula checks every
polynomial coefficient before the result is returned. The degree bound
applies to the weight, while the exponent remains quadratic. Unsupported
weights retain the original unevaluated source; undefined original
expressions and operational failures refuse explicitly.

Translations retain the exact phase `exp(-2*pi*I*center*k)`. The bridge
preserves typed symbols and original source arguments, checks convergence
premises with rational arithmetic, and keeps resource failures terminal.
The bilateral identity is scoped to real frequency; explicitly nonreal
frequencies remain unevaluated. The supported `noconds=False` profiles
retain the pinned oracle's sufficient conditions.

Nonzero constants and unsupported transform families remain unevaluated.
The separate angular-frequency native catalog retains its own convention.
Requests have fixed source, coefficient-growth, output and cumulative
resource limits, including at most 64 catalog terms. These direct integral
identities do not constitute a general transform algorithm, certified
compatibility profile, or portable proof-kernel certificate.

## Checked linear recurrences (development API)

The bounded `rsolve` interface retains the original equation and checks each
proposed expression against it and every supplied initial condition:

```python
from sympy import Function, Symbol, rsolve

n = Symbol("n", integer=True)
y = Function("y")
solution = rsolve(y(n + 1) - y(n) - n, y(n), {y(0): 0})
# n*(n - 1)/2
```

Constant-coefficient recurrences support polynomial/geometric forcing and
repeated characteristic roots. First-order homogeneous variable-coefficient
recurrences are admitted when the product engine returns a checkable closed
form, including factorial sequences. Private helper identities and fresh
output constants preserve user parameters, including parameters named `C0`
and distinct symbols with the same printed name.

First-order forced recurrences `y(n + 1) = a*(n + c)*y(n) + q(n)` also
have a bounded variation-of-constants route. Here `a` is a nonzero rational,
`c` is a positive integer, and dividing the forcing by the next homogeneous
factor must yield an admitted polynomial/geometric sum. For example:

```python
from sympy import factorial

solution = rsolve(
    y(n + 1) - (n + 1)*y(n) - factorial(n + 1),
    y(n),
    {y(0): 2},
)
# (n + 2)*factorial(n)
```

This route uses the existing native summation engine and independently checks
the returned expression in the original recurrence. Unsupported multipliers
or unevaluated sums refuse; they do not become an incomplete closed answer.

Sequence shifts and initial indices must be exact integers; initial-condition
applications must belong to the solved function. Fractional/Float shifts,
self-referential initial data, hidden original poles, undecidable parameter
branches and failed exact residual checks refuse explicitly. Limits are order
32, shift magnitude 1024, forcing degree 64, 64 initial conditions and a
predictive 4096-term expansion envelope. The factorial-forced route admits
at most 64 forcing terms and normalized polynomial weights through degree
32; rational geometric construction is bounded to 4096 bits.

Residual acceptance uses exact integer-shift identities and original-source
substitution. It establishes the returned identity on the common defined
integer lattice domain, without a completeness, singular-point extension,
portable-certificate or compatibility-profile claim.

---

## Exact integer equations and source domains (development API)

The bounded `diophantine` interface enumerates definite binary quadratic
solutions using integer projection bounds, integer square roots and exact
divisibility. Large translations do not pass through floating-point bounds:

```python
from sympy import Eq, Symbol, diophantine, solve, symbols

x, y = symbols("x y", integer=True)
N = 10**400 + 7
points = diophantine((x - N)**2 + y**2 - 1)
assert points == {(N - 1, 0), (N + 1, 0), (N, -1), (N, 1)}
```

Shifted bilinear equations `b*x*y + d*x + e*y + f = 0` use the identity
`(b*x + e)*(b*y + d) = d*e - b*f`. A nonzero right side yields every
signed divisor pair satisfying both coordinate congruences. A zero right
side yields each integral affine family:

```python
assert diophantine((x - 2)*(y + 3) - 6) == {
    (-4, -4), (-1, -5), (0, -6), (1, -9),
    (3, 3), (4, 0), (5, -1), (8, -2),
}
n = Symbol("n1", integer=True)
assert diophantine((x - 2)*(y + 3)) == {(2, n), (n, -3)}
```

Quadratic coefficients are bounded to 4096 bits. Enumeration admits at most
100,000 rows or trial divisors and 20,000,000 height-weighted work units;
the conic search chooses its shorter coordinate projection. Requests
exceeding these bounds raise `NotImplementedError` before enumeration.

Both `solve` and `diophantine` retain original expression domains before
normalization. A pole cannot disappear merely because identical terms
cancel between held Equality sides:

```python
source = Eq(1/x, 1/x + x, evaluate=False)
assert solve(source, x) == []
assert solve(source, x, check=False) == [0]
```

`solve` applies domain admission to scalar roots and complete system rows
before output formatting, retaining inconclusive candidates and the
existing `check=False` behavior. Its shared allowance covers every candidate,
including the exact candidates generated before Float output conversion.

`diophantine` filters finite integer points against the original domains.
It refuses a parametric family whose necessary exclusions remain unresolved,
as the current tuple format cannot express those conditions. Original
cancelled axes are retained. Zero-polynomial families and linear equations
with three or more axes and inactive coefficients refuse instead of returning
incomplete parameterizations. This source-admission lane accepts structured
expressions, bounded integer/name tokens, and at most 64 distinct coordinates;
explicit `syms` must be a built-in list or tuple of symbols. Compound expression
strings and external conversion hooks are unsupported.

`solveset` also retains original source domains in its complete periodic and
complex-exponential solution families. A held equation such as
`Eq(1/x, 1/x + sin(x), evaluate=False)` cannot acquire the invalid solution
`x = 0` after cancellation. Unknown definedness is represented by a
`ConditionSet` over the generated family and requested domain, retaining the
original equation and typed coordinate. Entire-function families remain
unconditional when their source is known to be defined. Meromorphic sources
may conservatively retain explicit conditions; this does not claim a more
general domain-solving procedure.

These are development compatibility features. The integer helpers check
original coefficient residuals, but these shell routes do not produce portable
proof certificates or certify an upstream profile. The
[execution report](artifacts/audit/2026-11-15-integer-conics-and-source-domains-progress.json)
separates the executed conic checks from the later public tests that still
require a native-extension run.

---

## Complete modular nth roots (development API)

`nthroot_mod(a, n, p, all_roots=False)` now solves positive-degree congruences
over bounded positive integer moduli, including prime powers, nonunits and
mixed composites. The all-roots result contains every distinct residue in
increasing order:

```python
from sympy import nthroot_mod

assert nthroot_mod(68, 3, 109, True) == [23, 32, 54]
assert nthroot_mod(68, 3, 109) == 23
assert nthroot_mod(8, 3, 72, True) == [
    2, 8, 14, 20, 26, 32, 38, 44, 50, 56, 62, 68,
]
assert nthroot_mod(9, 3, 27) is None
assert nthroot_mod(9, 3, 27, True) == []
```

The native generator reduces prime-power valuations, solves the appropriate
unit-group congruences, and combines the local roots by CRT. An independent
reference checker establishes the exact root count and checks every original
congruence, canonical residue and strict ordering. A valid subset cannot be
published as a complete answer. Powers of two use their noncyclic unit-group
structure; large prime square roots retain the specialized existing solver.

Native degrees and moduli are bounded by `u64`; a complete result has at most
65,536 roots, and odd-group discrete logarithms have at most 65,536 table
entries. Work, allocation and verification failures are explicit errors,
not empty solution sets. The scalar API chooses the least root except that
degree two retains the pinned `sqrt_mod` selection rule. Zero scalar roots
and degree-one congruences require no enumeration.

Native metered APIs keep generator and verifier accounting separate and
check cancellation before publication. Existing factorization and specialized
square-root helpers remain bounded synchronous calls, with cancellation
checks before and after them. This is an independently checked in-process
result, not a portable proof certificate or a certified compatibility profile.

## Principal complex powers (native API)

`ComplexBall::pow_principal(exponent, digits)` encloses
`exp(exponent * Log(base))` over the complete base and exponent rectangles.
`Expr::eval_complex_ball` now uses this operation for general powers,
including principal cube roots and genuinely complex exponents. For example,
the principal cube root of `-8` is enclosed around `1 + sqrt(3)*I`, and
`I**I` around `exp(-pi/2)`.

Exact signed integer exponents retain algebraic powering. An exactly zero
base requires a strictly positive, exactly real exponent enclosure.
Noninteger powers otherwise require a base excluding zero; rectangles
meeting the negative-axis cut refuse, while exactly negative real intervals
use principal argument `+pi`. Original undefined base or exponent
subexpressions remain errors even when an outer zero or one would hide them.

The real evaluator keeps its existing domain. Precision controls component
rounding, while input variation and exponent amplification remain in the
output width. Complex exponential, sine and cosine preserve that variation
through exact-endpoint exponential hulls. Fixed arithmetic preflights do not
constitute a caller-owned resource or cancellation budget.

The [implementation and validation report](artifacts/audit/2026-11-25-complex-powers-periodic-domains-nth-roots.json) records
the exact landed units, focused native runtime results, independent reviews,
and remaining validation limits after execution-host failures.

---

## Complex decimal evaluation (development API)

`N(expression, digits)`, `expression.evalf(digits)` and `expression.n(digits)`
now use native complex enclosures for admitted ground expressions. Real and
imaginary components are rounded independently to the requested significant
decimal digits, using nearest rounding with ties to even. The native entry
point is `Expr::evalf_complex_decimal(digits)`, returning two scientific
decimal strings.

```python
from sympy import Add, I, Mul, N, Pow, Rational, log, sin

value = N(log(1 + I, evaluate=False), 50)
real, imaginary = value.as_real_imag()

principal_root = N(Pow(-8, Rational(1, 3), evaluate=False), 50)
complex_power = N(Pow(1 + I, 2 + I, evaluate=False), 50)
complex_sine = sin(1 + I, evaluate=False).evalf(50)

tiny = Add(1, Mul(Rational(1, 10**400), I, evaluate=False), evaluate=False)
tiny_value = N(tiny, 50)
# The retained imaginary decimal is nonzero, including in its predicates.
assert tiny_value.as_real_imag()[1].is_zero is False
```

The admitted grammar includes exact integers and rationals, finite Float
leaves, `pi`, `E`, `I`, arithmetic, principal powers, exponential,
logarithm, square root, circular and hyperbolic sine/cosine/tangent,
absolute value, conjugation, real/imaginary parts and two-real-argument
`atan2`. Other existing real evaluation paths remain available for their
supported functions. Genuine custom evaluation hooks retain the supervised
callback route.

A component is published only when both rational enclosure endpoints round
to the same decimal. Only an exactly zero enclosure produces a zero
component; small values and unresolved cancellation are never chopped.
Held source children are preserved, including poles beneath a zero factor
or exponent. Once this grammar is admitted, domain, resource, precision and
rounding failures remain errors instead of falling through to binary64.

The native precision input range is 1–1000 significant digits, with
deterministic refinement up to 1536 working digits. Existing component
kernels can impose tighter arithmetic limits. Native admission bounds the
original tree to 4096 nodes, depth 64, 16384 bits per literal and 65536 total
literal bits; Python capture also bounds retained argument arity and
decimal storage. The existing borrowed preflight limits stored native
integer/rational literals in Python to 4096 bits. These are intrinsic limits,
not a uniform caller-owned
budget or cancellation guarantee for the complete Python evaluation path.

For caller-owned native work, `Expr::evalf_complex_decimal_metered(digits,
meter)` shares one cumulative `BudgetMeter` across source admission,
enclosure refinement, exact endpoint rounding and publication. It retains
typed cancellation and budget failures. This lane bounds the source to 1024
nodes, depth 32 and 4096-bit literals, with 65536-bit intermediate rationals,
at most 1792 working digits and fixed cumulative work/allocation ceilings.
Its real-only compositions also retain metered Lambert W and `atan2`.
Cancellation is checked at bounded operation boundaries, not within every
bigint operation or transcendental-series iteration.

The development PyO3 function `evalf_complex_decimal_native` accepts an
optional `budget=EvaluationBudget(...)`. Supplying it selects that metered
lane and makes every refusal terminal, including unsupported syntax.
Omitting it preserves the original grammar, size limits and `None` selection
for unsupported syntax. Calling the bridge directly covers native work;
its caller remains responsible for source capture and result construction.

### Shared budgets for public decimal evaluation

Pass `budget=...` to `N`, `.evalf` or `.n` to include source preparation,
native decimal evaluation and output construction in one reusable ledger:

```python
from sympy import EvaluationBudget, I, N, Rational

budget = EvaluationBudget(max_steps=10_000_000,
                          max_memory_bytes=64*1024*1024,
                          max_allocations=100_000)
value = N(Rational(1, 3) + I, 60, budget=budget)
imaginary_unit = I.n(60, budget=budget)  # reuses the same ledger
budget.cancel()                       # subsequent budgeted calls cancel
```

These public methods select the metered lane and its limits above, with
1–1000 significant digits. Finite Float leaves retain their stored value;
exact decimal components retain their decimal payload. Unsupported custom
evaluation hooks and algebraic-root wrappers raise an explicit refusal.
An explicit budget never enters an unbudgeted fallback, including after a
domain, precision or rounding failure. Omitting the budget preserves the
existing public evaluation policy.

`EvaluationBudgetExceeded` and `EvaluationCancelled` remain distinct errors,
and failed calls keep resources already spent. Cancellation is checked
before source inspection and at bounded preparation, native operation and
publication boundaries. The ledger charges deterministic logical work and
conservative storage reservations, including source copies and decimal
conversion. It does not measure CPython allocations or process memory,
and it does not interrupt every individual bigint or interpreter operation.

The result retains decimal Float components for rendering,
`as_real_imag()`, predicates and reevaluation. Ordinary Float arithmetic
without retained decimal operands keeps its existing binary64 path;
retained decimal arithmetic and shared Float identity are described below.
The displayed decimals are rounded values, not portable certificates or
intervals, and this feature does not certify a compatibility profile.

The [complex decimal progress report](artifacts/audit/2026-11-25-complex-decimal-evaluation-progress.json)
records the implementation, authored regressions, completed checks and
remaining runtime-validation limits.

### Arithmetic with retained decimal values

At 16–1000 requested decimal digits, `Float(text, dps)` rounds a finite
decimal literal from its original digits. Python integers and exact symbolic
integers and rationals use their exact values within a 4096-bit component
limit. Reconstructing a retained Float at the same precision preserves its
owner. Pickling preserves its digits and precision, and `int(value)`
truncates the stored value toward zero.

Scalar substitution and structural replacement retain these values. For example,
`(x - 1).subs(x, Float("1.000000000000000000000000000001", 40))` yields a
nonzero residual of `1e-30`. Replacement rules distinguish coefficients that
share a binary64 preview but differ in their stored decimal digits.

Finite decimal Float values returned by `N`, `.evalf` and high precision real
`nroots` now preserve their stored digits through scalar addition,
subtraction, multiplication, division and integer powers. Both operand orders
and evaluated `Add`, `Mul` and `Pow` constructors use this path. Each admitted
numeric operation performs exact native rational arithmetic and rounds once
at the greatest input Float precision:

```python
from sympy import Float, N, Rational

value = N(Rational(1, 8), 50)
result = (value + 1) / 3
assert result.dps == 50
assert str(result) == "0.375" + "0" * 47

tiny = N(Rational(1, 10**400), 50)
assert (2*tiny).is_nonzero is True
assert (2*tiny).is_finite is True

close = N(Rational(10**49 + 1, 10**49), 50)
assert close > 1
assert Float(1.5, 30) != Float(1.5, 15)
```

The input is the retained decimal value, not the original expression that
produced it. For example, multiplying a rounded decimal approximation to
`1/3` by three need not produce exactly one. An ordinary binary64 Float in a
mixed operation contributes its exact stored IEEE value; adding a higher
precision operand cannot recover digits already lost in an earlier input.
Ordinary Float arithmetic without a retained decimal operand keeps its
existing binary64 path.

Ordering compares admitted retained values without converting them to
binary64, including nonzero values such as `1e-400` and finite values such as
`1e400`. Finite Float structural equality includes precision, consistently
across ordinary and retained owners. Arithmetic and function expressions
compare their actual Float children, so coefficients that differ beyond
binary64 precision cannot silently become the same expression. Equal
retained and ordinary Float expressions also have equal hashes.

This is a bounded development lane: numerical operations support 1–1000
significant digits, integer exponents with magnitude at most 4096, and the
metered native source and work limits above. Each admitted numerical operation
uses one finite private ledger for source capture, exact work, copies and
result construction. Its charges are logical work and storage reservations,
not measurements of CPython allocations or process memory. Operators do not
accept a caller budget; an explicit `N(..., budget=...)` controls that
evaluation call, not operations already performed while constructing its
argument.

Symbolic operands and noninteger powers remain held with their original
decimal owners for later explicit evaluation. Unknown symbolic subclasses
remain opaque. Binary operators give foreign operands normal Python
reflected dispatch; evaluated constructors remain strict. Matrix scaling in either operand order, dense matrix division, entrywise
addition and subtraction on supported matrix pairs, and dense, sparse and
mixed matrix products preserve retained decimals. Each dot-product term
uses ordinary scalar multiplication, which rounds a decimal product at the
greatest precision of its operands. A single evaluated `Add` then sums the
terms and rounds a decimal result at the greatest resulting Float precision.
This follows the scalar evaluation order, including its 256-operand limit
on retained-decimal sums. In these decimal-bearing products, sparse matrix
arithmetic checks the relevant omitted factors before dropping implicit
zeros. An unresolved implicit product can produce an explicit refusal.
Native failures, exhaustion and cancellation never trigger a binary64
replacement. These rounded Float values are not enclosing intervals
or portable certificates, and this feature does not certify a compatibility
profile.

The [retained decimal arithmetic progress report](artifacts/audit/2026-11-26-retained-decimal-arithmetic-progress.json)
records the exact implementation, regression results and remaining validation
limits.

---

## High precision polynomial roots (development)

`nroots` and `Poly.nroots` now support 16–512 significant digits for bounded
exact QQ/ZZ univariate polynomials. All-real root sets admit degree at most
64. Mixed and nonreal root sets admit original degree at most 32 through
independently checked complex disks, including irreducible factors above
degree four and repeated roots. The existing algebraic-coordinate lane also
admits degree at most 64 when exact rational factors each have degree at most
four and its bounded factorization succeeds.

```python
from sympy import Poly, Symbol, nroots

x = Symbol("x")
roots = nroots(x**2 - 2, n=80)
repeated = Poly((x - 1)**3 * (x + 2), x).nroots(n=60)
assert len(repeated) == 4
complex_pair = nroots(x**2 + 2, n=80)
mixed = Poly((x - 2)**2 * (x**2 + 1), x).nroots(n=60)
assert len(complex_pair) == 2 and len(mixed) == 4
quintic = nroots(x**5 - 2, n=70)
repeated_quintic = Poly((x**5 - 2)**2, x).nroots(n=35)
assert len(quintic) == 5 and len(repeated_quintic) == 10
```

Native exact isolation establishes the complete real root count, ordering
and multiplicities before any result is returned. Each distinct root is
refined until the exact enclosure endpoints agree on its rounded decimal.
Linear roots use their exact rational quotient followed by native decimal
rounding, including finite values outside binary64's range. Results retain
their decimal text and requested precision; they are rounded approximations,
not enclosing intervals or portable certificates.

For a mixed or nonreal root set, the algebraic-coordinate lane first removes repeated
factors from a candidate root source. Independent exact divisibility checks
in both directions establish that the original and reduced polynomials
have the same roots. It then splits that source into exact real and imaginary
equations. An independently checked real univariate representation establishes
the complete set of algebraic coordinate pairs. Separate derivative checks
recover original multiplicities, whose sum must equal the original polynomial
degree. Real and
imaginary components are then rounded from checked exact enclosures.

If that lane explicitly refuses its degree envelope, original degree at most
32 may use the complex-disk lane. A bounded square-free decomposition proposes
factors and multiplicities. The independent checker reconstructs the complete
original polynomial, proves complete simple-root coverage within each factor,
and checks separation across factors. It then rounds both exact rational
component bounds of each disk; a component is returned only when those bounds
agree on the requested decimal. Exact polynomial symmetries prove axis-zero
components. Floating seeds are only proposals; small numerical components are
never silently erased. A decimal boundary that cannot be resolved within the
bounded refinement allowance returns no partial result.

Returned roots are displayed with real roots first, followed by the rounded
real and imaginary components; this is not an exact algebraic ordering claim.

The unsplit and disk lanes admit coefficients of at most 4096 bits; the
factorwise algebraic-coordinate lane has a 2048-bit coefficient envelope.
Sources outside the applicable degree, height or refinement bounds refuse
explicitly, without returning an incomplete real subset. The existing path for requests up to
15 digits remains available. High precision requests accept only the default
`maxsteps=50`: the exact algorithm uses its existing bounded native work
and refinement limits, rather than fifty numerical iterations. Nondefault
`maxsteps` values refuse explicitly. Both `cleanup` settings preserve every
root. Imaginary components disappear only when exact algebraic checks prove
they are zero; tiny nonzero components are retained. The complex composition's
generation, independent checks, refinement and public lifting charge the
captured request cumulatively, including both attempts when a degree refusal
selects the disk lane. The existing real-root preflight retains its
own native bounds. Resource exhaustion or cancellation remains terminal.

The [numeric continuation record](artifacts/audit/2026-11-26-numeric-continuation-progress.json)
records 60 passing focused cases against the genuine mathematical component
and its explicit runtime omissions. Full production-extension and
compatibility-profile validation remain separate.

---

## Planned algorithm program

The native program includes proof- or certificate-aware portfolios for:

- arbitrary-precision integer, rational, modular, algebraic, and certified ball arithmetic;
- dense, sparse, recursive, modular, and black-box polynomial representations;
- GCD, resultants, univariate and multivariate factorization;
- Gröbner bases, ideals, elimination, and order conversion;
- dense, sparse, structured, modular, and p-adic exact linear algebra;
- simplification and bounded conditional equality saturation;
- differentiation, sparse Jacobians/Hessians, and symbolic compilation;
- integration, limits, series, asymptotics, sums, products, and transforms;
- algebraic/transcendental equations, inequalities, sets, logic, SAT, and Diophantine problems;
- ODEs and selected PDE workflows with explicit completeness status;
- special functions, geometry, tensor/index calculus, statistics, units, physics, and control.

The selector chooses which work to try. The verifier decides what can be accepted.

See [`docs/ALGORITHM_PORTFOLIOS.md`](docs/ALGORITHM_PORTFOLIOS.md).

---

## Franken-suite integration

### asupersync

Structured concurrency, capability contexts, cancellation, budgets, deterministic lab execution, replay, transport, RaptorQ mechanisms, and operational monitoring foundations.

### FrankenSQLite

An optional embedded computation ledger for immutable universe manifests, verified cache entries, checkpoints, receipts, workspace history, and crash recovery. It stays outside the in-memory algebraic hot path and never defines term equality or proof validity.

### FrankenGraphDB

An optional rebuildable index over derivations, dependencies, proof use, counterexamples, branches, discrepancies, and collaborative work. Graph reachability is not logical entailment.

### FrankenNumPy and FrankenSciPy

Targets for verified symbolic-to-numeric lowering: residuals, Jacobians, Hessians, sparsity structures, domain guards, exact/certified reference lanes, quadrature, ODE, optimization, and root workflows.

Each integration remains optional and layered. Source-project mechanisms are not assumed live merely because they exist in a repository; integration claims require their own end-to-end gates.

---

## First architecture-proving campaign

The first implementation campaign is the **Certified Jacobian Pipeline**.

A user constructs a nonlinear residual system containing:

- exact polynomial blocks;
- transcendental built-ins;
- a deliberately held expression;
- a custom Python `Function` subclass;
- assumptions;
- a mutable matrix snapshot.

The campaign must demonstrate, in one end-to-end artifact bundle:

1. profile-correct Python construction, hashing, sorting, traversal, printing, and pickle;
2. explicit lowering that preserves held/custom surface behavior;
3. proof-producing sparse Jacobian generation;
4. a two-strategy factorization portfolio with independent verification;
5. verified residual/Jacobian compilation for FrankenNumPy/FrankenSciPy;
6. certified numeric enclosures;
7. typed cancellation, complete draining, and a resumable continuation;
8. checkpoint corruption, RaptorQ recovery, digest/schema/dependency validation, and fresh-process resume;
9. deterministic replay;
10. an agent semantic patch and verifier-checked branch merge;
11. rejection of an invalid remote candidate without verified-cache pollution;
12. parity-gated benchmarks against upstream SymPy and a scalar native lane.

Passing this campaign proves one deep architecture slice. It does not certify complete SymPy compatibility.

See [`docs/FIRST_IMPLEMENTATION_CAMPAIGN.md`](docs/FIRST_IMPLEMENTATION_CAMPAIGN.md).

---

## Implementation program

The machine-readable DAG contains 24 planned workstreams:

```text
WS00  Governance, registries, and claims
WS01  Conformance laboratory
WS02  IDs, schemas, budgets, and Cx
WS03  Exact arithmetic
WS04  Terms, domains, assumptions, and bindings
WS05  Python compatibility shell
WS06  Proof kernel and evidence
WS07  Rewriting and simplification
WS08  Polynomial arithmetic
WS09  GCD and factorization
WS10  Exact linear algebra
WS11  Certified numerics and algebraic numbers
WS12  Differentiation and symbolic compilation
WS13  Portfolios, cancellation, and replay
WS14  Agent protocol and semantic workspaces
WS15  Persistence, checkpoints, and RaptorQ repair
WS16  Remote workers and graph indexing
WS17  Gröbner bases and ideal algebra
WS18  Integration, limits, series, and transforms
WS19  Solvers, sets, logic, ODE, and PDE
WS20  Structured mathematics domains
WS21  Compatibility and ecosystem closure
WS22  Performance and architecture optimization
WS23  Packaging, release, and 1.0 certification
```

All 24 remain `planned` at the closure level; substantial slices have landed inside several workstreams (see [`registries/claims.toml`](registries/claims.toml) for per-claim implementation status).

See [`docs/WORKSTREAM_GRAPH.md`](docs/WORKSTREAM_GRAPH.md) and [`registries/workstreams.toml`](registries/workstreams.toml).

---

## Planned workspace architecture

```text
L7  Product packaging, CLI, Python distributions
L6  Protocol, Python bridge, Wasm, generated-code targets
L5  Persistence, distribution, graph index, repair adapters
L4  Planning, portfolios, workspaces, compilation, services
L3  Symbolic algorithm generators
L2  Terms, domains, assumptions, claims, proof kernel, verifiers
L1  Exact arithmetic, canonical encoding, deterministic collections
L0  Typed IDs, budgets, outcomes, schemas, capabilities
```

Key dependency rules:

- verifier crates cannot depend on optimizing generator crates;
- semantic core crates cannot depend on Python, persistence, graph, or network layers;
- asupersync is the only async runtime;
- ordinary native crates forbid unsafe code;
- no C/C++ CAS or arbitrary-precision FFI;
- the CPython bridge is contained behind an audited safe Rust binding layer rather than hand-written C API code;
- optional features cannot change term/proof semantics;
- generated code derives deterministically from reviewed registries.

See [`docs/CRATE_ARCHITECTURE_AND_DEPENDENCIES.md`](docs/CRATE_ARCHITECTURE_AND_DEPENDENCIES.md).

---

## Conformance and benchmarking

The planned conformance laboratory uses isolated processes for upstream SymPy, FrankenSymPy compatibility, native/reference execution, mathematical verification, comparison/minimization, and artifact publication.

Coverage goes far beyond the upstream suite:

- complete source/reflection inventory;
- generated type/domain/assumptions-aware fixtures;
- custom subclasses, metaclasses, converters, and `_eval_*` hooks;
- held/evaluated forms;
- mutable aliases and snapshots;
- warnings, exceptions, printers, pickles, module paths, and signatures;
- metamorphic tests;
- verifier mutation;
- fuzzing;
- deterministic concurrency and cancellation exploration;
- crash, corruption, repair, and malicious worker tests;
- ecosystem packages, notebooks, and serialized artifacts.

A benchmark case is timed only after it passes the declared compatibility and mathematical comparator in the same run. Reports include the live incumbent, raw paired data, outcome mix, memory, tails, proof/verifier cost, and exact execution mode.

See [`docs/CONFORMANCE_AND_BENCHMARKING.md`](docs/CONFORMANCE_AND_BENCHMARKING.md).

---

## Security posture

FrankenSymPy treats expressions and artifacts as potentially hostile programs/data. Planned controls include:

- multidimensional budgets and admission control;
- bounded decoders and output/printer limits;
- supervised Python and plugin callbacks;
- explicit unsafe pickle capability rather than ordinary protocol support;
- candidate/verified cache separation;
- local verification of untrusted worker/cache/storage artifacts;
- privacy-scoped content stores and IDs;
- supply-chain and dependency review;
- no broad memory-safety claim across CPython or third-party C extensions.

See [`docs/SECURITY_AND_RESOURCE_GOVERNANCE.md`](docs/SECURITY_AND_RESOURCE_GOVERNANCE.md).

---

## Documentation map

Start with:

- **[Comprehensive plan](COMPREHENSIVE_PLAN_FOR_FRANKENSYMPY.md)**
- **[Constitution](docs/CONSTITUTION.md)**
- **[Source-project audit](docs/SOURCE_PROJECT_AUDIT.md)**
- **[First implementation campaign](docs/FIRST_IMPLEMENTATION_CAMPAIGN.md)**
- **[Workstream graph](docs/WORKSTREAM_GRAPH.md)**
- **[Risk register and research agenda](docs/RISK_REGISTER_AND_RESEARCH_AGENDA.md)**

Deep architecture:

- [Compatibility contract](docs/COMPATIBILITY_CONTRACT.md)
- [Object model and IR](docs/OBJECT_MODEL_AND_IR.md)
- [Assumptions, domains, and numeric tower](docs/ASSUMPTIONS_DOMAINS_AND_NUMERIC_TOWER.md)
- [Evidence, proofs, and rewriting](docs/EVIDENCE_PROOFS_AND_REWRITES.md)
- [Algorithm portfolios](docs/ALGORITHM_PORTFOLIOS.md)
- [Runtime, budgets, and determinism](docs/RUNTIME_BUDGETS_AND_DETERMINISM.md)
- [Persistence, distribution, and repair](docs/PERSISTENCE_DISTRIBUTION_AND_REPAIR.md)
- [Agent-native protocol](docs/AGENT_NATIVE_PROTOCOL.md)
- [Conformance and benchmarking](docs/CONFORMANCE_AND_BENCHMARKING.md)
- [Security and resource governance](docs/SECURITY_AND_RESOURCE_GOVERNANCE.md)
- [Crate architecture and dependencies](docs/CRATE_ARCHITECTURE_AND_DEPENDENCIES.md)

Machine-readable governance:

- [Compatibility profiles](registries/compatibility_profiles.toml)
- [Evidence classes](registries/evidence_classes.toml)
- [Workstream DAG](registries/workstreams.toml)
- [Claims and gates](registries/claims.toml)

---

## Non-negotiable shortcuts

FrankenSymPy will not claim success by:

- hiding upstream SymPy as a runtime fallback;
- exposing one opaque Rust expression type and calling it drop-in compatible;
- using strings or printer output as semantic identity;
- canonicalizing away held or custom Python behavior;
- treating unknown assumptions as true or false;
- applying branch- or condition-sensitive rules unconditionally;
- calling heuristic, sampled numeric, selector, e-process, worker, or oracle evidence a proof;
- allowing generators to self-verify;
- publishing the first speculative candidate before verification;
- leaving detached or orphan work;
- treating database rows, graph reachability, cache flags, or RaptorQ decoding as mathematical truth;
- accepting repaired artifacts before digest/schema/dependency/evidence validation;
- importing a C/C++ CAS or big-number engine through FFI;
- admitting incompatible cases into benchmark aggregates;
- weakening tests, comparators, or goldens to land features;
- counting API stubs or planning documents as implementation completion.

---

## License

FrankenSymPy is licensed under the [MIT License with the repository rider](LICENSE).
