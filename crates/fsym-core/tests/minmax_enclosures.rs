//! Independent original-source bounds for clamping and extrema expressions.
//! Analytic branch derivatives, known integrals and exact extrema supply the
//! references; no generated derivative or candidate value enters verification.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_core::{
    BigRational, BoxExtremumKind, BoxOptimizationError, BoxOptimizationWitness,
    BoxOptimizationWorkspace, BoxPartitionStep, Expr, MAX_ROOT_BOX_NODES, QuadratureWitness,
    RealBall, RootBoxError, RootBoxWitness, ScalarRootBracketWitness, Symbol,
    certify_box_optimization, certify_integral_enclosure, certify_root_box,
    certify_scalar_root_bracket, enclose_objective, enclose_residual_jacobian,
    verify_box_optimization,
};
use std::sync::Arc;

fn q(numerator: i64, denominator: i64) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}

fn bounds(lower: i64, upper: i64) -> RealBall {
    RealBall::new(q(lower + upper, 2), q(upper - lower, 2)).unwrap()
}

fn function(name: &str, arguments: Vec<Expr>) -> Expr {
    Expr::Function(name.into(), arguments)
}

fn power(base: Expr, exponent: i64) -> Expr {
    Expr::Pow(Arc::new(base), Arc::new(Expr::from_i64(exponent)))
}

fn witness(point: i64) -> BoxOptimizationWitness {
    BoxOptimizationWitness {
        partition: vec![BoxPartitionStep::Leaf],
        point: vec![q(point, 1)],
        precision_digits: 24,
    }
}

#[test]
fn strict_branches_keep_exact_mixed_derivatives_and_original_sources() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    let x = Expr::Sym(variables[0].clone());
    let y = Expr::Sym(variables[1].clone());
    let quadratic = power(Expr::Add(vec![x, y]), 2);
    let domain = [RealBall::from_i64(1), RealBall::from_i64(2)];
    for (name, other) in [("Min", 100), ("Max", -100)] {
        let source = function(name, vec![Expr::from_i64(other), quadratic.clone()]);
        let first =
            enclose_residual_jacobian(std::slice::from_ref(&source), &variables, &domain, 24)
                .unwrap();
        assert_eq!(first.residual_values(), [RealBall::from_i64(9)]);
        assert_eq!(first.jacobian(), [vec![RealBall::from_i64(6); 2]]);
        let second = enclose_objective(&source, &variables, &domain, 24).unwrap();
        assert_eq!(second.objective(), &source);
        assert_eq!(second.value(), &RealBall::from_i64(9));
        assert_eq!(second.gradient(), vec![RealBall::from_i64(6); 2]);
        assert_eq!(second.hessian(), vec![vec![RealBall::from_i64(2); 2]; 2]);
    }
}

#[test]
fn whole_box_winner_checks_ignore_ties_between_losing_operands() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    for (name, other) in [("Min", 5), ("Max", -5)] {
        let source = function(
            name,
            vec![Expr::from_i64(other), Expr::from_i64(other), x.clone()],
        );
        let enclosed = enclose_objective(&source, &variables, &[bounds(1, 2)], 24).unwrap();
        assert_eq!(enclosed.value(), &bounds(1, 2));
        assert_eq!(enclosed.gradient(), [RealBall::from_i64(1)]);
        assert_eq!(enclosed.hessian(), [vec![RealBall::from_i64(0)]]);
    }
}

#[test]
fn singleton_extrema_preserve_value_gradient_and_curvature() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    for name in ["Min", "Max"] {
        let source = function(name, vec![power(x.clone(), 2)]);
        let enclosed = enclose_objective(&source, &variables, &[bounds(2, 2)], 24).unwrap();
        assert_eq!(enclosed.value(), &RealBall::from_i64(4));
        assert_eq!(enclosed.gradient(), [RealBall::from_i64(4)]);
        assert_eq!(enclosed.hessian(), [vec![RealBall::from_i64(2)]]);
    }
}

#[test]
fn seams_and_boundary_ties_never_supply_smooth_receipts() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    for name in ["Min", "Max"] {
        let source = function(name, vec![x.clone(), Expr::from_i64(0)]);
        for domain in [bounds(-1, 1), bounds(-1, 0), bounds(0, 1), bounds(0, 0)] {
            assert!(matches!(
                enclose_residual_jacobian(
                    std::slice::from_ref(&source),
                    &variables,
                    std::slice::from_ref(&domain),
                    24,
                ),
                Err(RootBoxError::Domain(_)),
            ));
            assert!(matches!(
                enclose_objective(&source, &variables, &[domain], 24),
                Err(RootBoxError::Domain(_)),
            ));
        }
    }
}

#[test]
fn source_bound_root_certification_accepts_a_strict_branch_but_not_a_corner() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    let rectified = function("Max", vec![x.clone(), Expr::from_i64(0)]);
    let source = Expr::Add(vec![rectified.clone(), Expr::from_i64(-2)]);
    let proposed = RootBoxWitness {
        domain: vec![bounds(1, 3)],
        center: vec![q(2, 1)],
        preconditioner: vec![vec![q(1, 1)]],
        precision_digits: 24,
    };
    let receipt = certify_root_box(std::slice::from_ref(&source), &variables, &proposed).unwrap();
    assert_eq!(receipt.root_enclosure(), [RealBall::from_i64(2)]);
    assert_eq!(receipt.residuals(), [source]);
    let crossing = RootBoxWitness {
        domain: vec![bounds(-1, 1)],
        center: vec![q(0, 1)],
        ..proposed
    };
    assert!(matches!(
        certify_root_box(&[rectified], &variables, &crossing),
        Err(RootBoxError::Domain(_)),
    ));
}

#[test]
fn clamp_ranges_and_coordinate_slopes_remain_valid_at_corners() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    let clamped = function(
        "Max",
        vec![
            Expr::from_i64(0),
            function("Min", vec![x.clone(), Expr::from_i64(1)]),
        ],
    );
    for (source, domain, range, slopes) in [
        (clamped, bounds(-1, 2), bounds(0, 1), bounds(0, 1)),
        (
            function("Max", vec![x.clone(), Expr::from_i64(0)]),
            bounds(0, 2),
            bounds(0, 2),
            bounds(1, 1),
        ),
        (
            function("Min", vec![x.clone(), Expr::from_i64(0)]),
            bounds(-2, 0),
            bounds(-2, 0),
            bounds(1, 1),
        ),
        (
            function("Min", vec![x, Expr::from_i64(0)]),
            bounds(0, 2),
            bounds(0, 0),
            bounds(0, 0),
        ),
    ] {
        let cell = BoxOptimizationWorkspace::new(
            &source,
            &variables,
            std::slice::from_ref(&domain),
            24,
            &mut Unbounded,
        )
        .unwrap()
        .enclose_cell(std::slice::from_ref(&domain))
        .unwrap();
        assert_eq!(cell.range(), &range);
        assert_eq!(cell.slope_bounds(), Some([slopes].as_slice()));
    }
}

#[test]
fn global_value_certificates_accept_kinks_without_claiming_derivatives() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    for (name, kind) in [
        ("Max", BoxExtremumKind::Minimum),
        ("Min", BoxExtremumKind::Maximum),
    ] {
        let source = function(name, vec![x.clone(), Expr::from_i64(0)]);
        let receipt = certify_box_optimization(
            &source,
            &variables,
            &[bounds(-1, 1)],
            kind,
            &q(1, 1000),
            &witness(0),
        )
        .unwrap();
        assert_eq!(receipt.objective(), &source);
        assert_eq!(receipt.value(), &RealBall::from_i64(0));
        assert_eq!(receipt.gap(), &q(0, 1));
    }
    let source = function("Max", vec![x, Expr::from_i64(0)]);
    assert_eq!(
        certify_box_optimization(
            &source,
            &variables,
            &[bounds(-1, 1)],
            BoxExtremumKind::Minimum,
            &q(1, 1000),
            &witness(1),
        ),
        Err(BoxOptimizationError::AccuracyNotReached),
    );
}

#[test]
fn finite_continuous_operands_admit_values_but_no_smooth_derivative() {
    let x = Symbol::new("x");
    let source = function(
        "Min",
        vec![
            function("sqrt", vec![Expr::Sym(x.clone())]),
            Expr::from_i64(2),
        ],
    );
    let proposed = ScalarRootBracketWitness {
        lower: q(0, 1),
        upper: q(0, 1),
        precision_digits: 24,
    };
    let receipt =
        certify_scalar_root_bracket(&source, &x, &q(0, 1), &q(1, 1), &q(1, 100), &proposed)
            .unwrap();
    assert_eq!(receipt.root_enclosure(), &RealBall::from_i64(0));
    assert!(enclose_objective(&source, &[x.clone()], &[bounds(0, 1)], 24).is_err());
    assert!(
        certify_scalar_root_bracket(&source, &x, &q(-1, 1), &q(1, 1), &q(1, 100), &proposed,)
            .is_err()
    );
}

#[test]
fn proper_integral_bounds_cross_a_clamp_corner() {
    let x = Symbol::new("x");
    let source = function("Max", vec![Expr::Sym(x.clone()), Expr::from_i64(0)]);
    let proposed = QuadratureWitness {
        partition: (-16..=16).map(|index| q(index, 16)).collect(),
        precision_digits: 24,
    };
    let receipt =
        certify_integral_enclosure(&source, &x, &q(-1, 1), &q(1, 1), &q(1, 16), &proposed).unwrap();
    // The elementary antiderivative on the positive half gives exactly 1/2.
    assert!(receipt.enclosure().contains(&q(1, 2)));
    assert!(receipt.enclosure().upper() - receipt.enclosure().lower() <= q(1, 16));
}

#[test]
fn losing_operands_retain_poles_invalid_domains_and_unsupported_functions() {
    let variables = [Symbol::new("x")];
    let x = Expr::Sym(variables[0].clone());
    for bad in [
        power(x.clone(), -1),
        function("log", vec![x.clone()]),
        function("opaque", vec![x.clone()]),
        Expr::Mul(vec![Expr::from_i64(0), power(x.clone(), -1)]),
    ] {
        for name in ["Min", "Max"] {
            let source = function(name, vec![Expr::from_i64(0), bad.clone()]);
            assert!(enclose_objective(&source, &variables, &[bounds(-1, 1)], 24).is_err());
            assert!(
                BoxOptimizationWorkspace::new(
                    &source,
                    &variables,
                    &[bounds(-1, 1)],
                    24,
                    &mut Unbounded,
                )
                .unwrap()
                .evaluate_point(&[q(0, 1)])
                .is_err()
            );
        }
    }
}

#[test]
fn empty_and_oversized_operands_refuse_before_returning_a_value() {
    let variables = [Symbol::new("x")];
    for name in ["Min", "Max"] {
        assert!(matches!(
            enclose_objective(&function(name, vec![]), &variables, &[bounds(0, 1)], 24),
            Err(RootBoxError::Unsupported(_)),
        ));
        let wide = function(name, vec![Expr::from_i64(0); MAX_ROOT_BOX_NODES]);
        assert!(matches!(
            enclose_objective(&wide, &variables, &[bounds(0, 1)], 24),
            Err(RootBoxError::ResourceLimit(_)),
        ));
    }
    // Compiler-private derivative selectors cannot be imported as trusted
    // original-source mathematical primitives.
    for name in ["_fsym_min_select", "_fsym_max_select"] {
        let source = function(name, vec![Expr::from_i64(0); 4]);
        assert!(matches!(
            enclose_objective(&source, &variables, &[bounds(0, 1)], 24),
            Err(RootBoxError::Unsupported(_)),
        ));
    }
}

#[derive(Default)]
struct Cancellation {
    calls: usize,
    at: Option<usize>,
}

impl BudgetMeter for Cancellation {
    fn charge(&mut self, _: Dimension, _: u64) -> Result<(), MeterError> {
        Ok(())
    }
    fn charge_batch(&mut self, _: &[(Dimension, u64)]) -> Result<(), MeterError> {
        Ok(())
    }
    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.calls += 1;
        if self.at == Some(self.calls) {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn nonsmooth_retries_preserve_budgets_and_cancellation_through_publication() {
    let variables = [Symbol::new("x")];
    let source = function(
        "Max",
        vec![Expr::Sym(variables[0].clone()), Expr::from_i64(0)],
    );
    let domain = [bounds(-1, 1)];
    let proposed = witness(0);
    let run = |meter: &mut Cancellation| {
        verify_box_optimization(
            &source,
            &variables,
            &domain,
            BoxExtremumKind::Minimum,
            &q(1, 1000),
            &proposed,
            meter,
        )
    };
    let mut baseline = Cancellation::default();
    run(&mut baseline).unwrap();
    for at in 1..=baseline.calls {
        assert_eq!(
            run(&mut Cancellation {
                calls: 0,
                at: Some(at)
            }),
            Err(BoxOptimizationError::Verification(RootBoxError::Meter(
                MeterError::Cancelled
            )))
        );
    }
    let allowance = 128 * 1024 * 1024;
    let mut meter = Budget::new(BudgetLimits::uniform(allowance, 0));
    verify_box_optimization(
        &source,
        &variables,
        &domain,
        BoxExtremumKind::Minimum,
        &q(1, 1000),
        &proposed,
        &mut meter,
    )
    .unwrap();
    for dimension in [
        Dimension::ComputeSteps,
        Dimension::MemoryBytes,
        Dimension::AllocationCount,
    ] {
        let consumed = allowance - meter.remaining(dimension);
        assert!(consumed > 0);
        let mut limits = BudgetLimits::uniform(allowance, 0);
        limits.dimensions[dimension.index()] = consumed - 1;
        assert!(
            verify_box_optimization(
                &source,
                &variables,
                &domain,
                BoxExtremumKind::Minimum,
                &q(1, 1000),
                &proposed,
                &mut Budget::new(limits),
            )
            .is_err()
        );
    }
}
