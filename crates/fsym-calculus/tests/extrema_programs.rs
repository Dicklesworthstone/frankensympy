//! Direct extrema values and guarded derivatives share original-source domains.

use fsym_budget::{Budget, BudgetLimits, BudgetMeter, Dimension, MeterError, Unbounded};
use fsym_calculus::compile::{CompiledBatch, CompiledExpr, CompiledOp, EvalError};
use fsym_calculus::program_artifact::{
    admit_objective_candidate, admit_residual_candidate, decode_objective_candidate,
    decode_residual_candidate, encode_objective_candidate, encode_residual_candidate,
};
use fsym_calculus::sparse_hessian::{ObjectiveEvaluationError, VerifiedObjective};
use fsym_calculus::sparse_jacobian::compiled_expression_matches;
use fsym_calculus::verified::{ResidualEvaluationError, VerifiedResidualSystem};
use fsym_core::{Expr, Symbol, parse};
use std::collections::HashMap;

fn function(name: &str, arguments: Vec<Expr>) -> Expr {
    Expr::Function(name.into(), arguments)
}

fn compile(expression: &Expr, names: &[&str]) -> CompiledExpr {
    let variables = names
        .iter()
        .enumerate()
        .map(|(index, name)| (Symbol::new(*name), index))
        .collect();
    CompiledExpr::try_compile(expression, &variables).unwrap()
}

#[test]
fn variadic_values_preserve_finite_extremes_and_nested_clamps() {
    let arguments = vec![Expr::symbol("x"), Expr::symbol("y"), Expr::from_i64(0)];
    let minimum = compile(&function("Min", arguments.clone()), &["x", "y"]);
    let maximum = compile(&function("Max", arguments), &["x", "y"]);
    assert_eq!(
        minimum.try_eval_finite(&[f64::MAX, -f64::MAX]),
        Ok(-f64::MAX)
    );
    assert_eq!(
        maximum.try_eval_finite(&[f64::MAX, -f64::MAX]),
        Ok(f64::MAX)
    );
    assert_eq!(minimum.try_eval_finite(&[2.0, 2.0]), Ok(0.0));
    assert_eq!(maximum.try_eval_finite(&[-2.0, -2.0]), Ok(0.0));

    let clipped = function(
        "Min",
        vec![
            function("Max", vec![Expr::symbol("x"), Expr::from_i64(0)]),
            Expr::from_i64(1),
        ],
    );
    let program = compile(&clipped, &["x"]);
    for (point, expected) in [
        (-3.0, 0.0),
        (0.0, 0.0),
        (0.25, 0.25),
        (1.0, 1.0),
        (8.0, 1.0),
    ] {
        assert_eq!(program.try_eval_finite(&[point]), Ok(expected));
    }
    for tag in ["Min", "Max"] {
        let singleton = compile(&function(tag, vec![Expr::symbol("x")]), &["x"]);
        assert_eq!(singleton.try_eval_finite(&[-7.0]), Ok(-7.0));
    }
}

#[test]
fn selectors_reject_only_ties_at_the_global_extremum() {
    for (tag, source, point, value) in [
        (
            "Min",
            vec![Expr::from_i64(1), Expr::from_i64(1), Expr::symbol("x")],
            -2.0,
            -2.0,
        ),
        (
            "Max",
            vec![Expr::from_i64(-1), Expr::from_i64(-1), Expr::symbol("x")],
            2.0,
            2.0,
        ),
    ] {
        let source = function(tag, source);
        let system = VerifiedResidualSystem::try_compile(&[source], &[Symbol::new("x")]).unwrap();
        let result = system.evaluate_sparse(&[point]).unwrap();
        assert_eq!(result.residuals, [value]);
        assert_eq!(result.jacobian, [1.0]);
        assert!(matches!(
            system.evaluate_sparse(&[-point]),
            Err(ResidualEvaluationError::Evaluation(
                EvalError::NonsmoothSource(_)
            ))
        ));
    }
}

#[test]
fn every_operand_domain_survives_value_selection_and_zero_derivatives() {
    for tag in ["Min", "Max"] {
        let invalid = Expr::Mul(vec![
            Expr::from_i64(0),
            Expr::pow(Expr::symbol("x"), Expr::from_i64(-1)),
        ]);
        let source = function(
            tag,
            vec![Expr::from_i64(if tag == "Min" { -1 } else { 1 }), invalid],
        );
        let program = compile(&source, &["x"]);
        assert_eq!(
            program.try_eval_finite(&[0.0]),
            Err(EvalError::NonFiniteValue)
        );
        let system = VerifiedResidualSystem::try_compile(&[source], &[Symbol::new("x")]).unwrap();
        assert!(system.evaluate_sparse(&[1.0]).is_ok());
        assert!(system.jacobian_vector_product(&[0.0], &[0.0]).is_err());
    }
    let source = function("Max", vec![Expr::symbol("x"), Expr::from_i64(1)]);
    let program = compile(&source, &["x"]);
    for point in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(program.try_eval(&[point]), Err(EvalError::NonFiniteValue));
    }
}

#[test]
fn bytecode_admission_binds_extremum_kind_arity_and_selector_halves() {
    let mapping = HashMap::from([(Symbol::new("x"), 0), (Symbol::new("y"), 1)]);
    for (tag, operation, wrong) in [
        ("Min", CompiledOp::Min(2), CompiledOp::Max(2)),
        ("Max", CompiledOp::Max(2), CompiledOp::Min(2)),
    ] {
        let source = function(tag, vec![Expr::symbol("x"), Expr::symbol("y")]);
        let program = compile(&source, &["x", "y"]);
        assert_eq!(
            program.ops(),
            [CompiledOp::LoadVar(0), CompiledOp::LoadVar(1), operation]
        );
        let forged =
            CompiledExpr::try_from_ops(vec![CompiledOp::LoadVar(0), CompiledOp::LoadVar(1), wrong])
                .unwrap();
        assert!(!compiled_expression_matches(&source, &mapping, &forged).unwrap());
        let restored: CompiledExpr =
            serde_json::from_slice(&serde_json::to_vec(&program).unwrap()).unwrap();
        assert!(compiled_expression_matches(&source, &mapping, &restored).unwrap());
    }
    for operation in [
        CompiledOp::Min(0),
        CompiledOp::Max(0),
        CompiledOp::MinSelect(0),
        CompiledOp::MaxSelect(0),
    ] {
        assert!(matches!(
            CompiledExpr::try_from_ops(vec![operation]),
            Err(EvalError::InvalidReductionArity { .. })
        ));
    }
    assert_eq!(
        CompiledExpr::try_from_ops(vec![CompiledOp::MinSelect(usize::MAX)]),
        Err(EvalError::DimensionOverflow)
    );
    for tag in ["_fsym_min_select", "_fsym_max_select"] {
        for arguments in [
            vec![],
            vec![Expr::symbol("x")],
            vec![Expr::symbol("x"), Expr::symbol("y"), Expr::from_i64(1)],
        ] {
            assert!(CompiledExpr::try_compile(&function(tag, arguments), &mapping).is_err());
        }
        let source = function(
            tag,
            vec![
                Expr::symbol("x"),
                Expr::symbol("y"),
                Expr::from_i64(10),
                Expr::from_i64(20),
            ],
        );
        let program = compile(&source, &["x", "y"]);
        assert_eq!(
            program.try_eval_finite(&[1.0, 2.0]),
            Ok(if tag == "_fsym_min_select" {
                10.0
            } else {
                20.0
            })
        );
        assert!(matches!(
            program.try_eval_finite(&[2.0, 2.0]),
            Err(EvalError::NonsmoothSource(_))
        ));
        assert!(compiled_expression_matches(&source, &mapping, &program).unwrap());
    }
}

#[test]
fn checked_nonlinear_jacobians_hessians_and_products_select_the_same_branch() {
    let variables = [Symbol::new("x"), Symbol::new("y")];
    for tag in ["Min", "Max"] {
        let source = function(tag, vec![parse("x^2").unwrap(), parse("2*y").unwrap()]);
        let system =
            VerifiedResidualSystem::try_compile(std::slice::from_ref(&source), &variables).unwrap();
        let objective = VerifiedObjective::try_compile(&source, &variables).unwrap();
        for (point, select_square) in [([2.0, 1.0], tag == "Max"), ([1.0, 2.0], tag == "Min")] {
            let (value, gradient, hessian) = if select_square {
                (
                    point[0] * point[0],
                    [2.0 * point[0], 0.0],
                    [2.0, 0.0, 0.0, 0.0],
                )
            } else {
                (2.0 * point[1], [0.0, 2.0], [0.0; 4])
            };
            let result = system.evaluate_sparse(&point).unwrap();
            assert_eq!(result.residuals, [value]);
            assert_eq!(result.jacobian, gradient);
            assert_eq!(
                system
                    .jacobian_vector_product(&point, &[3.0, -2.0])
                    .unwrap(),
                [3.0 * gradient[0] - 2.0 * gradient[1]]
            );
            assert_eq!(
                system
                    .jacobian_transpose_vector_product(&point, &[5.0])
                    .unwrap(),
                gradient.map(|entry| 5.0 * entry)
            );
            let result = objective.evaluate(&point).unwrap();
            assert_eq!(result.value, value);
            assert_eq!(result.gradient, gradient);
            let mut dense = [0.0; 4];
            for (&(row, column), entry) in objective.hessian_pattern().iter().zip(&result.hessian) {
                dense[2 * row + column] = *entry;
            }
            assert_eq!(dense, hessian);
            assert_eq!(
                objective
                    .hessian_vector_product(&point, &[3.0, -2.0])
                    .unwrap(),
                [3.0 * hessian[0], 0.0]
            );
        }
        assert!(matches!(
            system.evaluate_sparse(&[2.0, 2.0]),
            Err(ResidualEvaluationError::Evaluation(
                EvalError::NonsmoothSource(_)
            ))
        ));
        assert!(matches!(
            objective.evaluate(&[2.0, 2.0]),
            Err(ObjectiveEvaluationError::Evaluation(
                EvalError::NonsmoothSource(_)
            ))
        ));
    }
}

#[test]
fn smooth_source_checks_survive_zero_masks_powers_and_directions() {
    let corner = function("Max", vec![Expr::symbol("x"), Expr::from_i64(0)]);
    for source in [
        corner.clone(),
        Expr::Mul(vec![Expr::from_i64(0), corner.clone()]),
        Expr::pow(corner, Expr::from_i64(0)),
    ] {
        assert!(compile(&source, &["x"]).try_eval_finite(&[0.0]).is_ok());
        let system = VerifiedResidualSystem::try_compile(&[source], &[Symbol::new("x")]).unwrap();
        assert!(matches!(
            system.evaluate_sparse(&[0.0]),
            Err(ResidualEvaluationError::Evaluation(
                EvalError::NonsmoothSource("Max")
            ))
        ));
        assert!(system.jacobian_vector_product(&[0.0], &[0.0]).is_err());
        assert!(
            system
                .jacobian_transpose_vector_product(&[0.0], &[0.0])
                .is_err()
        );
    }
}

#[test]
fn shared_plans_and_exported_derivative_programs_retain_selection() {
    let source = function("Min", vec![parse("x^2").unwrap(), Expr::from_i64(2)]);
    let first = compile(&source, &["x"]);
    let batch = CompiledBatch::try_from_programs(vec![first.clone(), first]).unwrap();
    assert!(batch.shared_subexpression_count() > 0);
    assert_eq!(batch.try_eval_finite(&[3.0]).unwrap(), [2.0, 2.0]);
    assert_eq!(batch.try_eval_finite(&[1.0]).unwrap(), [1.0, 1.0]);
    let system = VerifiedResidualSystem::try_compile(&[source], &[Symbol::new("x")]).unwrap();
    let restored =
        VerifiedResidualSystem::from_json_bytes(&system.to_json_bytes().unwrap()).unwrap();
    assert_eq!(restored.residuals(), system.residuals());
    assert_eq!(restored.evaluate_sparse(&[3.0]).unwrap().jacobian, [0.0]);
    assert_eq!(restored.evaluate_sparse(&[1.0]).unwrap().jacobian, [2.0]);
}

#[test]
fn portable_candidates_preserve_rounding_sensitive_selection_sources() {
    let variables = [Symbol::new("x")];
    // The source evaluates additions in its retained order: at x = 1,
    // (x - 2^54) + 2^54 rounds to zero. Algebraic cleanup would replace
    // this operand by x and reverse its strict ordering against 1/2.
    let rounded = Expr::Add(vec![
        Expr::from_i64(1_i64 << 54),
        Expr::from_i64(-(1_i64 << 54)),
        Expr::symbol("x"),
    ]);
    for tag in ["Min", "Max"] {
        let source = function(tag, vec![rounded.clone(), parse("1/2").unwrap()]);
        let sources = [source.clone()];
        let system = VerifiedResidualSystem::try_compile(&sources, &variables).unwrap();
        let bytes = encode_residual_candidate(&system, &mut Unbounded).unwrap();
        let candidate = decode_residual_candidate(&bytes, &mut Unbounded).unwrap();
        let simplified = [function(
            tag,
            vec![Expr::symbol("x"), parse("1/2").unwrap()],
        )];
        assert!(
            admit_residual_candidate(&simplified, &variables, candidate.clone(), &mut Unbounded,)
                .is_err()
        );
        let restored =
            admit_residual_candidate(&sources, &variables, candidate, &mut Unbounded).unwrap();

        let objective = VerifiedObjective::try_compile(&source, &variables).unwrap();
        let bytes = encode_objective_candidate(&objective, &mut Unbounded).unwrap();
        let candidate = decode_objective_candidate(&bytes, &mut Unbounded).unwrap();
        let restored_objective =
            admit_objective_candidate(&source, &variables, candidate, &mut Unbounded).unwrap();
        for (point, minimum, maximum) in
            [(1.0, (0.0, 1.0), (0.5, 0.0)), (4.0, (0.5, 0.0), (4.0, 1.0))]
        {
            let (value, derivative) = if tag == "Min" { minimum } else { maximum };
            let evaluated = restored.evaluate_sparse(&[point]).unwrap();
            assert_eq!(evaluated.residuals, [value]);
            assert_eq!(evaluated.jacobian, [derivative]);
            let evaluated = restored_objective.evaluate(&[point]).unwrap();
            assert_eq!(evaluated.value, value);
            assert_eq!(evaluated.gradient, [derivative]);
            assert_eq!(
                restored_objective
                    .hessian_vector_product(&[point], &[1.0])
                    .unwrap(),
                [0.0]
            );
        }
    }
}

struct InterruptAt {
    budget: Budget,
    checkpoints: usize,
    stop: usize,
}

impl BudgetMeter for InterruptAt {
    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        BudgetMeter::charge(&mut self.budget, dimension, amount)
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        BudgetMeter::charge_batch(&mut self.budget, charges)
    }

    fn checkpoint(&mut self) -> Result<(), MeterError> {
        self.checkpoints += 1;
        if self.checkpoints == self.stop {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }
}

#[test]
fn reduction_work_is_cumulative_and_cancellation_cannot_publish() {
    let source = function(
        "Max",
        vec![Expr::symbol("x"), Expr::from_i64(0), Expr::from_i64(1)],
    );
    let program = compile(&source, &["x"]);
    let limits = BudgetLimits::uniform(1_000_000, 37);
    let mut measured = InterruptAt {
        budget: Budget::new(limits),
        checkpoints: 0,
        stop: usize::MAX,
    };
    assert_eq!(
        program.try_eval_finite_with_meter(&[2.0], &mut measured),
        Ok(2.0)
    );
    let used = limits.dimensions[Dimension::ComputeSteps.index()]
        - measured.budget.remaining(Dimension::ComputeSteps);
    assert!(used >= 3);
    for stop in 1..=measured.checkpoints {
        let mut meter = InterruptAt {
            budget: Budget::new(limits),
            checkpoints: 0,
            stop,
        };
        assert!(matches!(
            program.try_eval_finite_with_meter(&[2.0], &mut meter),
            Err(EvalError::Meter(MeterError::Cancelled))
        ));
    }
    let mut limited = limits;
    limited.dimensions[Dimension::ComputeSteps.index()] = used - 1;
    assert!(matches!(
        program.try_eval_finite_with_meter(&[2.0], &mut Budget::new(limited)),
        Err(EvalError::Meter(_))
    ));
}
