use fsym_budget::{BudgetMeter, Dimension, MeterError};
use fsym_core::{
    BigRational, Expr, IntegralEnclosureWorkspace, QuadratureError, RootBoxError, Symbol,
};
use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;

fn q(value: i64) -> BigRational {
    BigRational::from_integer(value.into())
}

#[derive(Clone, Copy, Default)]
struct Counts {
    steps: u64,
    bytes: u64,
    allocations: u64,
}

#[derive(Default)]
struct ObservedMeter {
    counts: Rc<Cell<Counts>>,
    cancelled: Rc<Cell<bool>>,
}

impl BudgetMeter for ObservedMeter {
    fn checkpoint(&mut self) -> Result<(), MeterError> {
        if self.cancelled.get() {
            Err(MeterError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn charge(&mut self, dimension: Dimension, amount: u64) -> Result<(), MeterError> {
        let mut counts = self.counts.get();
        match dimension {
            Dimension::ComputeSteps => counts.steps += amount,
            Dimension::MemoryBytes => counts.bytes += amount,
            Dimension::AllocationCount => counts.allocations += amount,
            _ => {}
        }
        self.counts.set(counts);
        Ok(())
    }

    fn charge_batch(&mut self, charges: &[(Dimension, u64)]) -> Result<(), MeterError> {
        for &(dimension, amount) in charges {
            self.charge(dimension, amount)?;
        }
        Ok(())
    }
}

#[test]
fn repeated_exact_endpoints_reuse_numeric_work_but_still_pay_and_observe_cancellation() {
    let x = Symbol::new("reused_exp_x");
    let source = Expr::Function(
        "exp".into(),
        vec![Expr::Mul(vec![Expr::from_i64(-1), Expr::Sym(x.clone())])],
    );
    let mut meter = ObservedMeter::default();
    let counts = meter.counts.clone();
    let cancelled = meter.cancelled.clone();
    let mut workspace = IntegralEnclosureWorkspace::new(&source, &x, 16, &mut meter).unwrap();
    let before = counts.get();
    let first = workspace.enclose_cell(&q(0), &q(1)).unwrap();
    let warm = counts.get();
    let repeated = workspace.enclose_cell(&q(0), &q(1)).unwrap();
    let reused = counts.get();
    assert_eq!(first, repeated);
    assert!(reused.steps > warm.steps);
    assert!(reused.bytes > warm.bytes);
    assert!(reused.allocations > warm.allocations);
    assert!(reused.steps - warm.steps < warm.steps - before.steps);
    assert!(reused.allocations - warm.allocations < warm.allocations - before.allocations);

    // The next subdivision has an endpoint equal to the parent's midpoint;
    // independent source evaluation still encloses the same proper integral.
    let half = BigRational::new(1.into(), 2.into());
    let left = workspace.enclose_cell(&q(0), &half).unwrap();
    let right = workspace.enclose_cell(&half, &q(1)).unwrap();
    assert!(first.intersect(&left.add(&right)).is_some());
    cancelled.set(true);
    assert!(matches!(
        workspace.enclose_cell(&q(0), &q(1)),
        Err(QuadratureError::Enclosure(RootBoxError::Meter(
            MeterError::Cancelled
        )))
    ));
}

#[test]
fn a_warm_exponential_value_never_hides_a_later_original_source_pole() {
    let x = Symbol::new("held_cache_guard_x");
    let pole = Expr::Pow(
        Arc::new(Expr::Add(vec![Expr::Sym(x.clone()), Expr::from_i64(-1)])),
        Arc::new(Expr::from_i64(-1)),
    );
    // The identical exp(0) is evaluated first in both cells. Its numeric
    // reuse grants no permission to skip the held inverse after a zero.
    let source = Expr::Mul(vec![
        Expr::Function("exp".into(), vec![Expr::from_i64(0)]),
        Expr::from_i64(0),
        pole,
    ]);
    let mut meter = ObservedMeter::default();
    let mut workspace = IntegralEnclosureWorkspace::new(&source, &x, 16, &mut meter).unwrap();
    workspace.enclose_cell(&q(0), &q(0)).unwrap();
    assert!(matches!(
        workspace.enclose_cell(&q(1), &q(1)),
        Err(QuadratureError::Enclosure(
            RootBoxError::Domain(_) | RootBoxError::Ball(_)
        ))
    ));
}
