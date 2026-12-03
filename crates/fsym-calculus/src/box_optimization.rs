//! Deterministic proposals for tolerance-certified global box optimization.
//!
//! Search retains a complete dyadic partition, including regions that cannot
//! improve the current feasible point. It returns only an untrusted witness;
//! the independent core checker must replay every leaf and the original
//! objective at the point before an accepted receipt can be published.

use fsym_budget::{BudgetMeter, MeterError};
use fsym_core::{
    BallError, BigRational, BoxCellEnclosure, BoxExtremumKind, BoxOptimizationError,
    BoxOptimizationPrepared, BoxOptimizationWitness, BoxOptimizationWorkspace, BoxPartitionStep,
    Expr, MAX_BOX_OPTIMIZATION_DEPTH, MAX_BOX_OPTIMIZATION_LEAVES, RealBall, RootBoxError, Symbol,
};
use num_traits::{Signed, Zero};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

mod checkpoint;
pub use checkpoint::BoxOptimizationSearchCheckpoint;
pub mod checkpoint_transport;

type Result<T> = std::result::Result<T, BoxOptimizationError>;

pub use fsym_core::BoxOptimizationCounters;

/// A single cooperative batch can split at most this many cells. Each split
/// evaluates both children before the next completed search transition.
pub const MAX_BOX_OPTIMIZATION_ADVANCE_SPLITS: usize = MAX_BOX_OPTIMIZATION_LEAVES;

/// Absolute accuracy is checked independently from these search limits.
/// Raising the leaf cap never relaxes the requested global value gap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BoxOptimizationOptions {
    pub precision_digits: u32,
    pub max_leaves: usize,
}

impl Default for BoxOptimizationOptions {
    fn default() -> Self {
        Self {
            precision_digits: 32,
            max_leaves: MAX_BOX_OPTIMIZATION_LEAVES,
        }
    }
}

/// Candidate-generation state, never an accepted mathematical conclusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BoxOptimizationSearchStatus {
    Searching,
    Complete,
    Failed,
}

/// Counts are from completed tree transitions; evaluation_count also includes
/// attempted evaluations in a transition that failed. Complete means a full
/// candidate is available for the independent verifier, not that it passed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BoxOptimizationProgress {
    pub status: BoxOptimizationSearchStatus,
    pub leaf_count: usize,
    pub split_count: usize,
    pub evaluation_count: usize,
}

struct Cell {
    domain: Vec<RealBall>,
    depth: usize,
    optimistic_bound: Option<BigRational>,
    split_axis: Option<usize>,
    domain_failure: Option<BoxOptimizationError>,
}

enum Node {
    Leaf(Cell),
    Split {
        axis: usize,
        left: usize,
        right: usize,
    },
}

struct Incumbent {
    point: Vec<BigRational>,
    feasible_bound: BigRational,
}

fn reserve<T>(capacity: usize, label: &'static str) -> Result<Vec<T>> {
    let mut result = Vec::new();
    result
        .try_reserve_exact(capacity)
        .map_err(|_| RootBoxError::ResourceLimit(label))?;
    Ok(result)
}

fn rational_bytes(value: &BigRational) -> u64 {
    128 + 16 * (value.numer().limb_count() + value.denom().limb_count())
}

fn copy_point(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    point: &[BigRational],
) -> Result<Vec<BigRational>> {
    workspace.account(
        point.len() as u64 + 1,
        point.iter().map(rational_bytes).sum(),
        2 * point.len() as u64 + 1,
    )?;
    let mut result = reserve(point.len(), "optimization candidate point allocation")?;
    result.extend(point.iter().cloned());
    Ok(result)
}

// Endpoint extraction is exact rational arithmetic too. Use the workspace
// operations so its limb-weighted bounds apply before any products/reduction.
fn endpoint(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    value: &RealBall,
    upper: bool,
) -> Result<BigRational> {
    if upper {
        let negative_radius = workspace.difference(&BigRational::zero(), value.radius())?;
        workspace.difference(value.midpoint(), &negative_radius)
    } else {
        workspace.difference(value.midpoint(), value.radius())
    }
}

fn magnitude(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    value: BigRational,
) -> Result<BigRational> {
    if value.is_negative() {
        workspace.difference(&BigRational::zero(), &value)
    } else {
        Ok(value)
    }
}

fn improves(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    candidate: &BigRational,
    previous: &BigRational,
    kind: BoxExtremumKind,
) -> Result<bool> {
    let order = workspace.compare(candidate, previous)?;
    Ok(match kind {
        BoxExtremumKind::Minimum => order.is_lt(),
        BoxExtremumKind::Maximum => order.is_gt(),
    })
}

fn consider_point(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    point: &[BigRational],
    value: &RealBall,
    kind: BoxExtremumKind,
    incumbent: &mut Option<Incumbent>,
) -> Result<()> {
    // An upper endpoint is feasible for minimization; a lower endpoint is
    // feasible for maximization. A rounded midpoint is never an incumbent.
    let feasible_bound = endpoint(workspace, value, kind == BoxExtremumKind::Minimum)?;
    if let Some(previous) = incumbent
        && !improves(workspace, &feasible_bound, &previous.feasible_bound, kind)?
    {
        return Ok(());
    }
    *incumbent = Some(Incumbent {
        point: copy_point(workspace, point)?,
        feasible_bound,
    });
    Ok(())
}

fn widest_axis(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    domain: &[RealBall],
) -> Result<Option<usize>> {
    let mut widest = None::<usize>;
    for (axis, coordinate) in domain.iter().enumerate() {
        workspace.account(1, 0, 0)?;
        if coordinate.radius().is_zero() {
            continue;
        }
        if let Some(previous) = widest
            && !workspace
                .compare(coordinate.radius(), domain[previous].radius())?
                .is_gt()
        {
            continue;
        }
        widest = Some(axis);
    }
    Ok(widest)
}

/// The split score is radius * sup(abs(slope)), with a widest-coordinate
/// fallback. The omitted factor two is common to every coordinate. A face
/// proposal moves only coordinates whose whole-cell Lipschitz slope has a
/// proved sign; slopes spanning zero leave that coordinate at the center.
/// Continuous-only cells use width alone and cannot propose a monotone face.
fn analyze_cell(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    domain: &[RealBall],
    enclosure: &BoxCellEnclosure,
    kind: BoxExtremumKind,
) -> Result<(Option<usize>, Option<Vec<BigRational>>)> {
    let widest = widest_axis(workspace, domain)?;
    let Some(slopes) = enclosure.slope_bounds() else {
        return Ok((widest, None));
    };
    let mut weighted = None::<(usize, BigRational)>;
    let mut face = None::<Vec<BigRational>>;
    let zero = BigRational::zero();
    for (axis, (coordinate, derivative)) in domain.iter().zip(slopes).enumerate() {
        workspace.account(1, 0, 0)?;
        if coordinate.radius().is_zero() {
            continue;
        }
        let lower = endpoint(workspace, derivative, false)?;
        let upper = endpoint(workspace, derivative, true)?;
        let lower_sign = workspace.compare(&lower, &zero)?;
        let upper_sign = workspace.compare(&upper, &zero)?;
        let increasing = !lower_sign.is_lt() && upper_sign.is_gt();
        let decreasing = !upper_sign.is_gt() && lower_sign.is_lt();
        if increasing || decreasing {
            let upper_face = match kind {
                BoxExtremumKind::Minimum => decreasing,
                BoxExtremumKind::Maximum => increasing,
            };
            if face.is_none() {
                face = Some(copy_point(workspace, enclosure.center())?);
            }
            if let Some(point) = &mut face {
                point[axis] = endpoint(workspace, coordinate, upper_face)?;
            }
        }
        let lower = magnitude(workspace, lower)?;
        let upper = magnitude(workspace, upper)?;
        let largest = if workspace.compare(&lower, &upper)?.is_gt() {
            lower
        } else {
            upper
        };
        let score = workspace.multiply(coordinate.radius(), &largest)?;
        if score.is_zero() {
            continue;
        }
        if let Some((_, previous)) = &weighted
            && !workspace.compare(&score, previous)?.is_gt()
        {
            continue;
        }
        weighted = Some((axis, score));
    }
    Ok((weighted.map(|(axis, _)| axis).or(widest), face))
}

fn subdivision_can_resolve(error: &BoxOptimizationError) -> bool {
    matches!(
        error,
        BoxOptimizationError::Verification(
            RootBoxError::Domain(_)
                | RootBoxError::Ball(
                    BallError::DivisionByZero(_) | BallError::NonRealSquareRoot(_)
                )
        )
    )
}

fn evaluate_cell(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    domain: Vec<RealBall>,
    depth: usize,
    kind: BoxExtremumKind,
    incumbent: &mut Option<Incumbent>,
) -> Result<Cell> {
    match workspace.enclose_cell(&domain) {
        Ok(enclosure) => {
            consider_point(
                workspace,
                enclosure.center(),
                enclosure.center_value(),
                kind,
                incumbent,
            )?;
            let (split_axis, face) = analyze_cell(workspace, &domain, &enclosure, kind)?;
            if let Some(point) = face {
                let value = workspace.evaluate_point(&point)?;
                consider_point(workspace, &point, &value, kind, incumbent)?;
            }
            let optimistic_bound = endpoint(
                workspace,
                enclosure.range(),
                kind == BoxExtremumKind::Maximum,
            )?;
            Ok(Cell {
                domain,
                depth,
                optimistic_bound: Some(optimistic_bound),
                split_axis,
                domain_failure: None,
            })
        }
        Err(error) if subdivision_can_resolve(&error) => {
            let split_axis = widest_axis(workspace, &domain)?;
            Ok(Cell {
                domain,
                depth,
                optimistic_bound: None,
                split_axis,
                domain_failure: Some(error),
            })
        }
        Err(error) => Err(error),
    }
}

fn leaf(nodes: &[Node], index: usize) -> Result<&Cell> {
    match nodes.get(index) {
        Some(Node::Leaf(cell)) => Ok(cell),
        _ => Err(BoxOptimizationError::InvalidPartition(
            "internal proposal leaf index",
        )),
    }
}

/// Read retained leaves and prepared children without publishing the children
/// in the live tree. Their indices are the positions of the eventual append.
struct LeafView<'a> {
    nodes: &'a [Node],
    children: &'a [Cell],
}

impl LeafView<'_> {
    fn get(&self, index: usize) -> Result<&Cell> {
        if index < self.nodes.len() {
            leaf(self.nodes, index)
        } else {
            self.children
                .get(index - self.nodes.len())
                .ok_or(BoxOptimizationError::InvalidPartition(
                    "internal prepared child index",
                ))
        }
    }
}

// A custom heap meters every rational comparison. std::BinaryHeap's Ord
// implementation could not propagate cancellation or charge its arithmetic.
// Unknown-domain leaves come first, and insertion indices break exact ties.
fn higher_priority(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    leaves: &LeafView<'_>,
    first: usize,
    second: usize,
    kind: BoxExtremumKind,
) -> Result<bool> {
    workspace.account(1, 0, 0)?;
    let order = match (
        &leaves.get(first)?.optimistic_bound,
        &leaves.get(second)?.optimistic_bound,
    ) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(left), Some(right)) => {
            let order = workspace.compare(left, right)?;
            match kind {
                BoxExtremumKind::Minimum => order,
                BoxExtremumKind::Maximum => order.reverse(),
            }
        }
    };
    Ok(order.is_lt() || (order.is_eq() && first < second))
}

fn heap_push(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    leaves: &LeafView<'_>,
    heap: &mut Vec<usize>,
    index: usize,
    kind: BoxExtremumKind,
) -> Result<()> {
    workspace.account(1, 0, 0)?;
    heap.push(index);
    let mut child = heap.len() - 1;
    while child != 0 {
        workspace.account(4, 0, 0)?;
        let parent = (child - 1) / 2;
        if !higher_priority(workspace, leaves, heap[child], heap[parent], kind)? {
            break;
        }
        heap.swap(child, parent);
        child = parent;
    }
    Ok(())
}

fn heap_pop(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    leaves: &LeafView<'_>,
    heap: &mut Vec<usize>,
    kind: BoxExtremumKind,
) -> Result<()> {
    workspace.account(1, 0, 0)?;
    heap.swap_remove(0);
    let mut parent = 0usize;
    while 2 * parent + 1 < heap.len() {
        workspace.account(4, 0, 0)?;
        let mut child = 2 * parent + 1;
        if child + 1 < heap.len()
            && higher_priority(workspace, leaves, heap[child + 1], heap[child], kind)?
        {
            child += 1;
        }
        if !higher_priority(workspace, leaves, heap[child], heap[parent], kind)? {
            break;
        }
        heap.swap(child, parent);
        parent = child;
    }
    Ok(())
}

fn serialize_partition(
    workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
    nodes: &[Node],
) -> Result<Vec<BoxPartitionStep>> {
    workspace.account(
        1,
        (nodes.len() * std::mem::size_of::<BoxPartitionStep>()
            + (MAX_BOX_OPTIMIZATION_DEPTH + 1) * std::mem::size_of::<usize>()) as u64,
        2,
    )?;
    let mut partition = reserve(nodes.len(), "optimization partition allocation")?;
    let mut pending = reserve(
        MAX_BOX_OPTIMIZATION_DEPTH + 1,
        "optimization traversal allocation",
    )?;
    pending.push(0usize);
    while let Some(index) = pending.pop() {
        workspace.account(1, 0, 0)?;
        match nodes.get(index) {
            Some(Node::Leaf(_)) => partition.push(BoxPartitionStep::Leaf),
            Some(Node::Split { axis, left, right }) => {
                partition.push(BoxPartitionStep::Split { axis: *axis });
                pending.push(*right);
                pending.push(*left);
            }
            None => {
                return Err(BoxOptimizationError::InvalidPartition(
                    "internal proposal tree index",
                ));
            }
        }
    }
    Ok(partition)
}

fn check_options(options: BoxOptimizationOptions) -> Result<()> {
    if !(1..=MAX_BOX_OPTIMIZATION_LEAVES).contains(&options.max_leaves) {
        return Err(RootBoxError::ResourceLimit(
            "requested optimization leaf count must be 1 through 1024",
        )
        .into());
    }
    Ok(())
}

struct SearchFrontier {
    nodes: Vec<Node>,
    heap: Vec<usize>,
    incumbent: Option<Incumbent>,
    leaf_count: usize,
    gap: Option<BigRational>,
    witness: Option<BoxOptimizationWitness>,
    // A committed split may survive cancellation before its convergence
    // check completes. Successful batches do not repeat that check.
    needs_settle: bool,
}

impl SearchFrontier {
    fn new(
        workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
        domain: &[RealBall],
        kind: BoxExtremumKind,
        options: BoxOptimizationOptions,
    ) -> Result<Self> {
        // Workspace admission has already reserved the bounded tree and heap
        // storage; rational payloads are charged separately before copying.
        let mut nodes = reserve(
            2 * options.max_leaves - 1,
            "optimization search tree allocation",
        )?;
        let mut heap = reserve(options.max_leaves, "optimization priority heap allocation")?;
        workspace.account(
            domain.len() as u64 + 1,
            domain
                .iter()
                .map(|value| rational_bytes(value.midpoint()) + rational_bytes(value.radius()))
                .sum(),
            4 * domain.len() as u64 + 1,
        )?;
        let mut root_domain = reserve(domain.len(), "optimization root domain allocation")?;
        root_domain.extend(domain.iter().cloned());
        let mut incumbent = None;
        let first = evaluate_cell(workspace, root_domain, 0, kind, &mut incumbent)?;
        nodes.push(Node::Leaf(first));
        heap.push(0);
        Ok(Self {
            nodes,
            heap,
            incumbent,
            leaf_count: 1,
            gap: None,
            witness: None,
            needs_settle: true,
        })
    }

    /// Establish convergence or the next valid split at each batch boundary.
    /// Every leaf stays in the cover, including leaves unable to improve the
    /// incumbent. Unknown-domain leaves have priority until discharged.
    fn settle(
        &mut self,
        workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
        kind: BoxExtremumKind,
        absolute_tolerance: &BigRational,
        options: BoxOptimizationOptions,
    ) -> Result<()> {
        workspace.account(1, 0, 0)?;
        let selected = *self
            .heap
            .first()
            .ok_or(BoxOptimizationError::InvalidPartition(
                "internal empty proposal heap",
            ))?;
        let cell = leaf(&self.nodes, selected)?;
        let mut settled_gap = None;
        let mut witness = None;
        if let (Some(bound), Some(best)) = (&cell.optimistic_bound, &self.incumbent) {
            let gap = match kind {
                BoxExtremumKind::Minimum => workspace.difference(&best.feasible_bound, bound)?,
                BoxExtremumKind::Maximum => workspace.difference(bound, &best.feasible_bound)?,
            };
            if gap.is_negative() {
                return Err(BoxOptimizationError::InconsistentEnclosure);
            }
            let complete = !workspace.compare(&gap, absolute_tolerance)?.is_gt();
            settled_gap = Some(gap);
            if complete {
                let partition = serialize_partition(workspace, &self.nodes)?;
                let point = copy_point(workspace, &best.point)?;
                witness = Some(BoxOptimizationWitness {
                    partition,
                    point,
                    precision_digits: options.precision_digits,
                });
            }
        }
        if witness.is_none()
            && (self.leaf_count >= options.max_leaves
                || cell.depth >= MAX_BOX_OPTIMIZATION_DEPTH
                || cell.split_axis.is_none())
        {
            return Err(cell
                .domain_failure
                .clone()
                .unwrap_or(BoxOptimizationError::AccuracyNotReached));
        }
        // No partial convergence state escapes if any comparison, copy or
        // cancellation fails. The retained cover remains ready to settle.
        workspace.account(1, 0, 0)?;
        self.gap = settled_gap;
        self.witness = witness;
        self.needs_settle = false;
        Ok(())
    }

    fn split(
        &mut self,
        workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
        kind: BoxExtremumKind,
    ) -> Result<()> {
        let selected = *self
            .heap
            .first()
            .ok_or(BoxOptimizationError::InvalidPartition(
                "internal empty proposal heap",
            ))?;
        let cell = leaf(&self.nodes, selected)?;
        let axis = cell
            .split_axis
            .ok_or(BoxOptimizationError::AccuracyNotReached)?;
        let depth = cell.depth + 1;
        // Child evaluation can improve an incumbent before the second child
        // fails. Keep an accounted private copy until both are complete.
        let mut incumbent = if let Some(best) = &self.incumbent {
            workspace.account(1, rational_bytes(&best.feasible_bound), 2)?;
            Some(Incumbent {
                point: copy_point(workspace, &best.point)?,
                feasible_bound: best.feasible_bound.clone(),
            })
        } else {
            None
        };
        let (left_domain, right_domain) = workspace.bisect(&cell.domain, axis)?;
        let children = [
            evaluate_cell(workspace, left_domain, depth, kind, &mut incumbent)?,
            evaluate_cell(workspace, right_domain, depth, kind, &mut incumbent)?,
        ];
        // Metered heap comparisons may cancel after arbitrary swaps. Stage
        // the small index buffer rather than mutating the retained heap.
        let heap_capacity = self.heap.len() + 1;
        workspace.account(
            heap_capacity as u64,
            (heap_capacity * std::mem::size_of::<usize>()) as u64,
            1,
        )?;
        let mut heap = reserve(heap_capacity, "prepared optimization heap allocation")?;
        heap.extend_from_slice(&self.heap);
        let leaves = LeafView {
            nodes: &self.nodes,
            children: &children,
        };
        heap_pop(workspace, &leaves, &mut heap, kind)?;
        let left_index = self.nodes.len();
        let right_index = left_index + 1;
        heap_push(workspace, &leaves, &mut heap, left_index, kind)?;
        heap_push(workspace, &leaves, &mut heap, right_index, kind)?;
        if self.nodes.capacity() - self.nodes.len() < 2 {
            return Err(BoxOptimizationError::InvalidPartition(
                "internal optimization tree capacity",
            ));
        }
        workspace.account(1, 0, 0)?;
        // This complete transition commits without allocation, arithmetic,
        // cancellation or other fallible work. Every earlier split survives.
        let [left, right] = children;
        self.nodes.push(Node::Leaf(left));
        self.nodes.push(Node::Leaf(right));
        self.nodes[selected] = Node::Split {
            axis,
            left: left_index,
            right: right_index,
        };
        self.heap = heap;
        self.incumbent = incumbent;
        self.leaf_count += 1;
        self.gap = None;
        self.needs_settle = true;
        Ok(())
    }

    fn advance(
        &mut self,
        workspace: &mut BoxOptimizationWorkspace<'_, impl BudgetMeter>,
        kind: BoxExtremumKind,
        absolute_tolerance: &BigRational,
        options: BoxOptimizationOptions,
        max_splits: usize,
    ) -> Result<()> {
        if self.needs_settle {
            self.settle(workspace, kind, absolute_tolerance, options)?;
            if self.witness.is_some() {
                return Ok(());
            }
        }
        for _ in 0..max_splits {
            self.split(workspace, kind)?;
            self.settle(workspace, kind, absolute_tolerance, options)?;
            if self.witness.is_some() {
                break;
            }
        }
        Ok(())
    }
}

/// Owned best-first optimization that yields after a bounded number of splits.
///
/// Original source, coordinates, exact domain, kind, tolerance and options are
/// frozen at construction. The same frontier, feasible incumbent and intrinsic
/// work counters survive every advance. Callers supply their same cumulative
/// ordinary ledger; verification consumes a separately protected allowance.
///
/// Cancellation preserves every complete split and discards only the private
/// unfinished transition. A fresh request may checkpoint or resume that cover;
/// all attempted work remains charged. Other attempted-work errors are terminal
/// and expose no candidate or resumable frontier. Subsequent advances return
/// that stored cause without spending more budget. Invalid batch sizes are
/// rejected before work and leave a live search unchanged.
pub struct BoxOptimizationSearch {
    prepared: BoxOptimizationPrepared,
    frontier: SearchFrontier,
    kind: BoxExtremumKind,
    absolute_tolerance: BigRational,
    options: BoxOptimizationOptions,
    failure: Option<BoxOptimizationError>,
}

impl BoxOptimizationSearch {
    /// Preflight and freeze the bindings, then evaluate the root cell. A
    /// monotone or otherwise immediately tight objective may already finish.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        objective: &Expr,
        variables: &[Symbol],
        domain: &[RealBall],
        kind: BoxExtremumKind,
        absolute_tolerance: &BigRational,
        options: BoxOptimizationOptions,
        meter: &mut impl BudgetMeter,
    ) -> Result<Self> {
        meter.checkpoint().map_err(RootBoxError::from)?;
        check_options(options)?;
        let mut prepared = BoxOptimizationPrepared::new(
            objective,
            variables,
            domain,
            options.precision_digits,
            meter,
        )?;
        let (absolute_tolerance, frontier) = prepared.with_workspace(meter, |workspace| {
            if !workspace
                .compare(absolute_tolerance, &BigRational::zero())?
                .is_gt()
            {
                return Err(BoxOptimizationError::InvalidTolerance);
            }
            workspace.account(1, rational_bytes(absolute_tolerance), 2)?;
            let absolute_tolerance = absolute_tolerance.clone();
            let mut frontier = SearchFrontier::new(workspace, domain, kind, options)?;
            frontier.settle(workspace, kind, &absolute_tolerance, options)?;
            Ok((absolute_tolerance, frontier))
        })?;
        Ok(Self {
            prepared,
            frontier,
            kind,
            absolute_tolerance,
            options,
            failure: None,
        })
    }

    /// Perform at most max_splits completed bisections. Progress and candidate
    /// selection do not depend on where successful batches yield. Cancellation
    /// retains a complete resumable cover and all caller/intrinsic consumption;
    /// any other attempted-work error remains terminal.
    pub fn advance(
        &mut self,
        max_splits: usize,
        meter: &mut impl BudgetMeter,
    ) -> Result<BoxOptimizationProgress> {
        if let Some(error) = &self.failure {
            return Err(error.clone());
        }
        if !(1..=MAX_BOX_OPTIMIZATION_ADVANCE_SPLITS).contains(&max_splits) {
            return Err(RootBoxError::ResourceLimit(
                "requested optimization batch must be 1 through 1024 splits",
            )
            .into());
        }
        if self.frontier.witness.is_some() {
            return Ok(self.progress());
        }
        // Poison before work so unwinding still leaves a terminal object.
        // Typed cancellation can clear it because every fallible transition
        // prepares private state and preserves the last complete live cover.
        self.failure = Some(BoxOptimizationError::InvalidPartition(
            "interrupted optimization search transition",
        ));
        let result = self.prepared.with_workspace(meter, |workspace| {
            self.frontier.advance(
                workspace,
                self.kind,
                &self.absolute_tolerance,
                self.options,
                max_splits,
            )
        });
        match result {
            Ok(()) => {
                self.failure = None;
                Ok(self.progress())
            }
            Err(error @ BoxOptimizationError::Verification(RootBoxError::Meter(
                MeterError::Cancelled,
            ))) => {
                self.failure = None;
                Err(error)
            }
            Err(error) => {
                self.failure = Some(error.clone());
                Err(error)
            }
        }
    }

    pub fn progress(&self) -> BoxOptimizationProgress {
        BoxOptimizationProgress {
            status: if self.failure.is_some() {
                BoxOptimizationSearchStatus::Failed
            } else if self.frontier.witness.is_some() {
                BoxOptimizationSearchStatus::Complete
            } else {
                BoxOptimizationSearchStatus::Searching
            },
            leaf_count: self.frontier.leaf_count,
            split_count: self.frontier.leaf_count - 1,
            evaluation_count: self.prepared.counters().evaluations,
        }
    }

    /// Borrow only a completed candidate. Independent replay is still needed
    /// before publishing an accepted result; this read consumes no allowance.
    pub fn completed_witness(&self) -> Option<&BoxOptimizationWitness> {
        if self.failure.is_some() {
            None
        } else {
            self.frontier.witness.as_ref()
        }
    }

    /// Move out a completed candidate without cloning its bounded buffers.
    pub fn into_completed_witness(self) -> Option<BoxOptimizationWitness> {
        if self.failure.is_some() {
            None
        } else {
            self.frontier.witness
        }
    }

    pub fn failure(&self) -> Option<&BoxOptimizationError> {
        self.failure.as_ref()
    }

    pub fn objective(&self) -> &Expr {
        self.prepared.objective()
    }

    pub fn variables(&self) -> &[Symbol] {
        self.prepared.variables()
    }

    pub fn domain(&self) -> &[RealBall] {
        self.prepared.domain()
    }

    pub fn kind(&self) -> BoxExtremumKind {
        self.kind
    }

    pub fn absolute_tolerance(&self) -> &BigRational {
        &self.absolute_tolerance
    }

    pub fn options(&self) -> BoxOptimizationOptions {
        self.options
    }

    pub fn counters(&self) -> BoxOptimizationCounters {
        self.prepared.counters()
    }

    /// The current exact feasible point proposal, without accepted evidence.
    pub fn incumbent_point(&self) -> Option<&[BigRational]> {
        if self.failure.is_some() {
            None
        } else {
            self.frontier
                .incumbent
                .as_ref()
                .map(|best| best.point.as_slice())
        }
    }

    /// Candidate feasible upper bound for a minimum, lower bound for a maximum.
    pub fn incumbent_bound(&self) -> Option<&BigRational> {
        if self.failure.is_some() {
            None
        } else {
            self.frontier
                .incumbent
                .as_ref()
                .map(|best| &best.feasible_bound)
        }
    }

    /// Candidate global lower bound for a minimum, upper bound for a maximum.
    /// An unresolved original-source domain obligation makes it unavailable.
    pub fn optimistic_bound(&self) -> Option<&BigRational> {
        if self.failure.is_some() {
            return None;
        }
        match self.frontier.nodes.get(*self.frontier.heap.first()?)? {
            Node::Leaf(cell) => cell.optimistic_bound.as_ref(),
            Node::Split { .. } => None,
        }
    }

    /// Candidate value gap at the last complete transition, never a receipt.
    pub fn value_gap(&self) -> Option<&BigRational> {
        if self.failure.is_some() {
            None
        } else {
            self.frontier.gap.as_ref()
        }
    }
}

/// Propose a complete finite-box partition and an exact feasible point.
///
/// This blocking convenience function drives the same bounded continuation
/// used by interactive callers. All work remains cumulative, all cells stay
/// covered, and only the independent core verifier may accept the witness.
#[allow(clippy::too_many_arguments)]
pub fn propose_box_optimization(
    objective: &Expr,
    variables: &[Symbol],
    domain: &[RealBall],
    kind: BoxExtremumKind,
    absolute_tolerance: &BigRational,
    options: BoxOptimizationOptions,
    meter: &mut impl BudgetMeter,
) -> Result<BoxOptimizationWitness> {
    let mut search = BoxOptimizationSearch::new(
        objective,
        variables,
        domain,
        kind,
        absolute_tolerance,
        options,
        meter,
    )?;
    while search.completed_witness().is_none() {
        search.advance(MAX_BOX_OPTIMIZATION_ADVANCE_SPLITS, meter)?;
    }
    search
        .into_completed_witness()
        .ok_or(BoxOptimizationError::InconsistentEnclosure)
}
