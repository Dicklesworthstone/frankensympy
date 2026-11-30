//! Exact degree-filtered Hilbert data from the leading monomials of a
//! degree-compatible Gröbner basis. Inclusion–exclusion on monomial multiples
//! produces the numerator. A separate verifier partitions exponent space at
//! every generator coordinate and checks the series by finite differences.
#![forbid(unsafe_code)]

use fsym_budget::{BudgetMeter, Dimension};
use std::collections::BTreeMap;

// The checked bases admit at most eight variables, 64 generators and degree
// 256. Fixed-width exponents avoid allocation inside either recurrence.
type Point = [u32; 8];
const MAX_GRID: usize = 65_536;
const OVERFLOW: &str = "Hilbert integer arithmetic exceeded its envelope";

fn charge(meter: &mut impl BudgetMeter, steps: usize, bytes: usize) -> Result<(), String> {
    meter.checkpoint().map_err(|e| e.to_string())?;
    if bytes == 0 {
        return meter
            .charge(Dimension::ComputeSteps, steps.max(1) as u64)
            .map_err(|e| e.to_string());
    }
    meter
        .charge_batch(&[
            (Dimension::ComputeSteps, steps.max(1) as u64),
            (Dimension::MemoryBytes, bytes as u64),
            (Dimension::AllocationCount, 1),
        ])
        .map_err(|e| e.to_string())?;
    Ok(())
}

/// Reduced numerator in ascending degree, pole order at 1, and multiplicity.
/// The zero ring uses dimension -1 and multiplicity 0.
#[derive(Debug, PartialEq, Eq)]
pub struct HilbertSeries {
    numerator: Vec<i128>,
    dimension: i32,
    multiplicity: i128,
}

impl HilbertSeries {
    pub fn into_parts(self) -> (Vec<i128>, i32, i128) {
        (self.numerator, self.dimension, self.multiplicity)
    }
}

fn trim(poly: &mut Vec<i128>) {
    while poly.last() == Some(&0) {
        poly.pop();
    }
}

// Multiplication by (1 - X^g) in the ring of orthant indicators uses the
// componentwise maximum (the intersection of two translates), not addition.
fn generate(
    n: usize,
    generators: &[Point],
    max_degree: usize,
    meter: &mut impl BudgetMeter,
) -> Result<Vec<i128>, String> {
    let mut weights = BTreeMap::from([([0; 8], 1_i128)]);
    for g in generators {
        charge(meter, (n + 1) * 24 * weights.len(), 240 * weights.len())?;
        let mut next = weights.clone();
        for (point, weight) in &weights {
            let mut union = *point;
            for j in 0..n {
                union[j] = union[j].max(g[j]);
            }
            let value = next.entry(union).or_default();
            *value = value.checked_sub(*weight).ok_or(OVERFLOW)?;
        }
        next.retain(|_, value| *value != 0);
        if next.len() > MAX_GRID {
            return Err("Hilbert orthant limit exceeded".into());
        }
        weights = next;
    }
    charge(meter, weights.len() * (n + 1), (max_degree + 1) * 16)?;
    let mut raw = vec![0_i128; max_degree + 1];
    for (point, coefficient) in weights {
        let degree = point.iter().sum::<u32>() as usize;
        raw[degree] = raw[degree].checked_add(coefficient).ok_or(OVERFLOW)?;
    }
    trim(&mut raw);
    Ok(raw)
}

// The standard-monomial indicator is constant on each half-open cell.
// Its backward differences are the unique weights of the corner orthants.
// Independently aggregate those weights by total degree. The number of
// unbounded directions in each standard cell also gives an independent
// dimension, and the transverse widths of top cells give multiplicity.
fn verify(
    n: usize,
    generators: &[Point],
    axes: &[Vec<u32>],
    candidate: &[i128],
    meter: &mut impl BudgetMeter,
) -> Result<(i32, i128), String> {
    let cells = axes
        .iter()
        .try_fold(1_usize, |count, axis| {
            count.checked_mul(axis.len()).filter(|&c| c <= MAX_GRID)
        })
        .ok_or("Hilbert verification grid limit exceeded")?;
    charge(meter, cells * (n + 1) * (generators.len() + 3), cells * 24)?;
    let mut indicator = vec![0_i128; cells];
    let mut degrees = vec![0_usize; cells];
    let mut dimension = -1;
    let mut multiplicity = 0_i128;
    for (i, value) in indicator.iter_mut().enumerate() {
        // Periodic checks also observe cancellation while traversing a grid.
        if i % 256 == 0 {
            meter.checkpoint().map_err(|e| e.to_string())?;
        }
        let mut quotient = i;
        let mut corner = [0_u32; 8];
        let mut free = 0;
        let mut width = 1_i128;
        for (j, axis) in axes.iter().enumerate() {
            let k = quotient % axis.len();
            quotient /= axis.len();
            corner[j] = axis[k];
            degrees[i] += axis[k] as usize;
            if let Some(hi) = axis.get(k + 1) {
                width *= i128::from(hi - axis[k]);
            } else {
                free += 1;
            }
        }
        if generators.iter().any(|g| (0..n).all(|j| g[j] <= corner[j])) {
            continue;
        }
        *value = 1;
        if free > dimension {
            dimension = free;
            multiplicity = 0;
        }
        if free == dimension {
            multiplicity = multiplicity.checked_add(width).ok_or(OVERFLOW)?;
        }
    }
    let mut stride = 1;
    for axis in axes {
        charge(meter, cells, 0)?;
        for i in (stride..cells).rev() {
            if (i / stride) % axis.len() != 0 {
                indicator[i] -= indicator[i - stride];
            }
        }
        stride *= axis.len();
    }
    let length = degrees.iter().max().copied().unwrap_or(0) + 1;
    charge(meter, cells + length, length * 16)?;
    let mut reference = vec![0_i128; length];
    for (weight, degree) in indicator.into_iter().zip(degrees) {
        reference[degree] += weight;
    }
    trim(&mut reference);
    if reference != candidate {
        return Err("Hilbert numerator disagrees with standard-monomial counts".into());
    }
    Ok((dimension, multiplicity))
}

/// Compute the standard graded series for a monomial ideal in a declared ring.
/// To apply this to a nonhomogeneous ideal's total-degree filtration, the
/// caller must supply a checked basis in a degree-compatible order.
pub fn checked_monomial_hilbert_series(
    variables: usize,
    leading: &[Vec<u32>],
    generator_meter: &mut impl BudgetMeter,
    verifier_meter: &mut impl BudgetMeter,
) -> Result<HilbertSeries, String> {
    if variables > 8 || leading.len() > 64 {
        return Err("Hilbert ring or generator count exceeds checked bounds".into());
    }
    charge(
        generator_meter,
        (leading.len() + 1) * (variables + 1) * 8,
        8192,
    )?;
    let mut axes = vec![vec![0]; variables];
    let mut generators = Vec::with_capacity(leading.len());
    for row in leading {
        if row.len() != variables || row.iter().map(|&v| u64::from(v)).sum::<u64>() > 256 {
            return Err("Hilbert leading monomial exceeds ring or degree bounds".into());
        }
        let mut point = [0; 8];
        point[..variables].copy_from_slice(row);
        generators.push(point);
        for (axis, &v) in axes.iter_mut().zip(row) {
            axis.push(v);
        }
    }
    let mut max_degree = 0;
    for axis in &mut axes {
        axis.sort_unstable();
        axis.dedup();
        max_degree += *axis.last().expect("axis contains zero") as usize;
    }
    let mut numerator = generate(variables, &generators, max_degree, generator_meter)?;
    let (dimension, multiplicity) =
        verify(variables, &generators, &axes, &numerator, verifier_meter)?;
    if dimension >= 0 {
        // Cancel exactly the common factors predicted by independent cell
        // dimension. Division by 1-t is a coefficient prefix sum.
        for _ in dimension as usize..variables {
            charge(generator_meter, numerator.len(), 0)?;
            let mut prefix = 0_i128;
            for value in &mut numerator {
                prefix = prefix.checked_add(*value).ok_or(OVERFLOW)?;
                *value = prefix;
            }
            if numerator.pop() != Some(0) {
                return Err("Hilbert dimension does not match the series pole".into());
            }
        }
    }
    let at_one = numerator
        .iter()
        .try_fold(0_i128, |sum, &v| sum.checked_add(v))
        .ok_or(OVERFLOW)?;
    if at_one != multiplicity {
        return Err("Hilbert multiplicity disagrees with standard cells".into());
    }
    generator_meter.checkpoint().map_err(|e| e.to_string())?;
    verifier_meter.checkpoint().map_err(|e| e.to_string())?;
    Ok(HilbertSeries {
        numerator,
        dimension,
        multiplicity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_budget::{Budget, BudgetLimits};

    fn meter() -> Budget {
        Budget::new(BudgetLimits::uniform(64 << 20, 0))
    }

    fn series(n: usize, rows: &[Vec<u32>]) -> (Vec<i128>, i32, i128) {
        checked_monomial_hilbert_series(n, rows, &mut meter(), &mut meter())
            .unwrap()
            .into_parts()
    }

    #[test]
    fn zero_unit_and_constant_rings() {
        for n in 0..=8 {
            assert_eq!(series(n, &[]), (vec![1], n as i32, 1));
            assert_eq!(series(n, &[vec![0; n]]), (vec![], -1, 0));
        }
    }

    #[test]
    fn embedded_components_and_multiplicity() {
        // x^2=xy=0 leaves the line k[y] and one independent degree-one x.
        assert_eq!(series(2, &[vec![2, 0], vec![1, 1]]), (vec![1, 1, -1], 1, 1));
        // (x^2,y^3) in k[x,y,z] is a thickened line of degree 6.
        assert_eq!(
            series(3, &[vec![2, 0, 0], vec![0, 3, 0]]),
            (vec![1, 2, 2, 1], 1, 6)
        );
        // A finite quotient's degree counts its length, including nilpotents.
        assert_eq!(
            series(2, &[vec![2, 0], vec![1, 1], vec![0, 3]]),
            (vec![1, 2, 1], 0, 4)
        );
    }

    #[test]
    fn all_small_two_variable_ideals_match_direct_enumeration() {
        let pool = [
            vec![3, 0],
            vec![2, 1],
            vec![1, 2],
            vec![0, 3],
            vec![1, 1],
            vec![2, 0],
        ];
        for subset in 0..1 << pool.len() {
            let rows: Vec<_> = pool
                .iter()
                .enumerate()
                .filter(|(i, _)| subset & (1 << i) != 0)
                .map(|(_, mon)| mon.clone())
                .collect();
            let (p, dimension, _) = series(2, &rows);
            let mut predicted = vec![0; 12];
            for (v, c) in predicted.iter_mut().zip(p) {
                *v = c;
            }
            for _ in 0..dimension {
                for j in 1..predicted.len() {
                    predicted[j] += predicted[j - 1];
                }
            }
            for (d, &count) in predicted.iter().enumerate() {
                let actual = (0..=d)
                    .filter(|&a| {
                        !rows
                            .iter()
                            .any(|g| g[0] as usize <= a && g[1] as usize <= d - a)
                    })
                    .count();
                assert_eq!(count, actual as i128, "generators {rows:?} at degree {d}");
            }
        }
    }

    #[test]
    fn verifier_rejects_changed_middle_coefficient_and_truncation() {
        let g = [[1, 1, 0, 0, 0, 0, 0, 0]];
        let axes = [vec![0, 1], vec![0, 1]];
        for corrupt in [&[1, 1, -1][..], &[1][..], &[0, 1, -1][..]] {
            assert!(verify(2, &g, &axes, corrupt, &mut meter()).is_err());
        }
    }

    #[test]
    fn refuse_invalid_coordinates_limits_and_exhausted_ledgers() {
        for (n, rows) in [
            (2, vec![vec![1]]),
            (1, vec![vec![257]]),
            (9, vec![]),
            (1, vec![vec![1]; 65]),
        ] {
            assert!(checked_monomial_hilbert_series(n, &rows, &mut meter(), &mut meter()).is_err());
        }
        for exhaust_generator in [false, true] {
            let mut small = Budget::new(BudgetLimits::uniform(1, 0));
            let mut normal = meter();
            let (g, v) = if exhaust_generator {
                (&mut small, &mut normal)
            } else {
                (&mut normal, &mut small)
            };
            assert!(checked_monomial_hilbert_series(2, &[vec![1, 1]], g, v).is_err());
        }
        let rows = (1..8).map(|p| vec![p; 8]).collect::<Vec<_>>();
        assert!(
            checked_monomial_hilbert_series(8, &rows, &mut meter(), &mut meter())
                .unwrap_err()
                .contains("grid")
        );
    }
}
