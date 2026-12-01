//! Simultaneous row and column permutations expose diagonal blocks for exact
//! determinants. The acyclic graph of strongly connected components orders
//! these blocks triangularly, and the two permutation signs cancel.

use crate::{Matrix, MatrixError, determinant_meter_error};
use fsym_budget::{BudgetMeter, Dimension};

fn charge_scan(meter: &mut impl BudgetMeter, n: usize) -> Result<(), MatrixError> {
    meter.checkpoint().map_err(determinant_meter_error)?;
    meter
        .charge(Dimension::ComputeSteps, (n + 1) as u64)
        .map_err(determinant_meter_error)
}

impl Matrix {
    /// Find principal blocks in the admitted square source using Kosaraju's
    /// algorithm. Return original axis indices grouped by block and exclusive
    /// block ends. Read edges directly from the source with linear scratch.
    pub(super) fn determinant_blocks(
        &self,
        meter: &mut impl BudgetMeter,
    ) -> Result<(Vec<usize>, Vec<usize>), MatrixError> {
        let n = self.rows;
        meter
            .charge_batch(&[
                (Dimension::AllocationCount, 5),
                (
                    Dimension::MemoryBytes,
                    (n * (size_of::<bool>() + 5 * size_of::<usize>())) as u64,
                ),
            ])
            .map_err(determinant_meter_error)?;
        let mut seen = vec![false; n];
        let mut stack = Vec::with_capacity(n);
        let mut finish = Vec::with_capacity(n);
        // Charge each complete row/column scan as it starts. A dense square
        // source has at most 512 cells between these cancellation checks.
        for root in 0..n {
            if seen[root] {
                continue;
            }
            charge_scan(meter, n)?;
            seen[root] = true;
            stack.push((root, 0));
            while let Some((row, next)) = stack.last_mut() {
                if *next == n {
                    meter.checkpoint().map_err(determinant_meter_error)?;
                    finish.push(*row);
                    stack.pop();
                    continue;
                }
                let col = *next;
                *next += 1;
                if !seen[col] && !self.data[*row * n + col].is_zero() {
                    charge_scan(meter, n)?;
                    seen[col] = true;
                    stack.push((col, 0));
                }
            }
        }

        seen.fill(false);
        let mut axes = Vec::with_capacity(n);
        let mut ends = Vec::with_capacity(n);
        for root in finish.into_iter().rev() {
            if seen[root] {
                continue;
            }
            // The portion appended for this component doubles as the queue
            // for traversal in the transpose. Never copy the source matrix.
            let mut cursor = axes.len();
            axes.push(root);
            seen[root] = true;
            while cursor < axes.len() {
                charge_scan(meter, n)?;
                let col = axes[cursor];
                cursor += 1;
                for (row, visited) in seen.iter_mut().enumerate() {
                    if !*visited && !self.data[row * n + col].is_zero() {
                        *visited = true;
                        axes.push(row);
                    }
                }
            }
            ends.push(axes.len());
        }
        Ok((axes, ends))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fsym_core::{BigRational, Expr};

    #[test]
    fn hidden_components_carry_pivoted_rational_determinants() {
        let n = 140;
        let mut a = Matrix::eye(n).unwrap();
        // The outer two axes form a block with determinant -3/2. It
        // straddles every contiguous cut, even though its size is just two.
        a.data[0] = Expr::from_i64(0);
        a.data[n - 1] = Expr::Rational(BigRational::new(3.into(), 4.into()));
        a.data[(n - 1) * n] = Expr::from_i64(2);
        // A one-way link to a separate block of determinant -5.
        a.data[1] = Expr::from_i64(11);
        a.data[n + 2] = Expr::from_i64(2);
        a.data[2 * n + 1] = Expr::from_i64(3);
        let expected = Expr::Rational(BigRational::new(15.into(), 2.into()));
        assert_eq!(a.det().unwrap(), expected);
        assert_eq!(a.transpose().det().unwrap(), expected);
        a.data[2 * n + 2] = Expr::from_i64(6);
        assert_eq!(a.det().unwrap(), Expr::from_i64(0));
    }

    #[test]
    fn components_match_mutual_reachability_on_all_four_axis_patterns() {
        let n = 4;
        for mask in 0..(1u32 << 12) {
            let mut a = Matrix::eye(n).unwrap();
            let mut reachable = [[false; 4]; 4];
            let mut bit = 0;
            for (r, row) in reachable.iter_mut().enumerate() {
                for (c, value) in row.iter_mut().enumerate() {
                    if r == c {
                        *value = true;
                    } else {
                        *value = mask & (1 << bit) != 0;
                        bit += 1;
                        if *value {
                            a.data[r * n + c] = Expr::from_i64(1);
                        }
                    }
                }
            }
            for k in 0..n {
                for i in 0..n {
                    for j in 0..n {
                        let via_k = reachable[i][k] && reachable[k][j];
                        reachable[i][j] |= via_k;
                    }
                }
            }
            let (axes, ends) = a.determinant_blocks(&mut fsym_budget::Unbounded).unwrap();
            let mut owner = [usize::MAX; 4];
            let mut start = 0;
            for (id, end) in ends.into_iter().enumerate() {
                for &axis in &axes[start..end] {
                    assert_eq!(owner[axis], usize::MAX);
                    owner[axis] = id;
                }
                start = end;
            }
            assert!(owner.iter().all(|&id| id != usize::MAX));
            for i in 0..n {
                for j in 0..n {
                    assert_eq!(owner[i] == owner[j], reachable[i][j] && reachable[j][i]);
                }
            }
        }
    }
}
