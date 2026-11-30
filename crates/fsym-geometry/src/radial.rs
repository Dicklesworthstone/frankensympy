//! Exact intersections of rational Euclidean circles and spheres with linear entities.

use super::{
    BigRational as Q, Circle, Expr, GeometryError, Point2D, Point3D, Sphere, numeric_value,
};
use fsym_simplify::simplify;
use std::cmp::Ordering;
use std::sync::Arc;

/// Admissible parameter values in P + t(Q - P).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LinearDomain {
    Line,
    Ray,
    Segment,
}

type Vector = [Q; 3];

fn exact(expr: &Expr) -> Result<Q, GeometryError> {
    let bits = match expr {
        Expr::Integer(n) => n.bits(),
        Expr::Rational(q) => q.numer().bits().max(q.denom().bits()),
        _ => return Err(GeometryError::SymbolicDegeneracyUndetermined),
    };
    if bits > 4096 {
        return Err(GeometryError::IntersectionCoordinateLimit);
    }
    numeric_value(expr).ok_or(GeometryError::SymbolicDegeneracyUndetermined)
}

fn xy(p: &Point2D) -> Result<Vector, GeometryError> {
    Ok([exact(&p.x)?, exact(&p.y)?, 0.into()])
}

fn xyz(p: &Point3D) -> Result<Vector, GeometryError> {
    Ok([exact(&p.x)?, exact(&p.y)?, exact(&p.z)?])
}

fn difference(p: &Vector, q: &Vector) -> Vector {
    std::array::from_fn(|i| &p[i] - &q[i])
}

fn dot(p: &Vector, q: &Vector) -> Q {
    &p[0] * &q[0] + &p[1] * &q[1] + &p[2] * &q[2]
}

fn rational(q: Q) -> Expr {
    if q.is_integer() {
        Expr::Integer(q.to_integer())
    } else {
        Expr::Rational(q)
    }
}

fn radical(d: &Q) -> Expr {
    if let (Some(n), Some(m)) = (d.numer().sqrt(), d.denom().sqrt())
        && &n * &n == *d.numer()
        && &m * &m == *d.denom()
    {
        return rational(Q::new(n, m));
    }
    simplify(&Expr::Pow(
        Arc::new(rational(d.clone())),
        Arc::new(rational(Q::new(1.into(), 2.into()))),
    ))
}

// Compare sign * sqrt(d) to a rational bound. Squaring is valid only after
// checking signs; this keeps irrational roots arbitrarily near endpoints exact.
fn compare_root(d: &Q, positive: bool, bound: &Q) -> Ordering {
    let zero = Q::from(0);
    if positive && bound < &zero {
        return Ordering::Greater;
    }
    if !positive && bound > &zero {
        return Ordering::Less;
    }
    let comparison = d.cmp(&(bound * bound));
    if positive {
        comparison
    } else {
        comparison.reverse()
    }
}

fn intersect(
    center: &Vector,
    radius: &Q,
    start: &Vector,
    direction: &Vector,
    domain: LinearDomain,
) -> Result<Vec<[Expr; 3]>, GeometryError> {
    let offset = difference(start, center);
    let a = dot(direction, direction);
    let b = dot(&offset, direction);
    let c = dot(&offset, &offset) - radius * radius;
    let zero = Q::from(0);
    if a == zero {
        if domain != LinearDomain::Segment {
            return Err(GeometryError::CoincidentPoints);
        }
        return Ok(if c == zero {
            vec![start.clone().map(rational)]
        } else {
            vec![]
        });
    }
    let disc = &b * &b - &a * &c;
    if disc < zero {
        return Ok(vec![]);
    }

    // For each coordinate, x = base + sign * coefficient * sqrt(disc).
    let slope: Vector = std::array::from_fn(|i| &direction[i] / &a);
    let base: Vector = std::array::from_fn(|i| &start[i] - &slope[i] * &b);
    // Absorb each rational scale into its radicand so reparametrizing a line
    // cannot change its returned quadratic coordinates.
    let offsets: [Expr; 3] = std::array::from_fn(|i| radical(&(&slope[i] * &slope[i] * &disc)));
    let mut points = Vec::with_capacity(2);
    // Use lexicographic Cartesian order independently of the supplied linear orientation.
    let descending = direction
        .iter()
        .find(|v| *v != &zero)
        .is_some_and(|v| v < &zero);
    for positive in [descending, !descending] {
        if !positive && disc == zero {
            continue;
        }
        if domain != LinearDomain::Line && compare_root(&disc, positive, &b).is_lt() {
            continue;
        }
        if domain == LinearDomain::Segment && compare_root(&disc, positive, &(&a + &b)).is_gt() {
            continue;
        }
        let point = std::array::from_fn(|i| {
            let offset = if positive == (slope[i] >= zero) {
                offsets[i].clone()
            } else {
                Expr::Mul(vec![Expr::from_i64(-1), offsets[i].clone()])
            };
            simplify(&Expr::Add(vec![rational(base[i].clone()), offset]))
        });
        points.push(point);
    }
    Ok(points)
}

fn points2(points: Vec<[Expr; 3]>) -> Vec<Point2D> {
    points
        .into_iter()
        .map(|[x, y, _]| Point2D::new(x, y))
        .collect()
}

impl Circle {
    /// Intersect this circle with a rational planar line, ray, or closed segment.
    pub fn intersect_linear(
        &self,
        p: &Point2D,
        q: &Point2D,
        domain: LinearDomain,
    ) -> Result<Vec<Point2D>, GeometryError> {
        let p = xy(p)?;
        let direction = difference(&xy(q)?, &p);
        Ok(points2(intersect(
            &xy(self.center())?,
            &exact(self.radius())?,
            &p,
            &direction,
            domain,
        )?))
    }

    /// None represents coincident circles. Some contains every isolated intersection point.
    pub fn intersect_circle(&self, other: &Self) -> Result<Option<Vec<Point2D>>, GeometryError> {
        let p = xy(self.center())?;
        let v = difference(&xy(other.center())?, &p);
        let norm = dot(&v, &v);
        let r = exact(self.radius())?;
        let s = exact(other.radius())?;
        if norm == Q::from(0) {
            return Ok(if r != s {
                Some(vec![])
            } else if r == Q::from(0) {
                Some(vec![self.center().clone()])
            } else {
                None
            });
        }
        // Subtract the two circle equations to obtain their rational radical axis.
        let t = (&r * &r - &s * &s + &norm) / (Q::from(2) * &norm);
        let origin = std::array::from_fn(|i| &p[i] + &v[i] * &t);
        let direction = [-v[1].clone(), v[0].clone(), 0.into()];
        Ok(Some(points2(intersect(
            &p,
            &r,
            &origin,
            &direction,
            LinearDomain::Line,
        )?)))
    }
}

impl Sphere {
    /// Intersect this sphere with a rational spatial line, ray, or closed segment.
    pub fn intersect_linear(
        &self,
        p: &Point3D,
        q: &Point3D,
        domain: LinearDomain,
    ) -> Result<Vec<Point3D>, GeometryError> {
        let p = xyz(p)?;
        let direction = difference(&xyz(q)?, &p);
        Ok(intersect(
            &xyz(self.center())?,
            &exact(self.radius())?,
            &p,
            &direction,
            domain,
        )?
        .into_iter()
        .map(|[x, y, z]| Point3D::new(x, y, z))
        .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(x: i64, y: i64) -> Point2D {
        Point2D::new(Expr::from_i64(x), Expr::from_i64(y))
    }

    #[test]
    fn rational_secants_tangencies_and_closed_endpoints() {
        let c = Circle::new(p(0, 0), Expr::from_i64(5)).unwrap();
        let hits = |a, b, d| c.intersect_linear(&a, &b, d).unwrap();
        assert_eq!(
            hits(p(8, 3), p(2, 3), LinearDomain::Line),
            [p(-4, 3), p(4, 3)]
        );
        assert_eq!(hits(p(4, 3), p(8, 3), LinearDomain::Ray), [p(4, 3)]);
        assert_eq!(hits(p(0, 3), p(4, 3), LinearDomain::Segment), [p(4, 3)]);
        assert_eq!(hits(p(-3, 5), p(1, 5), LinearDomain::Line), [p(0, 5)]);
        assert!(hits(p(-3, 6), p(1, 6), LinearDomain::Line).is_empty());
        assert!(hits(p(0, 0), p(0, 0), LinearDomain::Segment).is_empty());
        assert_eq!(hits(p(0, 5), p(0, 5), LinearDomain::Segment), [p(0, 5)]);
        assert_eq!(
            c.intersect_linear(&p(3, 4), &p(3, 4), LinearDomain::Ray),
            Err(GeometryError::CoincidentPoints)
        );
    }

    #[test]
    fn signed_irrational_endpoint_comparison_is_exact() {
        let d = Q::from(2);
        let below = Q::new(
            1_414_213_562_373_095_048_i64.into(),
            1_000_000_000_000_000_000_i64.into(),
        );
        let above = Q::new(
            1_414_213_562_373_095_049_i64.into(),
            1_000_000_000_000_000_000_i64.into(),
        );
        assert!(compare_root(&d, true, &below).is_gt());
        assert!(compare_root(&d, true, &above).is_lt());
        assert!(compare_root(&d, false, &(-below)).is_lt());
        assert!(compare_root(&d, false, &(-above)).is_gt());
        assert!(compare_root(&d, false, &Q::from(2)).is_lt());
        assert!(compare_root(&d, true, &Q::from(-2)).is_gt());
    }

    #[test]
    fn irrational_coordinates_are_independent_of_parameter_scale() {
        let circle = Circle::new(p(0, 0), Expr::from_i64(2)).unwrap();
        let crossing = |x, y| Point2D::new(rational(x), Expr::from_i64(y));
        let below = Q::new(
            1_732_050_807_568_877_293_i64.into(),
            1_000_000_000_000_000_000_i64.into(),
        );
        let above = Q::new(
            1_732_050_807_568_877_294_i64.into(),
            1_000_000_000_000_000_000_i64.into(),
        );
        let narrow = circle
            .intersect_linear(
                &crossing(below.clone(), 1),
                &crossing(above, 1),
                LinearDomain::Segment,
            )
            .unwrap();
        assert_eq!(
            narrow,
            [Point2D::new(radical(&Q::from(3)), Expr::from_i64(1))]
        );
        let excluded = circle
            .intersect_linear(
                &crossing(-below.clone(), 1),
                &crossing(below, 1),
                LinearDomain::Segment,
            )
            .unwrap();
        assert!(excluded.is_empty());
    }

    #[test]
    fn two_circles_and_sphere_secants() {
        let c = Circle::new(p(0, 0), Expr::from_i64(5)).unwrap();
        let c2 = Circle::new(p(6, 0), Expr::from_i64(5)).unwrap();
        assert_eq!(
            c.intersect_circle(&c2).unwrap(),
            Some(vec![p(3, -4), p(3, 4)])
        );
        assert_eq!(c.intersect_circle(&c).unwrap(), None);
        let inner = Circle::new(p(0, 0), Expr::from_i64(1)).unwrap();
        assert_eq!(c.intersect_circle(&inner).unwrap(), Some(vec![]));
        let point = Circle::new(p(0, 0), Expr::from_i64(0)).unwrap();
        assert_eq!(point.intersect_circle(&point).unwrap(), Some(vec![p(0, 0)]));
        let spatial = |z| Point3D::new(Expr::from_i64(3), Expr::from_i64(4), Expr::from_i64(z));
        let sphere = Sphere::new(spatial(0), Expr::from_i64(2)).unwrap();
        assert_eq!(
            sphere
                .intersect_linear(&spatial(1), &spatial(3), LinearDomain::Ray)
                .unwrap(),
            [spatial(2)]
        );
    }
}
