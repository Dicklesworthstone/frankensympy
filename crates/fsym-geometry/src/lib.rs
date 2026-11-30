//! # fsym-geometry
//!
//! Symbolic 2D and 3D geometry: points, lines, segments, rays, circles, polygons,
//! intersections, and distances (WS20).

#![forbid(unsafe_code)]

mod radial;
pub use radial::LinearDomain;

use fsym_core::{BigRational, Expr};
use fsym_simplify::simplify;
use serde::de::{Error as _, IgnoredAny, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use std::fmt;
use std::sync::Arc;
use thiserror::Error;

/// Maximum number of vertices admitted into a single polygon.
///
/// This is a trust-boundary limit, not a claim about the mathematical maximum polygon size.
pub const MAX_POLYGON_VERTICES: usize = 8_192;

/// Initial allocation allowed from an untrusted Serde sequence length hint.
const INITIAL_POLYGON_VERTEX_RESERVE: usize = 16;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum GeometryError {
    #[error("Coincident points cannot define a unique line")]
    CoincidentPoints,
    #[error("Invalid radius: radius cannot be negative")]
    NegativeRadius,
    #[error("Lines are parallel, no unique intersection")]
    ParallelLines,
    #[error("A symbolic degeneracy predicate is undecidable without additional assumptions")]
    SymbolicDegeneracyUndetermined,
    #[error("Exact radial intersections admit rational coordinates up to 4096 bits")]
    IntersectionCoordinateLimit,
    #[error("A polygon must have at least 3 vertices")]
    DegeneratePolygon,
    #[error("Polygon has {actual} vertices, exceeding the maximum of {max}")]
    PolygonVertexLimitExceeded { actual: usize, max: usize },
    #[error("Normal vector cannot be zero")]
    DegeneratePlane,
}

/// 2D Symbolic Point.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point2D {
    pub x: Expr,
    pub y: Expr,
}

impl Point2D {
    pub fn new(x: Expr, y: Expr) -> Self {
        Self { x, y }
    }

    /// Squared Euclidean distance between two points: (x2 - x1)^2 + (y2 - y1)^2.
    pub fn distance_squared(&self, other: &Self) -> Expr {
        let dx = Expr::Add(vec![
            other.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.x.clone()]),
        ]);
        let dy = Expr::Add(vec![
            other.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.y.clone()]),
        ]);
        let dx2 = Expr::Pow(Arc::new(dx), Arc::new(Expr::from_i64(2)));
        let dy2 = Expr::Pow(Arc::new(dy), Arc::new(Expr::from_i64(2)));
        simplify(&Expr::Add(vec![dx2, dy2]))
    }

    /// Midpoint between two 2D points: ((x1 + x2)/2, (y1 + y2)/2).
    pub fn midpoint(&self, other: &Self) -> Self {
        Segment2D::new(self.clone(), other.clone()).midpoint()
    }

    /// Dot product between two 2D points: x1*x2 + y1*y2.
    pub fn dot(&self, other: &Self) -> Expr {
        simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.x.clone(), other.x.clone()]),
            Expr::Mul(vec![self.y.clone(), other.y.clone()]),
        ]))
    }
}

impl fmt::Display for Point2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Point2D({}, {})", self.x, self.y)
    }
}

/// 3D Symbolic Point.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Point3D {
    pub x: Expr,
    pub y: Expr,
    pub z: Expr,
}

impl Point3D {
    pub fn new(x: Expr, y: Expr, z: Expr) -> Self {
        Self { x, y, z }
    }

    /// Squared Euclidean distance between two 3D points: (x2 - x1)^2 + (y2 - y1)^2 + (z2 - z1)^2.
    pub fn distance_squared(&self, other: &Self) -> Expr {
        let dx = Expr::Add(vec![
            other.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.x.clone()]),
        ]);
        let dy = Expr::Add(vec![
            other.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.y.clone()]),
        ]);
        let dz = Expr::Add(vec![
            other.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.z.clone()]),
        ]);
        let dx2 = Expr::Pow(Arc::new(dx), Arc::new(Expr::from_i64(2)));
        let dy2 = Expr::Pow(Arc::new(dy), Arc::new(Expr::from_i64(2)));
        let dz2 = Expr::Pow(Arc::new(dz), Arc::new(Expr::from_i64(2)));
        simplify(&Expr::Add(vec![dx2, dy2, dz2]))
    }

    /// Midpoint between two 3D points: ((x1 + x2)/2, (y1 + y2)/2, (z1 + z2)/2).
    pub fn midpoint(&self, other: &Self) -> Self {
        Segment3D::new(self.clone(), other.clone()).midpoint()
    }

    /// Dot product between two 3D points: x1*x2 + y1*y2 + z1*z2.
    pub fn dot(&self, other: &Self) -> Expr {
        simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.x.clone(), other.x.clone()]),
            Expr::Mul(vec![self.y.clone(), other.y.clone()]),
            Expr::Mul(vec![self.z.clone(), other.z.clone()]),
        ]))
    }
}

impl fmt::Display for Point3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Point3D({}, {}, {})", self.x, self.y, self.z)
    }
}

/// 3D Symbolic Segment between two endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment3D {
    pub p1: Point3D,
    pub p2: Point3D,
}

impl Segment3D {
    pub fn new(p1: Point3D, p2: Point3D) -> Self {
        Self { p1, p2 }
    }

    /// Midpoint of the 3D segment: ((x1 + x2)/2, (y1 + y2)/2, (z1 + z2)/2).
    pub fn midpoint(&self) -> Point3D {
        let half = Expr::Rational(BigRational::new(1.into(), 2.into()));
        let mx = simplify(&Expr::Mul(vec![
            half.clone(),
            Expr::Add(vec![self.p1.x.clone(), self.p2.x.clone()]),
        ]));
        let my = simplify(&Expr::Mul(vec![
            half.clone(),
            Expr::Add(vec![self.p1.y.clone(), self.p2.y.clone()]),
        ]));
        let mz = simplify(&Expr::Mul(vec![
            half,
            Expr::Add(vec![self.p1.z.clone(), self.p2.z.clone()]),
        ]));
        Point3D::new(mx, my, mz)
    }

    /// Squared length of the 3D segment.
    pub fn length_squared(&self) -> Expr {
        self.p1.distance_squared(&self.p2)
    }
}

impl fmt::Display for Segment3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Segment3D({}, {})", self.p1, self.p2)
    }
}

/// 2D Symbolic Line passing through two distinct points `p1` and `p2`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Line2D {
    p1: Point2D,
    p2: Point2D,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Line2DWire {
    p1: Point2D,
    p2: Point2D,
}

impl<'de> Deserialize<'de> for Line2D {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = Line2DWire::deserialize(deserializer)?;
        Self::new(wire.p1, wire.p2).map_err(serde::de::Error::custom)
    }
}

impl Line2D {
    pub fn new(p1: Point2D, p2: Point2D) -> Result<Self, GeometryError> {
        if p1 == p2 {
            return Err(GeometryError::CoincidentPoints);
        }
        let dx = coordinate_difference(&p2.x, &p1.x);
        let dy = coordinate_difference(&p2.y, &p1.y);
        match classify_zero_vector([&dx, &dy]) {
            ZeroVectorStatus::Zero => Err(GeometryError::CoincidentPoints),
            ZeroVectorStatus::NonZero => Ok(Self { p1, p2 }),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    pub fn p1(&self) -> &Point2D {
        &self.p1
    }

    pub fn p2(&self) -> &Point2D {
        &self.p2
    }

    /// Computes intersection point with another 2D line.
    pub fn intersection(&self, other: &Self) -> Result<Point2D, GeometryError> {
        // Line 1: (x1, y1) to (x2, y2)
        // Line 2: (x3, y3) to (x4, y4)
        // D = (x1 - x2)*(y3 - y4) - (y1 - y2)*(x3 - x4)
        let (x1, y1) = (&self.p1.x, &self.p1.y);
        let (x2, y2) = (&self.p2.x, &self.p2.y);
        let (x3, y3) = (&other.p1.x, &other.p1.y);
        let (x4, y4) = (&other.p2.x, &other.p2.y);

        let dx12 = simplify(&Expr::Add(vec![
            x1.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), x2.clone()]),
        ]));
        let dy12 = simplify(&Expr::Add(vec![
            y1.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), y2.clone()]),
        ]));
        let dx34 = simplify(&Expr::Add(vec![
            x3.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), x4.clone()]),
        ]));
        let dy34 = simplify(&Expr::Add(vec![
            y3.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), y4.clone()]),
        ]));

        let denom = simplify(&Expr::Add(vec![
            Expr::Mul(vec![dx12.clone(), dy34.clone()]),
            Expr::Mul(vec![Expr::from_i64(-1), dy12.clone(), dx34.clone()]),
        ]));

        match numeric_value(&denom) {
            Some(value) if value.numer().is_zero() => {
                return Err(GeometryError::ParallelLines);
            }
            Some(_) => {}
            None => return Err(GeometryError::SymbolicDegeneracyUndetermined),
        }

        let d12 = simplify(&Expr::Add(vec![
            Expr::Mul(vec![x1.clone(), y2.clone()]),
            Expr::Mul(vec![Expr::from_i64(-1), y1.clone(), x2.clone()]),
        ]));
        let d34 = simplify(&Expr::Add(vec![
            Expr::Mul(vec![x3.clone(), y4.clone()]),
            Expr::Mul(vec![Expr::from_i64(-1), y3.clone(), x4.clone()]),
        ]));

        let px_num = simplify(&Expr::Add(vec![
            Expr::Mul(vec![d12.clone(), dx34]),
            Expr::Mul(vec![Expr::from_i64(-1), dx12, d34.clone()]),
        ]));

        let py_num = simplify(&Expr::Add(vec![
            Expr::Mul(vec![d12, dy34]),
            Expr::Mul(vec![Expr::from_i64(-1), dy12, d34]),
        ]));

        let px = expr_div(px_num, denom.clone());
        let py = expr_div(py_num, denom);

        Ok(Point2D::new(px, py))
    }
}

fn numeric_value(expr: &Expr) -> Option<BigRational> {
    match expr {
        Expr::Integer(value) => Some(BigRational::from_integer(value.clone())),
        Expr::Rational(value) => Some(value.clone()),
        _ => None,
    }
}

fn exact_point_coordinates(point: &Point2D) -> Option<(BigRational, BigRational)> {
    Some((
        numeric_value(&simplify(&point.x))?,
        numeric_value(&simplify(&point.y))?,
    ))
}

fn exact_orientation(
    first: &(BigRational, BigRational),
    second: &(BigRational, BigRational),
    third: &(BigRational, BigRational),
) -> BigRational {
    let first_dx = &second.0 - &first.0;
    let first_dy = &second.1 - &first.1;
    let second_dx = &third.0 - &first.0;
    let second_dy = &third.1 - &first.1;
    &first_dx * &second_dy - &first_dy * &second_dx
}

/// Returns the indices of the strict convex hull in counter-clockwise order.
///
/// Repeated points and points on a hull edge are deliberately omitted. Callers can therefore
/// establish strict convexity by requiring the hull to contain every input point exactly once.
fn strict_convex_hull_indices(points: &[(BigRational, BigRational)]) -> Vec<usize> {
    let mut sorted: Vec<usize> = (0..points.len()).collect();
    sorted.sort_by(|&left, &right| {
        points[left]
            .0
            .cmp(&points[right].0)
            .then_with(|| points[left].1.cmp(&points[right].1))
    });
    sorted.dedup_by(|left, right| points[*left] == points[*right]);

    let zero = BigRational::from_integer(0.into());
    let mut lower = Vec::with_capacity(sorted.len());
    for &index in &sorted {
        while lower.len() >= 2
            && exact_orientation(
                &points[lower[lower.len() - 2]],
                &points[lower[lower.len() - 1]],
                &points[index],
            ) <= zero
        {
            lower.pop();
        }
        lower.push(index);
    }

    let mut upper = Vec::with_capacity(sorted.len());
    for &index in sorted.iter().rev() {
        while upper.len() >= 2
            && exact_orientation(
                &points[upper[upper.len() - 2]],
                &points[upper[upper.len() - 1]],
                &points[index],
            ) <= zero
        {
            upper.pop();
        }
        upper.push(index);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ZeroVectorStatus {
    Zero,
    NonZero,
    Unknown,
}

fn coordinate_difference(minuend: &Expr, subtrahend: &Expr) -> Expr {
    Expr::Add(vec![
        minuend.clone(),
        Expr::Mul(vec![Expr::from_i64(-1), subtrahend.clone()]),
    ])
}

/// Classifies whether an exact coordinate vector is zero without treating symbolic unknowns as
/// proof of nonzero-ness. One exact nonzero component establishes the whole vector as nonzero;
/// otherwise every component must reduce to an exact numeric zero to establish degeneracy.
fn classify_zero_vector<'a>(components: impl IntoIterator<Item = &'a Expr>) -> ZeroVectorStatus {
    let mut saw_unknown = false;
    for component in components {
        let simplified = simplify(component);
        match numeric_value(&simplified) {
            Some(value) if !value.numer().is_zero() => return ZeroVectorStatus::NonZero,
            Some(_) => {}
            None => saw_unknown = true,
        }
    }
    if saw_unknown {
        ZeroVectorStatus::Unknown
    } else {
        ZeroVectorStatus::Zero
    }
}

fn expr_div(num: Expr, den: Expr) -> Expr {
    if let (Some(a), Some(b)) = (numeric_value(&num), numeric_value(&den)) {
        if b.numer().is_zero() {
            let inv = Expr::Pow(Arc::new(den), Arc::new(Expr::from_i64(-1)));
            return simplify(&Expr::Mul(vec![num, inv]));
        }
        let r = a / b;
        return if r.is_integer() {
            Expr::Integer(r.to_integer())
        } else {
            Expr::Rational(r)
        };
    }
    let inv = Expr::Pow(Arc::new(den), Arc::new(Expr::from_i64(-1)));
    simplify(&Expr::Mul(vec![num, inv]))
}

/// 2D Symbolic Segment between two endpoints.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Segment2D {
    pub p1: Point2D,
    pub p2: Point2D,
}

impl Segment2D {
    pub fn new(p1: Point2D, p2: Point2D) -> Self {
        Self { p1, p2 }
    }

    /// Midpoint of the segment: ((x1 + x2)/2, (y1 + y2)/2).
    pub fn midpoint(&self) -> Point2D {
        let half = Expr::Rational(BigRational::new(1.into(), 2.into()));
        let mx = simplify(&Expr::Mul(vec![
            half.clone(),
            Expr::Add(vec![self.p1.x.clone(), self.p2.x.clone()]),
        ]));
        let my = simplify(&Expr::Mul(vec![
            half,
            Expr::Add(vec![self.p1.y.clone(), self.p2.y.clone()]),
        ]));
        Point2D::new(mx, my)
    }

    /// Squared length of the segment.
    pub fn length_squared(&self) -> Expr {
        self.p1.distance_squared(&self.p2)
    }
}

/// 2D Symbolic Ray emanating from `source` passing through `point`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Ray2D {
    source: Point2D,
    point: Point2D,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ray2DWire {
    source: Point2D,
    point: Point2D,
}

impl<'de> Deserialize<'de> for Ray2D {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = Ray2DWire::deserialize(deserializer)?;
        Self::new(wire.source, wire.point).map_err(serde::de::Error::custom)
    }
}

impl Ray2D {
    pub fn new(source: Point2D, point: Point2D) -> Result<Self, GeometryError> {
        if source == point {
            return Err(GeometryError::CoincidentPoints);
        }
        let dx = coordinate_difference(&point.x, &source.x);
        let dy = coordinate_difference(&point.y, &source.y);
        match classify_zero_vector([&dx, &dy]) {
            ZeroVectorStatus::Zero => Err(GeometryError::CoincidentPoints),
            ZeroVectorStatus::NonZero => Ok(Self { source, point }),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    pub fn source(&self) -> &Point2D {
        &self.source
    }

    pub fn point(&self) -> &Point2D {
        &self.point
    }

    /// Direction vector (dx, dy) = (point.x - source.x, point.y - source.y).
    pub fn direction(&self) -> Point2D {
        let dx = simplify(&Expr::Add(vec![
            self.point.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.source.x.clone()]),
        ]));
        let dy = simplify(&Expr::Add(vec![
            self.point.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.source.y.clone()]),
        ]));
        Point2D::new(dx, dy)
    }
}

impl fmt::Display for Ray2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Ray2D({}, {})", self.source, self.point)
    }
}

/// 2D Symbolic Triangle defined by three vertices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Triangle2D {
    pub p1: Point2D,
    pub p2: Point2D,
    pub p3: Point2D,
}

impl Triangle2D {
    pub fn new(p1: Point2D, p2: Point2D, p3: Point2D) -> Self {
        Self { p1, p2, p3 }
    }

    /// Centroid of the triangle: ((x1 + x2 + x3)/3, (y1 + y2 + y3)/3).
    pub fn centroid(&self) -> Point2D {
        let third = Expr::Rational(BigRational::new(1.into(), 3.into()));
        let cx = simplify(&Expr::Mul(vec![
            third.clone(),
            Expr::Add(vec![
                self.p1.x.clone(),
                self.p2.x.clone(),
                self.p3.x.clone(),
            ]),
        ]));
        let cy = simplify(&Expr::Mul(vec![
            third,
            Expr::Add(vec![
                self.p1.y.clone(),
                self.p2.y.clone(),
                self.p3.y.clone(),
            ]),
        ]));
        Point2D::new(cx, cy)
    }

    /// Double signed area via shoelace formula: x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2).
    pub fn double_signed_area(&self) -> Expr {
        let t1 = Expr::Mul(vec![
            self.p1.x.clone(),
            Expr::Add(vec![
                self.p2.y.clone(),
                Expr::Mul(vec![Expr::from_i64(-1), self.p3.y.clone()]),
            ]),
        ]);
        let t2 = Expr::Mul(vec![
            self.p2.x.clone(),
            Expr::Add(vec![
                self.p3.y.clone(),
                Expr::Mul(vec![Expr::from_i64(-1), self.p1.y.clone()]),
            ]),
        ]);
        let t3 = Expr::Mul(vec![
            self.p3.x.clone(),
            Expr::Add(vec![
                self.p1.y.clone(),
                Expr::Mul(vec![Expr::from_i64(-1), self.p2.y.clone()]),
            ]),
        ]);
        simplify(&Expr::Add(vec![t1, t2, t3]))
    }

    /// Decides whether the three vertices are collinear when their exact signed area is numeric.
    ///
    /// A symbolic nonzero-looking expression is not evidence of non-collinearity: it may vanish
    /// under a specialization. Such cases remain `None` until assumptions discharge the predicate.
    pub fn is_collinear(&self) -> Option<bool> {
        let area = self.double_signed_area();
        if area.is_zero() {
            Some(true)
        } else {
            numeric_value(&area).map(|value| value.numer().is_zero())
        }
    }

    /// Squared side lengths: (|p2 - p1|^2, |p3 - p2|^2, |p1 - p3|^2).
    pub fn side_lengths_squared(&self) -> (Expr, Expr, Expr) {
        (
            self.p1.distance_squared(&self.p2),
            self.p2.distance_squared(&self.p3),
            self.p3.distance_squared(&self.p1),
        )
    }

    /// Decides whether the triangle is a right triangle when its squared side lengths are numeric.
    ///
    /// Returns `None` if any side length or collinearity check is symbolic/undecidable.
    pub fn is_right(&self) -> Option<bool> {
        if self.is_collinear()? {
            return Some(false);
        }
        let (s1, s2, s3) = self.side_lengths_squared();
        let a = numeric_value(&simplify(&s1))?;
        let b = numeric_value(&simplify(&s2))?;
        let c = numeric_value(&simplify(&s3))?;
        if a.numer().is_zero() || b.numer().is_zero() || c.numer().is_zero() {
            return Some(false);
        }
        Some(&a + &b == c || &b + &c == a || &c + &a == b)
    }

    /// Decides whether the triangle is isosceles (at least two equal sides) when side lengths are numeric.
    pub fn is_isosceles(&self) -> Option<bool> {
        if self.is_collinear()? {
            return Some(false);
        }
        let (s1, s2, s3) = self.side_lengths_squared();
        let a = numeric_value(&simplify(&s1))?;
        let b = numeric_value(&simplify(&s2))?;
        let c = numeric_value(&simplify(&s3))?;
        if a.numer().is_zero() || b.numer().is_zero() || c.numer().is_zero() {
            return Some(false);
        }
        Some(a == b || b == c || c == a)
    }

    /// Decides whether the triangle is equilateral (all three equal sides) when side lengths are numeric.
    pub fn is_equilateral(&self) -> Option<bool> {
        if self.is_collinear()? {
            return Some(false);
        }
        let (s1, s2, s3) = self.side_lengths_squared();
        let a = numeric_value(&simplify(&s1))?;
        let b = numeric_value(&simplify(&s2))?;
        let c = numeric_value(&simplify(&s3))?;
        if a.numer().is_zero() || b.numer().is_zero() || c.numer().is_zero() {
            return Some(false);
        }
        Some(a == b && b == c)
    }
}

/// 2D General Symbolic Polygon defined by an ordered list of vertices.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Polygon2D {
    vertices: Vec<Point2D>,
}

struct BoundedPolygonVertices(Vec<Point2D>);

struct BoundedPolygonVerticesVisitor;

fn try_reserve_polygon_vertices<E>(vertices: &mut Vec<Point2D>, additional: usize) -> Result<(), E>
where
    E: serde::de::Error,
{
    vertices
        .try_reserve_exact(additional)
        .map_err(|_| E::custom("polygon vertex allocation refused"))
}

fn next_polygon_vertex_capacity(current: usize) -> Option<usize> {
    if current >= MAX_POLYGON_VERTICES {
        return None;
    }
    Some(
        current
            .checked_mul(2)
            .unwrap_or(MAX_POLYGON_VERTICES)
            .clamp(1, MAX_POLYGON_VERTICES),
    )
}

impl<'de> Deserialize<'de> for BoundedPolygonVertices {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer
            .deserialize_seq(BoundedPolygonVerticesVisitor)
            .map(Self)
    }
}

impl<'de> Visitor<'de> for BoundedPolygonVerticesVisitor {
    type Value = Vec<Point2D>;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "at most {MAX_POLYGON_VERTICES} polygon vertices")
    }

    fn visit_seq<A>(self, mut sequence: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let hint = sequence.size_hint();
        if let Some(hint) = hint
            && hint > MAX_POLYGON_VERTICES
        {
            return Err(A::Error::invalid_length(hint, &self));
        }

        let mut vertices = Vec::new();
        let initial_reserve = hint
            .unwrap_or(0)
            .min(INITIAL_POLYGON_VERTEX_RESERVE)
            .min(MAX_POLYGON_VERTICES);
        if initial_reserve != 0 {
            try_reserve_polygon_vertices::<A::Error>(&mut vertices, initial_reserve)?;
        }

        while vertices.len() < MAX_POLYGON_VERTICES {
            let Some(vertex) = sequence.next_element::<Point2D>()? else {
                return Ok(vertices);
            };
            if vertices.len() == vertices.capacity() {
                let target_capacity = next_polygon_vertex_capacity(vertices.capacity())
                    .ok_or_else(|| {
                        A::Error::custom("polygon vertex capacity invariant violated")
                    })?;
                let additional = target_capacity.checked_sub(vertices.len()).ok_or_else(|| {
                    A::Error::custom("polygon vertex capacity accounting overflow")
                })?;
                if additional == 0 {
                    return Err(A::Error::custom(
                        "polygon vertex capacity invariant violated",
                    ));
                }
                try_reserve_polygon_vertices::<A::Error>(&mut vertices, additional)?;
            }
            vertices.push(vertex);
        }

        if sequence.next_element::<IgnoredAny>()?.is_some() {
            return Err(A::Error::invalid_length(
                MAX_POLYGON_VERTICES.saturating_add(1),
                &self,
            ));
        }
        Ok(vertices)
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Polygon2DWire {
    vertices: BoundedPolygonVertices,
}

impl<'de> Deserialize<'de> for Polygon2D {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = Polygon2DWire::deserialize(deserializer)?;
        Self::new(wire.vertices.0).map_err(D::Error::custom)
    }
}

impl Polygon2D {
    pub fn new(vertices: Vec<Point2D>) -> Result<Self, GeometryError> {
        if vertices.len() < 3 {
            return Err(GeometryError::DegeneratePolygon);
        }
        if vertices.len() > MAX_POLYGON_VERTICES {
            return Err(GeometryError::PolygonVertexLimitExceeded {
                actual: vertices.len(),
                max: MAX_POLYGON_VERTICES,
            });
        }
        Ok(Self { vertices })
    }

    pub fn vertices(&self) -> &[Point2D] {
        &self.vertices
    }

    /// Double signed area via the Shoelace formula: sum_{i=0}^{n-1} (x_i y_{i+1} - x_{i+1} y_i).
    pub fn double_signed_area(&self) -> Expr {
        let n = self.vertices.len();
        let mut terms = Vec::with_capacity(n);
        for i in 0..n {
            let next = (i + 1) % n;
            let xi = &self.vertices[i].x;
            let yi = &self.vertices[i].y;
            let x_next = &self.vertices[next].x;
            let y_next = &self.vertices[next].y;

            let term = Expr::Add(vec![
                Expr::Mul(vec![xi.clone(), y_next.clone()]),
                Expr::Mul(vec![Expr::from_i64(-1), x_next.clone(), yi.clone()]),
            ]);
            terms.push(term);
        }
        simplify(&Expr::Add(terms))
    }

    /// Planar area centroid of the polygon (matching SymPy Polygon.centroid).
    ///
    /// For non-degenerate polygons with nonzero area:
    ///   C_x = \frac{1}{6A} \sum_{i=0}^{n-1} (x_i + x_{i+1}) (x_i y_{i+1} - x_{i+1} y_i)
    ///   C_y = \frac{1}{6A} \sum_{i=0}^{n-1} (y_i + y_{i+1}) (x_i y_{i+1} - x_{i+1} y_i)
    /// where 2A = double_signed_area.
    /// When the polygon area collapses to zero, falls back to the vertex arithmetic mean.
    pub fn centroid(&self) -> Point2D {
        let n = self.vertices.len();
        let double_area = self.double_signed_area();
        if !double_area.is_zero() {
            let denom = simplify(&Expr::Mul(vec![Expr::from_i64(3), double_area]));
            if !denom.is_zero() {
                let mut cx_terms = Vec::with_capacity(n);
                let mut cy_terms = Vec::with_capacity(n);
                for i in 0..n {
                    let next = (i + 1) % n;
                    let xi = &self.vertices[i].x;
                    let yi = &self.vertices[i].y;
                    let x_next = &self.vertices[next].x;
                    let y_next = &self.vertices[next].y;

                    let cross = Expr::Add(vec![
                        Expr::Mul(vec![xi.clone(), y_next.clone()]),
                        Expr::Mul(vec![Expr::from_i64(-1), x_next.clone(), yi.clone()]),
                    ]);
                    cx_terms.push(Expr::Mul(vec![
                        Expr::Add(vec![xi.clone(), x_next.clone()]),
                        cross.clone(),
                    ]));
                    cy_terms.push(Expr::Mul(vec![
                        Expr::Add(vec![yi.clone(), y_next.clone()]),
                        cross,
                    ]));
                }
                let cx_num = simplify(&Expr::Add(cx_terms));
                let cy_num = simplify(&Expr::Add(cy_terms));
                let cx = expr_div(cx_num, denom.clone());
                let cy = expr_div(cy_num, denom);
                return Point2D::new(cx, cy);
            }
        }

        // Fallback for zero-area degenerate polygons: vertex arithmetic mean
        let scale = Expr::Rational(BigRational::new(1.into(), (n as i64).into()));
        let mut sum_x = Vec::with_capacity(n);
        let mut sum_y = Vec::with_capacity(n);
        for v in &self.vertices {
            sum_x.push(v.x.clone());
            sum_y.push(v.y.clone());
        }
        let cx = simplify(&Expr::Mul(vec![scale.clone(), Expr::Add(sum_x)]));
        let cy = simplify(&Expr::Mul(vec![scale, Expr::Add(sum_y)]));
        Point2D::new(cx, cy)
    }

    /// Returns the squared length of each edge in order: |v_{i+1} - v_i|^2.
    pub fn edge_lengths_squared(&self) -> Vec<Expr> {
        let n = self.vertices.len();
        let mut lengths = Vec::with_capacity(n);
        for i in 0..n {
            let next = (i + 1) % n;
            lengths.push(self.vertices[i].distance_squared(&self.vertices[next]));
        }
        lengths
    }

    /// Decides whether the polygon is strictly convex when its vertices have numeric coordinates.
    ///
    /// For general symbolic vertices where orientation cannot be established conclusively,
    /// returns `None` to prevent unsound false positives.
    pub fn is_convex(&self) -> Option<bool> {
        let n = self.vertices.len();
        if n < 3 {
            return Some(false);
        }
        let points = self
            .vertices
            .iter()
            .map(exact_point_coordinates)
            .collect::<Option<Vec<_>>>()?;
        let hull = strict_convex_hull_indices(&points);
        if hull.len() != n {
            return Some(false);
        }

        let start = hull.iter().position(|&index| index == 0)?;
        let follows_counter_clockwise = (0..n).all(|offset| hull[(start + offset) % n] == offset);
        let follows_clockwise = (0..n).all(|offset| hull[(start + n - offset) % n] == offset);
        Some(follows_counter_clockwise || follows_clockwise)
    }
}

impl fmt::Display for Polygon2D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Polygon2D({} vertices)", self.vertices.len())
    }
}

/// 2D Symbolic Circle.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct Circle {
    center: Point2D,
    radius: Expr,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CircleWire {
    center: Point2D,
    radius: Expr,
}

impl<'de> Deserialize<'de> for Circle {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = CircleWire::deserialize(deserializer)?;
        Self::new(wire.center, wire.radius).map_err(serde::de::Error::custom)
    }
}

impl Circle {
    pub fn new(center: Point2D, radius: Expr) -> Result<Self, GeometryError> {
        let simplified = simplify(&radius);
        if numeric_value(&simplified)
            .is_some_and(|value| value < BigRational::from_integer(0.into()))
        {
            return Err(GeometryError::NegativeRadius);
        }
        Ok(Self { center, radius })
    }

    pub fn center(&self) -> &Point2D {
        &self.center
    }

    pub fn radius(&self) -> &Expr {
        &self.radius
    }

    /// Exact circle area: π * r^2.
    pub fn area(&self) -> Expr {
        let r2 = Expr::Pow(Arc::new(self.radius.clone()), Arc::new(Expr::from_i64(2)));
        simplify(&Expr::Mul(vec![Expr::Const(fsym_core::Constant::Pi), r2]))
    }

    /// Exact circle circumference: 2 * π * r.
    pub fn circumference(&self) -> Expr {
        simplify(&Expr::Mul(vec![
            Expr::from_i64(2),
            Expr::Const(fsym_core::Constant::Pi),
            self.radius.clone(),
        ]))
    }
}

impl fmt::Display for Circle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Circle({}, r={})", self.center, self.radius)
    }
}

/// 3D Symbolic Sphere.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct Sphere {
    center: Point3D,
    radius: Expr,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SphereWire {
    center: Point3D,
    radius: Expr,
}

impl<'de> Deserialize<'de> for Sphere {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = SphereWire::deserialize(deserializer)?;
        Self::new(wire.center, wire.radius).map_err(serde::de::Error::custom)
    }
}

impl Sphere {
    pub fn new(center: Point3D, radius: Expr) -> Result<Self, GeometryError> {
        let simplified = simplify(&radius);
        if numeric_value(&simplified)
            .is_some_and(|value| value < BigRational::from_integer(0.into()))
        {
            return Err(GeometryError::NegativeRadius);
        }
        Ok(Self { center, radius })
    }

    pub fn center(&self) -> &Point3D {
        &self.center
    }

    pub fn radius(&self) -> &Expr {
        &self.radius
    }

    /// Exact sphere volume: (4/3) * π * r^3.
    pub fn volume(&self) -> Expr {
        let four_thirds = Expr::Rational(BigRational::new(4.into(), 3.into()));
        let r3 = Expr::Pow(Arc::new(self.radius.clone()), Arc::new(Expr::from_i64(3)));
        simplify(&Expr::Mul(vec![
            four_thirds,
            Expr::Const(fsym_core::Constant::Pi),
            r3,
        ]))
    }

    /// Exact sphere surface area: 4 * π * r^2.
    pub fn surface_area(&self) -> Expr {
        let r2 = Expr::Pow(Arc::new(self.radius.clone()), Arc::new(Expr::from_i64(2)));
        simplify(&Expr::Mul(vec![
            Expr::from_i64(4),
            Expr::Const(fsym_core::Constant::Pi),
            r2,
        ]))
    }
}

impl fmt::Display for Sphere {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Sphere({}, r={})", self.center, self.radius)
    }
}

/// 3D Symbolic Line passing through two distinct points `p1` and `p2`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Line3D {
    p1: Point3D,
    p2: Point3D,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Line3DWire {
    p1: Point3D,
    p2: Point3D,
}

impl<'de> Deserialize<'de> for Line3D {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = Line3DWire::deserialize(deserializer)?;
        Self::new(wire.p1, wire.p2).map_err(serde::de::Error::custom)
    }
}

impl Line3D {
    pub fn new(p1: Point3D, p2: Point3D) -> Result<Self, GeometryError> {
        if p1 == p2 {
            return Err(GeometryError::CoincidentPoints);
        }
        let dx = coordinate_difference(&p2.x, &p1.x);
        let dy = coordinate_difference(&p2.y, &p1.y);
        let dz = coordinate_difference(&p2.z, &p1.z);
        match classify_zero_vector([&dx, &dy, &dz]) {
            ZeroVectorStatus::Zero => Err(GeometryError::CoincidentPoints),
            ZeroVectorStatus::NonZero => Ok(Self { p1, p2 }),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    pub fn p1(&self) -> &Point3D {
        &self.p1
    }

    pub fn p2(&self) -> &Point3D {
        &self.p2
    }

    /// Direction vector (dx, dy, dz) = (p2.x - p1.x, p2.y - p1.y, p2.z - p1.z).
    pub fn direction(&self) -> Point3D {
        let dx = simplify(&Expr::Add(vec![
            self.p2.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.p1.x.clone()]),
        ]));
        let dy = simplify(&Expr::Add(vec![
            self.p2.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.p1.y.clone()]),
        ]));
        let dz = simplify(&Expr::Add(vec![
            self.p2.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.p1.z.clone()]),
        ]));
        Point3D::new(dx, dy, dz)
    }
}

impl fmt::Display for Line3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Line3D({}, {})", self.p1, self.p2)
    }
}

/// 3D Symbolic Ray emanating from `source` passing through `point`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Ray3D {
    source: Point3D,
    point: Point3D,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Ray3DWire {
    source: Point3D,
    point: Point3D,
}

impl<'de> Deserialize<'de> for Ray3D {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = Ray3DWire::deserialize(deserializer)?;
        Self::new(wire.source, wire.point).map_err(serde::de::Error::custom)
    }
}

impl Ray3D {
    pub fn new(source: Point3D, point: Point3D) -> Result<Self, GeometryError> {
        if source == point {
            return Err(GeometryError::CoincidentPoints);
        }
        let dx = coordinate_difference(&point.x, &source.x);
        let dy = coordinate_difference(&point.y, &source.y);
        let dz = coordinate_difference(&point.z, &source.z);
        match classify_zero_vector([&dx, &dy, &dz]) {
            ZeroVectorStatus::Zero => Err(GeometryError::CoincidentPoints),
            ZeroVectorStatus::NonZero => Ok(Self { source, point }),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    pub fn source(&self) -> &Point3D {
        &self.source
    }

    pub fn point(&self) -> &Point3D {
        &self.point
    }

    /// Direction vector (dx, dy, dz) = (point.x - source.x, point.y - source.y, point.z - source.z).
    pub fn direction(&self) -> Point3D {
        let dx = simplify(&Expr::Add(vec![
            self.point.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.source.x.clone()]),
        ]));
        let dy = simplify(&Expr::Add(vec![
            self.point.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.source.y.clone()]),
        ]));
        let dz = simplify(&Expr::Add(vec![
            self.point.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.source.z.clone()]),
        ]));
        Point3D::new(dx, dy, dz)
    }
}

impl fmt::Display for Ray3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Ray3D({}, {})", self.source, self.point)
    }
}

/// 3D Symbolic Plane passing through `point` with `normal` vector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Plane3D {
    point: Point3D,
    normal: Point3D,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Plane3DWire {
    point: Point3D,
    normal: Point3D,
}

impl<'de> Deserialize<'de> for Plane3D {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = Plane3DWire::deserialize(deserializer)?;
        Self::new(wire.point, wire.normal).map_err(serde::de::Error::custom)
    }
}

impl Plane3D {
    pub fn new(point: Point3D, normal: Point3D) -> Result<Self, GeometryError> {
        match classify_zero_vector([&normal.x, &normal.y, &normal.z]) {
            ZeroVectorStatus::Zero => Err(GeometryError::DegeneratePlane),
            ZeroVectorStatus::NonZero => Ok(Self { point, normal }),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    pub fn from_three_points(p1: Point3D, p2: Point3D, p3: Point3D) -> Result<Self, GeometryError> {
        // v1 = p2 - p1, v2 = p3 - p1
        let v1x = simplify(&Expr::Add(vec![
            p2.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), p1.x.clone()]),
        ]));
        let v1y = simplify(&Expr::Add(vec![
            p2.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), p1.y.clone()]),
        ]));
        let v1z = simplify(&Expr::Add(vec![
            p2.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), p1.z.clone()]),
        ]));

        let v2x = simplify(&Expr::Add(vec![
            p3.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), p1.x.clone()]),
        ]));
        let v2y = simplify(&Expr::Add(vec![
            p3.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), p1.y.clone()]),
        ]));
        let v2z = simplify(&Expr::Add(vec![
            p3.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), p1.z.clone()]),
        ]));

        // cross product: n = v1 x v2
        let nx = simplify(&Expr::Add(vec![
            Expr::Mul(vec![v1y.clone(), v2z.clone()]),
            Expr::Mul(vec![Expr::from_i64(-1), v1z.clone(), v2y.clone()]),
        ]));
        let ny = simplify(&Expr::Add(vec![
            Expr::Mul(vec![v1z, v2x.clone()]),
            Expr::Mul(vec![Expr::from_i64(-1), v1x.clone(), v2z]),
        ]));
        let nz = simplify(&Expr::Add(vec![
            Expr::Mul(vec![v1x, v2y]),
            Expr::Mul(vec![Expr::from_i64(-1), v1y, v2x]),
        ]));

        let normal = Point3D::new(nx, ny, nz);
        Self::new(p1, normal)
    }

    pub fn point(&self) -> &Point3D {
        &self.point
    }

    pub fn normal(&self) -> &Point3D {
        &self.normal
    }

    /// Evaluates plane equation E(q) = n . (q - p). If 0, q is on the plane.
    pub fn eval_at_point(&self, q: &Point3D) -> Expr {
        let dx = Expr::Add(vec![
            q.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.point.x.clone()]),
        ]);
        let dy = Expr::Add(vec![
            q.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.point.y.clone()]),
        ]);
        let dz = Expr::Add(vec![
            q.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), self.point.z.clone()]),
        ]);

        let dot = Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), dx]),
            Expr::Mul(vec![self.normal.y.clone(), dy]),
            Expr::Mul(vec![self.normal.z.clone(), dz]),
        ]);
        simplify(&dot)
    }

    /// Computes squared perpendicular distance from a 3D point to this plane:
    /// d^2 = (n . (q - p))^2 / (nx^2 + ny^2 + nz^2).
    pub fn distance_squared(&self, q: &Point3D) -> Expr {
        let eval = self.eval_at_point(q);
        let num = Expr::Pow(Arc::new(eval), Arc::new(Expr::from_i64(2)));
        let nx2 = Expr::Pow(Arc::new(self.normal.x.clone()), Arc::new(Expr::from_i64(2)));
        let ny2 = Expr::Pow(Arc::new(self.normal.y.clone()), Arc::new(Expr::from_i64(2)));
        let nz2 = Expr::Pow(Arc::new(self.normal.z.clone()), Arc::new(Expr::from_i64(2)));
        let den = simplify(&Expr::Add(vec![nx2, ny2, nz2]));
        expr_div(simplify(&num), den)
    }

    /// Computes intersection point with a Line3D.
    pub fn intersection_line(&self, line: &Line3D) -> Result<Point3D, GeometryError> {
        let dir = line.direction();
        // n . dir
        let denom = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), dir.x.clone()]),
            Expr::Mul(vec![self.normal.y.clone(), dir.y.clone()]),
            Expr::Mul(vec![self.normal.z.clone(), dir.z.clone()]),
        ]));

        match numeric_value(&denom) {
            Some(value) if value.numer().is_zero() => {
                return Err(GeometryError::ParallelLines);
            }
            Some(_) => {}
            None => {
                if denom.is_zero() {
                    return Err(GeometryError::ParallelLines);
                }
                return Err(GeometryError::SymbolicDegeneracyUndetermined);
            }
        }

        // t = n . (p_plane - p_line1) / (n . dir)
        let diff_x = Expr::Add(vec![
            self.point.x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), line.p1.x.clone()]),
        ]);
        let diff_y = Expr::Add(vec![
            self.point.y.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), line.p1.y.clone()]),
        ]);
        let diff_z = Expr::Add(vec![
            self.point.z.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), line.p1.z.clone()]),
        ]);

        let numer = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), diff_x]),
            Expr::Mul(vec![self.normal.y.clone(), diff_y]),
            Expr::Mul(vec![self.normal.z.clone(), diff_z]),
        ]));

        let t = expr_div(numer, denom);

        let ix = simplify(&Expr::Add(vec![
            line.p1.x.clone(),
            Expr::Mul(vec![t.clone(), dir.x]),
        ]));
        let iy = simplify(&Expr::Add(vec![
            line.p1.y.clone(),
            Expr::Mul(vec![t.clone(), dir.y]),
        ]));
        let iz = simplify(&Expr::Add(vec![
            line.p1.z.clone(),
            Expr::Mul(vec![t, dir.z]),
        ]));

        Ok(Point3D::new(ix, iy, iz))
    }

    /// Checks whether two 3D planes are parallel: n1 x n2 = 0.
    pub fn is_parallel(&self, other: &Self) -> Result<bool, GeometryError> {
        let dx = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.y.clone(), other.normal.z.clone()]),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                self.normal.z.clone(),
                other.normal.y.clone(),
            ]),
        ]));
        let dy = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.z.clone(), other.normal.x.clone()]),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                self.normal.x.clone(),
                other.normal.z.clone(),
            ]),
        ]));
        let dz = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), other.normal.y.clone()]),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                self.normal.y.clone(),
                other.normal.x.clone(),
            ]),
        ]));

        match classify_zero_vector([&dx, &dy, &dz]) {
            ZeroVectorStatus::Zero => Ok(true),
            ZeroVectorStatus::NonZero => Ok(false),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    /// Checks whether two 3D planes are perpendicular: n1 . n2 = 0.
    pub fn is_perpendicular(&self, other: &Self) -> Result<bool, GeometryError> {
        let dot = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), other.normal.x.clone()]),
            Expr::Mul(vec![self.normal.y.clone(), other.normal.y.clone()]),
            Expr::Mul(vec![self.normal.z.clone(), other.normal.z.clone()]),
        ]));

        match classify_zero_vector([&dot]) {
            ZeroVectorStatus::Zero => Ok(true),
            ZeroVectorStatus::NonZero => Ok(false),
            ZeroVectorStatus::Unknown => Err(GeometryError::SymbolicDegeneracyUndetermined),
        }
    }

    /// Computes the intersection line of two 3D planes.
    pub fn intersection_plane(&self, other: &Self) -> Result<Line3D, GeometryError> {
        // Direction of intersection line: d = n1 x n2
        let dx = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.y.clone(), other.normal.z.clone()]),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                self.normal.z.clone(),
                other.normal.y.clone(),
            ]),
        ]));
        let dy = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.z.clone(), other.normal.x.clone()]),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                self.normal.x.clone(),
                other.normal.z.clone(),
            ]),
        ]));
        let dz = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), other.normal.y.clone()]),
            Expr::Mul(vec![
                Expr::from_i64(-1),
                self.normal.y.clone(),
                other.normal.x.clone(),
            ]),
        ]));

        match classify_zero_vector([&dx, &dy, &dz]) {
            ZeroVectorStatus::Zero => return Err(GeometryError::ParallelLines),
            ZeroVectorStatus::Unknown => return Err(GeometryError::SymbolicDegeneracyUndetermined),
            ZeroVectorStatus::NonZero => {}
        }

        // d1 = n1 . p1, d2 = n2 . p2
        let d1 = simplify(&Expr::Add(vec![
            Expr::Mul(vec![self.normal.x.clone(), self.point.x.clone()]),
            Expr::Mul(vec![self.normal.y.clone(), self.point.y.clone()]),
            Expr::Mul(vec![self.normal.z.clone(), self.point.z.clone()]),
        ]));
        let d2 = simplify(&Expr::Add(vec![
            Expr::Mul(vec![other.normal.x.clone(), other.point.x.clone()]),
            Expr::Mul(vec![other.normal.y.clone(), other.point.y.clone()]),
            Expr::Mul(vec![other.normal.z.clone(), other.point.z.clone()]),
        ]));

        // Select the coordinate with non-zero cross-product component
        let p0 = if !dz.is_zero() && numeric_value(&dz).is_some_and(|v| !v.numer().is_zero()) {
            let px = expr_div(
                simplify(&Expr::Add(vec![
                    Expr::Mul(vec![d1.clone(), other.normal.y.clone()]),
                    Expr::Mul(vec![Expr::from_i64(-1), d2.clone(), self.normal.y.clone()]),
                ])),
                dz.clone(),
            );
            let py = expr_div(
                simplify(&Expr::Add(vec![
                    Expr::Mul(vec![self.normal.x.clone(), d2]),
                    Expr::Mul(vec![Expr::from_i64(-1), other.normal.x.clone(), d1]),
                ])),
                dz.clone(),
            );
            Point3D::new(simplify(&px), simplify(&py), Expr::from_i64(0))
        } else if !dy.is_zero() && numeric_value(&dy).is_some_and(|v| !v.numer().is_zero()) {
            let neg_dy = Expr::Mul(vec![Expr::from_i64(-1), dy.clone()]);
            let px = expr_div(
                simplify(&Expr::Add(vec![
                    Expr::Mul(vec![d1.clone(), other.normal.z.clone()]),
                    Expr::Mul(vec![Expr::from_i64(-1), d2.clone(), self.normal.z.clone()]),
                ])),
                neg_dy.clone(),
            );
            let pz = expr_div(
                simplify(&Expr::Add(vec![
                    Expr::Mul(vec![self.normal.x.clone(), d2]),
                    Expr::Mul(vec![Expr::from_i64(-1), other.normal.x.clone(), d1]),
                ])),
                neg_dy,
            );
            Point3D::new(simplify(&px), Expr::from_i64(0), simplify(&pz))
        } else {
            let py = expr_div(
                simplify(&Expr::Add(vec![
                    Expr::Mul(vec![d1.clone(), other.normal.z.clone()]),
                    Expr::Mul(vec![Expr::from_i64(-1), d2.clone(), self.normal.z.clone()]),
                ])),
                dx.clone(),
            );
            let pz = expr_div(
                simplify(&Expr::Add(vec![
                    Expr::Mul(vec![self.normal.y.clone(), d2]),
                    Expr::Mul(vec![Expr::from_i64(-1), other.normal.y.clone(), d1]),
                ])),
                dx.clone(),
            );
            Point3D::new(Expr::from_i64(0), simplify(&py), simplify(&pz))
        };

        let p1 = Point3D::new(
            simplify(&Expr::Add(vec![p0.x.clone(), dx])),
            simplify(&Expr::Add(vec![p0.y.clone(), dy])),
            simplify(&Expr::Add(vec![p0.z.clone(), dz])),
        );

        Line3D::new(p0, p1)
    }
}

impl fmt::Display for Plane3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Plane3D(p={}, n={})", self.point, self.normal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::de::DeserializeSeed;
    use serde::de::value::Error as ValueError;
    use std::cell::Cell;
    use std::rc::Rc;

    struct HintPointSeq {
        remaining: usize,
        claimed: Option<usize>,
        next_calls: Rc<Cell<usize>>,
        vertex: serde_json::Value,
    }

    impl HintPointSeq {
        fn new(remaining: usize, claimed: Option<usize>, next_calls: Rc<Cell<usize>>) -> Self {
            Self {
                remaining,
                claimed,
                next_calls,
                vertex: serde_json::to_value(Point2D::new(Expr::from_i64(0), Expr::from_i64(0)))
                    .expect("test point must serialize"),
            }
        }
    }

    impl<'de> SeqAccess<'de> for HintPointSeq {
        type Error = serde_json::Error;

        fn next_element_seed<T>(&mut self, seed: T) -> Result<Option<T::Value>, Self::Error>
        where
            T: DeserializeSeed<'de>,
        {
            if self.remaining == 0 {
                return Ok(None);
            }
            self.remaining -= 1;
            self.next_calls.set(self.next_calls.get() + 1);
            seed.deserialize(self.vertex.clone()).map(Some)
        }

        fn size_hint(&self) -> Option<usize> {
            self.claimed
        }
    }

    #[test]
    fn test_point_distance() {
        let p1 = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        let p2 = Point2D::new(Expr::from_i64(3), Expr::from_i64(4));
        let dist_sq = p1.distance_squared(&p2);
        assert_eq!(dist_sq, Expr::from_i64(25));
    }

    #[test]
    fn test_line_intersection() {
        // Line 1: from (0, 0) to (2, 2) (y = x)
        // Line 2: from (0, 2) to (2, 0) (y = 2 - x)
        // Intersection: (1, 1)
        let l1 = Line2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(2)),
        )
        .unwrap();
        let l2 = Line2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(2)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(0)),
        )
        .unwrap();

        let pt = l1.intersection(&l2).unwrap();
        assert_eq!(pt.x, Expr::from_i64(1));
        assert_eq!(pt.y, Expr::from_i64(1));
    }

    #[test]
    fn test_parallel_lines_fail_intersection_with_typed_refusal() {
        // Line2D::intersection must return Err(ParallelLines) when
        // the two lines have exactly the same direction. The
        // existing test_line_intersection covers the happy path;
        // this pins the parallel rejection branch so a future
        // change to the numeric_value path cannot silently swallow
        // a parallel case into a None or a misleading error.
        let l1 = Line2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(1)),
        )
        .unwrap();
        let l2 = Line2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(2)),
        )
        .unwrap();
        assert_eq!(l1.intersection(&l2), Err(GeometryError::ParallelLines));
    }

    #[test]
    fn test_triangle_centroid_and_collinearity() {
        let p1 = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        let p2 = Point2D::new(Expr::from_i64(6), Expr::from_i64(0));
        let p3 = Point2D::new(Expr::from_i64(0), Expr::from_i64(6));

        let tri = Triangle2D::new(p1, p2, p3);
        assert_eq!(tri.is_collinear(), Some(false));
        let centroid = tri.centroid();
        assert_eq!(centroid.x, Expr::from_i64(2));
        assert_eq!(centroid.y, Expr::from_i64(2));

        // Collinear test
        let c1 = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        let c2 = Point2D::new(Expr::from_i64(1), Expr::from_i64(1));
        let c3 = Point2D::new(Expr::from_i64(2), Expr::from_i64(2));
        let tri_col = Triangle2D::new(c1, c2, c3);
        assert_eq!(tri_col.is_collinear(), Some(true));
    }

    #[test]
    fn symbolic_geometry_preserves_degeneracy_uncertainty() {
        let a = Expr::symbol("a");
        let first = Line2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), a.clone()),
        )
        .unwrap();
        let second = Line2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(1), Expr::symbol("b")),
        )
        .unwrap();
        assert_eq!(
            first.intersection(&second),
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );

        let symbolic_triangle = Triangle2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), a),
            Point2D::new(Expr::from_i64(2), Expr::symbol("b")),
        );
        assert_eq!(symbolic_triangle.is_collinear(), None);
    }

    #[test]
    fn test_point3d_and_segment3d() {
        let p1 = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let p2 = Point3D::new(Expr::from_i64(2), Expr::from_i64(4), Expr::from_i64(4));
        assert_eq!(p1.distance_squared(&p2), Expr::from_i64(36));

        let seg = Segment3D::new(p1, p2);
        assert_eq!(seg.length_squared(), Expr::from_i64(36));
        let mid = seg.midpoint();
        assert_eq!(mid.x, Expr::from_i64(1));
        assert_eq!(mid.y, Expr::from_i64(2));
        assert_eq!(mid.z, Expr::from_i64(2));
    }

    #[test]
    fn test_sphere_and_circle_metrics() {
        let origin = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        let circle = Circle::new(origin, Expr::from_i64(3)).unwrap();
        // Area = 9 * pi
        let expected_area = Expr::Mul(vec![
            Expr::from_i64(9),
            Expr::Const(fsym_core::Constant::Pi),
        ]);
        assert_eq!(circle.area(), expected_area);
        // Circumference = 6 * pi
        let expected_circ = Expr::Mul(vec![
            Expr::from_i64(6),
            Expr::Const(fsym_core::Constant::Pi),
        ]);
        assert_eq!(circle.circumference(), expected_circ);

        let origin3d = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let sphere = Sphere::new(origin3d, Expr::from_i64(3)).unwrap();
        // Surface area = 36 * pi
        let expected_sa = Expr::Mul(vec![
            Expr::from_i64(36),
            Expr::Const(fsym_core::Constant::Pi),
        ]);
        assert_eq!(sphere.surface_area(), expected_sa);
        // Volume = 36 * pi: (4/3) * pi * 27 = 36 * pi
        let expected_vol = Expr::Mul(vec![
            Expr::from_i64(36),
            Expr::Const(fsym_core::Constant::Pi),
        ]);
        assert_eq!(sphere.volume(), expected_vol);
    }

    #[test]
    fn test_polygon2d_area_centroid_and_wire_invariants() {
        // Square [0,0], [2,0], [2,2], [0,2] -> Area 4, double signed area 8, Centroid (1, 1)
        let vertices = vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(2)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(2)),
        ];
        let poly = Polygon2D::new(vertices).unwrap();
        assert_eq!(poly.double_signed_area(), Expr::from_i64(8));
        let c = poly.centroid();
        assert_eq!(c.x, Expr::from_i64(1));
        assert_eq!(c.y, Expr::from_i64(1));

        // Non-symmetric quadrilateral matching SymPy Polygon.centroid doctest:
        // [(0, 0), (1, 0), (5, 1), (0, 1)] -> Centroid (31/18, 11/18)
        let quad_vertices = vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(5), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(1)),
        ];
        let quad = Polygon2D::new(quad_vertices).unwrap();
        let quad_centroid = quad.centroid();
        assert_eq!(quad_centroid.x, Expr::rational(31, 18).unwrap());
        assert_eq!(quad_centroid.y, Expr::rational(11, 18).unwrap());

        // Less than 3 vertices rejected
        assert_eq!(
            Polygon2D::new(vec![
                Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
                Point2D::new(Expr::from_i64(1), Expr::from_i64(1)),
            ]),
            Err(GeometryError::DegeneratePolygon)
        );

        // Wire decoding validation
        let poly_wire = serde_json::to_value(&poly).unwrap();
        assert_eq!(
            serde_json::from_value::<Polygon2D>(poly_wire.clone()).unwrap(),
            poly
        );

        // Sphere wire decoding validation
        let origin3d = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let valid_sphere = Sphere::new(origin3d, Expr::from_i64(2)).unwrap();
        let mut sphere_wire = serde_json::to_value(&valid_sphere).unwrap();
        assert_eq!(
            serde_json::from_value::<Sphere>(sphere_wire.clone()).unwrap(),
            valid_sphere
        );
        sphere_wire.as_object_mut().unwrap().insert(
            "radius".to_owned(),
            serde_json::to_value(Expr::from_i64(-5)).unwrap(),
        );
        assert!(serde_json::from_value::<Sphere>(sphere_wire).is_err());
    }

    #[test]
    fn polygon_vertex_limit_distrusts_sequence_hints_and_stops_early() {
        let point = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        assert_eq!(
            Polygon2D::new(vec![point; MAX_POLYGON_VERTICES + 1]),
            Err(GeometryError::PolygonVertexLimitExceeded {
                actual: MAX_POLYGON_VERTICES + 1,
                max: MAX_POLYGON_VERTICES,
            })
        );

        for hostile_hint in [Some(MAX_POLYGON_VERTICES + 1), Some(usize::MAX)] {
            let next_calls = Rc::new(Cell::new(0));
            let error = BoundedPolygonVerticesVisitor
                .visit_seq(HintPointSeq::new(
                    MAX_POLYGON_VERTICES + 2,
                    hostile_hint,
                    Rc::clone(&next_calls),
                ))
                .expect_err("an over-limit hint must fail before reading elements");
            assert!(error.to_string().contains("at most 8192"));
            assert_eq!(next_calls.get(), 0);
        }

        for underreported_hint in [None, Some(1), Some(MAX_POLYGON_VERTICES)] {
            let next_calls = Rc::new(Cell::new(0));
            let error = BoundedPolygonVerticesVisitor
                .visit_seq(HintPointSeq::new(
                    MAX_POLYGON_VERTICES + 2,
                    underreported_hint,
                    Rc::clone(&next_calls),
                ))
                .expect_err("an underreported sequence must not bypass the vertex limit");
            assert!(error.to_string().contains("at most 8192"));
            assert_eq!(
                next_calls.get(),
                MAX_POLYGON_VERTICES + 1,
                "the decoder must stop after observing one excess element"
            );
        }

        let next_calls = Rc::new(Cell::new(0));
        let vertices = BoundedPolygonVerticesVisitor
            .visit_seq(HintPointSeq::new(
                MAX_POLYGON_VERTICES,
                None,
                Rc::clone(&next_calls),
            ))
            .expect("the exact vertex limit is admitted by the streaming decoder");
        assert_eq!(vertices.len(), MAX_POLYGON_VERTICES);
        assert_eq!(next_calls.get(), MAX_POLYGON_VERTICES);
    }

    #[test]
    fn polygon_vertex_capacity_growth_and_allocation_failure_are_bounded() {
        assert_eq!(next_polygon_vertex_capacity(0), Some(1));
        assert_eq!(next_polygon_vertex_capacity(1), Some(2));
        assert_eq!(next_polygon_vertex_capacity(2), Some(4));
        assert_eq!(
            next_polygon_vertex_capacity(MAX_POLYGON_VERTICES - 1),
            Some(MAX_POLYGON_VERTICES)
        );
        assert_eq!(next_polygon_vertex_capacity(MAX_POLYGON_VERTICES), None);

        let mut vertices = Vec::<Point2D>::new();
        let error = try_reserve_polygon_vertices::<ValueError>(&mut vertices, usize::MAX)
            .expect_err("an impossible reservation must fail");
        assert!(error.to_string().contains("allocation refused"));
        assert!(vertices.is_empty());
    }

    #[test]
    fn symbolic_line_and_plane_construction_requires_a_proven_nonzero_vector() {
        let x = Expr::symbol("x");
        let zero = Expr::from_i64(0);
        let one = Expr::from_i64(1);

        assert_eq!(
            Line2D::new(
                Point2D::new(zero.clone(), zero.clone()),
                Point2D::new(x.clone(), zero.clone()),
            ),
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );
        assert!(
            Line2D::new(
                Point2D::new(x.clone(), zero.clone()),
                Point2D::new(x.clone(), one.clone()),
            )
            .is_ok(),
            "one exact nonzero coordinate difference proves distinctness"
        );

        assert_eq!(
            Line3D::new(
                Point3D::new(zero.clone(), zero.clone(), zero.clone()),
                Point3D::new(x.clone(), zero.clone(), zero.clone()),
            ),
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );
        assert!(
            Line3D::new(
                Point3D::new(x.clone(), zero.clone(), zero.clone()),
                Point3D::new(x.clone(), zero.clone(), one.clone()),
            )
            .is_ok(),
            "one exact nonzero coordinate difference proves distinctness"
        );

        let origin = Point3D::new(zero.clone(), zero.clone(), zero.clone());
        assert_eq!(
            Plane3D::new(
                origin.clone(),
                Point3D::new(x.clone(), zero.clone(), zero.clone()),
            ),
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );
        assert!(
            Plane3D::new(
                origin.clone(),
                Point3D::new(x.clone(), one.clone(), zero.clone()),
            )
            .is_ok(),
            "one exact nonzero normal component proves a nonzero vector"
        );

        let symbolic_collinearity = Plane3D::from_three_points(
            origin.clone(),
            Point3D::new(x.clone(), zero.clone(), zero.clone()),
            Point3D::new(zero.clone(), one, zero.clone()),
        );
        assert_eq!(
            symbolic_collinearity,
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );

        let cancelled = Expr::Add(vec![
            x.clone(),
            Expr::Mul(vec![Expr::from_i64(-1), x.clone()]),
        ]);
        assert_eq!(
            Plane3D::new(origin, Point3D::new(cancelled, zero.clone(), zero.clone()),),
            Err(GeometryError::DegeneratePlane),
            "algebraically zero components remain a typed zero-vector refusal"
        );

        let uncertain_plane_wire = serde_json::json!({
            "point": Point3D::new(zero.clone(), zero.clone(), zero.clone()),
            "normal": Point3D::new(x, zero.clone(), zero),
        });
        let error = serde_json::from_value::<Plane3D>(uncertain_plane_wire)
            .expect_err("wire decoding must replay the symbolic degeneracy check");
        assert!(error.to_string().contains("undecidable"));
    }

    #[test]
    fn test_line3d_and_plane3d_metrics_and_wire_invariants() {
        // Line3D through (0,0,0) and (1,2,3)
        let p1 = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let p2 = Point3D::new(Expr::from_i64(1), Expr::from_i64(2), Expr::from_i64(3));
        let line = Line3D::new(p1.clone(), p2.clone()).unwrap();
        let dir = line.direction();
        assert_eq!(dir.x, Expr::from_i64(1));
        assert_eq!(dir.y, Expr::from_i64(2));
        assert_eq!(dir.z, Expr::from_i64(3));

        // Coincident points rejected for Line3D
        assert_eq!(
            Line3D::new(p1.clone(), p1.clone()),
            Err(GeometryError::CoincidentPoints)
        );

        // Plane3D from 3 points: (0,0,0), (1,0,0), (0,1,0) -> XY-plane, normal = (0,0,1)
        let pt1 = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let pt2 = Point3D::new(Expr::from_i64(1), Expr::from_i64(0), Expr::from_i64(0));
        let pt3 = Point3D::new(Expr::from_i64(0), Expr::from_i64(1), Expr::from_i64(0));
        let xy_plane = Plane3D::from_three_points(pt1, pt2, pt3).unwrap();
        assert_eq!(xy_plane.normal().z, Expr::from_i64(1));

        // Point (0,0,5) has distance^2 = 25 to XY-plane
        let q = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(5));
        assert_eq!(xy_plane.distance_squared(&q), Expr::from_i64(25));

        // Line from (0,0,5) to (1,1,4) intersects XY-plane at (5, 5, 0)
        let l_intersect = Line3D::new(
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(5)),
            Point3D::new(Expr::from_i64(1), Expr::from_i64(1), Expr::from_i64(4)),
        )
        .unwrap();
        let inter_pt = xy_plane.intersection_line(&l_intersect).unwrap();
        assert_eq!(inter_pt.x, Expr::from_i64(5));
        assert_eq!(inter_pt.y, Expr::from_i64(5));
        assert_eq!(inter_pt.z, Expr::from_i64(0));

        // Parallel line (0,0,1) to (1,0,1) to XY plane returns ParallelLines error
        let l_parallel = Line3D::new(
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(1)),
            Point3D::new(Expr::from_i64(1), Expr::from_i64(0), Expr::from_i64(1)),
        )
        .unwrap();
        assert_eq!(
            xy_plane.intersection_line(&l_parallel),
            Err(GeometryError::ParallelLines)
        );

        // Degenerate plane with zero normal rejected
        let zero_normal = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        assert_eq!(
            Plane3D::new(p1.clone(), zero_normal),
            Err(GeometryError::DegeneratePlane)
        );

        // Serde roundtrips
        let plane_wire = serde_json::to_value(&xy_plane).unwrap();
        assert_eq!(
            serde_json::from_value::<Plane3D>(plane_wire).unwrap(),
            xy_plane
        );
        let line_wire = serde_json::to_value(&line).unwrap();
        assert_eq!(serde_json::from_value::<Line3D>(line_wire).unwrap(), line);
    }

    #[test]
    fn test_ray2d_and_ray3d_construction_direction_and_serde() {
        // Ray2D
        let s2 = Point2D::new(Expr::from_i64(1), Expr::from_i64(2));
        let p2 = Point2D::new(Expr::from_i64(4), Expr::from_i64(6));
        let ray2 = Ray2D::new(s2.clone(), p2.clone()).unwrap();
        assert_eq!(ray2.source(), &s2);
        assert_eq!(ray2.point(), &p2);
        let dir2 = ray2.direction();
        assert_eq!(dir2.x, Expr::from_i64(3));
        assert_eq!(dir2.y, Expr::from_i64(4));

        // Coincident points error
        assert_eq!(
            Ray2D::new(s2.clone(), s2.clone()),
            Err(GeometryError::CoincidentPoints)
        );

        // Ray2D Serde roundtrip
        let ray2_wire = serde_json::to_value(&ray2).unwrap();
        assert_eq!(serde_json::from_value::<Ray2D>(ray2_wire).unwrap(), ray2);

        // Ray3D
        let s3 = Point3D::new(Expr::from_i64(1), Expr::from_i64(2), Expr::from_i64(3));
        let p3 = Point3D::new(Expr::from_i64(3), Expr::from_i64(5), Expr::from_i64(7));
        let ray3 = Ray3D::new(s3.clone(), p3.clone()).unwrap();
        assert_eq!(ray3.source(), &s3);
        assert_eq!(ray3.point(), &p3);
        let dir3 = ray3.direction();
        assert_eq!(dir3.x, Expr::from_i64(2));
        assert_eq!(dir3.y, Expr::from_i64(3));
        assert_eq!(dir3.z, Expr::from_i64(4));

        // Coincident points error
        assert_eq!(
            Ray3D::new(s3.clone(), s3.clone()),
            Err(GeometryError::CoincidentPoints)
        );

        // Ray3D Serde roundtrip
        let ray3_wire = serde_json::to_value(&ray3).unwrap();
        assert_eq!(serde_json::from_value::<Ray3D>(ray3_wire).unwrap(), ray3);
    }

    #[test]
    fn test_ray_symbolic_degeneracy_is_refused_undetermined() {
        // A Ray cannot be constructed from a symbolic point whose difference
        // from the source does not reduce to a known numeric value: the
        // direction could be zero (the user just hasn't proved it yet), and
        // the constructor must not silently accept an undetermined
        // degeneracy. Both 2D and 3D refuse the same way.
        let sym = Expr::symbol("x");
        let s2 = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        let p2 = Point2D::new(sym.clone(), sym.clone());
        assert_eq!(
            Ray2D::new(s2, p2),
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );

        let s3 = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let p3 = Point3D::new(sym.clone(), sym.clone(), sym);
        assert_eq!(
            Ray3D::new(s3, p3),
            Err(GeometryError::SymbolicDegeneracyUndetermined)
        );
    }

    #[test]
    fn test_triangle_classifications() {
        // Right triangle: (0,0), (3,0), (0,4) -> side lengths 3, 4, 5 (squared: 9, 25, 16)
        let right_tri = Triangle2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(3), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(4)),
        );
        assert_eq!(right_tri.is_right(), Some(true));
        assert_eq!(right_tri.is_isosceles(), Some(false));
        assert_eq!(right_tri.is_equilateral(), Some(false));

        // Isosceles right triangle: (0,0), (2,0), (0,2) -> side lengths 2, 2, 2*sqrt(2) (squared: 4, 8, 4)
        let iso_tri = Triangle2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(2)),
        );
        assert_eq!(iso_tri.is_right(), Some(true));
        assert_eq!(iso_tri.is_isosceles(), Some(true));
        assert_eq!(iso_tri.is_equilateral(), Some(false));

        // Collinear points: (0,0), (1,1), (2,2) -> not a valid triangle
        let col_tri = Triangle2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(2)),
        );
        assert_eq!(col_tri.is_right(), Some(false));
        assert_eq!(col_tri.is_isosceles(), Some(false));
        assert_eq!(col_tri.is_equilateral(), Some(false));

        // Symbolic triangle: undetermined
        let sym_tri = Triangle2D::new(
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::symbol("x"), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(0), Expr::symbol("y")),
        );
        assert_eq!(sym_tri.is_right(), None);
    }

    #[test]
    fn test_polygon_edge_lengths_and_convexity() {
        // Convex unit square: (0,0), (1,0), (1,1), (0,1)
        let square = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(1)),
        ])
        .unwrap();

        let edge_sq = square.edge_lengths_squared();
        assert_eq!(edge_sq.len(), 4);
        for len in edge_sq {
            assert_eq!(simplify(&len), Expr::from_i64(1));
        }
        assert_eq!(square.is_convex(), Some(true));

        // Non-convex arrowhead / dart: (0,0), (2,1), (1,0), (2,-1)
        let dart = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(-1)),
        ])
        .unwrap();
        assert_eq!(dart.is_convex(), Some(false));

        // Matching local turn signs do not establish a simple polygon. Every turn of this
        // self-intersecting star is clockwise, but its vertex order is not the convex-hull cycle.
        let star = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(3)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(-3)),
            Point2D::new(Expr::from_i64(-3), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(3), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(-2), Expr::from_i64(-3)),
        ])
        .unwrap();
        assert_eq!(star.is_convex(), Some(false));

        // Strict convexity excludes collinear boundary vertices and repeated vertices.
        let collinear_boundary = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(2), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(1)),
        ])
        .unwrap();
        assert_eq!(collinear_boundary.is_convex(), Some(false));

        let repeated_vertex = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(0)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(1), Expr::from_i64(1)),
            Point2D::new(Expr::from_i64(0), Expr::from_i64(1)),
        ])
        .unwrap();
        assert_eq!(repeated_vertex.is_convex(), Some(false));

        let clockwise_rational_triangle = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(
                Expr::from_i64(0),
                Expr::Rational(BigRational::new(1.into(), 3.into())),
            ),
            Point2D::new(
                Expr::Rational(BigRational::new(1.into(), 2.into())),
                Expr::from_i64(0),
            ),
        ])
        .unwrap();
        assert_eq!(clockwise_rational_triangle.is_convex(), Some(true));

        // Symbolic polygon: orientation undetermined -> returns None
        let sym_poly = Polygon2D::new(vec![
            Point2D::new(Expr::from_i64(0), Expr::from_i64(0)),
            Point2D::new(Expr::symbol("x"), Expr::from_i64(0)),
            Point2D::new(Expr::symbol("x"), Expr::symbol("y")),
        ])
        .unwrap();
        assert_eq!(sym_poly.is_convex(), None);
    }

    #[test]
    fn test_plane3d_parallel_perpendicular_and_intersection() {
        // Plane 1: xy-plane (z = 0) with normal (0, 0, 1) through (0, 0, 0)
        let xy_plane = Plane3D::new(
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0)),
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(1)),
        )
        .unwrap();

        // Plane 2: parallel to xy-plane (z = 5) with normal (0, 0, 1) through (0, 0, 5)
        let z5_plane = Plane3D::new(
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(5)),
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(1)),
        )
        .unwrap();

        // Plane 3: yz-plane (x = 0) with normal (1, 0, 0) through (0, 0, 0)
        let yz_plane = Plane3D::new(
            Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0)),
            Point3D::new(Expr::from_i64(1), Expr::from_i64(0), Expr::from_i64(0)),
        )
        .unwrap();

        // Parallel test
        assert_eq!(xy_plane.is_parallel(&z5_plane), Ok(true));
        assert_eq!(xy_plane.is_parallel(&yz_plane), Ok(false));

        // Perpendicular test
        assert_eq!(xy_plane.is_perpendicular(&yz_plane), Ok(true));
        assert_eq!(xy_plane.is_perpendicular(&z5_plane), Ok(false));

        // Intersection of parallel planes must fail with ParallelLines
        assert_eq!(
            xy_plane.intersection_plane(&z5_plane).unwrap_err(),
            GeometryError::ParallelLines
        );

        // Intersection of xy-plane (z=0) and yz-plane (x=0) is the y-axis (x=0, z=0)
        let inter_line = xy_plane.intersection_plane(&yz_plane).unwrap();
        // Points on inter_line must lie on both xy_plane and yz_plane
        assert_eq!(xy_plane.eval_at_point(inter_line.p1()), Expr::from_i64(0));
        assert_eq!(xy_plane.eval_at_point(inter_line.p2()), Expr::from_i64(0));
        assert_eq!(yz_plane.eval_at_point(inter_line.p1()), Expr::from_i64(0));
        assert_eq!(yz_plane.eval_at_point(inter_line.p2()), Expr::from_i64(0));
    }

    #[test]
    fn test_expr_div_mixed_rationals_and_circle_negative_radius_preflight() {
        // Mixed integer and rational division
        let six = Expr::from_i64(6);
        let three_halves = Expr::Rational(BigRational::new(3.into(), 2.into()));
        let res = expr_div(six, three_halves);
        assert_eq!(res, Expr::from_i64(4));

        let half = Expr::Rational(BigRational::new(1.into(), 2.into()));
        let four = Expr::from_i64(4);
        let res2 = expr_div(half, four);
        assert_eq!(res2, Expr::Rational(BigRational::new(1.into(), 8.into())));

        // Unsimplified negative radius rejection
        let center = Point2D::new(Expr::from_i64(0), Expr::from_i64(0));
        let unsimplified_neg = Expr::Add(vec![Expr::from_i64(1), Expr::from_i64(-5)]);
        assert_eq!(
            Circle::new(center, unsimplified_neg),
            Err(GeometryError::NegativeRadius)
        );

        let center3d = Point3D::new(Expr::from_i64(0), Expr::from_i64(0), Expr::from_i64(0));
        let unsimplified_neg3d = Expr::Add(vec![Expr::from_i64(2), Expr::from_i64(-3)]);
        assert_eq!(
            Sphere::new(center3d, unsimplified_neg3d),
            Err(GeometryError::NegativeRadius)
        );
    }
}
