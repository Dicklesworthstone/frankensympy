use fsym_calculus::gruntz::Direction;
use fsym_calculus::limit_dir;
use fsym_core::elementary::{eval_function, eval_pow};
use fsym_core::{Constant, Expr, Symbol};

fn angle(y: Expr, x: Expr) -> Expr {
    Expr::Function("atan2".into(), vec![y, x])
}

fn integer(value: i64) -> Expr {
    Expr::from_i64(value)
}

#[test]
fn sides_of_the_negative_axis_track_the_first_nonzero_vertical_term() {
    let t = Symbol::new("t");
    let h = Expr::Sym(t.clone()) - integer(2);
    let pi = Expr::Const(Constant::Pi);
    for power in [1, 2, 3, 4] {
        for sign in [-1, 1] {
            let expr = angle(
                integer(sign) * eval_pow(h.clone(), integer(power)),
                integer(-2),
            );
            let right = if sign > 0 { pi.clone() } else { -pi.clone() };
            let left = if power % 2 == 0 {
                right.clone()
            } else {
                -right.clone()
            };
            assert_eq!(
                limit_dir(&expr, &t, &integer(2), Direction::Plus).unwrap(),
                right
            );
            assert_eq!(
                limit_dir(&expr, &t, &integer(2), Direction::Minus).unwrap(),
                left
            );
            let both = limit_dir(&expr, &t, &integer(2), Direction::Both);
            if power % 2 == 0 {
                assert_eq!(both.unwrap(), right);
            } else {
                assert!(both.is_err());
            }
        }
    }
}

#[test]
fn rays_at_the_origin_and_infinity_preserve_quadrants() {
    let t = Symbol::new("t");
    let v = Expr::Sym(t.clone());
    for (y, x) in [(1, 1), (-1, 1), (1, -1), (-1, -1), (0, -1), (-1, 0)] {
        let expr = angle(integer(y) * v.clone(), integer(x) * v.clone());
        for (center, side, sign) in [
            (integer(0), Direction::Plus, 1),
            (integer(0), Direction::Minus, -1),
            (Expr::Const(Constant::Infinity), Direction::Plus, 1),
            (Expr::Const(Constant::NegativeInfinity), Direction::Plus, -1),
        ] {
            let expected = eval_function("atan2", &[integer(sign * y), integer(sign * x)]).unwrap();
            assert_eq!(limit_dir(&expr, &t, &center, side).unwrap(), expected);
        }
    }
}

#[test]
fn poles_and_vanishing_coordinates_use_relative_growth() {
    let t = Symbol::new("t");
    let v = Expr::Sym(t.clone());
    let pi = Expr::Const(Constant::Pi);
    let expr = angle(-v.clone(), -eval_pow(v.clone(), integer(-2)));
    assert_eq!(
        limit_dir(&expr, &t, &integer(0), Direction::Plus).unwrap(),
        -pi.clone()
    );
    assert_eq!(
        limit_dir(&expr, &t, &integer(0), Direction::Minus).unwrap(),
        pi
    );
    let vertical = angle(integer(-1), eval_pow(v, integer(-2)));
    let expected = eval_function("atan2", &[integer(-1), integer(0)]).unwrap();
    assert_eq!(
        limit_dir(
            &vertical,
            &t,
            &Expr::Const(Constant::Infinity),
            Direction::Plus
        )
        .unwrap(),
        expected
    );
    assert!(
        limit_dir(
            &angle(integer(0), integer(0)),
            &t,
            &integer(0),
            Direction::Both
        )
        .is_err()
    );
}

#[test]
fn a_nested_angle_on_the_cut_cannot_be_evaluated_by_point_substitution() {
    let t = Symbol::new("t");
    let expression = integer(1) + angle(Expr::Sym(t.clone()), integer(-1));
    if let Ok(value) = limit_dir(&expression, &t, &integer(0), Direction::Minus) {
        assert_eq!(value, integer(1) - Expr::Const(Constant::Pi));
    }
    let continuous = integer(1) + angle(Expr::Sym(t.clone()), integer(1));
    assert_eq!(
        limit_dir(&continuous, &t, &integer(0), Direction::Both).unwrap(),
        integer(1)
    );
}

#[test]
fn unequal_components_keep_the_exact_angle_in_both_half_planes() {
    let t = Symbol::new("t");
    let v = Expr::Sym(t.clone());
    let expr = angle(integer(2) * v.clone(), integer(3) * v);
    let slope = Expr::Rational(fsym_core::BigRational::new(2.into(), 3.into()));
    let acute = Expr::Function("atan".into(), vec![slope]);
    assert_eq!(
        limit_dir(&expr, &t, &integer(0), Direction::Plus).unwrap(),
        acute
    );
    assert_eq!(
        limit_dir(&expr, &t, &integer(0), Direction::Minus).unwrap(),
        acute - Expr::Const(Constant::Pi)
    );
}
