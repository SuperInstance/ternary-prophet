use ternary_prophet::*;

const V: [Ternary; 3] = [Ternary::Negative, Ternary::Zero, Ternary::Positive];

fn noise(mut s: u64, n: usize) -> Vec<Ternary> {
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            V[((s >> 33) % 3) as usize]
        })
        .collect()
}

fn predict(recency: f64, data: &[Ternary], h: usize) -> Prediction {
    let mut p = Prophet::new(recency);
    p.observe(data);
    p.predict(h)
}

#[test]
fn the_parameter_changes_the_forecast() {
    let mut d = vec![Ternary::Negative; 40];
    d.extend([Ternary::Positive; 3]);
    assert_eq!(predict(1.0, &d, 1).predicted, Ternary::Negative);
    assert_eq!(predict(0.3, &d, 1).predicted, Ternary::Positive);
}

#[test]
fn confidence_follows_the_track_record() {
    let cycle: Vec<Ternary> = (0..90).map(|i| V[i % 3]).collect();
    for h in 1..=7 {
        let p = predict(0.9, &cycle, h);
        assert_eq!(p.predicted, V[(89 + h) % 3], "h={h}");
        assert!(p.confidence > 0.9);
        assert_eq!(p.lower_bound, p.upper_bound);
    }
    let mean: f64 = (1..40)
        .map(|s| predict(1.0, &noise(s, 80), 1).confidence)
        .sum::<f64>()
        / 39.0;
    assert!((0.2..0.45).contains(&mean), "{mean}");
    assert_eq!(predict(f64::NAN, &cycle, 1).confidence, 0.0);
    assert_eq!(predict(0.9, &cycle, 0).confidence, 0.0);
    assert!(predict(0.9, &cycle, usize::MAX).confidence < 0.4);
}

#[test]
fn small_and_bad_input_does_not_panic() {
    let d = noise(3, 40);
    let mut one = ProphetEvolver::new(1);
    one.evolve();
    ProphetEvolver::new(0).evolve();
    for split in [-1.0, 0.0, 1.0, 2.0, f64::NAN] {
        assert_eq!(one.evaluate(&d, split), None);
    }
    assert!(one.evaluate(&d, 0.25).is_some());
    let mut e = ProphetEnsemble::new();
    assert!(e.add_prophet(Prophet::new(0.5), f64::NAN).is_err());
    assert!(e.add_prophet(Prophet::new(0.5), -1.0).is_err());
    assert_eq!(AccuracyTracker::new().accuracy(), None);
}
