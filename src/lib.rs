#![forbid(unsafe_code)]

//! Prediction and forecasting with uncertainty for ternary state systems.
//!
//! Provides prophet-based forecasting for {-1, 0, +1} state sequences:
//! trend detection, seasonality analysis, ensemble forecasting, accuracy
//! tracking, and model evolution.

/// A ternary value: Negative (-1), Zero (0), or Positive (+1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Ternary {
    Negative,
    Zero,
    Positive,
}

impl Ternary {
    pub fn value(self) -> i8 {
        match self {
            Ternary::Negative => -1,
            Ternary::Zero => 0,
            Ternary::Positive => 1,
        }
    }

    pub fn from_value(v: i8) -> Option<Self> {
        match v {
            -1 => Some(Ternary::Negative),
            0 => Some(Ternary::Zero),
            1 => Some(Ternary::Positive),
            _ => None,
        }
    }
}

// ─── Prediction ──────────────────────────────────────────────────────

/// A forecast with confidence interval.
#[derive(Debug, Clone)]
pub struct Prediction {
    /// Predicted value.
    pub predicted: Ternary,
    /// Confidence level (0.0 to 1.0).
    pub confidence: f64,
    /// Lower bound of confidence interval (most pessimistic).
    pub lower_bound: Ternary,
    /// Upper bound of confidence interval (most optimistic).
    pub upper_bound: Ternary,
    /// Number of steps ahead this prediction is for.
    pub horizon: usize,
}

impl Prediction {
    /// Create a prediction with the same bounds as the predicted value (narrow interval).
    pub fn narrow(predicted: Ternary, confidence: f64, horizon: usize) -> Self {
        Prediction {
            predicted,
            confidence,
            lower_bound: predicted,
            upper_bound: predicted,
            horizon,
        }
    }

    /// Create a prediction with a wide interval.
    pub fn wide(predicted: Ternary, confidence: f64, horizon: usize) -> Self {
        Prediction {
            predicted,
            confidence,
            lower_bound: Ternary::Negative,
            upper_bound: Ternary::Positive,
            horizon,
        }
    }

    /// Check if a value falls within the confidence interval.
    pub fn contains(&self, value: Ternary) -> bool {
        value.value() >= self.lower_bound.value() && value.value() <= self.upper_bound.value()
    }
}

// ─── TrendDetector ───────────────────────────────────────────────────

/// Identifies trends in ternary data.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Trend {
    /// Values trending toward +1.
    Rising,
    /// Values trending toward -1.
    Falling,
    /// Values stable around 0.
    Stable,
    /// No clear trend.
    Flat,
}

/// Detects trends in ternary state sequences.
pub struct TrendDetector {
    /// Window size for trend detection.
    window_size: usize,
}

impl TrendDetector {
    pub fn new(window_size: usize) -> Self {
        TrendDetector {
            window_size: window_size.max(3),
        }
    }

    /// Detect the current trend in a data window.
    pub fn detect(&self, data: &[Ternary]) -> Trend {
        if data.len() < 3 {
            return Trend::Flat;
        }

        let window: Vec<Ternary> = if data.len() > self.window_size {
            data[data.len() - self.window_size..].to_vec()
        } else {
            data.to_vec()
        };

        // Linear regression on window
        let n = window.len() as f64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut sum_xy = 0.0f64;
        let mut sum_xx = 0.0f64;

        for (i, t) in window.iter().enumerate() {
            let x = i as f64;
            let y = t.value() as f64;
            sum_x += x;
            sum_y += y;
            sum_xy += x * y;
            sum_xx += x * x;
        }

        let denom = n * sum_xx - sum_x * sum_x;
        if denom.abs() < f64::EPSILON {
            return Trend::Flat;
        }

        let slope = (n * sum_xy - sum_x * sum_y) / denom;

        if slope > 0.2 {
            Trend::Rising
        } else if slope < -0.2 {
            Trend::Falling
        } else {
            let variance = compute_variance(&window);
            if variance < 0.1 {
                Trend::Stable
            } else {
                Trend::Flat
            }
        }
    }

    /// Detect trend strength (0.0 to 1.0).
    pub fn strength(&self, data: &[Ternary]) -> f64 {
        if data.len() < 3 {
            return 0.0;
        }

        let window: Vec<Ternary> = if data.len() > self.window_size {
            data[data.len() - self.window_size..].to_vec()
        } else {
            data.to_vec()
        };

        let n = window.len() as f64;
        let mut sum_x = 0.0f64;
        let mut sum_y = 0.0f64;
        let mut sum_xy = 0.0f64;
        let mut sum_xx = 0.0f64;

        for (i, t) in window.iter().enumerate() {
            let x = i as f64;
            let y = t.value() as f64;
            sum_x += x;
            sum_y += y;
            sum_xy += x * y;
            sum_xx += x * x;
        }

        let denom = n * sum_xx - sum_x * sum_x;
        if denom.abs() < f64::EPSILON {
            return 0.0;
        }

        let slope = (n * sum_xy - sum_x * sum_y) / denom;
        slope.abs().min(1.0)
    }
}

fn compute_variance(data: &[Ternary]) -> f64 {
    if data.is_empty() {
        return 0.0;
    }
    let n = data.len() as f64;
    let mean = data.iter().map(|t| t.value() as f64).sum::<f64>() / n;
    data.iter()
        .map(|t| (t.value() as f64 - mean).powi(2))
        .sum::<f64>()
        / n
}

// ─── Seasonality ─────────────────────────────────────────────────────

/// Detects cyclic patterns in ternary data.
#[derive(Debug, Clone)]
pub struct SeasonalPattern {
    /// Detected period (number of steps per cycle).
    pub period: usize,
    /// The repeating pattern.
    pub pattern: Vec<Ternary>,
    /// Strength of the seasonal signal (0.0 to 1.0).
    pub strength: f64,
}

/// Analyzes ternary data for seasonal/cyclic patterns.
pub struct Seasonality;

impl Seasonality {
    /// Detect the dominant period using autocorrelation.
    pub fn detect_period(
        data: &[Ternary],
        min_period: usize,
        max_period: usize,
    ) -> Option<SeasonalPattern> {
        let min_period = min_period.max(1);
        if data.len() < min_period.saturating_mul(2) {
            return None;
        }
        // Only the newest values: the search is quadratic.
        let data = &data[data.len().saturating_sub(MAX_PERIOD_DATA)..];
        let values: Vec<f64> = data.iter().map(|t| t.value() as f64).collect();
        let n = values.len();
        let mean = values.iter().sum::<f64>() / n as f64;
        let centered: Vec<f64> = values.iter().map(|v| v - mean).collect();
        let variance: f64 = centered.iter().map(|v| v * v).sum();

        if variance < f64::EPSILON {
            return None;
        }

        let mut best_period = 0;
        let mut best_corr = 0.0f64;

        for period in min_period..=max_period.min(n / 2) {
            let corr: f64 = centered
                .iter()
                .zip(&centered[period..])
                .map(|(a, b)| a * b)
                .sum::<f64>()
                / variance;

            if corr > best_corr {
                best_corr = corr;
                best_period = period;
            }
        }

        if best_period == 0 || best_corr < 0.3 {
            return None;
        }

        // The last full cycle, rotated so that index `data.len() % period`
        // is the next value.
        let mut pattern = data[n - best_period..].to_vec();
        pattern.rotate_right((n - best_period) % best_period);
        Some(SeasonalPattern {
            period: best_period,
            pattern,
            strength: best_corr,
        })
    }

    /// Forecast n steps ahead using a detected seasonal pattern.
    pub fn forecast(
        pattern: &SeasonalPattern,
        steps_ahead: usize,
        data_len: usize,
    ) -> Option<Ternary> {
        let period = pattern.period;
        if period == 0 || steps_ahead == 0 {
            return None;
        }
        let idx = (data_len % period + (steps_ahead - 1) % period) % period;
        pattern.pattern.get(idx).copied()
    }
}

// ─── Prophet ─────────────────────────────────────────────────────────

/// Values used to fit the line and to look for a season.
const MAX_PERIOD_DATA: usize = 256;

/// Most past forecasts checked for the confidence.
const BACKTEST: usize = 50;

fn window(data: &[Ternary]) -> &[Ternary] {
    &data[data.len().saturating_sub(MAX_PERIOD_DATA)..]
}

/// The value `horizon` steps after the end of `data` (not empty): the season if
/// a strong one is found, otherwise a straight line fitted by least squares
/// with each step into the past weighted by `recency`.
fn point_forecast(data: &[Ternary], horizon: usize, recency: f64) -> Ternary {
    let data = window(data);
    let n = data.len();
    let last = data[n - 1];
    if n >= 6 {
        if let Some(season) = Seasonality::detect_period(data, 2, n / 2) {
            if season.strength > 0.5 {
                if let Some(value) = Seasonality::forecast(&season, horizon, n) {
                    return value;
                }
            }
        }
    }

    // x is the distance from the newest value, so the newest is x = 0.
    let (mut sw, mut sx, mut sy, mut sxy, mut sxx) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut weight = 1.0;
    for (age, t) in data.iter().rev().enumerate() {
        let x = -(age as f64);
        let y = f64::from(t.value());
        sw += weight;
        sx += weight * x;
        sy += weight * y;
        sxy += weight * x * y;
        sxx += weight * x * x;
        weight *= recency;
    }
    let denom = sw * sxx - sx * sx;
    if denom <= 1e-12 {
        return last;
    }
    let slope = (sw * sxy - sx * sy) / denom;
    let value = (sy - slope * sx) / sw + slope * horizon as f64;
    if value > 0.33 {
        Ternary::Positive
    } else if value < -0.33 {
        Ternary::Negative
    } else {
        Ternary::Zero
    }
}

/// The main forecasting engine for ternary state sequences.
#[derive(Debug, Clone)]
pub struct Prophet {
    /// Historical data.
    data: Vec<Ternary>,
    /// Detected trend.
    trend: Option<Trend>,
    /// Detected seasonality.
    seasonality: Option<SeasonalPattern>,
    /// Prediction confidence decay per step.
    confidence_decay: f64,
}

impl Prophet {
    /// `recency` in 0.0–1.0 is the weight of each step into the past when the
    /// trend line is fitted: 1.0 treats all values alike, smaller values follow
    /// recent ones. NaN gives predictions with confidence 0.
    pub fn new(confidence_decay: f64) -> Self {
        Prophet {
            data: Vec::new(),
            trend: None,
            seasonality: None,
            confidence_decay: confidence_decay.clamp(0.0, 1.0),
        }
    }

    /// Add observations.
    pub fn observe(&mut self, values: &[Ternary]) {
        self.data.extend_from_slice(values);
        self.reanalyze();
    }

    /// Re-analyze the data for trends and seasonality.
    pub fn reanalyze(&mut self) {
        if self.data.len() >= 3 {
            let detector = TrendDetector::new(10);
            self.trend = Some(detector.detect(&self.data));
        }
        let window = window(&self.data);
        self.seasonality = if window.len() >= 6 {
            Seasonality::detect_period(window, 2, window.len() / 2)
        } else {
            None
        };
    }

    /// Generate a prediction for n steps ahead.
    pub fn predict(&self, horizon: usize) -> Prediction {
        if self.data.is_empty() || horizon == 0 || self.confidence_decay.is_nan() {
            return Prediction::wide(Ternary::Zero, 0.0, horizon);
        }
        let predicted = point_forecast(&self.data, horizon, self.confidence_decay);
        let confidence = self.hit_rate(horizon);
        if confidence > 0.7 {
            Prediction::narrow(predicted, confidence, horizon)
        } else {
            Prediction::wide(predicted, confidence, horizon)
        }
    }

    /// Forecast recent values from the data before them, `horizon` steps
    /// ahead, and return the smoothed share that were right:
    /// `(hits + 1) / (trials + 3)`. With no trials this is one third.
    fn hit_rate(&self, horizon: usize) -> f64 {
        let n = self.data.len();
        let (mut hits, mut trials) = (0u32, 0u32);
        // `end` is the length of the history used for one trial.
        let last = n.saturating_sub(horizon);
        let first = last.saturating_sub(BACKTEST - 1).max(3);
        for end in first..=last {
            let got = point_forecast(&self.data[..end], horizon, self.confidence_decay);
            hits += u32::from(got == self.data[end + horizon - 1]);
            trials += 1;
        }
        f64::from(hits + 1) / f64::from(trials + 3)
    }

    /// Get the current data length.
    pub fn data_len(&self) -> usize {
        self.data.len()
    }

    /// Get the detected trend.
    pub fn trend(&self) -> Option<&Trend> {
        self.trend.as_ref()
    }

    /// Get the detected seasonality.
    pub fn seasonality(&self) -> Option<&SeasonalPattern> {
        self.seasonality.as_ref()
    }
}

// ─── ProphetEnsemble ─────────────────────────────────────────────────

/// Combines multiple prophets for better forecasts.
#[derive(Debug, Clone)]
pub struct ProphetEnsemble {
    prophets: Vec<Prophet>,
    weights: Vec<f64>,
}

impl ProphetEnsemble {
    pub fn new() -> Self {
        ProphetEnsemble {
            prophets: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Add a prophet with a weight.
    pub fn add_prophet(&mut self, prophet: Prophet, weight: f64) -> Result<(), &'static str> {
        if !(weight.is_finite() && weight >= 0.0) {
            return Err("weight must be finite and not negative");
        }
        self.prophets.push(prophet);
        self.weights.push(weight);
        Ok(())
    }

    /// Generate an ensemble prediction.
    pub fn predict(&self, horizon: usize) -> Prediction {
        // Scaled by the largest weight, so that the sum cannot overflow.
        let top = self.weights.iter().fold(0.0_f64, |a, &b| a.max(b));
        let total: f64 = self.weights.iter().map(|w| w / top).sum();
        if top <= 0.0 {
            return Prediction::wide(Ternary::Zero, 0.0, horizon);
        }

        // Weight and weighted confidence behind -1, 0 and +1.
        let mut votes = [0.0; 3];
        let mut support = [0.0; 3];
        for (prophet, &weight) in self.prophets.iter().zip(&self.weights) {
            let pred = prophet.predict(horizon);
            let share = weight / top / total;
            let slot = (pred.predicted.value() + 1) as usize;
            votes[slot] += share;
            support[slot] += share * pred.confidence;
        }

        // A tie for first place goes to Zero.
        let best = votes.iter().fold(0.0_f64, |a, &b| a.max(b));
        let leaders: Vec<usize> = (0..3).filter(|&i| votes[i] >= best - 1e-12).collect();
        let slot = if leaders.len() == 1 { leaders[0] } else { 1 };
        let predicted = Ternary::from_value(slot as i8 - 1).unwrap_or(Ternary::Zero);

        // Prophets that voted otherwise add nothing to the confidence.
        Prediction::wide(predicted, support[slot], horizon)
    }

    /// Number of prophets in the ensemble.
    pub fn len(&self) -> usize {
        self.prophets.len()
    }

    pub fn is_empty(&self) -> bool {
        self.prophets.is_empty()
    }
}

impl Default for ProphetEnsemble {
    fn default() -> Self {
        Self::new()
    }
}

// ─── AccuracyTracker ─────────────────────────────────────────────────

/// Tracks prediction accuracy over time.
#[derive(Debug, Clone)]
pub struct AccuracyTracker {
    /// (predicted, actual) pairs.
    history: Vec<(Ternary, Ternary)>,
    /// Running accuracy.
    correct: usize,
    total: usize,
}

impl AccuracyTracker {
    pub fn new() -> Self {
        AccuracyTracker {
            history: Vec::new(),
            correct: 0,
            total: 0,
        }
    }

    /// Record a prediction vs actual outcome.
    pub fn record(&mut self, predicted: Ternary, actual: Ternary) {
        if predicted == actual {
            self.correct += 1;
        }
        self.total += 1;
        self.history.push((predicted, actual));
    }

    /// Current accuracy (0.0 to 1.0).
    pub fn accuracy(&self) -> Option<f64> {
        (self.total > 0).then_some(self.correct as f64 / self.total as f64)
    }

    /// Accuracy within the last n predictions.
    pub fn recent_accuracy(&self, n: usize) -> Option<f64> {
        let recent = &self.history[self.history.len().saturating_sub(n)..];
        let correct = recent.iter().filter(|(p, a)| p == a).count();
        (!recent.is_empty()).then_some(correct as f64 / recent.len() as f64)
    }

    /// Confusion matrix: predicted vs actual counts.
    pub fn confusion_matrix(&self) -> [[usize; 3]; 3] {
        let mut matrix = [[0usize; 3]; 3];
        for (pred, actual) in &self.history {
            let pi = (pred.value() + 1) as usize;
            let ai = (actual.value() + 1) as usize;
            matrix[pi][ai] += 1;
        }
        matrix
    }

    /// Total predictions recorded.
    pub fn total(&self) -> usize {
        self.total
    }
}

impl Default for AccuracyTracker {
    fn default() -> Self {
        Self::new()
    }
}

// ─── ProphetEvolver ──────────────────────────────────────────────────

/// Most candidates an evolver holds.
pub const MAX_POPULATION: usize = 1000;

/// Evolves better forecasting models by tuning parameters.
#[derive(Debug, Clone)]
pub struct ProphetEvolver {
    /// Population of (confidence_decay, fitness) pairs.
    population: Vec<(f64, f64)>,
    /// Best decay found so far.
    best_decay: f64,
    /// Best fitness.
    best_fitness: f64,
    /// Number of generations evolved.
    generations: usize,
}

impl ProphetEvolver {
    pub fn new(population_size: usize) -> Self {
        let population_size = population_size.min(MAX_POPULATION);
        let mut population = Vec::new();
        for _ in 0..population_size {
            let decay = 0.5 + 0.5 * (population.len() as f64 / population_size as f64);
            population.push((decay, 0.0));
        }
        ProphetEvolver {
            population,
            best_decay: 0.9,
            best_fitness: 0.0,
            generations: 0,
        }
    }

    /// Evaluate a prophet's fitness on training data.
    pub fn evaluate(&mut self, data: &[Ternary], test_split: f64) -> Option<f64> {
        if !(test_split > 0.0 && test_split < 1.0) || self.population.is_empty() {
            return None;
        }
        let split = ((data.len() as f64) * (1.0 - test_split)) as usize;
        if split < 3 || split >= data.len() {
            return None;
        }
        // At most the newest 500 test points.
        let first = split.max(data.len().saturating_sub(500));

        let mut best: Option<(f64, f64)> = None;
        for (decay, fitness) in &mut self.population {
            let correct = (first..data.len())
                .filter(|&i| point_forecast(&data[..i], 1, *decay) == data[i])
                .count();
            *fitness = correct as f64 / (data.len() - first) as f64;
            if best.is_none_or(|(_, f)| *fitness > f) {
                best = Some((*decay, *fitness));
            }
        }

        let (decay, fitness) = best?;
        self.best_decay = decay;
        self.best_fitness = fitness;
        Some(fitness)
    }

    /// Evolve one generation: mutate and select.
    pub fn evolve(&mut self) {
        // Sort by fitness descending
        self.population
            .sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Keep top half, mutate copies
        if self.population.is_empty() {
            return;
        }
        let keep = (self.population.len() / 2).max(1);
        let top: Vec<(f64, f64)> = self.population[..keep].to_vec();

        for i in keep..self.population.len() {
            let parent_idx = i % top.len();
            let parent_decay = top[parent_idx].0;
            // Gaussian-ish mutation
            let mutation =
                (self.generations as f64 * 0.01 + 0.05) * ((i as f64 * 7.3 + 1.5) % 1.0 - 0.5);
            let new_decay = (parent_decay + mutation).clamp(0.1, 0.99);
            self.population[i] = (new_decay, 0.0);
        }

        self.generations += 1;
    }

    /// Get the best decay parameter found.
    pub fn best_decay(&self) -> f64 {
        self.best_decay
    }

    /// Get the best fitness achieved.
    pub fn best_fitness(&self) -> f64 {
        self.best_fitness
    }

    /// Build a prophet with the best parameters.
    pub fn best_prophet(&self) -> Prophet {
        Prophet::new(self.best_decay)
    }

    /// Number of generations evolved.
    pub fn generations(&self) -> usize {
        self.generations
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prediction_narrow() {
        let p = Prediction::narrow(Ternary::Positive, 0.9, 1);
        assert_eq!(p.predicted, Ternary::Positive);
        assert_eq!(p.lower_bound, Ternary::Positive);
        assert!(p.contains(Ternary::Positive));
        assert!(!p.contains(Ternary::Negative));
    }

    #[test]
    fn test_prediction_wide() {
        let p = Prediction::wide(Ternary::Zero, 0.5, 3);
        assert!(p.contains(Ternary::Negative));
        assert!(p.contains(Ternary::Zero));
        assert!(p.contains(Ternary::Positive));
    }

    #[test]
    fn test_trend_detector_rising() {
        let detector = TrendDetector::new(10);
        let data = vec![
            Ternary::Negative,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Positive,
        ];
        assert_eq!(detector.detect(&data), Trend::Rising);
    }

    #[test]
    fn test_trend_detector_falling() {
        let detector = TrendDetector::new(10);
        let data = vec![
            Ternary::Positive,
            Ternary::Positive,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Negative,
        ];
        assert_eq!(detector.detect(&data), Trend::Falling);
    }

    #[test]
    fn test_trend_detector_stable() {
        let detector = TrendDetector::new(10);
        let data = vec![
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Zero,
        ];
        assert_eq!(detector.detect(&data), Trend::Stable);
    }

    #[test]
    fn test_trend_detector_too_short() {
        let detector = TrendDetector::new(10);
        assert_eq!(detector.detect(&[Ternary::Positive]), Trend::Flat);
    }

    #[test]
    fn test_trend_strength() {
        let detector = TrendDetector::new(10);
        let rising = vec![
            Ternary::Negative,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Positive,
        ];
        let flat = vec![
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Zero,
        ];
        assert!(detector.strength(&rising) > detector.strength(&flat));
    }

    #[test]
    fn test_seasonality_detect() {
        let data = vec![
            Ternary::Positive,
            Ternary::Zero,
            Ternary::Negative,
            Ternary::Positive,
            Ternary::Zero,
            Ternary::Negative,
            Ternary::Positive,
            Ternary::Zero,
            Ternary::Negative,
        ];
        let pattern = Seasonality::detect_period(&data, 2, 4);
        assert!(pattern.is_some());
        let pattern = pattern.unwrap();
        assert_eq!(pattern.period, 3);
        assert!(pattern.strength > 0.3);
    }

    #[test]
    fn test_seasonality_no_pattern() {
        let data = vec![
            Ternary::Positive,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
        ];
        let pattern = Seasonality::detect_period(&data, 2, 4);
        // Too short for reliable detection
        assert!(pattern.is_none() || pattern.unwrap().strength < 0.5);
    }

    #[test]
    fn test_seasonality_forecast() {
        let pattern = SeasonalPattern {
            period: 3,
            pattern: vec![Ternary::Positive, Ternary::Zero, Ternary::Negative],
            strength: 0.8,
        };
        assert_eq!(
            Seasonality::forecast(&pattern, 1, 3),
            Some(Ternary::Positive)
        ); // idx=(3+1-1)%3=0
        assert_eq!(Seasonality::forecast(&pattern, 2, 3), Some(Ternary::Zero)); // idx=(3+2-1)%3=1
        assert_eq!(
            Seasonality::forecast(&pattern, 3, 3),
            Some(Ternary::Negative)
        ); // idx=(3+3-1)%3=2
    }

    #[test]
    fn test_prophet_observe_and_predict() {
        let mut prophet = Prophet::new(0.9);
        prophet.observe(&[Ternary::Negative, Ternary::Zero, Ternary::Positive]);
        let pred = prophet.predict(1);
        assert_eq!(pred.horizon, 1);
        assert!(pred.confidence > 0.0);
    }

    #[test]
    fn test_prophet_empty_predict() {
        let prophet = Prophet::new(0.9);
        let pred = prophet.predict(1);
        assert_eq!(pred.predicted, Ternary::Zero);
    }

    #[test]
    fn test_prophet_trend_detected() {
        let mut prophet = Prophet::new(0.9);
        prophet.observe(&[
            Ternary::Negative,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Zero,
            Ternary::Positive,
        ]);
        assert!(prophet.trend().is_some());
    }

    #[test]
    fn test_prophet_seasonality_detected() {
        let mut prophet = Prophet::new(0.9);
        let data = vec![
            Ternary::Positive,
            Ternary::Zero,
            Ternary::Negative,
            Ternary::Positive,
            Ternary::Zero,
            Ternary::Negative,
            Ternary::Positive,
            Ternary::Zero,
        ];
        prophet.observe(&data);
        assert!(prophet.seasonality().is_some());
    }

    #[test]
    fn test_ensemble_predict() {
        let mut ensemble = ProphetEnsemble::new();
        let mut p1 = Prophet::new(0.9);
        p1.observe(&[Ternary::Negative, Ternary::Zero, Ternary::Positive]);
        let mut p2 = Prophet::new(0.7);
        p2.observe(&[Ternary::Negative, Ternary::Zero, Ternary::Positive]);

        ensemble.add_prophet(p1, 1.0).unwrap();
        ensemble.add_prophet(p2, 0.5).unwrap();

        let pred = ensemble.predict(1);
        assert_eq!(pred.horizon, 1);
        assert!(!ensemble.is_empty());
    }

    #[test]
    fn test_ensemble_empty() {
        let ensemble = ProphetEnsemble::new();
        assert!(ensemble.is_empty());
        let pred = ensemble.predict(1);
        assert_eq!(pred.confidence, 0.0);
    }

    #[test]
    fn test_accuracy_tracker() {
        let mut tracker = AccuracyTracker::new();
        tracker.record(Ternary::Positive, Ternary::Positive);
        tracker.record(Ternary::Negative, Ternary::Positive);
        tracker.record(Ternary::Zero, Ternary::Zero);
        assert!((tracker.accuracy().unwrap() - 0.6667).abs() < 0.01);
    }

    #[test]
    fn test_accuracy_tracker_perfect() {
        let mut tracker = AccuracyTracker::new();
        tracker.record(Ternary::Positive, Ternary::Positive);
        tracker.record(Ternary::Positive, Ternary::Positive);
        assert!((tracker.accuracy().unwrap() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_accuracy_tracker_recent() {
        let mut tracker = AccuracyTracker::new();
        tracker.record(Ternary::Positive, Ternary::Negative); // miss
        tracker.record(Ternary::Positive, Ternary::Positive); // hit
        assert!((tracker.recent_accuracy(1).unwrap() - 1.0).abs() < f64::EPSILON);
    }

    #[test]
    fn test_accuracy_confusion_matrix() {
        let mut tracker = AccuracyTracker::new();
        tracker.record(Ternary::Positive, Ternary::Positive);
        tracker.record(Ternary::Negative, Ternary::Negative);
        let matrix = tracker.confusion_matrix();
        assert_eq!(matrix[2][2], 1); // Positive predicted Positive
        assert_eq!(matrix[0][0], 1); // Negative predicted Negative
    }

    #[test]
    fn test_evolver() {
        let mut evolver = ProphetEvolver::new(5);
        let data = vec![
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
        ];
        let fitness = evolver.evaluate(&data, 0.3).unwrap();
        assert!(fitness >= 0.0);
        assert!(evolver.best_decay() > 0.0);
    }

    #[test]
    fn test_evolver_evolve() {
        let mut evolver = ProphetEvolver::new(6);
        let data = vec![
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
            Ternary::Negative,
            Ternary::Zero,
            Ternary::Positive,
        ];
        evolver.evaluate(&data, 0.3).unwrap();
        evolver.evolve();
        assert_eq!(evolver.generations(), 1);
        let prophet = evolver.best_prophet();
        assert_eq!(prophet.data_len(), 0); // new prophet, no data yet
    }

    #[test]
    fn test_ensemble_len() {
        let mut ensemble = ProphetEnsemble::new();
        assert_eq!(ensemble.len(), 0);
        ensemble.add_prophet(Prophet::new(0.9), 1.0).unwrap();
        assert_eq!(ensemble.len(), 1);
    }
}

#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
