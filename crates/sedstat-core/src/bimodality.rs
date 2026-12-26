//! Mode detection and the bimodality coefficient (Rock 1988).

use std::cmp::Ordering;
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum BimodalityError {
    LengthMismatch { classes: usize, values: usize },
    Separation(f64),
}

impl fmt::Display for BimodalityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { classes, values } => write!(
                f,
                "classes_um and values must have the same length, got {classes} and {values}"
            ),
            Self::Separation(d) => write!(f, "min_separation must be at least 1, got {d}"),
        }
    }
}

impl std::error::Error for BimodalityError {}

/// Returns (size in µm, volume %) of each mode, sorted by size.
///
/// Peaks are searched in the values smoothed by a centred moving average of
/// `smooth_window` classes; a window of 1 or longer than the data skips the
/// smoothing. A peak is a strict local maximum; on a plateau of equal values
/// it is the middle class (the left one of two). A peak needs a lower
/// neighbour on both sides, so the first and last class are never peaks.
///
/// `min_separation` (in classes, rounded up) drops the lower of two peaks
/// that are closer than this, the higher peaks being placed first. Of the
/// remaining peaks, `min_prominence` (in smoothed volume %) keeps those whose
/// prominence reaches it. Last, `min_pct` keeps the peaks whose unsmoothed
/// value reaches it, and that value is the one returned.
///
/// # Errors
///
/// [`BimodalityError::LengthMismatch`] if the inputs differ in length,
/// [`BimodalityError::Separation`] if `min_separation` is below 1 or NaN.
pub fn detect_modes(
    classes_um: &[f64],
    values: &[f64],
    min_pct: f64,
    smooth_window: usize,
    min_prominence: Option<f64>,
    min_separation: Option<f64>,
) -> Result<Vec<(f64, f64)>, BimodalityError> {
    if classes_um.len() != values.len() {
        return Err(BimodalityError::LengthMismatch {
            classes: classes_um.len(),
            values: values.len(),
        });
    }
    if let Some(d) = min_separation
        && (d.is_nan() || d < 1.0)
    {
        return Err(BimodalityError::Separation(d));
    }
    let smoothed = if smooth_window > 1 && values.len() >= smooth_window {
        moving_average(values, smooth_window)
    } else {
        values.to_vec()
    };
    let mut peaks = local_maxima(&smoothed);
    if let Some(d) = min_separation {
        peaks = select_by_distance(&peaks, &smoothed, d.ceil());
    }
    if let Some(p) = min_prominence {
        peaks.retain(|&i| p <= prominence(&smoothed, i));
    }
    let mut modes: Vec<(f64, f64)> = peaks
        .into_iter()
        .filter(|&i| values[i] >= min_pct)
        .map(|i| (classes_um[i], values[i]))
        .collect();
    modes.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(modes)
}

/// Mean of the `window` values around each class, missing neighbours at the
/// edges counted as zero. For an even window the extra class is on the left.
fn moving_average(values: &[f64], window: usize) -> Vec<f64> {
    let weight = 1.0 / window as f64;
    let n = values.len() as isize;
    let (before, after) = ((window / 2) as isize, ((window - 1) / 2) as isize);
    (0..n)
        .map(|i| {
            ((i - before).max(0)..=(i + after).min(n - 1))
                .map(|m| values[m as usize] * weight)
                .fold(0.0, |acc, x| acc + x)
        })
        .collect()
}

fn local_maxima(x: &[f64]) -> Vec<usize> {
    let mut peaks = Vec::new();
    let Some(last) = x.len().checked_sub(1) else {
        return peaks;
    };
    let mut i = 1;
    while i < last {
        if x[i - 1] < x[i] {
            let mut ahead = i + 1;
            while ahead < last && x[ahead] == x[i] {
                ahead += 1;
            }
            if x[ahead] < x[i] {
                peaks.push((i + ahead - 1) / 2);
                i = ahead;
            }
        }
        i += 1;
    }
    peaks
}

/// Keeps the peaks that no higher peak comes closer to than `distance`.
/// Of equal peaks, the one further right is placed first.
fn select_by_distance(peaks: &[usize], x: &[f64], distance: f64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..peaks.len()).collect();
    order.sort_by(|&a, &b| {
        x[peaks[a]]
            .partial_cmp(&x[peaks[b]])
            .unwrap_or(Ordering::Equal)
    });
    let mut keep = vec![true; peaks.len()];
    let close = |a: usize, b: usize| ((peaks[b] - peaks[a]) as f64) < distance;
    for &j in order.iter().rev() {
        if !keep[j] {
            continue;
        }
        for k in (0..j).rev().take_while(|&k| close(k, j)) {
            keep[k] = false;
        }
        for k in (j + 1..peaks.len()).take_while(|&k| close(j, k)) {
            keep[k] = false;
        }
    }
    peaks
        .iter()
        .zip(keep)
        .filter_map(|(&p, k)| k.then_some(p))
        .collect()
}

/// Height of the peak above the higher of the lowest points on either side
/// before the curve rises above the peak.
fn prominence(x: &[f64], peak: usize) -> f64 {
    let lowest = |range: &mut dyn Iterator<Item = usize>| {
        range
            .take_while(|&i| x[i] <= x[peak])
            .fold(x[peak], |min, i| if x[i] < min { x[i] } else { min })
    };
    let left = lowest(&mut (0..=peak).rev());
    let right = lowest(&mut (peak..x.len()));
    x[peak] - if right > left { right } else { left }
}

/// Pearson's bimodality coefficient, (skewness² + 1) / kurtosis, NaN for a
/// kurtosis of zero. Values above 0.555, the coefficient of a uniform
/// distribution, suggest bimodality.
pub fn bimodality_coefficient(skewness: f64, kurtosis: f64) -> f64 {
    if kurtosis == 0.0 {
        return f64::NAN;
    }
    (skewness * skewness + 1.0) / kurtosis
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sizes(n: usize) -> Vec<f64> {
        (1..=n).map(|i| i as f64).collect()
    }

    fn modes(
        values: &[f64],
        smooth: usize,
        prom: Option<f64>,
        sep: Option<f64>,
    ) -> Vec<(f64, f64)> {
        detect_modes(&sizes(values.len()), values, 0.0, smooth, prom, sep).unwrap()
    }

    // Expected values in these tests come from scipy.signal.find_peaks 1.17.1.

    #[test]
    fn plateau_peak_is_its_middle_class() {
        let v = [1.0, 5.0, 5.0, 5.0, 1.0, 4.0, 4.0, 1.0];
        assert_eq!(modes(&v, 1, None, None), [(3.0, 5.0), (6.0, 4.0)]);
    }

    #[test]
    fn edges_are_never_peaks() {
        assert_eq!(
            modes(&[9.0, 1.0, 5.0, 1.0, 9.0], 1, None, None),
            [(3.0, 5.0)]
        );
        assert_eq!(modes(&[1.0, 5.0, 5.0, 5.0], 1, None, None), []);
    }

    #[test]
    fn equal_peaks_keep_the_right_one_first() {
        let v = [0.0, 5.0, 0.0, 5.0, 0.0, 5.0, 0.0];
        assert_eq!(modes(&v, 1, None, Some(3.0)), [(2.0, 5.0), (6.0, 5.0)]);
    }

    #[test]
    fn separation_is_rounded_up() {
        let v = [0.0, 5.0, 0.0, 6.0, 0.0];
        assert_eq!(modes(&v, 1, None, Some(2.5)), [(4.0, 6.0)]);
        assert_eq!(modes(&v, 1, None, Some(2.0)), [(2.0, 5.0), (4.0, 6.0)]);
    }

    #[test]
    fn prominence_of_nested_peaks() {
        let v = [0.0, 3.0, 1.0, 4.0, 1.0, 10.0, 2.0, 6.0, 0.0];
        let p: Vec<f64> = [1, 3, 5, 7].iter().map(|&i| prominence(&v, i)).collect();
        assert_eq!(p, [2.0, 3.0, 10.0, 4.0]);
        assert_eq!(
            modes(&v, 1, Some(2.5), None),
            [(4.0, 4.0), (6.0, 10.0), (8.0, 6.0)]
        );
    }

    #[test]
    fn moving_average_odd_and_even_window() {
        let v = [1.0, 2.0, 8.0, 3.0, 1.0, 1.0, 6.0, 7.0, 2.0];
        let three = [
            1.0,
            3.6666666666666665,
            4.333333333333333,
            4.0,
            1.6666666666666665,
            2.6666666666666665,
            4.666666666666666,
            5.0,
            2.9999999999999996,
        ];
        assert_eq!(moving_average(&v, 3), three);
        let four = [0.75, 2.75, 3.5, 3.5, 3.25, 2.75, 3.75, 4.0, 3.75];
        assert_eq!(moving_average(&v, 4), four);
    }

    #[test]
    fn min_pct_applies_to_the_unsmoothed_value() {
        let v = [1.0, 2.0, 8.0, 3.0, 1.0, 1.0, 6.0, 7.0, 2.0];
        let c = sizes(v.len());
        assert_eq!(
            detect_modes(&c, &v, 2.0, 3, None, None).unwrap(),
            [(3.0, 8.0), (8.0, 7.0)]
        );
        assert_eq!(
            detect_modes(&c, &v, 7.5, 3, None, None).unwrap(),
            [(3.0, 8.0)]
        );
    }

    #[test]
    fn nan_breaks_a_peak() {
        assert_eq!(
            modes(&[1.0, 5.0, f64::NAN, 6.0, 1.0, 3.0], 1, None, None),
            []
        );
    }

    #[test]
    fn empty_and_short_input() {
        assert_eq!(modes(&[], 3, Some(1.0), Some(2.0)), []);
        assert_eq!(modes(&[1.0, 2.0], 3, None, None), []);
    }

    #[test]
    fn rejects_length_mismatch_and_small_separation() {
        assert_eq!(
            detect_modes(&[1.0, 2.0], &[1.0], 0.0, 1, None, None),
            Err(BimodalityError::LengthMismatch {
                classes: 2,
                values: 1
            })
        );
        for d in [0.5, f64::NAN] {
            assert!(matches!(
                detect_modes(&[1.0], &[1.0], 0.0, 1, None, Some(d)),
                Err(BimodalityError::Separation(_))
            ));
        }
    }

    #[test]
    fn coefficient() {
        assert_eq!(bimodality_coefficient(0.0, 2.0), 0.5);
        assert_eq!(bimodality_coefficient(-1.0, 4.0), 0.5);
        assert!(bimodality_coefficient(0.5, 0.0).is_nan());
    }
}
