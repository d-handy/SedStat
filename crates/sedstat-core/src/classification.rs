//! Textural classification of grain size statistics: sorting, skewness,
//! kurtosis and grade names, after Blott & Pye (2001) and Folk & Ward (1957).
//!
//! Every classification returns `None` for a NaN statistic, which has no
//! class; NaN would otherwise fail every comparison and land in the last one.

use std::fmt;
use std::str::FromStr;

use crate::fractions::SiltSandBoundary;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassificationError {
    UnknownScheme(String),
    UnknownMeasure(String),
}

impl fmt::Display for ClassificationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownScheme(name) => write!(f, "unknown classification scheme {name:?}."),
            Self::UnknownMeasure(name) => write!(f, "unknown classification measure {name:?}."),
        }
    }
}

impl std::error::Error for ClassificationError {}

/// Classification scheme. It sets the grade scale, the sorting labels and
/// the silt/sand boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    Gradistat,
    FolkWard1957,
    Usda,
    Iso14688,
}

impl Scheme {
    /// Silt/sand boundary of the scheme: 50 µm for USDA, 63 µm otherwise.
    pub fn silt_sand_boundary(self) -> SiltSandBoundary {
        match self {
            Self::Usda => SiltSandBoundary::Um50,
            Self::Gradistat | Self::FolkWard1957 | Self::Iso14688 => SiltSandBoundary::Um63,
        }
    }
}

impl FromStr for Scheme {
    type Err = ClassificationError;

    /// Parses the member name of the Python `ClassificationScheme`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "GRADISTAT" => Ok(Self::Gradistat),
            "FOLK_WARD_1957" => Ok(Self::FolkWard1957),
            "USDA" => Ok(Self::Usda),
            "ISO14688" => Ok(Self::Iso14688),
            _ => Err(ClassificationError::UnknownScheme(s.to_string())),
        }
    }
}

/// The statistic being classified and the method it comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Measure {
    MeanWentworthPhi,
    MeanWentworthUm,
    SortingFwLog,
    SortingFwGeo,
    SortingMomentsLog,
    SortingMomentsGeo,
    SkewnessFwLog,
    SkewnessFwGeo,
    SkewnessMomentsLog,
    SkewnessMomentsGeo,
    KurtosisFwLog,
    KurtosisFwGeo,
    KurtosisMomentsLog,
    KurtosisMomentsGeo,
}

impl FromStr for Measure {
    type Err = ClassificationError;

    /// Parses the name of the matching `Classifier` method, e.g. `sorting_fw_log`.
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Ok(match s {
            "mean_wentworth_phi" => Self::MeanWentworthPhi,
            "mean_wentworth_um" => Self::MeanWentworthUm,
            "sorting_fw_log" => Self::SortingFwLog,
            "sorting_fw_geo" => Self::SortingFwGeo,
            "sorting_moments_log" => Self::SortingMomentsLog,
            "sorting_moments_geo" => Self::SortingMomentsGeo,
            "skewness_fw_log" => Self::SkewnessFwLog,
            "skewness_fw_geo" => Self::SkewnessFwGeo,
            "skewness_moments_log" => Self::SkewnessMomentsLog,
            "skewness_moments_geo" => Self::SkewnessMomentsGeo,
            "kurtosis_fw_log" => Self::KurtosisFwLog,
            "kurtosis_fw_geo" => Self::KurtosisFwGeo,
            "kurtosis_moments_log" => Self::KurtosisMomentsLog,
            "kurtosis_moments_geo" => Self::KurtosisMomentsGeo,
            _ => return Err(ClassificationError::UnknownMeasure(s.to_string())),
        })
    }
}

type Table = &'static [(f64, &'static str)];

/// Name of the first class whose upper limit exceeds `value`; values at or
/// above every limit (+inf) get the last class.
fn pick(table: Table, value: f64) -> Option<&'static str> {
    if value.is_nan() {
        return None;
    }
    let name = table
        .iter()
        .find(|&&(upper, _)| value < upper)
        .map_or(table[table.len() - 1].1, |&(_, name)| name);
    Some(name)
}

// Sorting in phi. USDA and ISO 14688 define no statistical sorting classes
// of their own and use the GRADISTAT labels.
const SORTING_PHI_GRADISTAT: Table = &[
    (0.35, "Very Well Sorted"),
    (0.50, "Well Sorted"),
    (0.70, "Moderately Well Sorted"),
    (1.00, "Moderately Sorted"),
    (2.00, "Poorly Sorted"),
    (4.00, "Very Poorly Sorted"),
    (f64::INFINITY, "Extremely Poorly Sorted"),
];

const SORTING_PHI_FOLK_WARD: Table = &[
    (0.35, "Well Sorted"),
    (0.50, "Moderately Well Sorted"),
    (0.71, "Moderately Sorted"),
    (1.00, "Poorly Sorted"),
    (2.00, "Very Poorly Sorted"),
    (f64::INFINITY, "Extremely Poorly Sorted"),
];

// Geometric sorting: the phi limits as 2^σφ, e.g. 2^0.35 ≈ 1.27.
const SORTING_GEO_GRADISTAT: Table = &[
    (1.27, "Very Well Sorted"),
    (1.41, "Well Sorted"),
    (1.62, "Moderately Well Sorted"),
    (2.00, "Moderately Sorted"),
    (4.00, "Poorly Sorted"),
    (16.0, "Very Poorly Sorted"),
    (f64::INFINITY, "Extremely Poorly Sorted"),
];

const SORTING_GEO_FOLK_WARD: Table = &[
    (1.27, "Well Sorted"),
    (1.41, "Moderately Well Sorted"),
    (1.63, "Moderately Sorted"),
    (2.00, "Poorly Sorted"),
    (4.00, "Very Poorly Sorted"),
    (f64::INFINITY, "Extremely Poorly Sorted"),
];

const WENTWORTH_PHI: Table = &[
    (-11.0, "Very Large Boulder"),
    (-10.0, "Large Boulder"),
    (-9.0, "Medium Boulder"),
    (-8.0, "Small Boulder"),
    (-7.0, "Very Small Boulder"),
    (-6.0, "Very Coarse Gravel"),
    (-5.0, "Coarse Gravel"),
    (-4.0, "Medium Gravel"),
    (-3.0, "Fine Gravel"),
    (-2.0, "Very Fine Gravel"),
    (-1.0, "Granule"),
    (0.0, "Very Coarse Sand"),
    (1.0, "Coarse Sand"),
    (2.0, "Medium Sand"),
    (3.0, "Fine Sand"),
    (4.0, "Very Fine Sand"),
    (5.0, "Very Coarse Silt"),
    (6.0, "Coarse Silt"),
    (7.0, "Medium Silt"),
    (8.0, "Fine Silt"),
    (9.0, "Very Fine Silt"),
    (f64::INFINITY, "Clay"),
];

// Upper limits in mm.
const WENTWORTH_MM: Table = &[
    (0.002, "Clay"),
    (0.004, "Very Fine Silt"),
    (0.008, "Fine Silt"),
    (0.016, "Medium Silt"),
    (0.031, "Coarse Silt"),
    (0.063, "Very Coarse Silt"),
    (0.125, "Very Fine Sand"),
    (0.250, "Fine Sand"),
    (0.500, "Medium Sand"),
    (1.000, "Coarse Sand"),
    (2.000, "Very Coarse Sand"),
    (4.000, "Very Fine Gravel"),
    (8.000, "Fine Gravel"),
    (16.0, "Medium Gravel"),
    (32.0, "Coarse Gravel"),
    (64.0, "Very Coarse Gravel"),
    (128.0, "Very Small Boulder"),
    (256.0, "Small Boulder"),
    (512.0, "Medium Boulder"),
    (1024.0, "Large Boulder"),
    (2048.0, "Very Large Boulder"),
    (f64::INFINITY, "Very Large Boulder+"),
];

// ISO 14688-1:2017 Table 1, 63 µm convention. Clay, silt and sand limits
// match Wentworth; the standard differs at the coarse end (no granule
// class, cobbles, boulders and large boulders). Limits in mm: 0.002,
// 0.0063, 0.02, 0.063, 0.2, 0.63, 2.0, 6.3, 20, 63, 200, 630.
const ISO14688_PHI: Table = &[
    (-9.30, "Large Boulder"),
    (-7.64, "Boulder"),
    (-5.98, "Cobble"),
    (-4.32, "Coarse Gravel"),
    (-2.66, "Medium Gravel"),
    (-1.00, "Fine Gravel"),
    (0.67, "Coarse Sand"),
    (2.32, "Medium Sand"),
    (3.99, "Fine Sand"),
    (5.64, "Coarse Silt"),
    (7.31, "Medium Silt"),
    (8.97, "Fine Silt"),
    (f64::INFINITY, "Clay"),
];

const ISO14688_MM: Table = &[
    (0.002, "Clay"),
    (0.0063, "Fine Silt"),
    (0.02, "Medium Silt"),
    (0.063, "Coarse Silt"),
    (0.2, "Fine Sand"),
    (0.63, "Medium Sand"),
    (2.0, "Coarse Sand"),
    (6.3, "Fine Gravel"),
    (20.0, "Medium Gravel"),
    (63.0, "Coarse Gravel"),
    (200.0, "Cobble"),
    (630.0, "Boulder"),
    (f64::INFINITY, "Large Boulder"),
];

fn sorting_phi(scheme: Scheme) -> Table {
    match scheme {
        Scheme::FolkWard1957 => SORTING_PHI_FOLK_WARD,
        Scheme::Gradistat | Scheme::Usda | Scheme::Iso14688 => SORTING_PHI_GRADISTAT,
    }
}

fn sorting_geo(scheme: Scheme) -> Table {
    match scheme {
        Scheme::FolkWard1957 => SORTING_GEO_FOLK_WARD,
        Scheme::Gradistat | Scheme::Usda | Scheme::Iso14688 => SORTING_GEO_GRADISTAT,
    }
}

fn skewness_fw_log(sk: f64) -> &'static str {
    if sk > 0.30 {
        "Very Fine Skewed"
    } else if sk > 0.10 {
        "Fine Skewed"
    } else if sk >= -0.10 {
        "Symmetrical"
    } else if sk >= -0.30 {
        "Coarse Skewed"
    } else {
        "Very Coarse Skewed"
    }
}

fn skewness_fw_geo(sk: f64) -> &'static str {
    if sk < -0.30 {
        "Very Fine Skewed"
    } else if sk < -0.10 {
        "Fine Skewed"
    } else if sk <= 0.10 {
        "Symmetrical"
    } else if sk <= 0.30 {
        "Coarse Skewed"
    } else {
        "Very Coarse Skewed"
    }
}

fn skewness_moments_log(sk: f64) -> &'static str {
    if sk > 1.30 {
        "Very Fine Skewed"
    } else if sk > 0.43 {
        "Fine Skewed"
    } else if sk >= -0.43 {
        "Symmetrical"
    } else if sk >= -1.30 {
        "Coarse Skewed"
    } else {
        "Very Coarse Skewed"
    }
}

fn skewness_moments_geo(sk: f64) -> &'static str {
    if sk <= -1.30 {
        "Very Fine Skewed"
    } else if sk <= -0.43 {
        "Fine Skewed"
    } else if sk < 0.43 {
        "Symmetrical"
    } else if sk < 1.30 {
        "Coarse Skewed"
    } else {
        "Very Coarse Skewed"
    }
}

fn kurtosis_fw(kg: f64) -> &'static str {
    if kg < 0.67 {
        "Very Platykurtic"
    } else if kg < 0.90 {
        "Platykurtic"
    } else if kg < 1.11 {
        "Mesokurtic"
    } else if kg < 1.50 {
        "Leptokurtic"
    } else if kg < 3.00 {
        "Very Leptokurtic"
    } else {
        "Extremely Leptokurtic"
    }
}

fn kurtosis_moments(k: f64) -> &'static str {
    if k < 1.70 {
        "Very Platykurtic"
    } else if k < 2.55 {
        "Platykurtic"
    } else if k < 3.70 {
        "Mesokurtic"
    } else if k < 7.40 {
        "Leptokurtic"
    } else {
        "Very Leptokurtic"
    }
}

/// Class name of `value` for `measure` under `scheme`, or `None` for NaN.
///
/// Mean sizes are in phi for [`Measure::MeanWentworthPhi`] and in µm for
/// [`Measure::MeanWentworthUm`]. Only the grade names and sorting depend on
/// the scheme; skewness and kurtosis classes are the same in all of them.
pub fn classify(measure: Measure, value: f64, scheme: Scheme) -> Option<&'static str> {
    let iso = scheme == Scheme::Iso14688;
    match measure {
        Measure::MeanWentworthPhi => pick(if iso { ISO14688_PHI } else { WENTWORTH_PHI }, value),
        Measure::MeanWentworthUm => {
            pick(if iso { ISO14688_MM } else { WENTWORTH_MM }, value / 1000.0)
        }
        Measure::SortingFwLog | Measure::SortingMomentsLog => pick(sorting_phi(scheme), value),
        Measure::SortingFwGeo | Measure::SortingMomentsGeo => pick(sorting_geo(scheme), value),
        _ if value.is_nan() => None,
        Measure::SkewnessFwLog => Some(skewness_fw_log(value)),
        Measure::SkewnessFwGeo => Some(skewness_fw_geo(value)),
        Measure::SkewnessMomentsLog => Some(skewness_moments_log(value)),
        Measure::SkewnessMomentsGeo => Some(skewness_moments_geo(value)),
        Measure::KurtosisFwLog | Measure::KurtosisFwGeo => Some(kurtosis_fw(value)),
        Measure::KurtosisMomentsLog | Measure::KurtosisMomentsGeo => Some(kurtosis_moments(value)),
    }
}

/// Sorting class names of `scheme`, best to worst sorted.
pub fn sorting_class_names(scheme: Scheme) -> Vec<&'static str> {
    sorting_phi(scheme).iter().map(|&(_, name)| name).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_returns_none_for_nan() {
        let table: Table = &[(1.0, "a"), (2.0, "b"), (f64::INFINITY, "c")];
        assert_eq!(pick(table, f64::NAN), None);
    }

    #[test]
    fn pick_falls_back_to_the_last_entry_for_infinity() {
        let table: Table = &[(1.0, "a"), (2.0, "b"), (f64::INFINITY, "c")];
        assert_eq!(pick(table, f64::INFINITY), Some("c"));
    }

    #[test]
    fn every_measure_gives_none_for_nan_and_a_class_for_infinity() {
        let measures = [
            "mean_wentworth_phi",
            "mean_wentworth_um",
            "sorting_fw_log",
            "sorting_fw_geo",
            "sorting_moments_log",
            "sorting_moments_geo",
            "skewness_fw_log",
            "skewness_fw_geo",
            "skewness_moments_log",
            "skewness_moments_geo",
            "kurtosis_fw_log",
            "kurtosis_fw_geo",
            "kurtosis_moments_log",
            "kurtosis_moments_geo",
        ];
        for name in measures {
            let m: Measure = name.parse().unwrap();
            assert_eq!(classify(m, f64::NAN, Scheme::Gradistat), None, "{name}");
            assert!(
                classify(m, f64::INFINITY, Scheme::Gradistat).is_some(),
                "{name}"
            );
            assert!(
                classify(m, f64::NEG_INFINITY, Scheme::Gradistat).is_some(),
                "{name}"
            );
        }
    }

    #[test]
    fn scheme_changes_sorting_and_grade_names() {
        assert_eq!(
            classify(Measure::SortingFwLog, 0.30, Scheme::Gradistat),
            Some("Very Well Sorted")
        );
        assert_eq!(
            classify(Measure::SortingFwLog, 0.30, Scheme::FolkWard1957),
            Some("Well Sorted")
        );
        assert_eq!(
            classify(Measure::MeanWentworthPhi, -6.5, Scheme::Iso14688),
            Some("Cobble")
        );
        assert_eq!(
            classify(Measure::MeanWentworthUm, 182.5, Scheme::Gradistat),
            Some("Fine Sand")
        );
    }

    #[test]
    fn unknown_names_are_rejected() {
        assert_eq!(
            "WENTWORTH".parse::<Scheme>(),
            Err(ClassificationError::UnknownScheme("WENTWORTH".to_string()))
        );
        assert!("sorting".parse::<Measure>().is_err());
        assert_eq!(
            ClassificationError::UnknownScheme("X".to_string()).to_string(),
            "unknown classification scheme \"X\"."
        );
    }

    #[test]
    fn sorting_class_names_follow_the_scheme() {
        assert_eq!(sorting_class_names(Scheme::Usda).len(), 7);
        assert_eq!(sorting_class_names(Scheme::FolkWard1957)[0], "Well Sorted");
    }
}
