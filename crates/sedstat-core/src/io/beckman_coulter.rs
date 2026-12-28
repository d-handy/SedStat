//! Reader for Beckman Coulter LS `.$av` export files.
//!
//! The file format is described in `sedstat.io.beckman_coulter`. Text,
//! numbers and error messages follow Python's rules (`str.strip`, `float`,
//! `int`, `repr`), so the reader behaves as the Python version did before
//! the port.

use std::collections::HashMap;
use std::fmt;

/// Statistics the instrument software writes into `[SizeStats]`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct DeviceStats {
    pub mean_um: Option<f64>,
    pub mode_um: Option<f64>,
    pub median_um: Option<f64>,
    pub std_um: Option<f64>,
    pub skew: Option<f64>,
    /// Kurtosis − 3, as the instrument reports it.
    pub excess_kurtosis: Option<f64>,
    pub fw_mean_phi: Option<f64>,
    pub fw_median_phi: Option<f64>,
    pub fw_std_phi: Option<f64>,
    pub fw_skew: Option<f64>,
    pub fw_kurt: Option<f64>,
}

impl DeviceStats {
    fn slot(&mut self, key: &str) -> Option<&mut Option<f64>> {
        Some(match key {
            "Mean" => &mut self.mean_um,
            "Mode" => &mut self.mode_um,
            "Median" => &mut self.median_um,
            "SD" => &mut self.std_um,
            "Skew" => &mut self.skew,
            "Kurtosis" => &mut self.excess_kurtosis,
            "FWMean" => &mut self.fw_mean_phi,
            "FWMedian" => &mut self.fw_median_phi,
            "FWSD" => &mut self.fw_std_phi,
            "FWSkew" => &mut self.fw_skew,
            "FWKurt" => &mut self.fw_kurt,
            _ => return None,
        })
    }
}

/// Content of one `.$av` file.
#[derive(Debug, Clone, PartialEq)]
pub struct AvFile {
    /// Channel edges from `[#Bindiam]`, one more than `values`.
    pub classes_um: Vec<f64>,
    /// Volume % per channel, without the instrument's trailing placeholder.
    pub values: Vec<f64>,
    /// Mean of the `Obs` values of the `[SizeN]` blocks.
    pub concentration: Option<f64>,
    pub group_id: Option<String>,
    pub density: Option<f64>,
    pub operator: Option<String>,
    pub num_runs: Option<i64>,
    pub device: DeviceStats,
    /// Metadata without a field of its own, keyed `block.key`, in the order
    /// each key first appears; a repeated key keeps its last value.
    pub extra_meta: Vec<(String, String)>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum AvError {
    UnreadableValue {
        value: String,
        block: String,
        line: usize,
        name: String,
    },
    NoBoundaries {
        name: String,
    },
    NoValues {
        name: String,
    },
    CountMismatch {
        boundaries: usize,
        values: usize,
        name: String,
    },
    NotIncreasing {
        lower: f64,
        upper: f64,
        position: usize,
        name: String,
    },
    OnlyPlaceholder {
        name: String,
    },
    PlaceholderNotZero {
        count: usize,
        value: f64,
        name: String,
    },
}

impl fmt::Display for AvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnreadableValue {
                value,
                block,
                line,
                name,
            } => write!(
                f,
                "Unreadable value {} in [{block}] at line {line} of {name}.",
                py_repr(value)
            ),
            Self::NoBoundaries { name } => {
                write!(f, "No class boundaries ([#Bindiam]) found in {name}.")
            }
            Self::NoValues { name } => {
                write!(f, "No measurement data ([#Binheight]) found in {name}.")
            }
            Self::CountMismatch {
                boundaries,
                values,
                name,
            } => write!(
                f,
                "[#Bindiam] has {boundaries} values and [#Binheight] has {values} in {name}; \
                 expected {values} or {} class boundaries.",
                values + 1
            ),
            Self::NotIncreasing {
                lower,
                upper,
                position,
                name,
            } => write!(
                f,
                "Class boundaries must be strictly increasing in {name}; found {} ≥ {} at \
                 position {position}.",
                py_float_repr(*lower),
                py_float_repr(*upper)
            ),
            Self::OnlyPlaceholder { name } => write!(
                f,
                "[#Binheight] in {name} holds no channel besides the placeholder."
            ),
            Self::PlaceholderNotZero { count, value, name } => write!(
                f,
                "[#Bindiam] and [#Binheight] both have {count} values in {name}; the last \
                 [#Binheight] value follows the coarsest channel edge and must be 0, got {}.",
                py_format_g(*value)
            ),
        }
    }
}

impl std::error::Error for AvError {}

/// `[SIsave0]` keys that have a field of their own in [`AvFile`].
const SISAVE0_RECORD_FIELDS: [&str; 3] = ["GroupID", "Density", "Operator"];

#[derive(Default)]
struct Sections {
    classes: Vec<f64>,
    values: Vec<f64>,
    concentrations: Vec<f64>,
    device: DeviceStats,
    meta: HashMap<String, String>,
    extra_meta: Vec<(String, String)>,
}

impl Sections {
    fn insert_extra(&mut self, key: String, value: &str) {
        match self.extra_meta.iter_mut().find(|(k, _)| *k == key) {
            Some(entry) => value.clone_into(&mut entry.1),
            None => self.extra_meta.push((key, value.to_owned())),
        }
    }

    fn extra(&self, key: &str) -> Option<&str> {
        self.extra_meta
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    fn dispatch(
        &mut self,
        line: &str,
        block: &str,
        line_no: usize,
        name: &str,
    ) -> Result<(), AvError> {
        match block {
            "#Bindiam" | "#Binheight" => {
                if line.is_empty() {
                    return Ok(());
                }
                match py_float(line).filter(|v| v.is_finite()) {
                    Some(v) if block == "#Bindiam" => self.classes.push(v),
                    Some(v) => self.values.push(v),
                    None => {
                        return Err(AvError::UnreadableValue {
                            value: line.to_owned(),
                            block: block.to_owned(),
                            line: line_no,
                            name: name.to_owned(),
                        });
                    }
                }
            }
            "SizeStats" => {
                if let Some((key, val)) = split_kv(line)
                    && let Some(slot) = self.device.slot(key)
                    && let Some(v) = py_float(val)
                {
                    *slot = Some(v);
                }
            }
            "SIsave0" => {
                if let Some((key, val)) = split_kv(line) {
                    self.meta.insert(key.to_owned(), val.to_owned());
                    if !SISAVE0_RECORD_FIELDS.contains(&key) {
                        self.insert_extra(format!("SIsave0.{key}"), val);
                    }
                }
            }
            "common" => {
                if let Some((key, val)) = split_kv(line) {
                    self.insert_extra(format!("common.{key}"), val);
                }
            }
            _ if is_run_block(block) => {
                if let Some((key, val)) = split_kv(line) {
                    if key == "Obs" {
                        self.concentrations.extend(py_float(val));
                    } else {
                        self.insert_extra(format!("{block}.{key}"), val);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn num_runs(&self) -> Option<i64> {
        // Python: `meta.get("NumRuns") or extra_meta.get("common.NumRuns")`,
        // so an empty first value falls through to the second.
        let text = self
            .meta
            .get("NumRuns")
            .map(String::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| self.extra("common.NumRuns"))
            .or_else(|| {
                self.extra_meta
                    .iter()
                    .find(|(k, _)| k.ends_with(".NumRuns"))
                    .map(|(_, v)| v.as_str())
            })?;
        py_int(text)
    }
}

/// Parse the content of a `.$av` file; `name` is the file name used in
/// error messages.
///
/// # Errors
///
/// [`AvError`] if `[#Bindiam]` or `[#Binheight]` is missing or holds a value
/// that is not a finite number, if the class boundaries are not strictly
/// increasing, if there are not N or N+1 boundaries for N values, or if with
/// N boundaries the last value is not 0 or is the only value.
pub fn parse_av(content: &[u8], name: &str) -> Result<AvFile, AvError> {
    let text: String = content.iter().map(|&b| char::from(b)).collect();
    let mut sections = Sections::default();
    let mut block: Option<&str> = None;

    for (index, raw_line) in split_lines(&text).into_iter().enumerate() {
        let line = py_strip(raw_line);
        if let Some(header) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            block = Some(header);
        } else if let Some(current) = block {
            sections.dispatch(line, current, index + 1, name)?;
        }
    }

    validate(&sections, name)?;
    let values = drop_placeholder(&sections, name)?;
    let concentration = (!sections.concentrations.is_empty()).then(|| {
        sections.concentrations.iter().sum::<f64>() / sections.concentrations.len() as f64
    });
    let num_runs = sections.num_runs();
    let density = sections.meta.get("Density").and_then(|s| py_float(s));

    Ok(AvFile {
        classes_um: sections.classes,
        values,
        concentration,
        group_id: sections.meta.get("GroupID").cloned(),
        density,
        operator: sections.meta.get("Operator").cloned(),
        num_runs,
        device: sections.device,
        extra_meta: sections.extra_meta,
    })
}

fn validate(sections: &Sections, name: &str) -> Result<(), AvError> {
    let (n_classes, n_values) = (sections.classes.len(), sections.values.len());
    if n_classes == 0 {
        return Err(AvError::NoBoundaries {
            name: name.to_owned(),
        });
    }
    if n_values == 0 {
        return Err(AvError::NoValues {
            name: name.to_owned(),
        });
    }
    if n_classes != n_values && n_classes != n_values + 1 {
        return Err(AvError::CountMismatch {
            boundaries: n_classes,
            values: n_values,
            name: name.to_owned(),
        });
    }
    if let Some(position) = sections.classes.windows(2).position(|w| w[0] >= w[1]) {
        return Err(AvError::NotIncreasing {
            lower: sections.classes[position],
            upper: sections.classes[position + 1],
            position,
            name: name.to_owned(),
        });
    }
    Ok(())
}

/// With equal counts, `[#Bindiam]` holds the lower edge of each channel plus
/// the upper edge of the last one, so the last `[#Binheight]` value belongs
/// to no channel. Checked against the `[SizeStats]` of an LS 13 320 file
/// (#94).
fn drop_placeholder(sections: &Sections, name: &str) -> Result<Vec<f64>, AvError> {
    let values = &sections.values;
    if sections.classes.len() != values.len() {
        return Ok(values.clone());
    }
    if values.len() < 2 {
        return Err(AvError::OnlyPlaceholder {
            name: name.to_owned(),
        });
    }
    let last = values[values.len() - 1];
    if last != 0.0 {
        return Err(AvError::PlaceholderNotZero {
            count: values.len(),
            value: last,
            name: name.to_owned(),
        });
    }
    Ok(values[..values.len() - 1].to_vec())
}

/// Lines as Python's text mode splits them: at `\n`, `\r\n` and a lone `\r`.
fn split_lines(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let mut lines = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < bytes.len() {
        match bytes[i] {
            b'\n' | b'\r' => {
                lines.push(&text[start..i]);
                i += if bytes[i] == b'\r' && bytes.get(i + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                start = i;
            }
            _ => i += 1,
        }
    }
    if start < bytes.len() {
        lines.push(&text[start..]);
    }
    lines
}

fn split_kv(line: &str) -> Option<(&str, &str)> {
    line.split_once('=')
        .map(|(key, val)| (py_strip(key), py_strip(val)))
}

/// `str.isspace` for the Latin-1 range: Rust's whitespace plus \x1c–\x1f.
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
}

/// `block.startswith("Size") and block[4:].isdigit()`; in the Latin-1 range
/// `isdigit` also accepts ¹, ² and ³.
fn is_run_block(block: &str) -> bool {
    block.strip_prefix("Size").is_some_and(|rest| {
        !rest.is_empty()
            && rest
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '¹' | '²' | '³'))
    })
}

/// Python allows `_` in numbers only between two digits.
fn without_digit_underscores(s: &str) -> Option<String> {
    let chars: Vec<char> = s.chars().collect();
    let valid = chars.iter().enumerate().all(|(i, &c)| {
        c != '_'
            || (i > 0
                && chars[i - 1].is_ascii_digit()
                && chars.get(i + 1).is_some_and(char::is_ascii_digit))
    });
    valid.then(|| chars.iter().filter(|&&c| c != '_').collect())
}

/// Python's `float()` on a stripped Latin-1 string.
fn py_float(s: &str) -> Option<f64> {
    without_digit_underscores(s)?.parse().ok()
}

/// Python's `int()` on a stripped Latin-1 string, limited to `i64`.
fn py_int(s: &str) -> Option<i64> {
    without_digit_underscores(s)?.parse().ok()
}

/// Python's `repr()` of a Latin-1 string.
fn py_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::from(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if matches!(u32::from(c), 0x20..=0x7e | 0xa1..=0xac | 0xae..=0xff) => out.push(c),
            c => out.push_str(&format!("\\x{:02x}", u32::from(c))),
        }
    }
    out.push(quote);
    out
}

fn split_exponent(sci: &str) -> (&str, i32) {
    let (mantissa, exp) = sci
        .split_once('e')
        .expect("LowerExp output has an exponent");
    (
        mantissa,
        exp.parse().expect("LowerExp exponent is an integer"),
    )
}

fn python_exponent(exp: i32) -> String {
    let sign = if exp < 0 { '-' } else { '+' };
    format!("e{sign}{:02}", exp.abs())
}

/// Python's `repr()` of a finite float.
fn py_float_repr(x: f64) -> String {
    let sci = format!("{x:e}");
    let (mantissa, exp) = split_exponent(&sci);
    if (-4..16).contains(&exp) {
        let fixed = x.to_string();
        if fixed.contains('.') {
            fixed
        } else {
            fixed + ".0"
        }
    } else {
        format!("{mantissa}{}", python_exponent(exp))
    }
}

fn strip_fraction_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

/// Python's `format(x, "g")` of a finite float.
fn py_format_g(x: f64) -> String {
    if x == 0.0 {
        return if x.is_sign_negative() { "-0" } else { "0" }.to_owned();
    }
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = split_exponent(&sci);
    if (-4..6).contains(&exp) {
        let decimals = usize::try_from(5 - exp).expect("exp is below 6");
        strip_fraction_zeros(&format!("{x:.decimals$}")).to_owned()
    } else {
        format!("{}{}", strip_fraction_zeros(mantissa), python_exponent(exp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAME: &str = "test.$av";

    fn parse(text: &str) -> Result<AvFile, AvError> {
        parse_av(text.as_bytes(), NAME)
    }

    fn message(text: &str) -> String {
        parse(text).unwrap_err().to_string()
    }

    const SAMPLE: &str = "[common]\nProgram=Beckman Coulter LS\n\n\
        [SIsave0]\nGroupID=TestGroup\nDensity=2.65\nOperator=JD\nNumRuns=3\n\n\
        [#Bindiam]\n2\n4\n8\n16\n32\n64\n\n\
        [#Binheight]\n5\n20\n50\n20\n5\n0\n\n\
        [SizeStats]\nMean= 18.5\nKurtosis= 0.7\nFWMean= 6.3\nUnknown= 1\n\
        [Size0]\nObs= 12.5\nRunTime=60\n[Size1]\nObs= 11.5\n";

    #[test]
    fn reads_channels_metadata_and_device_statistics() {
        let av = parse(SAMPLE).unwrap();
        assert_eq!(av.classes_um, [2.0, 4.0, 8.0, 16.0, 32.0, 64.0]);
        assert_eq!(av.values, [5.0, 20.0, 50.0, 20.0, 5.0]);
        assert_eq!(av.concentration, Some(12.0));
        assert_eq!(av.group_id.as_deref(), Some("TestGroup"));
        assert_eq!(av.density, Some(2.65));
        assert_eq!(av.operator.as_deref(), Some("JD"));
        assert_eq!(av.num_runs, Some(3));
        assert_eq!(av.device.mean_um, Some(18.5));
        assert_eq!(av.device.excess_kurtosis, Some(0.7));
        assert_eq!(av.device.fw_mean_phi, Some(6.3));
        assert_eq!(av.device.mode_um, None);
        assert_eq!(
            av.extra_meta,
            [
                ("common.Program", "Beckman Coulter LS"),
                ("SIsave0.NumRuns", "3"),
                ("Size0.RunTime", "60"),
            ]
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
        );
    }

    #[test]
    fn keeps_values_when_there_is_one_boundary_more() {
        let av = parse("[#Bindiam]\n1\n2\n4\n[#Binheight]\n40\n60\n").unwrap();
        assert_eq!(av.values, [40.0, 60.0]);
        assert_eq!(av.concentration, None);
        assert_eq!(av.num_runs, None);
    }

    #[test]
    fn splits_lines_as_python_text_mode() {
        let lf = parse("[#Bindiam]\n1\n2\n4\n[#Binheight]\n40\n60\n").unwrap();
        let crlf = parse("[#Bindiam]\r\n1\r\n2\r\n4\r\n[#Binheight]\r\n40\r\n60").unwrap();
        let cr = parse("[#Bindiam]\r1\r2\r4\r[#Binheight]\r40\r60\r").unwrap();
        assert_eq!(lf, crlf);
        assert_eq!(lf, cr);
        assert_eq!(
            message("[#Bindiam]\r\n1\r\rx\n"),
            "Unreadable value 'x' in [#Bindiam] at line 4 of test.$av."
        );
    }

    #[test]
    fn decodes_latin_1() {
        let mut content =
            b"[SIsave0]\nOperator=J\xf6rg\n[#Bindiam]\n1\n2\n[#Binheight]\n100\n".to_vec();
        let av = parse_av(&content, NAME).unwrap();
        assert_eq!(av.operator.as_deref(), Some("Jörg"));
        content.extend_from_slice(b"\xa0");
        assert!(
            parse_av(&content, NAME).is_ok(),
            "NBSP is whitespace in Python"
        );
    }

    #[test]
    fn reads_numbers_as_python_does() {
        assert_eq!(py_float("1_000.5"), Some(1000.5));
        assert_eq!(py_float("1e1_0"), Some(1e10));
        assert_eq!(py_float("1__0"), None);
        assert_eq!(py_float("_1"), None);
        assert_eq!(py_float("1_"), None);
        assert_eq!(py_float("+.5"), Some(0.5));
        assert!(py_float("-NaN").unwrap().is_nan());
        assert_eq!(py_float("8,0"), None);
        assert_eq!(py_int("+1_2"), Some(12));
        assert_eq!(py_int("1.0"), None);
        assert_eq!(py_strip("\u{1c} x\u{85}\u{a0}"), "x");
        assert!(is_run_block("Size12"));
        assert!(is_run_block("Size²"));
        assert!(!is_run_block("Size"));
        assert!(!is_run_block("SizeStats"));
    }

    #[test]
    fn falls_back_through_the_num_runs_sources() {
        let base = "[#Bindiam]\n1\n2\n[#Binheight]\n100\n";
        let num_runs = |meta: &str| parse(&format!("{meta}{base}")).unwrap().num_runs;
        assert_eq!(
            num_runs("[SIsave0]\nNumRuns=\n[common]\nNumRuns=4\n"),
            Some(4)
        );
        assert_eq!(num_runs("[SIsave0]\nNumRuns=\n[common]\nNumRuns=\n"), None);
        assert_eq!(num_runs("[Size0]\nNumRuns=2\n"), Some(2));
        assert_eq!(num_runs("[common]\nNumRuns=x\n"), None);
    }

    #[test]
    fn repeated_keys_keep_their_first_position_and_last_value() {
        let av = parse("[common]\nA=1\nB=2\nA=3\n[#Bindiam]\n1\n2\n[#Binheight]\n100\n").unwrap();
        assert_eq!(
            av.extra_meta,
            [("common.A", "3"), ("common.B", "2")].map(|(k, v)| (k.to_owned(), v.to_owned()))
        );
    }

    #[test]
    fn ignores_unreadable_metadata() {
        let av = parse(
            "[SIsave0]\nDensity=abc\n[SizeStats]\nMean=x\n[Size0]\nObs=?\nno equals sign\n\
             [#Bindiam]\n1\n2\n[#Binheight]\n100\n",
        )
        .unwrap();
        assert_eq!(av.density, None);
        assert_eq!(av.device.mean_um, None);
        assert_eq!(av.concentration, None);
    }

    #[test]
    fn reports_errors_with_the_python_messages() {
        assert_eq!(
            message("[#Bindiam]\n2\n4\n8,0\n"),
            "Unreadable value '8,0' in [#Bindiam] at line 4 of test.$av."
        );
        assert_eq!(
            message("[#Binheight]\nnan\n"),
            "Unreadable value 'nan' in [#Binheight] at line 2 of test.$av."
        );
        assert_eq!(
            message("[#Binheight]\n1\n"),
            "No class boundaries ([#Bindiam]) found in test.$av."
        );
        assert_eq!(
            message("[#Bindiam]\n1\n"),
            "No measurement data ([#Binheight]) found in test.$av."
        );
        assert_eq!(
            message("[#Bindiam]\n1\n2\n3\n4\n5\n6\n[#Binheight]\n1\n2\n3\n"),
            "[#Bindiam] has 6 values and [#Binheight] has 3 in test.$av; expected 3 or 4 \
             class boundaries."
        );
        assert_eq!(
            message("[#Bindiam]\n1\n8\n8\n[#Binheight]\n50\n50\n"),
            "Class boundaries must be strictly increasing in test.$av; found 8.0 ≥ 8.0 at \
             position 1."
        );
        assert_eq!(
            message("[#Bindiam]\n2\n[#Binheight]\n0\n"),
            "[#Binheight] in test.$av holds no channel besides the placeholder."
        );
        assert_eq!(
            message("[#Bindiam]\n1\n2\n[#Binheight]\n95\n5\n"),
            "[#Bindiam] and [#Binheight] both have 2 values in test.$av; the last \
             [#Binheight] value follows the coarsest channel edge and must be 0, got 5."
        );
    }

    #[test]
    fn formats_values_as_python_does() {
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'\"b"), "'a\\'\"b'");
        assert_eq!(
            py_repr("a\tb\\\u{7f}\u{a0}\u{ad}é"),
            "'a\\tb\\\\\\x7f\\xa0\\xadé'"
        );
        assert_eq!(py_float_repr(8.0), "8.0");
        assert_eq!(py_float_repr(-0.0), "-0.0");
        assert_eq!(py_float_repr(1e-5), "1e-05");
        assert_eq!(py_float_repr(1e-4), "0.0001");
        assert_eq!(py_float_repr(1e15), "1000000000000000.0");
        assert_eq!(py_float_repr(1.5e16), "1.5e+16");
        assert_eq!(py_float_repr(123_456.789), "123456.789");
        assert_eq!(py_format_g(5.0), "5");
        assert_eq!(py_format_g(0.123_456_7), "0.123457");
        assert_eq!(py_format_g(999_999.5), "1e+06");
        assert_eq!(py_format_g(1e-7), "1e-07");
        assert_eq!(py_format_g(-0.0), "-0");
        assert_eq!(py_format_g(1_234_562.5), "1.23456e+06");
        assert_eq!(py_format_g(1e100), "1e+100");
    }
}
