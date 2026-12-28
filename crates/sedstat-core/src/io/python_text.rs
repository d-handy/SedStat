//! Python's text rules for numbers and strings, so that the readers and
//! writers behave and report as the Python versions did before the port.

/// `str.isspace`: Rust's whitespace plus \x1c–\x1f.
fn py_is_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

pub(crate) fn py_strip(s: &str) -> &str {
    s.trim_matches(py_is_space)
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

/// Python's `float()` on a stripped string; Python also reads non-ASCII
/// decimal digits, Rust does not.
pub(crate) fn py_float(s: &str) -> Option<f64> {
    without_digit_underscores(s)?.parse().ok()
}

/// Python's `int()` on a stripped string, limited to `i64`.
pub(crate) fn py_int(s: &str) -> Option<i64> {
    without_digit_underscores(s)?.parse().ok()
}

/// Whether Python's `repr()` prints `c` as it is. Exact in the Latin-1
/// range; above it, only whitespace, controls and common format characters
/// are escaped, since Rust has no table of Unicode categories.
fn py_printable(c: char) -> bool {
    match u32::from(c) {
        0x20..=0x7e | 0xa1..=0xac | 0xae..=0xff => true,
        0..=0xff => false,
        _ => {
            !(c.is_whitespace()
                || c.is_control()
                || matches!(c, '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{2064}' | '\u{feff}'))
        }
    }
}

/// Python's `repr()` of a string.
pub(crate) fn py_repr(s: &str) -> String {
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
            c if py_printable(c) => out.push(c),
            c => {
                let code = u32::from(c);
                out.push_str(&match code {
                    0..=0xff => format!("\\x{code:02x}"),
                    0x100..=0xffff => format!("\\u{code:04x}"),
                    _ => format!("\\U{code:08x}"),
                });
            }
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

/// Python's text for NaN and the infinities.
fn non_finite(x: f64) -> Option<String> {
    if x.is_nan() {
        Some("nan".to_owned())
    } else if x.is_infinite() {
        Some(if x > 0.0 { "inf" } else { "-inf" }.to_owned())
    } else {
        None
    }
}

/// Python's `repr()` of a float.
pub(crate) fn py_float_repr(x: f64) -> String {
    if let Some(text) = non_finite(x) {
        return text;
    }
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

/// Python's `format(x, "g")` of a float.
pub(crate) fn py_format_g(x: f64) -> String {
    if let Some(text) = non_finite(x) {
        return text;
    }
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
    }

    #[test]
    fn formats_values_as_python_does() {
        assert_eq!(py_repr("it's"), "\"it's\"");
        assert_eq!(py_repr("a'\"b"), "'a\\'\"b'");
        assert_eq!(
            py_repr("a\tb\\\u{7f}\u{a0}\u{ad}é"),
            "'a\\tb\\\\\\x7f\\xa0\\xadé'"
        );
        assert_eq!(
            py_repr("a\u{200b}\u{3000}b\u{1f600}ü"),
            "'a\\u200b\\u3000b\u{1f600}ü'"
        );
        assert_eq!(py_float_repr(8.0), "8.0");
        assert_eq!(py_float_repr(f64::NAN), "nan");
        assert_eq!(py_float_repr(f64::NEG_INFINITY), "-inf");
        assert_eq!(py_format_g(f64::INFINITY), "inf");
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
