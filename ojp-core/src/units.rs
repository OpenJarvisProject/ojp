//! Unit conversion for the assistant: models do it in their heads and get it wrong.
use anyhow::{Context, Result, bail};

/// What is measured, and how many of its base unit one of these is.
const UNITS: &[(&str, f64, &[&str])] = &[
    ("length", 0.001, &["mm", "millimeter", "millimetre"]), ("length", 0.01, &["cm", "centimeter", "centimetre"]), ("length", 1.0, &["m", "meter", "metre"]), ("length", 1000.0, &["km", "kilometer", "kilometre"]),
    ("length", 0.0254, &["in", "inch", "inches", "\""]), ("length", 0.3048, &["ft", "foot", "feet", "'"]), ("length", 0.9144, &["yd", "yard"]), ("length", 1609.344, &["mi", "mile"]), ("length", 1852.0, &["nmi", "nautical mile"]),
    ("weight", 0.001, &["mg", "milligram"]), ("weight", 1.0, &["g", "gram"]), ("weight", 1000.0, &["kg", "kilo", "kilogram"]), ("weight", 1e6, &["t", "tonne", "metric ton"]), ("weight", 28.349523125, &["oz", "ounce"]), ("weight", 453.59237, &["lb", "lbs", "pound"]), ("weight", 6350.29318, &["st", "stone"]), ("weight", 907184.74, &["ton", "us ton", "short ton"]),
    ("volume", 0.001, &["ml", "milliliter", "millilitre"]), ("volume", 0.01, &["cl", "centiliter", "centilitre"]), ("volume", 0.1, &["dl", "deciliter", "decilitre"]), ("volume", 1.0, &["l", "liter", "litre"]), ("volume", 0.00492892159375, &["tsp", "teaspoon"]), ("volume", 0.01478676478125, &["tbsp", "tablespoon"]), ("volume", 0.0295735295625, &["fl oz", "fluid ounce"]), ("volume", 0.2365882365, &["cup"]), ("volume", 0.473176473, &["pt", "pint"]), ("volume", 0.946352946, &["qt", "quart"]), ("volume", 3.785411784, &["gal", "gallon"]), ("volume", 1000.0, &["m3", "cubic meter", "cubic metre"]),
    ("speed", 1.0, &["m/s", "meters per second", "metres per second"]), ("speed", 1.0 / 3.6, &["km/h", "kmh", "kph", "kilometers per hour", "kilometres per hour"]), ("speed", 0.44704, &["mph", "miles per hour"]), ("speed", 1852.0 / 3600.0, &["knot", "kn"]),
    ("area", 1.0, &["m2", "sqm", "square meter", "square metre"]), ("area", 1e6, &["km2", "square kilometer", "square kilometre"]), ("area", 0.09290304, &["sqft", "ft2", "square foot", "square feet"]), ("area", 4046.8564224, &["acre"]), ("area", 10000.0, &["ha", "hectare"]), ("area", 2589988.110336, &["square mile"]),
    ("data", 1.0, &["byte"]), ("data", 0.125, &["bit"]), ("data", 1e3, &["kb", "kilobyte"]), ("data", 1e6, &["mb", "megabyte"]), ("data", 1e9, &["gb", "gigabyte"]), ("data", 1e12, &["tb", "terabyte"]), ("data", 1024.0, &["kib"]), ("data", 1048576.0, &["mib"]), ("data", 1073741824.0, &["gib"]), ("data", 1099511627776.0, &["tib"]), ("data", 125000.0, &["mbit", "megabit"]), ("data", 1.25e8, &["gbit", "gigabit"]),
    ("time", 1.0, &["s", "sec", "second"]), ("time", 60.0, &["min", "minute"]), ("time", 3600.0, &["h", "hr", "hour"]), ("time", 86400.0, &["day"]), ("time", 604800.0, &["week"]), ("time", 31557600.0, &["year"]),
    ("energy", 1.0, &["j", "joule"]), ("energy", 1000.0, &["kj", "kilojoule"]), ("energy", 4184.0, &["kcal", "calorie", "cal"]), ("energy", 3.6e6, &["kwh", "kilowatt hour"]),
];

fn find(unit: &str) -> Result<(&'static str, f64, &'static str)> {
    let u = unit.trim().to_lowercase().replace('²', "2").replace('³', "3").replace('_', " ");
    let u = u.trim_start_matches("degrees ").trim_end_matches('.');
    let one = |n: &str| u == n || n.len() > 2 && (u.strip_suffix('s') == Some(n));
    UNITS.iter().find(|(_, _, names)| names.iter().any(|n| one(n))).map(|(kind, size, names)| (*kind, *size, names[0])).with_context(|| format!("I don't know the unit {unit:?} (for money, use web_search: the rate changes)"))
}

/// A temperature in kelvin, or kelvin in that unit.
fn temperature(unit: &str) -> Option<(&'static str, fn(f64) -> f64, fn(f64) -> f64)> {
    let u = unit.trim().to_lowercase().replace('°', "");
    Some(match u.trim_start_matches("degrees ").trim_start_matches("degree ").trim() {
        "c" | "celsius" | "centigrade" => ("°C", |v| v + 273.15, |k| k - 273.15),
        "f" | "fahrenheit" => ("°F", |v| (v + 459.67) / 1.8, |k| k * 1.8 - 459.67),
        "k" | "kelvin" => ("K", |v| v, |k| k),
        _ => return None,
    })
}

pub fn convert(value: &str, from: &str, to: &str) -> Result<String> {
    let v: f64 = match value.trim().replace(',', "").parse().ok().filter(|v: &f64| v.is_finite()) {
        Some(v) => v,
        None => two_part(value, from).with_context(|| format!("{value:?} isn't a number"))?,
    };
    let (result, a, b) = match (temperature(from), temperature(to)) {
        (Some((a, up, _)), Some((b, _, down))) => (down(up(v)), a, b),
        (None, None) => {
            let ((kind, size, a), (kind2, size2, b)) = (find(from)?, find(to)?);
            if kind != kind2 {
                bail!("{from} is a {kind} and {to} is a {kind2}; that can't be converted");
            }
            (v * size / size2, a, b)
        }
        _ => bail!("{from} can't be converted to {to}"),
    };
    Ok(format!("{} {a} = {} {b}", short(v), short(result)))
}

/// "6 foot 2", "6'2\"", "5 ft 10 in" in feet; "5 lb 3 oz" in pounds; "11 st 4" in stone.
fn two_part(value: &str, from: &str) -> Option<f64> {
    let numbers: Vec<f64> = value.split(|c: char| !(c.is_ascii_digit() || c == '.')).filter(|p| !p.is_empty()).map(|p| p.parse().ok()).collect::<Option<_>>()?;
    let &[big, small] = numbers.as_slice() else { return None };
    let parts = match find(from).ok()?.2 {
        "ft" => 12.0,
        "lb" => 16.0,
        "st" => 14.0,
        _ => return None,
    };
    (small < parts).then_some(big + small / parts)
}

/// About six digits that matter, without trailing zeros.
fn short(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    let decimals = (5 - v.abs().log10().floor() as i32).clamp(0, 12) as usize;
    let s = format!("{v:.decimals$}");
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts() {
        let c = |v, a, b| convert(v, a, b).unwrap_or_else(|e| format!("error: {e}"));
        assert_eq!(c("72", "fahrenheit", "celsius"), "72 °F = 22.2222 °C");
        assert_eq!(c("-40", "°C", "F"), "-40 °C = -40 °F");
        assert_eq!(c("5", "miles", "km"), "5 mi = 8.04672 km");
        assert_eq!(c("180", "lbs", "kg"), "180 lb = 81.6466 kg");
        assert_eq!(c("6", "feet", "cm"), "6 ft = 182.88 cm");
        assert_eq!(c("2", "cups", "ml"), "2 cup = 473.176 ml");
        assert_eq!(c("1,000", "MB", "GB"), "1000 mb = 1 gb");
        assert_eq!(c("6 foot 2", "foot", "cm"), "6.16667 ft = 187.96 cm");
        assert_eq!(c("6'2\"", "ft", "cm"), "6.16667 ft = 187.96 cm");
        assert_eq!(c("5 lb 8 oz", "lb", "kg"), "5.5 lb = 2.49476 kg");
        assert!(c("6 foot 14", "foot", "cm").starts_with("error"));
        assert!(c("5", "kg", "miles").contains("can't be converted"));
        assert!(c("5", "dollars", "euros").contains("web_search"));
        assert!(c("5", "celsius", "kg").starts_with("error"));
        assert!(c("five", "kg", "g").starts_with("error"));
    }

    #[test]
    fn no_unit_is_listed_twice() {
        let mut names: Vec<&str> = UNITS.iter().flat_map(|u| u.2).copied().collect();
        let n = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), n);
    }
}
