//! Times as people say them ("tomorrow at 9am", "in an hour and a half", "friday evening"), worked out here
//! because language models get date arithmetic wrong.
use anyhow::{Result, bail};

/// A date and time on the clock, without a time zone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Local {
    /// Days since 1970-01-01.
    pub day: i64,
    /// Minutes since midnight.
    pub minute: i64,
}

const WEEKDAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
const MONTHS: [&str; 12] = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];

/// Days since 1970 of a date (Howard Hinnant's algorithm).
fn days(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
    era * 146097 + yoe * 365 + yoe / 4 - yoe / 100 + doy - 719468
}

/// Year, month and day of a day since 1970.
fn date(day: i64) -> (i64, i64, i64) {
    let z = day + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + i64::from(m <= 2), m, doy - (153 * mp + 2) / 5 + 1)
}

/// Monday is 0.
fn weekday(day: i64) -> i64 {
    (day + 3).rem_euclid(7)
}

fn is_date(y: i64, m: i64, d: i64) -> bool {
    (1..=12).contains(&m) && d >= 1 && date(days(y, m, d)) == (y, m, d)
}

/// What a moment is called: "tomorrow (Sunday, December 20) at 9:00 AM".
pub fn say(at: Local, now: Local) -> String {
    let (y, m, d) = date(at.day);
    let named = |s: &str| s[..1].to_uppercase() + &s[1..];
    let full = format!("{}, {} {d}", named(WEEKDAYS[weekday(at.day) as usize]), named(MONTHS[m as usize - 1]));
    let day = match at.day - now.day {
        0 => "today".to_string(),
        1 => format!("tomorrow ({full})"),
        _ if y == date(now.day).0 => full,
        _ => format!("{full}, {y}"),
    };
    let (h, min) = (at.minute / 60, at.minute % 60);
    format!("{day} at {}:{min:02} {}", if h % 12 == 0 { 12 } else { h % 12 }, if h < 12 { "AM" } else { "PM" })
}

/// Work out `text` as seen from `now`. The result is always later than `now`.
pub fn parse(text: &str, now: Local) -> Result<Local> {
    let lower = text.to_lowercase().replace("o'clock", " ").replace("a.m.", "am").replace("p.m.", "pm");
    // 2026-12-24T09:00 is a date and a time.
    let lower = if lower.get(..10).and_then(iso_date).is_some() && lower.as_bytes().get(10) == Some(&b't') { lower.replacen('t', " ", 1) } else { lower };
    let words: Vec<String> = lower
        .split(|c: char| c.is_whitespace() || c == ',' || c == '(' || c == ')')
        .map(|w| w.trim_end_matches(['.', '!', '?']).to_string())
        .filter(|w| !w.is_empty() && !matches!(w.as_str(), "at" | "on" | "the" | "of" | "by" | "around" | "about" | "this" | "coming" | "and" | "from" | "now" | "time"))
        .collect();
    if words.iter().any(|w| matches!(w.as_str(), "every" | "daily" | "weekly" | "monthly" | "each")) {
        bail!("repeating reminders aren't possible yet, only a single time");
    }
    let mut day: Option<i64> = None;
    let mut minute: Option<i64> = None;
    let mut half: Option<bool> = None; // Some(true): afternoon or evening
    let mut part: Option<i64> = None; // when "morning" and the like stand alone
    let mut offset: Option<i64> = None; // "in 2 hours", in minutes
    let mut bare = false; // an hour without am, pm or minutes: "at 9"
    let mut i = 0;
    while i < words.len() {
        let w = words[i].as_str();
        let next = words.get(i + 1).map(String::as_str);
        let after = words.get(i + 2).map(String::as_str);
        i += 1;
        // Amounts: "2 hours", "1.5 hours", "an hour", "half an hour", "45min".
        let (number, unit, used) = if w == "half" && matches!(next, Some("a" | "an")) {
            (Some(0.5), after, 2)
        } else if w == "half" {
            (Some(0.5), next, 1)
        } else if matches!(w, "a" | "an") {
            // "a half" ends "an hour and a half".
            if next == Some("half") && let Some(o) = offset {
                offset = Some(o + 30);
                i += 1;
                continue;
            }
            (Some(1.0), next, 1)
        } else if let Ok(n) = w.parse::<f64>() {
            (Some(n), next, 1)
        } else if let Some(n) = number_word(w) {
            (Some(n), next, 1)
        } else {
            let digits = w.len() - w.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.').len();
            (w[..digits].parse::<f64>().ok(), Some(&w[digits..]), 0)
        };
        if let (Some(n), Some(size)) = (number, unit.and_then(unit_minutes)) {
            if !(0.0..=1_000_000.0).contains(&n) {
                bail!("{text:?} is too far away");
            }
            // "In 3 days at 9am" names a day; "in 2 hours" a moment.
            if size >= 1440 {
                day = Some(day.unwrap_or(now.day) + (n * size as f64 / 1440.0).round() as i64);
            } else {
                offset = Some(offset.unwrap_or(0) + (n * size as f64).round() as i64);
            }
            i += used;
            continue;
        }
        if let Some(target) = WEEKDAYS.iter().position(|d| *d == w || w.len() >= 3 && w.len() <= 5 && d.starts_with(w)) {
            let ahead = (target as i64 - weekday(now.day)).rem_euclid(7);
            day = Some(now.day + ahead);
            continue;
        }
        if let Some(m) = month(w) {
            // "December 24", "24 December" (the number before was kept as a bare hour).
            let d = next.and_then(day_number).inspect(|_| i += 1).or_else(|| if bare { minute.take().map(|m| m / 60) } else { None });
            let Some(d) = d else { bail!("which day of {}?", MONTHS[m as usize - 1]) };
            bare = false;
            let named = words.get(i).and_then(|y| y.parse::<i64>().ok()).filter(|y| (2000..2200).contains(y)).inspect(|_| i += 1);
            let mut y = named.unwrap_or(date(now.day).0);
            if !is_date(y, m, d) && !(m == 2 && d == 29) {
                bail!("{} has no day {d}", MONTHS[m as usize - 1]);
            }
            while named.is_none() && (!is_date(y, m, d) || days(y, m, d) < now.day) {
                y += 1;
            }
            day = Some(days(y, m, d));
            continue;
        }
        match w {
            "today" => day = Some(now.day),
            "tonight" => (day, half, part) = (Some(now.day), Some(true), Some(20 * 60)),
            "tomorrow" | "tmrw" | "tmr" => day = Some(now.day + 1),
            "day" if next == Some("after") && after == Some("tomorrow") => (day, i) = (Some(now.day + 2), i + 2),
            "after" if next == Some("tomorrow") => (day, i) = (Some(now.day + 2), i + 1),
            "next" if next == Some("week") => (day, i) = (Some(now.day + 7), i + 1),
            "next" | "in" | "for" => {}
            "noon" | "midday" => minute = Some(12 * 60),
            "midnight" => {
                // The end of the day that is meant.
                minute = Some(0);
                day = Some(day.unwrap_or(now.day) + 1);
            }
            "morning" => (half, part) = (Some(false), Some(9 * 60)),
            "afternoon" => (half, part) = (Some(true), Some(15 * 60)),
            "evening" => (half, part) = (Some(true), Some(19 * 60)),
            "night" => (half, part) = (Some(true), Some(21 * 60)),
            "am" => half = Some(false),
            "pm" => half = Some(true),
            _ => {
                if let Some(d) = iso_date(w) {
                    day = Some(d);
                } else if let Some((m, marked, has_minutes)) = clock(w) {
                    minute = Some(m);
                    half = marked.or(half);
                    bare = marked.is_none() && !has_minutes;
                } else if let Some(n) = number_word(w) {
                    (minute, bare) = (Some(n as i64 * 60), true);
                } else {
                    bail!("I don't understand {w:?} in {text:?}; say it like \"in 2 hours\", \"tomorrow at 9am\" or \"friday 18:30\"");
                }
            }
        }
    }
    if let Some(offset) = offset {
        if day.is_some() || minute.is_some() {
            bail!("{text:?} has both an amount of time and a time of day");
        }
        if offset < 1 {
            bail!("that is less than a minute away");
        }
        let total = now.minute + offset;
        return Ok(Local { day: now.day + total.div_euclid(1440), minute: total.rem_euclid(1440) });
    }
    if day.is_none() && minute.is_none() && part.is_none() {
        bail!("when? Say it like \"in 2 hours\", \"tomorrow at 9am\" or \"friday 18:30\"");
    }
    if let (Some(m), Some(late)) = (minute, half) {
        minute = Some(match (m / 60, late) {
            (12, false) => m - 720,
            (h, true) if (1..12).contains(&h) => m + 720,
            _ => m,
        });
    } else if let (Some(m), true) = (minute, bare) {
        let h = m / 60;
        if day.is_none_or(|d| d == now.day) && (1..=12).contains(&h) {
            // "At 9", today: whichever 9 comes next.
            if let Some(next) = [m % 720, m % 720 + 720].into_iter().find(|t| *t > now.minute) {
                minute = Some(next);
            }
        } else if (1..=6).contains(&h) {
            // "Friday at 3" is in the afternoon.
            minute = Some(m + 720);
        }
    }
    // A day by itself: in the morning.
    let minute = minute.or(part).unwrap_or(9 * 60);
    let named = day.is_some();
    let mut at = Local { day: day.unwrap_or(now.day), minute };
    let past = |at: Local| (at.day, at.minute) <= (now.day, now.minute);
    if past(at) {
        let weekday_named = words.iter().any(|w| WEEKDAYS.iter().any(|d| d == w));
        if !named {
            at.day += 1;
        } else if weekday_named && at.day == now.day {
            at.day += 7;
        } else {
            bail!("{} has already passed", say(at, now));
        }
    }
    Ok(at)
}

/// How far away a date is, in words.
pub fn days_until(text: &str, now: Local) -> Result<String> {
    // Only the day counts; by the end of it, so that today isn't over.
    let lower = text.to_lowercase();
    let named = lower.trim().trim_end_matches(" day").trim_end_matches(" eve");
    let text = match named {
        "christmas" | "xmas" if lower.contains("eve") => "december 24",
        "christmas" | "xmas" => "december 25",
        "new year's" | "new years" | "new year" if lower.contains("eve") => "december 31",
        "new year's" | "new years" | "new year" => "january 1",
        "halloween" => "october 31",
        "valentine's" | "valentines" => "february 14",
        _ => text,
    };
    let at = parse(&format!("{text} 23:59"), now).or_else(|_| parse(text, now))?;
    let on = say(at, now);
    let on = on.split(" at ").next().unwrap_or(&on);
    Ok(match at.day - now.day {
        0 => "That is today.".into(),
        1 => format!("1 day: it is {on}."),
        n => format!("{n} days: it is on {on}."),
    })
}

fn number_word(w: &str) -> Option<f64> {
    ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"].iter().position(|n| *n == w).map(|n| n as f64 + 1.0).or(match w {
        "fifteen" => Some(15.0),
        "twenty" => Some(20.0),
        "thirty" => Some(30.0),
        "couple" => Some(2.0),
        _ => None,
    })
}

fn unit_minutes(w: &str) -> Option<i64> {
    Some(match w {
        "m" | "min" | "mins" | "minute" | "minutes" => 1,
        "h" | "hr" | "hrs" | "hour" | "hours" => 60,
        "d" | "day" | "days" => 1440,
        "week" | "weeks" => 10080,
        _ => return None,
    })
}

fn month(w: &str) -> Option<i64> {
    MONTHS.iter().position(|m| *m == w || w.len() >= 3 && w.len() <= 4 && m.starts_with(w)).map(|m| m as i64 + 1)
}

fn day_number(w: &str) -> Option<i64> {
    w.trim_end_matches(|c: char| c.is_ascii_alphabetic()).parse().ok().filter(|d| (1..=31).contains(d) && !w.ends_with("am") && !w.ends_with("pm"))
}

fn iso_date(w: &str) -> Option<i64> {
    let p: Vec<i64> = w.split('-').map(|p| p.parse().ok()).collect::<Option<_>>()?;
    let &[y, m, d] = p.as_slice() else { return None };
    (y > 1999 && is_date(y, m, d)).then(|| days(y, m, d))
}

/// "9", "9am", "9:30", "21:00:00", "9.30pm", "24th" (kept as a number for a month after it): minutes,
/// whether it says am or pm, and whether it has minutes.
fn clock(w: &str) -> Option<(i64, Option<bool>, bool)> {
    let (w, half) = match (w.strip_suffix("am"), w.strip_suffix("pm")) {
        (Some(w), _) => (w, Some(false)),
        (_, Some(w)) => (w, Some(true)),
        _ => (w, None),
    };
    let ordinal = ["st", "nd", "rd", "th"].iter().find_map(|e| w.strip_suffix(e));
    let w = ordinal.unwrap_or(w);
    let mut p = w.split([':', '.']);
    let h: i64 = p.next()?.parse().ok()?;
    let m: Option<i64> = p.next().map(|m| m.parse().ok().filter(|m| (0..60).contains(m))).map_or(Some(None), |m| m.map(Some))?;
    // Days of a month go up to 31; as an hour that is caught when nothing follows.
    if h > if ordinal.is_some() { 31 } else { 23 } && m.is_some() || h > 31 || half.is_some() && !(1..=12).contains(&h) {
        return None;
    }
    Some((h * 60 + m.unwrap_or(0), half, m.is_some()))
}

/// The clock on this device now.
pub fn now() -> Local {
    local(crate::reminders::now())
}

/// A moment (seconds since 1970) on this device's clock.
pub fn local(epoch: u64) -> Local {
    #[cfg(unix)]
    {
        let t = epoch as libc::time_t;
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        unsafe { libc::localtime_r(&t, &mut tm) };
        Local { day: days(i64::from(tm.tm_year) + 1900, i64::from(tm.tm_mon) + 1, i64::from(tm.tm_mday)), minute: i64::from(tm.tm_hour) * 60 + i64::from(tm.tm_min) }
    }
    #[cfg(not(unix))]
    {
        Local { day: (epoch / 86400) as i64, minute: (epoch % 86400 / 60) as i64 }
    }
}

/// Seconds since 1970 of a time on this device's clock.
pub fn epoch(at: Local) -> u64 {
    #[cfg(unix)]
    {
        let (y, m, d) = date(at.day);
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        (tm.tm_year, tm.tm_mon, tm.tm_mday) = ((y - 1900) as i32, (m - 1) as i32, d as i32);
        (tm.tm_hour, tm.tm_min, tm.tm_isdst) = ((at.minute / 60) as i32, (at.minute % 60) as i32, -1);
        unsafe { libc::mktime(&mut tm) }.max(0) as u64
    }
    #[cfg(not(unix))]
    {
        ((at.day * 1440 + at.minute).max(0) * 60) as u64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Saturday, December 19, 2026, 15:20.
    fn at(text: &str) -> String {
        let now = Local { day: days(2026, 12, 19), minute: 15 * 60 + 20 };
        parse(text, now).map_or_else(|e| format!("error: {e}"), |t| {
            let (y, m, d) = date(t.day);
            format!("{y}-{m:02}-{d:02} {:02}:{:02}", t.minute / 60, t.minute % 60)
        })
    }

    #[test]
    fn times_as_people_say_them() {
        for (text, want) in [
            ("in 45 minutes", "2026-12-19 16:05"), ("45 min", "2026-12-19 16:05"), ("in 2 hours", "2026-12-19 17:20"), ("1.5 hours", "2026-12-19 16:50"),
            ("in an hour", "2026-12-19 16:20"), ("in half an hour", "2026-12-19 15:50"), ("in an hour and a half", "2026-12-19 16:50"), ("in 1 hour and 30 minutes", "2026-12-19 16:50"),
            ("in 10 hours", "2026-12-20 01:20"), ("90m", "2026-12-19 16:50"), ("in two hours", "2026-12-19 17:20"),
            ("tomorrow at 9am", "2026-12-20 09:00"), ("tomorrow 9:30 pm", "2026-12-20 21:30"), ("9 am tomorrow", "2026-12-20 09:00"), ("tomorrow", "2026-12-20 09:00"),
            ("tomorrow at 3", "2026-12-20 15:00"), ("tomorrow morning at 8", "2026-12-20 08:00"), ("tomorrow evening", "2026-12-20 19:00"), ("tomorrow noon", "2026-12-20 12:00"),
            ("tonight", "2026-12-19 20:00"), ("tonight at 9", "2026-12-19 21:00"), ("at 6", "2026-12-19 18:00"), ("at 3", "2026-12-20 03:00"), ("18:30", "2026-12-19 18:30"), ("9am", "2026-12-20 09:00"),
            ("midnight", "2026-12-20 00:00"), ("12pm tomorrow", "2026-12-20 12:00"), ("12am tomorrow", "2026-12-20 00:00"),
            ("friday at 18:00", "2026-12-25 18:00"), ("on monday", "2026-12-21 09:00"), ("next tuesday at 10am", "2026-12-22 10:00"), ("saturday at 10am", "2026-12-26 10:00"), ("saturday at 5pm", "2026-12-19 17:00"),
            ("december 24 at 6pm", "2026-12-24 18:00"), ("24 december 18:00", "2026-12-24 18:00"), ("dec 24th", "2026-12-24 09:00"), ("the 24th of december at noon", "2026-12-24 12:00"), ("january 3", "2027-01-03 09:00"), ("march 3rd 2027 at 8:15am", "2027-03-03 08:15"),
            ("2026-12-24T09:00", "2026-12-24 09:00"), ("2026-12-24 09:00:00", "2026-12-24 09:00"), ("in 3 days at 9am", "2026-12-22 09:00"), ("in a week", "2026-12-26 09:00"), ("the day after tomorrow at 7pm", "2026-12-21 19:00"),
        ] {
            assert_eq!(at(text), want, "{text}");
        }
    }

    #[test]
    fn days_to_a_date() {
        let now = Local { day: days(2026, 12, 19), minute: 920 };
        let d = |t: &str| days_until(t, now).unwrap();
        assert_eq!(d("december 25"), "6 days: it is on Friday, December 25.");
        assert_eq!(d("christmas"), d("december 25"));
        assert_eq!(d("Christmas Eve"), "5 days: it is on Thursday, December 24.");
        assert_eq!(d("New Year's Day"), "13 days: it is on Friday, January 1, 2027.");
        assert_eq!(d("2026-12-20"), "1 day: it is tomorrow (Sunday, December 20).");
        assert_eq!(d("december 19"), "That is today.");
        assert!(days_until("easter", now).is_err());
    }

    #[test]
    fn what_makes_no_sense_is_refused() {
        for text in ["", "soon", "today at 9am", "every day at 8", "february 31", "25:00", "2020-01-01 10:00", "in 0 minutes", "in 2 hours at 5pm", "december"] {
            assert!(at(text).starts_with("error"), "{text}: {}", at(text));
        }
    }

    #[test]
    fn there_and_back() {
        for t in [0u64, 1_766_000_000, 1_790_000_040, 1_830_000_000] {
            let t = t / 60 * 60;
            assert_eq!(epoch(local(t)), t);
        }
        let now = Local { day: days(2026, 12, 19), minute: 920 };
        assert_eq!(say(Local { day: now.day + 1, minute: 540 }, now), "tomorrow (Sunday, December 20) at 9:00 AM");
        assert_eq!(say(Local { day: now.day + 20, minute: 0 }, now), "Friday, January 8, 2027 at 12:00 AM");
    }
}
