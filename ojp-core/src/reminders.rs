//! Timers and reminders that survive closing the app: they are stored in a
//! small file and a background thread (started by the engine) notifies when
//! one is due. Reminders that came due while the app was closed are announced
//! the next time it starts.
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Reminder {
    /// When it is due, in seconds since 1970.
    pub due: u64,
    pub text: String,
    /// How it repeats ([`crate::when::Every::store`]); empty: it doesn't.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub every: String,
}

impl Reminder {
    /// "every day at 8:00 AM", if it repeats.
    pub fn repeats(&self) -> Option<String> {
        crate::when::Every::load(&self.every).map(|e| e.say())
    }
}

/// Serializes read-modify-write cycles on the file.
static LOCK: Mutex<()> = Mutex::new(());

fn path() -> PathBuf {
    if let Some(p) = std::env::var_os("OJP_REMINDERS_FILE") {
        return PathBuf::from(p);
    }
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/share")).join("ojp/reminders.json")
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn read() -> Vec<Reminder> {
    std::fs::read_to_string(path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default()
}

fn write(list: &[Reminder]) -> Result<()> {
    let path = path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(list)?)?;
    std::fs::rename(tmp, path).context("saving reminders")
}

/// Add a reminder due in `minutes`.
pub fn add(minutes: u64, text: &str) -> Result<()> {
    add_at(now() + minutes * 60, text, "")
}

/// Add a reminder for a moment (seconds since 1970), repeating as `every` says.
pub fn add_at(due: u64, text: &str, every: &str) -> Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    list.push(Reminder { due, text: text.to_string(), every: every.to_string() });
    list.sort_by_key(|r| r.due);
    write(&list)
}

/// Take away the pending reminder that `wanted` means: by words in its text, or the only one there is.
pub fn remove(wanted: &str) -> Result<Reminder> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let i = pick(&list, wanted)?;
    let gone = list.remove(i);
    write(&list)?;
    Ok(gone)
}

fn pick(list: &[Reminder], wanted: &str) -> Result<usize> {
    if list.is_empty() {
        anyhow::bail!("there are no pending timers or reminders");
    }
    let words = |t: &str| -> Vec<String> {
        let skip = ["the", "a", "an", "my", "to", "about", "reminder", "reminders", "timer", "minute", "minutes", "at", "for", "cancel"];
        t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty() && !skip.contains(w)).map(str::to_string).collect()
    };
    let wanted_words = words(wanted);
    let score = |r: &Reminder| {
        let text = words(&r.text);
        wanted_words.iter().filter(|w| text.contains(w)).count()
    };
    let best = list.iter().map(score).max().unwrap_or(0);
    let mut fits: Vec<usize> = (0..list.len()).filter(|i| score(&list[*i]) == best).collect();
    if best == 0 && wanted.to_lowercase().contains("timer") {
        fits.retain(|i| list[*i].text.to_lowercase().contains("timer"));
    }
    match fits[..] {
        [one] if best > 0 || wanted_words.is_empty() => Ok(one),
        _ => anyhow::bail!("which one? Pending: {}", list.iter().map(|r| r.text.as_str()).collect::<Vec<_>>().join("; ")),
    }
}

/// All pending reminders, soonest first.
pub fn list() -> Vec<Reminder> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    read()
}

/// The next time of one that repeats. However long the computer was off, it comes once, not once a day missed.
fn again(r: &Reminder, now: u64) -> Option<Reminder> {
    use crate::when;
    let next = when::epoch(when::Every::load(&r.every)?.next(when::local(r.due), when::local(now)));
    Some(Reminder { due: next.max(now + 60), ..r.clone() })
}

/// Remove and return the reminders due at `now`. Ones that repeat are set for their next time.
pub fn take_due(now: u64) -> Vec<Reminder> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (due, mut pending): (Vec<Reminder>, Vec<Reminder>) = read().into_iter().partition(|r| r.due <= now);
    if !due.is_empty() {
        pending.extend(due.iter().filter_map(|r| again(r, now)));
        pending.sort_by_key(|r| r.due);
        let _ = write(&pending);
    }
    due
}

/// How long ago / from now, in words: "in 5 minutes", "2 hours ago".
pub fn describe(due: u64, now: u64) -> String {
    let (secs, past) = if due >= now { (due - now, false) } else { (now - due, true) };
    let (n, unit) = match secs {
        0..=59 => (secs.max(1), "second"),
        60..=5399 => ((secs + 30) / 60, "minute"),
        _ => ((secs + 1800) / 3600, "hour"),
    };
    let plural = if n == 1 { "" } else { "s" };
    if past { format!("{n} {unit}{plural} ago") } else { format!("in {n} {unit}{plural}") }
}

type Listener = Box<dyn Fn(&str) + Send + Sync>;
static LISTENER: OnceLock<Listener> = OnceLock::new();

/// Also hand each due reminder's text to `listener` (the daemon passes them on to its clients).
/// Can be set once per process.
pub fn set_listener(listener: impl Fn(&str) + Send + Sync + 'static) {
    let _ = LISTENER.set(Box::new(listener));
}

/// Start the thread that announces due reminders (once per process).
pub fn start_watcher() {
    static STARTED: OnceLock<()> = OnceLock::new();
    if STARTED.set(()).is_err() {
        return;
    }
    std::thread::Builder::new()
        .name("ojp-reminders".into())
        .spawn(|| loop {
            let now = now();
            for r in take_due(now) {
                let late = now.saturating_sub(r.due) > 120;
                let body = if late { format!("{} (was due {})", r.text, describe(r.due, now)) } else { r.text.clone() };
                if let Some(listener) = LISTENER.get() {
                    listener(&body);
                }
                // A desktop notification too; quietly nothing where there is no desktop (a daemon on a server).
                let _ = std::process::Command::new("notify-send")
                    .args(["-a", "OpenJarvis", "Reminder", &body])
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .status();
            }
            std::thread::sleep(Duration::from_secs(10));
        })
        .ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeating_ones_come_back_once() {
        let day = 86_400;
        let r = Reminder { due: 1_790_000_040, text: "vitamins".into(), every: "minutes 1440".into() };
        assert_eq!(again(&r, r.due + 5).unwrap().due, r.due + day);
        assert_eq!(again(&r, r.due + 10 * day + 5).unwrap().due, r.due + 11 * day);
        assert_eq!(again(&Reminder { every: String::new(), ..r.clone() }, r.due), None);
        // Files from before have no "every".
        assert_eq!(serde_json::from_str::<Reminder>(r#"{"due": 5, "text": "x"}"#).unwrap().every, "");
    }

    #[test]
    fn the_right_one_is_cancelled() {
        let r = |t: &str| Reminder { due: 1, text: t.into(), every: String::new() };
        let list = [r("check the oven"), r("call mum"), r("Your 10 minute timer is up")];
        assert_eq!(pick(&list, "call mum").unwrap(), 1);
        assert_eq!(pick(&list, "the oven reminder").unwrap(), 0);
        assert_eq!(pick(&list, "timer").unwrap(), 2);
        assert!(pick(&list, "my reminder").is_err(), "more than one fits");
        assert!(pick(&list, "dentist").is_err());
        assert_eq!(pick(&list[..1], "my reminder").unwrap(), 0);
        assert!(pick(&[], "timer").is_err());
    }

    #[test]
    fn describe_in_words() {
        assert_eq!(describe(1000 + 300, 1000), "in 5 minutes");
        assert_eq!(describe(1000 + 60, 1000), "in 1 minute");
        assert_eq!(describe(1000, 1000 + 7200), "2 hours ago");
        assert_eq!(describe(1000 + 20, 1000), "in 20 seconds");
    }

    #[test]
    fn reminders_persist_and_come_due_in_order() {
        let dir = std::env::temp_dir().join(format!("ojp-rem-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        unsafe { std::env::set_var("OJP_REMINDERS_FILE", dir.join("r.json")) };
        add(30, "stretch").unwrap();
        add(5, "tea").unwrap();
        let listed = list();
        assert_eq!(listed.iter().map(|r| r.text.as_str()).collect::<Vec<_>>(), ["tea", "stretch"]);
        let t = now();
        assert!(take_due(t).is_empty());
        let due = take_due(t + 10 * 60);
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].text, "tea");
        assert_eq!(list().len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }
}
