//! Which snapshots to keep. A snapshot costs only what changed since it was taken,
//! but those costs pile up, so old ones are thinned out on their own:
//! the last few, one a day for a week, one a week for a month, and anything the
//! owner (or the night review) pinned. When free space runs low, the oldest go
//! first, whatever the rules say, but never the newest one.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    /// Before a root command ojpd asked for.
    Action,
    /// Before the package manager changed anything (its hook).
    Package,
    /// The once-a-day one.
    Daily,
    /// Asked for by name.
    Manual,
    /// Before the one-time setup.
    Setup,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snap {
    /// Also its directory name.
    pub id: String,
    /// Unix seconds.
    pub time: u64,
    pub kind: Kind,
    /// What it was taken before, in plain words.
    pub label: String,
    /// Kept whatever the rules say (until unpinned).
    #[serde(default)]
    pub pinned: bool,
    /// The filesystem generation when it was taken: what changed since can be listed from it.
    #[serde(default)]
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Keep {
    pub recent: usize,
    pub daily: usize,
    pub weekly: usize,
    /// Below this much free space (percent of the disk), the oldest snapshots go.
    pub min_free_percent: u8,
}

impl Default for Keep {
    fn default() -> Self {
        Keep { recent: 10, daily: 7, weekly: 4, min_free_percent: 15 }
    }
}

const DAY: u64 = 86_400;

/// The snapshots the rules no longer keep, oldest first.
pub fn expired(snaps: &[Snap], now: u64, keep: &Keep) -> Vec<String> {
    let mut by_age: Vec<&Snap> = snaps.iter().collect();
    by_age.sort_by(|a, b| b.time.cmp(&a.time).then(b.id.cmp(&a.id)));
    let mut kept = std::collections::HashSet::new();
    for s in by_age.iter().take(keep.recent.max(1)) {
        kept.insert(s.id.clone());
    }
    let mut days = std::collections::HashSet::new();
    let mut weeks = std::collections::HashSet::new();
    for s in &by_age {
        let age_days = now.saturating_sub(s.time) / DAY;
        let day = s.time / DAY;
        // Unix day 0 was a Thursday; weeks here start on Monday.
        let week = (day + 3) / 7;
        if age_days < keep.daily as u64 && days.insert(day) {
            kept.insert(s.id.clone());
        }
        if age_days < keep.weekly as u64 * 7 && weeks.insert(week) {
            kept.insert(s.id.clone());
        }
        if s.pinned {
            kept.insert(s.id.clone());
        }
    }
    let mut out: Vec<&Snap> = snaps.iter().filter(|s| !kept.contains(&s.id)).collect();
    out.sort_by_key(|s| s.time);
    out.into_iter().map(|s| s.id.clone()).collect()
}

/// When space is short: the next snapshot to delete. Oldest unpinned first, then
/// oldest pinned; never the newest.
pub fn next_for_space(snaps: &[Snap]) -> Option<String> {
    let newest = snaps.iter().max_by_key(|s| (s.time, s.id.clone()))?;
    let mut rest: Vec<&Snap> = snaps.iter().filter(|s| s.id != newest.id).collect();
    rest.sort_by_key(|s| (s.pinned, s.time));
    rest.first().map(|s| s.id.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(id: &str, time: u64) -> Snap {
        Snap { id: id.into(), time, kind: Kind::Action, label: String::new(), pinned: false, generation: 0 }
    }

    #[test]
    fn a_busy_day_is_thinned_to_the_last_few() {
        let now = 100 * DAY;
        // 30 actions in the last 30 hours.
        let snaps: Vec<Snap> = (0..30).map(|i| snap(&format!("a{i:02}"), now - i * 3600)).collect();
        let gone = expired(&snaps, now, &Keep::default());
        // The newest 10 stay, plus the newest of yesterday (a day/week boundary may keep one more).
        assert!(gone.len() >= 18 && gone.len() <= 19, "{gone:?}");
        for i in 0..10 {
            assert!(!gone.contains(&format!("a{i:02}")));
        }
        assert!(gone.contains(&"a29".to_string()) || gone.contains(&"a28".to_string()));
    }

    #[test]
    fn a_month_of_dailies_keeps_a_week_of_days_and_a_month_of_weeks() {
        let now = 1000 * DAY + 3600;
        let snaps: Vec<Snap> = (0..60).map(|d| snap(&format!("d{d:02}"), now - d * DAY)).collect();
        let keep = Keep { recent: 3, ..Keep::default() };
        let gone = expired(&snaps, now, &keep);
        let kept: Vec<&Snap> = snaps.iter().filter(|s| !gone.contains(&s.id)).collect();
        // 7 days + roughly 3 more weekly ones within 28 days; nothing older than 4 weeks.
        assert!(kept.len() >= 9 && kept.len() <= 11, "{}", kept.len());
        assert!(kept.iter().all(|s| now - s.time < 28 * DAY));
    }

    #[test]
    fn pinned_snapshots_stay() {
        let now = 1000 * DAY;
        let mut snaps: Vec<Snap> = (0..40).map(|d| snap(&format!("d{d:02}"), now - d * DAY)).collect();
        snaps[39].pinned = true;
        let gone = expired(&snaps, now, &Keep::default());
        assert!(!gone.contains(&"d39".to_string()));
        assert!(gone.contains(&"d38".to_string()));
    }

    #[test]
    fn space_takes_the_oldest_unpinned_but_never_the_newest() {
        let mut snaps = vec![snap("old", 10), snap("mid", 20), snap("new", 30)];
        snaps[0].pinned = true;
        assert_eq!(next_for_space(&snaps).as_deref(), Some("mid"));
        snaps.remove(1);
        assert_eq!(next_for_space(&snaps).as_deref(), Some("old"));
        snaps.remove(0);
        assert_eq!(next_for_space(&snaps), None);
    }
}
