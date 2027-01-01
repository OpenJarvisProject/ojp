//! The owner's PIN: stored only as a salted, slow hash in a file only root can read,
//! and locked for a while after a few wrong tries.

use sha2::{Digest, Sha256};

const ROUNDS: u32 = 200_000;
const TRIES: u32 = 5;
const LOCK_SECS: u64 = 15 * 60;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn stretch(salt: &str, pin: &str, rounds: u32) -> String {
    let mut h = Sha256::digest(format!("{salt}:{pin}").as_bytes());
    for _ in 1..rounds {
        let mut d = Sha256::new();
        d.update(h);
        d.update(salt.as_bytes());
        h = d.finalize();
    }
    hex(&h)
}

/// A PIN the owner can type on a phone: 6 to 12 digits.
pub fn acceptable(pin: &str) -> Result<(), &'static str> {
    if !(6..=12).contains(&pin.len()) || !pin.chars().all(|c| c.is_ascii_digit()) {
        return Err("the PIN must be 6 to 12 digits");
    }
    if pin.chars().all(|c| c == pin.chars().next().unwrap()) || "0123456789012".contains(pin) || "9876543210987".contains(pin) {
        return Err("that PIN is too easy to guess");
    }
    Ok(())
}

/// The stored form: `salt:rounds:hash`.
pub fn hash(pin: &str) -> String {
    let mut salt = [0u8; 16];
    getrandom::fill(&mut salt).expect("the system's random source");
    let salt = hex(&salt);
    format!("{salt}:{ROUNDS}:{}", stretch(&salt, pin, ROUNDS))
}

pub fn matches(stored: &str, pin: &str) -> bool {
    let mut parts = stored.trim().splitn(3, ':');
    let (Some(salt), Some(rounds), Some(want)) = (parts.next(), parts.next(), parts.next()) else { return false };
    let Ok(rounds) = rounds.parse::<u32>() else { return false };
    let got = stretch(salt, pin, rounds.clamp(1, 10_000_000));
    // Compare without an early exit.
    got.len() == want.len() && got.bytes().zip(want.bytes()).fold(0u8, |acc, (a, b)| acc | (a ^ b)) == 0
}

/// Wrong tries, kept in memory by the running helper.
#[derive(Debug, Default)]
pub struct Guard {
    wrong: u32,
    locked_until: u64,
}

pub enum Verdict {
    Ok,
    Wrong,
    Locked(u64),
}

impl Guard {
    pub fn locked_for(&self, now: u64) -> u64 {
        self.locked_until.saturating_sub(now)
    }

    pub fn check(&mut self, stored: Option<&str>, pin: &str, now: u64) -> Verdict {
        if self.locked_for(now) > 0 {
            return Verdict::Locked(self.locked_for(now));
        }
        if stored.is_some_and(|s| matches(s, pin)) {
            self.wrong = 0;
            return Verdict::Ok;
        }
        self.wrong += 1;
        if self.wrong >= TRIES {
            self.wrong = 0;
            self.locked_until = now + LOCK_SECS;
        }
        Verdict::Wrong
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pin_matches_only_itself() {
        let stored = hash("482913");
        assert!(matches(&stored, "482913"));
        assert!(!matches(&stored, "482914"));
        assert_ne!(hash("482913"), stored, "salted");
    }

    #[test]
    fn easy_pins_are_refused() {
        for p in ["1234", "111111", "123456", "987654", "12345a"] {
            assert!(acceptable(p).is_err(), "{p}");
        }
        assert!(acceptable("482913").is_ok());
    }

    #[test]
    fn five_wrong_tries_lock_it() {
        let stored = format!("s:1:{}", stretch("s", "482913", 1));
        let mut g = Guard::default();
        for _ in 0..5 {
            assert!(matches!(g.check(Some(&stored), "000000", 100), Verdict::Wrong));
        }
        assert!(matches!(g.check(Some(&stored), "482913", 100), Verdict::Locked(_)));
        assert!(matches!(g.check(Some(&stored), "482913", 100 + LOCK_SECS), Verdict::Ok));
    }
}
