//! Long-term memory: things the assistant knows about the user, kept in a
//! private file on the device (`memory.jsonl`, one JSON object per line, readable
//! only by the user). Nothing is sent anywhere.
//!
//! Each memory has its full text, a short summary (what the model reads when
//! it only needs the gist, which saves tokens) and a few tags from a small
//! fixed vocabulary ("cooking", "schedule", "people", ...). Words that mean
//! nearly the same thing ("baking", "recipe", "dinner") all map to one tag
//! ("cooking"), so there are never endless near-duplicate tags; only the user
//! adds tags (`/tag add`).
//!
//! Recall is keyword search ranked with BM25, plus a rule that keeps it useful
//! while the memory is small: with up to 15 memories, all of them are given to
//! the model, so a question phrased with different words still finds the
//! answer. (Search by meaning, with embeddings, can be added behind the same
//! interface later.)
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct Memory {
    pub id: u64,
    /// Seconds since 1970 when it was saved.
    pub created: u64,
    pub text: String,
    /// A short version (at most about 90 characters). Empty in older files: use the text.
    #[serde(default)]
    pub summary: String,
    /// Tags from the vocabulary, lowercase.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Made by the assistant itself (see `learn`), from these exact words of the user.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub auto: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub quote: String,
    /// The user has seen it in `/review`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub reviewed: bool,
    /// The memory this one took the place of.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub was: Option<Box<Memory>>,
    /// The conversation it came from (that conversation's number on the device that saved it; 0: not known).
    /// What one conversation says about one thing goes into one memory.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub chat: u64,
}

fn is_zero(n: &u64) -> bool {
    *n == 0
}

thread_local! {
    /// The conversation a turn on this thread belongs to, for what the model saves with `remember`.
    static CHAT: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// What is saved on this thread from now on comes from conversation `chat` (0: none).
pub fn set_chat(chat: u64) {
    CHAT.with(|c| c.set(chat));
}

thread_local! {
    /// The user's words say they are correcting something ("sorry, it's Mira"): see [`corrects`].
    static CORRECTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// ... and that it was only a mistake ("sorry, I got it wrong"), not something that changed since.
    static MISTAKE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// What the last [`add`] on this thread replaced, if it corrected a memory.
    static REPLACED: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

/// Whether what the user just said corrects something (set before the model's `remember` runs).
pub fn set_correcting(yes: bool) {
    CORRECTING.with(|c| c.set(yes));
}

/// Whether the user says what they told before was a mistake, so the old value was never true and isn't kept.
pub fn set_mistake(yes: bool) {
    MISTAKE.with(|c| c.set(yes));
}

/// "Sorry, I got it wrong: it's 7391": a mistake put right. "I work at Hooli now", "he moved to Bergen": something
/// that changed, where the old value stays remembered as what it used to be.
pub fn says_mistake(said: &str) -> bool {
    let t = format!(" {} ", said.to_lowercase().replace('\u{2019}', "'"));
    let mistake = [" sorry", "wrong", "mistake", "mistaken", " i meant", " i mean ", "typo", "misspoke", "misremember", "correction", "not right", "incorrect"].iter().any(|p| t.contains(p));
    let changed = [" now", "anymore", "no longer", "changed", " moved", " new ", " since ", " used to ", " switched", " started", " quit", " stopped", " became", " got a "].iter().any(|p| t.contains(p));
    mistake && !changed
}

/// A memory's text without what it used to say: "My brother lives in Bergen" of
/// "My brother lives in Bergen (before: My brother lives in Oslo)".
pub fn current(text: &str) -> &str {
    text.split(BEFORE).next().unwrap_or(text).trim_end()
}

const BEFORE: &str = " (before: ";

/// `new`, with `old` (a sentence that was true until now, maybe with its own past) kept as what it used to be,
/// newest first: "I work at Acme (before: I work at Hooli; I work at Initech)". The oldest go when it gets too long.
fn with_past(new: &str, old: &str) -> String {
    let new = current(new).trim_end_matches(['.', '!']);
    let mut past: Vec<&str> = vec![current(old).trim_end_matches(['.', '!'])];
    if let Some((_, rest)) = old.split_once(BEFORE) {
        past.extend(rest.trim_end_matches(['.', '!']).trim_end_matches(')').split("; ").map(str::trim).filter(|p| !p.is_empty()));
    }
    past.retain(|p| !p.eq_ignore_ascii_case(new));
    past.dedup_by(|a, b| a.eq_ignore_ascii_case(b));
    loop {
        let text = if past.is_empty() { new.to_string() } else { format!("{new}{BEFORE}{})", past.join("; ")) };
        if text.chars().count() <= MAX_LEN || past.is_empty() {
            return text;
        }
        past.pop();
    }
}

/// Only what is true now of a memory that holds a mistake put right: its past is kept, the wrong value isn't.
fn keep_past(new: &str, old: &str) -> String {
    match old.split_once(BEFORE) {
        Some((_, rest)) => format!("{}{BEFORE}{rest}", current(new).trim_end_matches(['.', '!'])),
        None => current(new).to_string(),
    }
}

/// What the last save on this thread replaced: the old words, when it was a correction.
pub fn take_replaced() -> Option<String> {
    REPLACED.with(|r| r.borrow_mut().take())
}

/// Does the user say they are correcting or changing something they told before?
pub fn says_correction(said: &str) -> bool {
    let t = format!(" {} ", said.to_lowercase().replace('\u{2019}', "'"));
    [" sorry", " actually", "wrong", "mistake", "mistaken", " i meant", " not ", "n't", "anymore", "no longer", "instead", "correction", " correct ", "changed", " now", " moved"]
        .iter()
        .any(|p| t.contains(p))
}

/// Is `new` the same fact as `old` with its value changed: "locker code is 7391" for "locker code is 7319",
/// "sister is called Mira" for "... Mara"? The same words but one or two swapped for others. Swapped numbers
/// (only digits) are always a correction; swapped words only when the user says so (`said_so`), or "I like cats" would replace
/// "I like dogs".
fn corrects(old: &str, new: &str, said_so: bool) -> bool {
    // Words that only say that something is corrected.
    const SAYS: &[&str] = &["sorry", "actually", "wrong", "mistake", "mistaken", "correct", "correction", "instead", "anymore", "longer", "meant", "now", "not", "no", "changed", "new", "don", "doesn", "isn", "t", "user"];
    let set = |t: &str| terms(t).into_iter().filter(|w| !SAYS.contains(&w.as_str())).collect::<HashSet<String>>();
    // "lives in Bergen (before: ... Oslo)": only what is true now is compared.
    let (o, n) = (set(current(old)), set(current(new)));
    let gone: Vec<&String> = o.difference(&n).collect();
    let added: Vec<&String> = n.difference(&o).collect();
    let shared = o.intersection(&n).any(|w| w.chars().count() >= 3 && !w.chars().all(|c| c.is_ascii_digit()));
    if !shared || gone.is_empty() || gone.len() != added.len() || gone.len() > 2 {
        return false;
    }
    said_so || gone.iter().chain(&added).all(|w| w.chars().all(|c| c.is_ascii_digit()))
}

/// The part of what the user said that corrects a memory, ready to save: "my locker code is 7391" out of
/// "sorry, I got it wrong: my locker code is 7391". For when the model answers without saving it.
pub fn correction_in(said: &str) -> Option<String> {
    if !says_correction(said) {
        return None;
    }
    let list = list();
    let mut parts: Vec<&str> = said.split([':', ';', ',', '\u{2014}']).map(str::trim).collect();
    parts.push(said.trim());
    if let Some(p) = parts.into_iter().filter(|p| p.split_whitespace().count() >= 3).find(|p| corrected(&list, p, true).is_some()) {
        return Some(p.trim_end_matches(['.', '!']).to_string());
    }
    swapped_value(&list, said).or_else(|| moved_place(&list, said))
}

/// "He moved to Bergen last month" after "My brother lives in Oslo": the newest memory that says where
/// someone lives, with the new place. When the user names who moved ("my sister moved to ..."), the memory has to be about them.
fn moved_place(list: &[Memory], said: &str) -> Option<String> {
    let lower = said.to_lowercase();
    let at = lower.find("moved to ")? + "moved to ".len();
    // The place: the words after "moved to", up to "last month", "in May", a comma ...
    let place: Vec<&str> = said[at..]
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '-'))
        .take_while(|w| !w.is_empty() && w.chars().next().is_some_and(char::is_uppercase))
        .take(3)
        .collect();
    if place.is_empty() {
        return None;
    }
    let who = subject_words(&lower[..at - "moved to ".len()]);
    for m in list.iter().rev() {
        for sentence in m.text.split(". ") {
            let sentence = current(sentence);
            let s = sentence.to_lowercase();
            let Some(from) = [" lives in ", " live in ", " living in "].iter().find_map(|p| s.find(p).map(|i| i + p.len())) else {
                continue;
            };
            if !who.is_empty() && who.intersection(&subject_words(&s[..from])).next().is_none() {
                continue;
            }
            // The old place: to the end of the sentence or the next comma. (Saving it keeps the old sentence, as the past.)
            let end = s[from..].find([',', '.', ';', '(']).map_or(s.len(), |i| from + i);
            return Some(format!("{}{}{}", &sentence[..from], place.join(" "), current(&sentence[end..])).trim_end_matches('.').to_string());
        }
    }
    None
}

/// "I don't work from home on mondays anymore, it's tuesdays now": a memory sentence that says Mondays, which
/// the user names with a new one of the same kind (a weekday, a month, a number), with the old swapped for it.
fn swapped_value(list: &[Memory], said: &str) -> Option<String> {
    const WEEKDAYS: [&str; 7] = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"];
    const MONTHS: [&str; 12] = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"];
    let kind = |w: &str| -> Option<u8> {
        let w = w.trim_end_matches('s');
        if WEEKDAYS.contains(&w) {
            Some(0)
        } else if MONTHS.contains(&w) {
            Some(1)
        } else if !w.is_empty() && w.chars().all(|c| c.is_ascii_digit()) {
            Some(2)
        } else {
            None
        }
    };
    let words = |t: &str| t.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_string).collect::<Vec<_>>();
    let said_words = words(said);
    for m in list.iter().rev() {
        for sentence in m.text.split(". ") {
            let have = words(sentence);
            // About the same thing: two words of it said again, besides the values.
            let shared = subject_words(sentence).intersection(&subject_words(said)).count();
            if shared < 1 {
                continue;
            }
            // One value of the sentence named again, and one new value of the same kind.
            let old: Vec<&String> = have.iter().filter(|w| kind(w).is_some() && said_words.contains(w)).collect();
            let new: Vec<&String> = said_words.iter().filter(|w| kind(w).is_some() && !have.contains(w)).collect();
            // Or, beside a value said again ("march"), one value swapped for another of its kind: "it's on
            // march 5" for "on March 3".
            let (old, new) = if let ([o], [n]) = (&old[..], &new[..]) && kind(o) == kind(n) {
                (old, new)
            } else {
                let gone: Vec<&String> = have.iter().filter(|w| kind(w).is_some() && !said_words.contains(w)).collect();
                let again = have.iter().any(|w| kind(w).is_some() && said_words.contains(w));
                match (&gone[..], &new[..]) {
                    ([o], [n]) if kind(o) == kind(n) && again => (gone.clone(), new.clone()),
                    _ => continue,
                }
            };
            if let ([old], [new]) = (&old[..], &new[..]) {
                // Keeping how it was written: "Mondays" becomes "Tuesdays".
                let swap = |w: &str| -> String {
                    if !w.eq_ignore_ascii_case(old) {
                        return w.to_string();
                    }
                    let mut n = new.to_string();
                    if w.starts_with(char::is_uppercase) {
                        n = n[..1].to_uppercase() + &n[1..];
                    }
                    n
                };
                let text: String = sentence.split_inclusive(|c: char| !c.is_alphanumeric()).map(|piece| {
                    let word = piece.trim_end_matches(|c: char| !c.is_alphanumeric());
                    format!("{}{}", swap(word), &piece[word.len()..])
                }).collect();
                return Some(text.trim_end_matches(['.', '!']).to_string());
            }
        }
    }
    None
}

/// Does `text` correct a saved memory (see [`corrects`])?
pub fn corrects_a_memory(text: &str, said_so: bool) -> bool {
    corrected(&list(), text, said_so).is_some()
}

/// The memories a correction may be about, for a hint to the model.
pub fn corrects_any(said: &str) -> bool {
    says_correction(said) && !related(said, 1).is_empty()
}

/// The memory, and the sentence in it, that `text` corrects. A memory added to in one conversation holds
/// several sentences ("A. B"); only the one that is no longer true is replaced.
fn corrected(list: &[Memory], text: &str, said_so: bool) -> Option<(usize, String)> {
    list.iter().enumerate().rev().find_map(|(i, m)| {
        m.text.split(". ").map(|s| s.trim().trim_end_matches(['.', '!'])).find(|s| corrects(s, text, said_so)).map(|s| (i, s.to_string()))
    })
}

fn current_chat() -> u64 {
    CHAT.with(|c| c.get())
}

/// Something the assistant wants to remember by itself.
#[derive(Debug, Clone, PartialEq)]
pub struct NewMemory {
    pub text: String,
    pub quote: String,
    pub tags: Vec<String>,
    /// The memory that is no longer true because of it.
    pub replaces: Option<u64>,
    /// The conversation it came from (0: not known).
    pub chat: u64,
}

impl Memory {
    /// What to show when the full text isn't needed.
    pub fn gist(&self) -> &str {
        if self.summary.is_empty() { &self.text } else { &self.summary }
    }
}

/// The built-in vocabulary: tag, then the words that mean it. Matching ignores
/// case and a trailing "s".
const SEED_TAGS: &[(&str, &[&str])] = &[
    ("people", &["family", "friend", "sister", "brother", "mother", "mom", "mum", "father", "dad", "wife", "husband", "partner", "girlfriend", "boyfriend", "kid", "son", "daughter", "cousin", "aunt", "uncle", "grandma", "grandpa", "colleague", "coworker", "boss", "neighbor", "neighbour"]),
    ("cooking", &["baking", "bake", "recipe", "food", "meal", "dinner", "lunch", "breakfast", "kitchen", "diet", "vegetarian", "vegan", "cuisine", "snack", "tea", "coffee", "drink", "ingredient", "restaurant"]),
    ("schedule", &["calendar", "appointment", "meeting", "shift", "deadline", "agenda", "timetable", "weekday", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday", "birthday", "event"]),
    ("ideas", &["idea", "concept", "brainstorm", "invention", "inspiration"]),
    ("plans", &["plan", "goal", "intend", "someday", "resolution", "ambition"]),
    ("projects", &["project", "repo", "prototype"]),
    ("work", &["job", "career", "office", "company", "employer", "salary", "client", "manager", "workplace"]),
    ("health", &["allergy", "allergic", "medication", "medicine", "doctor", "dentist", "exercise", "fitness", "sleep", "injury", "therapy", "hospital", "symptom"]),
    ("hobbies", &["hobby", "interest", "music", "game", "gaming", "reading", "book", "sport", "movie", "film", "show", "art", "drawing", "photography", "guitar", "piano", "anime"]),
    ("preferences", &["favorite", "favourite", "like", "love", "dislike", "hate", "prefer", "enjoy", "fan"]),
    ("places", &["address", "city", "travel", "trip", "vacation", "holiday", "flight", "hotel", "country", "town", "street", "moved"]),
    ("tech", &["computer", "laptop", "phone", "software", "linux", "code", "coding", "programming", "server", "network", "app", "keyboard", "android"]),
    ("money", &["budget", "bank", "finance", "bill", "rent", "saving", "debt", "invoice", "tax", "salary", "price", "paid"]),
    ("pets", &["pet", "dog", "cat", "puppy", "kitten", "hamster", "fish"]),
    ("home", &["house", "apartment", "flat", "garden", "furniture", "cleaning", "laundry", "room", "roommate"]),
    ("learning", &["study", "course", "language", "russian", "class", "exam", "school", "university", "learn", "homework"]),
];

/// The tag used when nothing in the vocabulary fits.
pub const OTHER: &str = "other";

fn tags_path() -> PathBuf {
    path().with_file_name("memory-tags.json")
}

/// The vocabulary: built-in tags plus whatever the user added or extended.
pub fn vocabulary() -> Vec<(String, Vec<String>)> {
    let mut vocab: Vec<(String, Vec<String>)> =
        SEED_TAGS.iter().map(|(t, w)| (t.to_string(), w.iter().map(|x| x.to_string()).collect())).collect();
    let user: HashMap<String, Vec<String>> =
        crate::storage::load_json(&tags_path());
    for (tag, words) in user {
        match vocab.iter_mut().find(|(t, _)| *t == tag) {
            Some((_, existing)) => existing.extend(words),
            None => vocab.push((tag, words)),
        }
    }
    vocab
}

fn stem(word: &str) -> String {
    let w = word.to_lowercase();
    let w = w.trim_end_matches('s');
    if w.is_empty() { "s".into() } else { w.to_string() }
}

/// Which tag a single word means, if any ("baking" -> "cooking").
pub fn tag_for_word(word: &str) -> Option<String> {
    let w = stem(word);
    vocabulary().into_iter().find(|(tag, words)| stem(tag) == w || words.iter().any(|x| stem(x) == w)).map(|(tag, _)| tag)
}

/// Tags for a text, by its words (at most three; "other" if none fit).
pub fn auto_tags(text: &str) -> Vec<String> {
    let vocab = vocabulary();
    let words: Vec<String> = text.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(stem).collect();
    let mut scored: Vec<(usize, String)> = vocab
        .iter()
        .map(|(tag, aliases)| {
            let hits = words.iter().filter(|w| **w == stem(tag) || aliases.iter().any(|a| stem(a) == **w)).count();
            (hits, tag.clone())
        })
        .filter(|(h, _)| *h > 0)
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0));
    let mut tags: Vec<String> = scored.into_iter().take(3).map(|(_, t)| t).collect();
    if tags.is_empty() {
        tags.push(OTHER.into());
    }
    tags
}

/// A short version of a text: the text itself when short, else its first clause.
pub fn auto_summary(text: &str) -> String {
    let t = text.trim();
    if t.chars().count() <= 90 {
        return t.to_string();
    }
    let first = t.split(['.', ';', '!', '?']).next().unwrap_or(t).trim();
    let cut: String = first.chars().take(90).collect();
    if first.chars().count() > 90 { format!("{}…", cut.trim_end()) } else { cut }
}

/// The tag with this name, or the one it clearly means ("idea", "interests"), for commands.
pub fn tag_named(word: &str) -> Option<String> {
    if word.eq_ignore_ascii_case(OTHER) { Some(OTHER.into()) } else { tag_for_word(word) }
}

/// Add a tag (or extra words for an existing tag) to the vocabulary.
pub fn add_vocabulary(tag: &str, words: &[String]) -> Result<()> {
    let tag = tag.trim().to_lowercase();
    if tag.is_empty() || !tag.chars().all(|c| c.is_alphanumeric() || c == '-') || tag.len() > 24 {
        bail!("a tag is one short word");
    }
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = tags_path();
    let mut user: HashMap<String, Vec<String>> = crate::storage::load_json(&path);
    let entry = user.entry(tag).or_default();
    for w in words {
        let w = w.trim().to_lowercase();
        if !w.is_empty() && !entry.contains(&w) {
            entry.push(w);
        }
    }
    write_private(&path, &serde_json::to_vec_pretty(&user)?)
}

/// Every tag with how many memories carry it, most used first.
pub fn tag_counts() -> Vec<(String, usize)> {
    let memories = list();
    let mut counts: Vec<(String, usize)> = vocabulary()
        .into_iter()
        .map(|(t, _)| (t.clone(), memories.iter().filter(|m| m.tags.contains(&t)).count()))
        .collect();
    counts.push((OTHER.into(), memories.iter().filter(|m| m.tags.iter().any(|t| t == OTHER)).count()));
    counts.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    counts
}

/// Replace a memory's tags and summary (used after the model has looked at it).
pub fn set_meta(id: u64, tags: Vec<String>, summary: String) -> Result<()> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let m = list.iter_mut().find(|m| m.id == id).with_context(|| format!("no memory #{id}"))?;
    m.tags = tags;
    m.summary = summary;
    write(&list)
}

/// Memories carrying `tag`, newest first.
pub fn with_tag(tag: &str) -> Vec<Memory> {
    let mut found: Vec<Memory> = list().into_iter().filter(|m| m.tags.iter().any(|t| t == tag)).collect();
    found.sort_by(|a, b| b.created.cmp(&a.created));
    found
}

/// Serializes read-modify-write cycles on the file.
static LOCK: Mutex<()> = Mutex::new(());

/// With this many memories or fewer, all of them go to the model.
const SMALL: usize = 15;
/// How many ranked memories go to the model once there are more than `SMALL`.
const TOP: usize = 6;
/// A saved memory is at most this long.
pub const MAX_LEN: usize = 300;

fn path() -> PathBuf {
    if let Some(p) = std::env::var_os("OJP_MEMORY_FILE") {
        return PathBuf::from(p);
    }
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    std::env::var_os("XDG_DATA_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".local/share")).join("ojp/memory.jsonl")
}

/// A file kept beside the memories.
pub fn file(name: &str) -> PathBuf {
    path().with_file_name(name)
}

/// Write a file that only the user can read, all at once.
pub fn write_private(path: &std::path::Path, body: &[u8]) -> Result<()> {
    crate::storage::write_atomic(path, body)
}

fn read() -> Vec<Memory> {
    let path = path();
    let bytes = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Vec::new(),
        Err(e) => {
            eprintln!("ojp: couldn't read {}: {e}", path.display());
            return Vec::new();
        }
    };
    // One memory per line. A line that can't be read (a bad byte, cut short) loses only itself, and the
    // whole file is kept aside first, since the next save leaves that line out.
    let text = String::from_utf8_lossy(&bytes);
    let mut bad = 0;
    let list: Vec<Memory> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).map_err(|_| bad += 1).ok())
        .collect();
    if bad > 0 || matches!(text, std::borrow::Cow::Owned(_)) {
        crate::storage::keep_damaged(&path, &bytes, &format!("{bad} unreadable line(s)"));
    }
    list
}

fn write(list: &[Memory]) -> Result<()> {
    let path = path();
    let mut body = String::new();
    for m in list {
        body.push_str(&serde_json::to_string(m)?);
        body.push('\n');
    }
    write_private(&path, body.as_bytes())
}

fn now() -> u64 {
    crate::reminders::now()
}

/// Words that carry no meaning for search.
const STOP: &[&str] = &[
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "am", "i", "me", "my", "mine", "you", "your", "we", "our", "it", "its",
    "of", "to", "in", "on", "at", "for", "with", "and", "or", "but", "do", "does", "did", "have", "has", "had", "that", "this", "what",
    "whats", "who", "which", "when", "where", "how", "about", "tell", "remember", "know", "can", "could", "please", "any", "some",
    "from", "by", "as", "so", "if", "than", "then", "there", "their", "they", "them", "he", "she", "his", "her", "s",
];

/// Lowercase words, without filler words and with plurals trimmed.
pub(crate) fn terms(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !STOP.contains(w))
        .map(|w| {
            let w = w.trim_end_matches('s');
            if w.is_empty() { "s".to_string() } else { w.to_string() }
        })
        .collect()
}

/// A word in `out` (something about to be sent to the internet) that is known from the user's memories or
/// todo list and not from what they `said` in this conversation: the model may be passing on something private.
pub fn gives_away(out: &str, said: &str) -> Option<String> {
    let known: Vec<String> = list().into_iter().map(|m| m.text).chain(crate::todo::context()).collect();
    from_known(&known, out, said)
}

fn from_known(known: &[String], out: &str, said: &str) -> Option<String> {
    let said: HashSet<String> = terms(said).into_iter().collect();
    let known: HashSet<String> = known.iter().flat_map(|t| terms(t)).collect();
    terms(out).into_iter().find(|w| w.len() >= 3 && known.contains(w) && !said.contains(w))
}

/// A memory cleaned for saving: one line, not too long.
pub fn clean(text: &str) -> Result<String> {
    let t = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let t = t.trim().trim_end_matches(['.', '!']).trim();
    if t.chars().count() < 3 {
        bail!("there's nothing to remember in that");
    }
    if t.chars().count() > MAX_LEN {
        bail!("that's too long to remember as one thing (over {MAX_LEN} characters)");
    }
    Ok(t.to_string())
}

/// Save a memory. Saying the same thing again does not add it twice, and more about something already
/// saved from the same conversation is added to that memory.
pub fn add(text: &str) -> Result<Memory> {
    let text = clean(text)?;
    let chat = current_chat();
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let key = terms(&text);
    let words: HashSet<&String> = key.iter().collect();
    if let Some(existing) = list.iter().find(|m| m.text.eq_ignore_ascii_case(&text) || (!key.is_empty() && words.is_subset(&terms(current(&m.text)).iter().collect()))) {
        return Ok(existing.clone());
    }
    let created = now().max(list.iter().map(|m| m.created + 1).max().unwrap_or(0));
    let mut tombs = read_tombstones();
    REPLACED.with(|r| r.borrow_mut().take());
    // A correction takes the place of what it corrects (`/undo` brings that back), instead of being kept beside it.
    // What changed stays in it as what it used to be; a mistake put right is gone.
    if let Some((i, part)) = corrected(&list, &text, CORRECTING.with(|c| c.get())) {
        let mistake = MISTAKE.with(|c| c.get());
        let text = if mistake { keep_past(&text, &part) } else { with_past(&text, &part) };
        let m = &mut list[i];
        let mut old = m.clone();
        old.was = None;
        tombs.retain(|t| t.key != key_of(&old.text));
        tombs.push(Tombstone { key: key_of(&old.text), at: created });
        let whole = m.text.trim().trim_end_matches(['.', '!']) == part;
        m.text = if whole {
            text.clone()
        } else {
            m.text.split(". ").map(|s| if s.trim().trim_end_matches(['.', '!']) == part { text.trim_end_matches(['.', '!']) } else { s }).collect::<Vec<_>>().join(". ")
        };
        m.summary = auto_summary(&m.text);
        if whole {
            m.tags = auto_tags(&m.text);
        }
        m.was = Some(Box::new(old));
        m.created = created;
        m.reviewed = false;
        let memory = m.clone();
        write(&list)?;
        write_tombstones(&tombs)?;
        REPLACED.with(|r| *r.borrow_mut() = Some(current(&part).to_string()));
        return Ok(memory);
    }
    if let Some(i) = same_talk(&list, &text, chat) {
        let memory = join(&mut list, i, &text, created, &mut tombs);
        write(&list)?;
        write_tombstones(&tombs)?;
        return Ok(memory);
    }
    let id = list.iter().map(|m| m.id).max().unwrap_or(0) + 1;
    let (tags, summary) = (auto_tags(&text), auto_summary(&text));
    let memory = Memory { id, created, text, summary, tags, chat, ..Default::default() };
    list.push(memory.clone());
    write(&list)?;
    Ok(memory)
}

/// Words that say what a memory is about: not filler, not numbers ("trip", "biscuit", "rome").
fn subject_words(text: &str) -> HashSet<String> {
    const COMMON: &[&str] = &[
        "like", "love", "want", "need", "really", "just", "also", "going", "think", "would", "will", "much", "very", "good", "thing",
        "time", "year", "make", "user", "prefer", "alway", "never", "into", "been", "usually", "every", "should", "their", "there",
        "these", "those", "some", "more", "most", "other", "only", "same", "still", "work", "called", "named",
    ];
    terms(text).into_iter().filter(|w| w.chars().count() >= 4 && !COMMON.contains(&w.as_str()) && !w.chars().all(|c| c.is_ascii_digit())).collect()
}

/// The latest memory from conversation `chat` that is about the same thing as `text`, if `text` still fits in it.
fn same_talk(list: &[Memory], text: &str, chat: u64) -> Option<usize> {
    if chat == 0 {
        return None;
    }
    let words = subject_words(text);
    list.iter().rposition(|m| {
        m.chat == chat && m.text.chars().count() + text.chars().count() + 2 <= MAX_LEN && subject_words(&m.text).intersection(&words).next().is_some()
    })
}

/// Add `text` to memory `i`: what it was comes back with `/undo`, and other devices drop the old one.
fn join(list: &mut [Memory], i: usize, text: &str, created: u64, tombs: &mut Vec<Tombstone>) -> Memory {
    let m = &mut list[i];
    // Added to twice in one go: `/undo` goes back to what it was before both.
    if m.created != created {
        let mut old = m.clone();
        old.was = None;
        tombs.retain(|t| t.key != key_of(&old.text));
        tombs.push(Tombstone { key: key_of(&old.text), at: created });
        m.was = Some(Box::new(old));
    }
    m.text = format!("{}. {text}", m.text.trim_end_matches(['.', '!']));
    m.summary = auto_summary(&m.text);
    for t in auto_tags(text) {
        if t != OTHER && !m.tags.contains(&t) && m.tags.len() < 3 {
            m.tags.retain(|x| x != OTHER);
            m.tags.push(t);
        }
    }
    m.created = created;
    m.reviewed = false;
    m.clone()
}

/// Something that only mattered when it was said, however it is worded: a setting that was just changed
/// ("Phone brightness set to 0%"), what was asked for, what is going on right now. Not worth keeping.
pub fn fleeting(text: &str) -> bool {
    let t = text.to_lowercase().replace('’', "'");
    let words: Vec<&str> = t.split(|c: char| !c.is_alphanumeric() && c != '%' && c != '\'' && c != '-').filter(|w| !w.is_empty()).collect();
    let has = |w: &str| words.contains(&w);
    let says = |p: &[&str]| p.iter().any(|p| t.contains(p));
    // About the conversation or the assistant, not about the user.
    let about_talk = says(&["user asked", "user wants", "user requested", "user wanted", "asked me to", "asked you to", "asked the assistant", "asked jarvis", "i asked", "this conversation", "the assistant", "requested to"]);
    let now = says(&["right now", "just now", "at the moment", "for now", "this minute", "tonight"]);
    let lasting = ["always", "usually", "prefer", "prefers", "every", "never", "like", "likes", "love", "loves", "hate", "hates", "favorite", "favourite"].iter().any(|w| has(w)) || says(&["can't stand", "don't like", "doesn't like"]);
    let setting = ["brightness", "volume", "wifi", "wi-fi", "bluetooth", "flashlight", "torch", "airplane", "caffeine", "screenshot", "timer", "dnd", "hotspot", "nfc", "ringer", "mute", "muted", "unmute", "unmuted"].iter().any(|w| has(w))
        || says(&["do not disturb", "screen timeout", "dark mode", "light mode"]);
    let changed = says(&["set to", "set it", "set my", "set the", "turned on", "turned off", "turn on", "turn off", "switched on", "switched off", "changed to", "lowered", "raised", "dimmed", "was set", "is set"])
        || words.iter().any(|w| w.len() > 1 && w.ends_with('%') && w[..w.len() - 1].chars().all(|c| c.is_ascii_digit()));
    about_talk || now || (!lasting && (setting || changed))
}

/// Save what the assistant picked out of a conversation. Leaves out what is already known, and what the user
/// had it forget. All of one call carry the same time, so `undo` takes them back together.
pub fn learn(new: Vec<NewMemory>) -> Result<Vec<Memory>> {
    let vocab: HashSet<String> = vocabulary().into_iter().map(|(t, _)| t).collect();
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (mut list, tombs) = (read(), read_tombstones());
    // Never the same second as an earlier save, or `undo` would take that back too.
    let created = now().max(list.iter().map(|m| m.created + 1).max().unwrap_or(0));
    let mut made = Vec::new();
    for n in new {
        let Ok(text) = clean(&n.text) else { continue };
        let words: HashSet<String> = terms(&text).into_iter().collect();
        let known = |m: &Memory| {
            let w: HashSet<String> = terms(current(&m.text)).into_iter().collect();
            !words.is_empty() && (words.intersection(&w).count() * 10 >= words.union(&w).count() * 8 || words.is_subset(&w))
        };
        if list.iter().any(known) || tombs.iter().any(|t| t.key == key_of(&text)) || fleeting(&text) {
            continue;
        }
        if n.replaces.is_none() && let Some(i) = same_talk(&list, &text, n.chat) {
            let mut tombs = read_tombstones();
            let memory = join(&mut list, i, &text, created, &mut tombs);
            let _ = write_tombstones(&tombs);
            let mut memory = memory;
            memory.auto = true;
            list[i].auto = true;
            if !n.quote.is_empty() {
                list[i].quote = clip_quote(&format!("{} … {}", list[i].quote, n.quote));
                memory.quote = list[i].quote.clone();
            }
            made.retain(|m: &Memory| m.id != memory.id);
            made.push(memory);
            continue;
        }
        let mut tags: Vec<String> = n.tags.into_iter().filter(|t| vocab.contains(t)).collect();
        tags.dedup();
        if tags.is_empty() {
            tags = auto_tags(&text);
        }
        let id = list.iter().map(|m| m.id).max().unwrap_or(0) + 1;
        let was = n.replaces.and_then(|old| list.iter().position(|m| m.id == old)).map(|i| {
            // One step back is enough; a chain would grow for ever.
            let mut old = list.remove(i);
            old.was = None;
            Box::new(old)
        });
        // What it used to be stays in it: "I work at Hooli (before: I work at Initech)".
        let text = match &was {
            Some(old) => with_past(&text, &old.text),
            None => text,
        };
        if let Some(old) = &was {
            // Other devices still have the old one; it is no longer true.
            let mut tombs = read_tombstones();
            tombs.retain(|t| t.key != key_of(&old.text));
            tombs.push(Tombstone { key: key_of(&old.text), at: created });
            let _ = write_tombstones(&tombs);
        }
        let memory = Memory { id, created, summary: auto_summary(&text), text, tags, auto: true, quote: clip_quote(&n.quote), reviewed: false, was, chat: n.chat };
        list.push(memory.clone());
        made.push(memory);
    }
    if !made.is_empty() {
        write(&list)?;
    }
    Ok(made)
}

fn clip_quote(quote: &str) -> String {
    quote.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(MAX_LEN).collect()
}

/// Take back what was saved last (everything from that moment); what it had replaced comes back.
pub fn undo() -> Result<Vec<String>> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let Some(last) = list.iter().map(|m| m.created).max() else { return Ok(Vec::new()) };
    let (gone, mut kept): (Vec<Memory>, Vec<Memory>) = list.drain(..).partition(|m| m.created == last);
    let mut tombs = read_tombstones();
    for m in &gone {
        tombs.retain(|t| t.key != key_of(&m.text));
        tombs.push(Tombstone { key: key_of(&m.text), at: now().max(m.created) });
        if let Some(was) = m.was.as_deref() {
            tombs.retain(|t| t.key != key_of(&was.text));
            kept.extend(Some(was.clone()));
        }
    }
    kept.sort_by_key(|m| m.id);
    write(&kept)?;
    write_tombstones(&tombs)?;
    Ok(gone.into_iter().map(|m| m.text).collect())
}

/// The user has seen everything that was remembered by itself; returns how many were new.
pub fn mark_reviewed() -> Result<usize> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let mut n = 0;
    for m in list.iter_mut().filter(|m| m.auto && !m.reviewed) {
        m.reviewed = true;
        n += 1;
    }
    write(&list)?;
    Ok(n)
}

/// The memories most related to a text.
pub fn related(text: &str, limit: usize) -> Vec<Memory> {
    rank(&list(), text).into_iter().take(limit).map(|(_, m)| m).collect()
}

pub(crate) fn share_a_word(a: &str, b: &str) -> bool {
    let b = terms(b);
    terms(a).iter().any(|w| b.contains(w))
}

/// Search: a tag in the query narrows it to that tag; if the other words find nothing there, everything is
/// searched, so a wrongly filed memory is still found.
pub fn find(query: &str, limit: usize) -> Vec<Memory> {
    let words: Vec<&str> = query.split_whitespace().collect();
    // The name of a tag anywhere, or a word that means one if it is all there is.
    let names: HashSet<String> = vocabulary().into_iter().map(|(t, _)| stem(&t)).collect();
    let at = words.iter().position(|w| names.contains(&stem(w))).or_else(|| (words.len() == 1 && tag_for_word(words[0]).is_some()).then_some(0));
    let mut found = Vec::new();
    if let Some(at) = at {
        let filed = with_tag(&tag_for_word(words[at]).unwrap_or_default());
        let rest: Vec<&str> = words.iter().enumerate().filter(|(i, _)| *i != at).map(|(_, w)| *w).collect();
        if terms(&rest.join(" ")).is_empty() {
            found = filed;
        } else {
            found = rank(&filed, &rest.join(" ")).into_iter().map(|(_, m)| m).collect();
        }
    }
    if found.is_empty() || words.len() == 1 {
        for (_, m) in search(query, limit) {
            if !found.iter().any(|f| f.id == m.id) {
                found.push(m);
            }
        }
    }
    found.truncate(limit);
    found
}

pub fn list() -> Vec<Memory> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    read()
}

/// BM25 relevance of each memory to `query`, best first (only those that share a word).
pub fn search(query: &str, limit: usize) -> Vec<(f32, Memory)> {
    let memories = list();
    rank(&memories, query).into_iter().take(limit).collect()
}

fn rank(memories: &[Memory], query: &str) -> Vec<(f32, Memory)> {
    let q: HashSet<String> = terms(query).into_iter().collect();
    if q.is_empty() || memories.is_empty() {
        return Vec::new();
    }
    // Tags the question is about ("baking tips" -> cooking): memories with one
    // of them are relevant even when they share no word with the question.
    let query_tags: HashSet<String> = query.split(|c: char| !c.is_alphanumeric()).filter_map(tag_for_word).collect();
    let docs: Vec<Vec<String>> = memories.iter().map(|m| terms(&m.text)).collect();
    let n = docs.len() as f32;
    let avg_len = docs.iter().map(Vec::len).sum::<usize>().max(1) as f32 / n;
    let mut df: HashMap<&str, f32> = HashMap::new();
    for d in &docs {
        for t in d.iter().collect::<HashSet<_>>() {
            *df.entry(t.as_str()).or_default() += 1.0;
        }
    }
    let (k1, b) = (1.4_f32, 0.75_f32);
    let mut scored: Vec<(f32, Memory)> = docs
        .iter()
        .zip(memories)
        .filter_map(|(d, m)| {
            let len = d.len() as f32;
            let score: f32 = q
                .iter()
                .map(|term| {
                    let tf = d.iter().filter(|t| *t == term).count() as f32;
                    if tf == 0.0 {
                        return 0.0;
                    }
                    let dfv = df.get(term.as_str()).copied().unwrap_or(0.0);
                    let idf = ((n - dfv + 0.5) / (dfv + 0.5) + 1.0).ln();
                    idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * len / avg_len))
                })
                .sum();
            let tag_bonus = if m.tags.iter().any(|t| query_tags.contains(t)) { 1.5 } else { 0.0 };
            let score = score + tag_bonus;
            (score > 0.0).then(|| (score, m.clone()))
        })
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(b.1.created.cmp(&a.1.created)));
    scored
}

/// When something was said, for what goes out of date.
fn said_on(m: &Memory) -> String {
    if !m.tags.iter().any(|t| matches!(t.as_str(), "plans" | "schedule" | "projects")) {
        return String::new();
    }
    // Days since 1970 to a date (Howard Hinnant's algorithm).
    let z = (m.created / 86400) as i64 + 719_468;
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let (day, month) = (doy - (153 * mp + 2) / 5 + 1, if mp < 10 { mp + 3 } else { mp - 9 });
    format!(" on {}-{month:02}-{day:02}", yoe + z.div_euclid(146_097) * 400 + i64::from(month <= 2))
}

/// What to tell the model about the user for this request, or None if there is nothing.
pub fn context_for(request: &str) -> Option<String> {
    let all = list();
    if all.is_empty() {
        return None;
    }
    let chosen: Vec<Memory> = if all.len() <= SMALL {
        all
    } else {
        let mut picked: Vec<Memory> = rank(&all, request).into_iter().take(TOP).map(|(_, m)| m).collect();
        // The newest few as well: they are the likeliest to matter right now.
        for m in all.iter().rev().take(3) {
            if !picked.iter().any(|p| p.id == m.id) {
                picked.push(m.clone());
            }
        }
        picked
    };
    // Each line is attributed to the user so a small model doesn't take "I love tea" as its own.
    // What changed says what it used to be, as the past: "lives in Bergen (before: ... Oslo)".
    let lines: Vec<String> = chosen
        .iter()
        .map(|m| match m.text.split_once(BEFORE) {
            Some((now, past)) => {
                let past: Vec<String> = past.trim_end_matches(')').split("; ").map(|p| format!("\"{p}\"")).collect();
                format!("- The user told you{}: \"{}\" (this changed; before, it was {})", said_on(m), auto_summary(now), past.join(", and before that "))
            }
            None => format!("- The user told you{}: \"{}\"", said_on(m), m.gist()),
        })
        .collect();
    Some(format!("[Your memory of the user:\n{}]", lines.join("\n")))
}

/// The memories a forget request would remove: `#3` is memory number 3, otherwise
/// every memory containing the words (all of them), or failing that the single best match.
pub fn forget_matches(query: &str) -> Result<Vec<Memory>> {
    let all = list();
    let query = query.trim();
    if let Some(id) = query.strip_prefix('#').and_then(|n| n.trim().parse::<u64>().ok()) {
        let found: Vec<Memory> = all.into_iter().filter(|m| m.id == id).collect();
        if found.is_empty() {
            bail!("I don't have a memory numbered #{id}");
        }
        return Ok(found);
    }
    let words = terms(query);
    if words.is_empty() {
        bail!("forget what?");
    }
    let all_words: Vec<Memory> = all.iter().filter(|m| { let t = terms(&m.text); words.iter().all(|w| t.contains(w)) }).cloned().collect();
    if !all_words.is_empty() {
        return Ok(all_words);
    }
    match rank(&all, query).into_iter().next() {
        Some((_, m)) => Ok(vec![m]),
        None => bail!("I don't remember anything like that"),
    }
}

/// Remove memories (at most five at a time, so one careless word can't wipe the lot).
pub fn forget(query: &str) -> Result<Vec<Memory>> {
    let matches = forget_matches(query)?;
    if matches.len() > 5 {
        bail!("that matches {} memories; be more specific or use /forget #number", matches.len());
    }
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let ids: HashSet<u64> = matches.iter().map(|m| m.id).collect();
    let kept: Vec<Memory> = read().into_iter().filter(|m| !ids.contains(&m.id)).collect();
    write(&kept)?;
    // Remember that these were forgotten, so a device that still has them can't bring them back.
    let mut tombs = read_tombstones();
    let at = now();
    for m in &matches {
        tombs.retain(|t| t.key != key_of(&m.text));
        tombs.push(Tombstone { key: key_of(&m.text), at });
    }
    write_tombstones(&tombs)?;
    Ok(matches)
}

// --- tidying up ---------------------------------------------------------------

/// The memories in groups that were most likely said in one conversation: the same conversation number, or
/// (saved before those were kept) saved within half an hour of each other. Oldest first.
pub fn conversations() -> Vec<Vec<Memory>> {
    let mut all = list();
    all.sort_by_key(|m| (m.created, m.id));
    let mut groups: Vec<Vec<Memory>> = Vec::new();
    for m in all {
        let joins = |g: &Vec<Memory>| {
            let last = g.last().expect("never empty");
            if m.chat != 0 || last.chat != 0 { g.iter().any(|x| x.chat == m.chat && m.chat != 0) } else { m.created.saturating_sub(last.created) <= 1800 }
        };
        match groups.iter_mut().rev().find(|g| joins(g)) {
            Some(g) => g.push(m),
            None => groups.push(vec![m]),
        }
    }
    groups
}

/// A clean-up: memories to remove, and groups to make into one memory with a new text.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Tidy {
    pub drop: Vec<u64>,
    pub merge: Vec<(Vec<u64>, String)>,
}

fn before_tidy_path() -> PathBuf {
    path().with_file_name("memory-before-tidy.json")
}

/// The memories as they were before a clean-up, and when it was done.
#[derive(Serialize, Deserialize)]
struct BeforeTidy {
    at: u64,
    memories: Vec<Memory>,
}

/// Carry out a clean-up. What was there before is kept aside, for [`untidy`]. Returns how many memories
/// there were and are.
pub fn apply_tidy(plan: &Tidy) -> Result<(usize, usize)> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let list = read();
    let before = list.len();
    let at = now().max(list.iter().map(|m| m.created + 1).max().unwrap_or(0));
    write_private(&before_tidy_path(), &serde_json::to_vec(&BeforeTidy { at, memories: list.clone() })?)?;
    let mut tombs = read_tombstones();
    let gone: HashSet<u64> = plan.drop.iter().chain(plan.merge.iter().flat_map(|(ids, _)| ids)).copied().collect();
    let mut kept: Vec<Memory> = Vec::new();
    for m in &list {
        if gone.contains(&m.id) {
            tombs.retain(|t| t.key != key_of(&m.text));
            tombs.push(Tombstone { key: key_of(&m.text), at });
        } else {
            kept.push(m.clone());
        }
    }
    for (ids, text) in &plan.merge {
        let parts: Vec<&Memory> = list.iter().filter(|m| ids.contains(&m.id)).collect();
        let Some(first) = parts.first() else { continue };
        let Ok(text) = clean(text) else { continue };
        let mut tags: Vec<String> = Vec::new();
        for t in parts.iter().flat_map(|m| m.tags.iter()) {
            if t != OTHER && !tags.contains(t) && tags.len() < 3 {
                tags.push(t.clone());
            }
        }
        if tags.is_empty() {
            tags = auto_tags(&text);
        }
        let quote: Vec<&str> = parts.iter().map(|m| m.quote.as_str()).filter(|q| !q.is_empty()).collect();
        kept.push(Memory {
            id: first.id,
            created: at,
            summary: auto_summary(&text),
            text,
            tags,
            auto: parts.iter().all(|m| m.auto),
            quote: clip_quote(&quote.join(" … ")),
            reviewed: parts.iter().all(|m| m.reviewed || !m.auto),
            was: None,
            chat: first.chat,
        });
    }
    kept.sort_by_key(|m| m.id);
    let after = kept.len();
    write(&kept)?;
    write_tombstones(&tombs)?;
    Ok((before, after))
}

/// Put back the memories as they were before the last clean-up. Returns how many there are again.
pub fn untidy() -> Result<usize> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = before_tidy_path();
    let bytes = std::fs::read(&path).context("there is no clean-up to take back")?;
    let BeforeTidy { at, memories } = serde_json::from_slice(&bytes).context("the copy from before the clean-up can't be read")?;
    let mut tombs = read_tombstones();
    tombs.retain(|t| !memories.iter().any(|m| key_of(&m.text) == t.key));
    // Saved since the clean-up: still there.
    let mut all = memories;
    for m in read() {
        if m.created > at && !all.iter().any(|x| key_of(&x.text) == key_of(&m.text)) {
            let id = all.iter().map(|x| x.id).max().unwrap_or(0) + 1;
            all.push(Memory { id, ..m });
        }
    }
    let n = all.len();
    write(&all)?;
    write_tombstones(&tombs)?;
    let _ = std::fs::remove_file(&path);
    Ok(n)
}

// --- sharing memories between paired devices ---------------------------------

/// A memory that was forgotten, identified by its words (ids differ per device).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Tombstone {
    pub key: String,
    /// When it was forgotten, seconds since 1970.
    pub at: u64,
}

/// Everything one device knows, for merging into another.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct SyncState {
    pub memories: Vec<Memory>,
    pub deleted: Vec<Tombstone>,
}

/// What makes two memories "the same" on different devices: the same meaningful words.
fn key_of(text: &str) -> String {
    let k = terms(text).join(" ");
    if k.is_empty() { text.to_lowercase() } else { k }
}

fn tombstones_path() -> PathBuf {
    path().with_file_name("memory-deleted.json")
}

fn read_tombstones() -> Vec<Tombstone> {
    crate::storage::load_json(&tombstones_path())
}

fn write_tombstones(list: &[Tombstone]) -> Result<()> {
    write_private(&tombstones_path(), &serde_json::to_vec(list)?)
}

pub fn export_sync() -> SyncState {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    SyncState { memories: read(), deleted: read_tombstones() }
}

/// Merge another device's memories into this one: new ones are added, and
/// anything either device forgot stays forgotten (unless it was saved again
/// afterwards). Returns how many memories were added or removed here.
pub fn merge(remote: SyncState) -> Result<usize> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut local = read();
    let mut tombs = read_tombstones();
    let mut changes = 0;
    for t in remote.deleted {
        match tombs.iter_mut().find(|x| x.key == t.key) {
            Some(x) if x.at >= t.at => {}
            Some(x) => x.at = t.at,
            None => tombs.push(t.clone()),
        }
        let before = local.len();
        local.retain(|m| !(key_of(&m.text) == t.key && m.created <= t.at));
        changes += before - local.len();
    }
    for m in remote.memories {
        let key = key_of(&m.text);
        if tombs.iter().any(|t| t.key == key && t.at >= m.created) || local.iter().any(|l| key_of(&l.text) == key) {
            continue;
        }
        let id = local.iter().map(|x| x.id).max().unwrap_or(0) + 1;
        local.push(Memory { id, ..m });
        changes += 1;
    }
    if changes > 0 || !tombs.is_empty() {
        write(&local)?;
        write_tombstones(&tombs)?;
    }
    Ok(changes)
}

#[cfg(test)]
mod tests {

    #[test]
    fn moving_elsewhere_updates_where_they_live() {
        use super::{Memory, moved_place};
        let list = |texts: &[&str]| texts.iter().map(|t| Memory { text: t.to_string(), ..Default::default() }).collect::<Vec<_>>();
        let brother = list(&["I like dogs", "My brother lives in Oslo"]);
        assert_eq!(moved_place(&brother, "he moved to Bergen last month").as_deref(), Some("My brother lives in Bergen"));
        assert_eq!(moved_place(&list(&["I live in Paris, near the river"]), "I moved to New York in May").as_deref(), Some("I live in New York, near the river"));
        // Moved before: what it says now is what changes.
        let moved = list(&["My brother lives in Bergen (before: My brother lives in Oslo)"]);
        assert_eq!(moved_place(&moved, "he moved to Rome").as_deref(), Some("My brother lives in Rome"));
        // Someone else moved: not the brother's memory.
        assert_eq!(moved_place(&brother, "my sister moved to Rome"), None);
        // No place named.
        assert_eq!(moved_place(&brother, "he moved to a bigger flat"), None);
    }

    #[test]
    fn a_move_keeps_the_old_place_as_the_past() {
        let (_g, dir) = fresh();
        add("My brother lives in Oslo").unwrap();
        let texts = || list().into_iter().map(|m| m.text).collect::<Vec<_>>();
        let said = |words: &str| {
            set_correcting(says_correction(words));
            set_mistake(says_mistake(words));
            add(&correction_in(words).unwrap()).unwrap();
        };
        said("he moved to Bergen last month");
        assert_eq!(texts(), ["My brother lives in Bergen (before: My brother lives in Oslo)"]);
        said("he moved to Rome");
        assert_eq!(texts(), ["My brother lives in Rome (before: My brother lives in Bergen; My brother lives in Oslo)"]);
        // Back where he was: not taken for something already known.
        said("he moved to Oslo again");
        assert_eq!(texts(), ["My brother lives in Oslo (before: My brother lives in Rome; My brother lives in Bergen)"]);
        // A mistake put right: the wrong place goes, the real past stays.
        said("sorry, I got it wrong, my brother lives in Olso");
        set_correcting(false);
        set_mistake(false);
        assert_eq!(texts(), ["my brother lives in Olso (before: My brother lives in Rome; My brother lives in Bergen)"]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn the_model_is_told_what_changed() {
        let (_g, dir) = fresh();
        add("My brother lives in Oslo").unwrap();
        set_correcting(true);
        add("My brother lives in Bergen").unwrap();
        set_correcting(false);
        let told = context_for("where does my brother live").unwrap();
        assert!(told.contains("\"My brother lives in Bergen\" (this changed; before, it was \"My brother lives in Oslo\")"), "{told}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn what_changed_is_kept_as_the_past() {
        use super::{says_mistake, with_past};
        assert!(says_mistake("sorry, I got it wrong: my locker code is 7391") && says_mistake("I meant Mira, not Mara"));
        assert!(!says_mistake("I work at Hooli now") && !says_mistake("sorry, I forgot to say I moved to Rome") && !says_mistake("my favourite colour is green"));
        assert_eq!(with_past("I work at Acme", "I work at Hooli (before: I work at Initech)"), "I work at Acme (before: I work at Hooli; I work at Initech)");
        // Back to what it was: not listed as its own past.
        assert_eq!(with_past("I work at Initech", "I work at Hooli (before: I work at Initech)"), "I work at Initech (before: I work at Hooli)");
        // Too long: the oldest go first.
        let long = format!("x {} (before: {}; oldest)", "a".repeat(140), "b".repeat(140));
        let kept = with_past("x now", &long);
        assert!(kept.chars().count() <= super::MAX_LEN && kept.contains("aaaa") && !kept.contains("oldest"), "{kept}");
    }

    #[test]
    fn a_damaged_memory_file_loses_nothing_that_can_be_read() {
        let (_g, dir) = fresh();
        let good = |t: &str| serde_json::to_string(&serde_json::json!({"id": 1, "text": t, "tags": [], "created": 1})).unwrap();
        // A bad byte (which used to make the whole file read as empty) and a line cut short by a crash.
        let mut body = format!("{}\n{}\n", good("first"), good("second")).into_bytes();
        body.extend(b"{\"id\": 3, \"text\": \"caf\xe9\", \"tags\": [], \"created\": 1}\n{\"id\": 4, \"te");
        std::fs::write(path(), &body).unwrap();
        let texts: Vec<String> = read().into_iter().map(|m| m.text).collect();
        let kept: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.file_name().into_string().unwrap()).filter(|n| n.contains(".damaged-")).collect();
        let copy = kept.first().map(|n| std::fs::read(dir.join(n)).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(texts, ["first", "second", "caf\u{fffd}"]);
        assert_eq!(kept.len(), 1, "{kept:?}");
        assert_eq!(copy.unwrap(), body);
    }

    use super::*;

    #[test]
    fn a_remembered_word_the_user_did_not_say_is_noticed() {
        let known = ["I'm allergic to penicillin".to_string(), "My dog is called Rex".to_string()];
        assert_eq!(from_known(&known, "cold medicine without penicillin", "search for cold medicine").as_deref(), Some("penicillin"));
        assert_eq!(from_known(&known, "cold medicine", "search for cold medicine"), None);
        assert_eq!(from_known(&known, "dog food", "look up dog food"), None, "the user said it");
        assert_eq!(from_known(&known, "https://x.org/?q=Rex", "look that up").as_deref(), Some("rex"));
    }
    #[test]
    fn what_it_learns_can_be_replaced_taken_back_and_reviewed() {
        let (_g, dir) = fresh();
        let new = |text: &str, tag: &str, replaces| NewMemory { text: text.into(), quote: format!("well, {text}"), tags: vec![tag.into(), "made-up".into()], replaces, chat: 0 };
        let job = add("I work at Initech").unwrap();
        let made = learn(vec![new("I work at Hooli", "work", Some(job.id)), new("I want to learn the guitar", "plans", None), new("I want to learn the guitar!", "plans", None)]).unwrap();
        assert_eq!(made.len(), 2, "the repeat is left out");
        assert_eq!(made[0].tags, ["work"], "only tags from the list");
        assert!(list().iter().all(|m| m.text != "I work at Initech"));
        assert!(said_on(&Memory { created: 1_766_016_000, tags: vec!["plans".into()], ..Default::default() }).ends_with("2025-12-18"));
        assert_eq!(mark_reviewed().unwrap(), 2);
        assert_eq!(undo().unwrap().len(), 2);
        assert_eq!(list().iter().map(|m| m.text.as_str()).collect::<Vec<_>>(), ["I work at Initech"], "what was replaced is back");
        assert!(learn(vec![new("I want to learn the guitar", "plans", None)]).unwrap().is_empty(), "not learned again after being taken back");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_tag_narrows_the_search_but_does_not_hide() {
        let (_g, dir) = fresh();
        let tagged = |text: &str, tag: &str| set_meta(add(text).unwrap().id, vec![tag.into()], String::new()).unwrap();
        tagged("A game about a lighthouse keeper", "ideas");
        tagged("I play a game called Combat Master", "hobbies");
        tagged("Penicillin gives me a rash", "other");
        let find = |q: &str| super::find(q, 9).into_iter().map(|m| m.text).collect::<Vec<_>>();
        assert_eq!(find("ideas game"), ["A game about a lighthouse keeper"]);
        assert_eq!(find("interests").len(), 1);
        assert_eq!(find("health penicillin"), ["Penicillin gives me a rash"], "filed wrongly, found anyway");
        assert_eq!(find("game").len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    static ENV: Mutex<()> = Mutex::new(());

    fn fresh() -> (std::sync::MutexGuard<'static, ()>, PathBuf) {
        let guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        // A folder of its own each time (a clock read twice in a row can give the same number).
        static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!("ojp-mem-{}-{}", std::process::id(), NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&dir).unwrap();
        unsafe { std::env::set_var("OJP_MEMORY_FILE", dir.join("memory.jsonl")) };
        (guard, dir)
    }

    #[test]
    fn a_correction_replaces_what_it_corrects() {
        let (_g, dir) = fresh();
        let texts = || list().into_iter().map(|m| m.text).collect::<Vec<_>>();
        // A number swapped: a correction, said so or not.
        set_correcting(false);
        add("User's locker code is 7319").unwrap();
        add("User's locker code is 7391").unwrap();
        assert_eq!(take_replaced().as_deref(), Some("User's locker code is 7319"));
        // A name swapped only counts when the user says it's a correction.
        add("User likes dogs").unwrap();
        add("User likes cats").unwrap();
        assert_eq!(take_replaced(), None);
        set_correcting(says_correction("I made a mistake, my sister is called Mira"));
        set_mistake(says_mistake("I made a mistake, my sister is called Mira"));
        add("User's sister is called Mara").unwrap();
        add("User's sister is called Mira").unwrap();
        set_correcting(false);
        set_mistake(false);
        let now = texts();
        // Not said to be a mistake: the old code is kept as what it used to be.
        assert!(now.contains(&"User's locker code is 7391 (before: User's locker code is 7319)".to_string()), "{now:?}");
        assert!(now.iter().any(|t| t.contains("dogs")) && now.iter().any(|t| t.contains("cats")), "{now:?}");
        assert!(now.iter().any(|t| t.contains("Mira")) && !now.iter().any(|t| t.contains("Mara")), "{now:?}");
        // /undo brings back what was corrected.
        undo().unwrap();
        assert!(texts().iter().any(|t| t.contains("Mara")), "{:?}", texts());
        // More about a thing is no correction: "Mara lives in Oslo" keeps "called Mara".
        assert!(!corrects("User's sister is called Mara", "User's sister Mara lives in Oslo", true));
        assert!(!corrects("User's flight is at 7am", "User's train is at 9am", false));
        assert!(!corrects("Ana's birthday is March 3", "Ben's birthday is March 3", false));
        // In a memory of several sentences, only the one corrected changes.
        let joined = vec![Memory { id: 9, text: "User works from home on Mondays. User's boss is Ann".into(), ..Default::default() }];
        assert_eq!(corrected(&joined, "User works from home on Tuesdays", true).map(|(_, s)| s).as_deref(), Some("User works from home on Mondays"));
        assert!(says_correction("I don't work from home on mondays anymore") && !says_correction("remember my birthday is in june"));
        // Found in the user's own words, when the model didn't save it.
        add("User's locker code is 7391").unwrap();
        assert_eq!(correction_in("sorry, I got it wrong: my locker code is 7319").as_deref(), Some("my locker code is 7319"));
        assert_eq!(correction_in("my locker code is 7319"), None);
        // Said as "not this anymore, that now": the value of the same kind is swapped in.
        add("User works from home on Mondays").unwrap();
        assert_eq!(correction_in("I don't work from home on mondays anymore, it's tuesdays now").as_deref(), Some("User works from home on Tuesdays"));
        assert_eq!(correction_in("I don't work from home anymore"), None);
        add("dentist appointment on March 3").unwrap();
        assert_eq!(correction_in("sorry, it's on march 5").as_deref(), Some("dentist appointment on March 5"));
        assert_eq!(correction_in("sorry, what did I say?"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn merging_adds_new_and_forgetting_sticks() {
        let (_g, dir) = fresh();
        add("My sister is called Mia").unwrap();
        add("I work at Initech").unwrap();
        // Another device knows one of these, plus something new.
        let other = SyncState {
            memories: vec![
                Memory { id: 7, created: 100, text: "I work at Initech".into(), summary: String::new(), tags: vec![], ..Default::default() },
                Memory { id: 8, created: 101, text: "My cat is called Biscuit".into(), summary: String::new(), tags: vec!["pets".into()], ..Default::default() },
            ],
            deleted: vec![],
        };
        assert_eq!(merge(other.clone()).unwrap(), 1, "only the new one is added");
        assert_eq!(list().len(), 3);
        assert_eq!(merge(other).unwrap(), 0, "merging twice changes nothing");
        // Forget here; the other device still has it, and merging must not bring it back.
        forget("sister").unwrap();
        let theirs = SyncState { memories: vec![Memory { id: 1, created: 5, text: "my sister is called mia".into(), summary: String::new(), tags: vec![], ..Default::default() }], deleted: vec![] };
        assert_eq!(merge(theirs).unwrap(), 0);
        assert!(list().iter().all(|m| !m.text.contains("sister")));
        // And a forget made elsewhere removes it here.
        let forgot = SyncState { memories: vec![], deleted: vec![Tombstone { key: key_of("My cat is called Biscuit"), at: u64::MAX / 2 }] };
        assert_eq!(merge(forgot).unwrap(), 1);
        assert!(list().iter().all(|m| !m.text.contains("Biscuit")));
        std::fs::remove_dir_all(dir).ok();
    }

    #[test]
    fn saves_lists_and_does_not_duplicate() {
        let (_g, dir) = fresh();
        let a = add("My sister is called Mia.").unwrap();
        assert_eq!(a.id, 1);
        assert_eq!(a.text, "My sister is called Mia");
        let again = add("my sister is called MIA").unwrap();
        assert_eq!(again.id, 1, "same fact twice is one memory");
        let b = add("I work at Initech on Tuesdays").unwrap();
        assert_eq!(b.id, 2);
        assert_eq!(list().len(), 2);
        assert!(add("hi").is_err() && add(&"x ".repeat(200)).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(dir.join("memory.jsonl")).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "private to the user");
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn search_ranks_by_relevance() {
        let (_g, dir) = fresh();
        for t in ["My sister is called Mia", "I work at Initech on Tuesdays", "I am allergic to peanuts", "My dentist appointment is on Friday"] {
            add(t).unwrap();
        }
        assert_eq!(search("What's my sister's name?", 3)[0].1.text, "My sister is called Mia");
        assert_eq!(search("where do I work", 3)[0].1.text, "I work at Initech on Tuesdays");
        assert_eq!(search("peanut allergy?", 3)[0].1.text, "I am allergic to peanuts");
        assert!(search("quantum chromodynamics", 3).is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn small_memories_are_all_given_to_the_model() {
        let (_g, dir) = fresh();
        assert!(context_for("anything").is_none());
        add("I love green tea").unwrap();
        add("My sister is called Mia").unwrap();
        let c = context_for("What do I like to drink?").unwrap();
        assert!(c.contains("green tea") && c.contains("Mia"), "{c}");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn large_memories_give_the_relevant_ones_and_the_newest() {
        let (_g, dir) = fresh();
        for i in 0..30 {
            add(&format!("fact number {i} about topic{i}")).unwrap();
        }
        add("My sister is called Mia").unwrap();
        for i in 30..40 {
            add(&format!("fact number {i} about topic{i}")).unwrap();
        }
        let c = context_for("what is my sister called").unwrap();
        assert!(c.contains("Mia"), "relevant one is included: {c}");
        assert!(c.contains("topic39"), "newest is included: {c}");
        assert!(c.lines().count() < 14, "stays short: {}", c.lines().count());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn forgetting_is_exact_and_limited() {
        let (_g, dir) = fresh();
        add("My sister is called Mia").unwrap();
        add("I work at Initech").unwrap();
        add("My brother is called Leo").unwrap();
        assert_eq!(forget_matches("#2").unwrap()[0].text, "I work at Initech");
        assert!(forget_matches("#9").is_err());
        let gone = forget("sister Mia").unwrap();
        assert_eq!(gone.len(), 1);
        assert_eq!(list().len(), 2);
        assert!(forget("zebra").is_err());
        // an over-broad word cannot wipe everything
        for i in 0..7 {
            add(&format!("note {i} called thing{i}")).unwrap();
        }
        assert!(forget("called").unwrap_err().to_string().contains("matches"));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn similar_words_share_one_tag() {
        let (_g, dir) = fresh();
        assert_eq!(tag_for_word("baking").as_deref(), Some("cooking"));
        assert_eq!(tag_for_word("Recipes").as_deref(), Some("cooking"));
        assert_eq!(tag_for_word("dinner").as_deref(), Some("cooking"));
        assert_eq!(tag_for_word("appointments").as_deref(), Some("schedule"));
        assert_eq!(tag_for_word("zebra"), None);
        assert!(auto_tags("I love baking sourdough bread").contains(&"cooking".to_string()));
        assert_eq!(auto_tags("My sister is called Mia"), vec!["people"]);
        assert_eq!(auto_tags("The sky is blue"), vec![OTHER]);
        assert!(auto_tags("My dentist appointment is on Friday").contains(&"schedule".to_string()));
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn memories_are_filed_and_found_by_tag() {
        let (_g, dir) = fresh();
        let m = add("I make pasta for dinner on Sundays").unwrap();
        assert!(m.tags.contains(&"cooking".to_string()), "{:?}", m.tags);
        add("My sister is called Mia").unwrap();
        // The question shares no word with the memory, only the tag.
        let found = search("any baking tips for me?", 3);
        assert_eq!(found[0].1.text, "I make pasta for dinner on Sundays");
        assert_eq!(with_tag("cooking").len(), 1);
        assert_eq!(with_tag("people").len(), 1);
        let counts = tag_counts();
        assert_eq!(counts.iter().find(|(t, _)| t == "cooking").unwrap().1, 1);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn long_memories_get_a_short_gist() {
        let (_g, dir) = fresh();
        let long = "My daughter has a recital at the community hall on the fifteenth of March, and I promised to bring her cello and a thermos of tea before it starts.";
        let m = add(long).unwrap();
        assert!(m.summary.chars().count() <= 91 && m.summary.starts_with("My daughter has a recital"), "{}", m.summary);
        assert_eq!(m.gist(), m.summary);
        let short = add("I love green tea").unwrap();
        assert_eq!(short.gist(), "I love green tea");
        // The context for the model carries the gist, not the long text.
        let c = context_for("recital").unwrap();
        assert!(c.contains("My daughter has a recital") && !c.contains("thermos"), "{c}");
        // The model (or the user) can refine the filing afterwards.
        set_meta(m.id, vec!["people".into(), "schedule".into()], "Daughter's cello recital, 15 March".into()).unwrap();
        assert_eq!(list().iter().find(|x| x.id == m.id).unwrap().gist(), "Daughter's cello recital, 15 March");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn users_can_add_tags_but_not_silly_ones() {
        let (_g, dir) = fresh();
        add_vocabulary("gardening", &["plants".into(), "Flowers".into()]).unwrap();
        assert_eq!(tag_for_word("flower").as_deref(), Some("gardening"));
        assert!(auto_tags("I water my plants every morning").contains(&"gardening".to_string()));
        add_vocabulary("cooking", &["grilling".into()]).unwrap();
        assert_eq!(tag_for_word("grilling").as_deref(), Some("cooking"));
        assert!(add_vocabulary("two words", &[]).is_err() && add_vocabulary("", &[]).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn what_only_mattered_then_is_not_kept() {
        for t in ["Phone brightness is set to 0%", "The user asked to set the brightness to minimum", "User wants wifi turned off", "I set my volume to 40", "I'm cooking pasta right now", "Brightness is 50%"] {
            assert!(fleeting(t), "{t}");
        }
        for t in ["I prefer the brightness on automatic", "My cat Biscuit is 4 years old", "I work at Hooli", "My trip ends March 10", "I always mute my phone at night", "I currently live in Oslo", "I'm allergic to penicillin"] {
            assert!(!fleeting(t), "{t}");
        }
    }

    #[test]
    fn one_conversation_about_one_thing_is_one_memory() {
        let (_g, dir) = fresh();
        set_chat(7);
        let a = add("My trip to Rome ends March 10").unwrap();
        let b = add("My trip budget is 900 euros").unwrap();
        let c = add("I'm allergic to penicillin").unwrap();
        set_chat(8);
        let d = add("My trip to Oslo is in May").unwrap();
        set_chat(0);
        assert_eq!(a.id, b.id, "the same trip, the same conversation");
        assert_eq!(b.text, "My trip to Rome ends March 10. My trip budget is 900 euros");
        assert_ne!(c.id, a.id, "something else");
        assert_ne!(d.id, a.id, "another conversation");
        assert_eq!(list().len(), 3);
        assert_eq!(add("My trip budget is 900 euros").unwrap().id, a.id, "said again: nothing new");
        // Other devices drop the old version; /undo brings it back.
        assert!(read_tombstones().iter().any(|t| t.key == key_of("My trip to Rome ends March 10")));
        let gone = undo().unwrap();
        assert_eq!(gone, ["My trip to Oslo is in May"]);
        undo().unwrap();
        undo().unwrap();
        let texts: Vec<String> = list().into_iter().map(|m| m.text).collect();
        assert_eq!(texts, ["My trip to Rome ends March 10"]);
        assert!(!read_tombstones().iter().any(|t| t.key == key_of("My trip to Rome ends March 10")));
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn what_it_learns_in_one_conversation_goes_together() {
        let (_g, dir) = fresh();
        let new = |text: &str, chat| NewMemory { text: text.into(), quote: text.into(), tags: vec!["pets".into()], replaces: None, chat };
        learn(vec![new("My cat is called Biscuit", 3)]).unwrap();
        let made = learn(vec![new("My cat Biscuit is 4 years old", 3), new("Phone brightness is set to 0%", 3), new("My cat Biscuit hates the vacuum", 4)]).unwrap();
        let texts: Vec<String> = list().into_iter().map(|m| m.text).collect();
        assert_eq!(texts, ["My cat is called Biscuit. My cat Biscuit is 4 years old", "My cat Biscuit hates the vacuum"]);
        assert_eq!(made.len(), 2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_clean_up_can_be_taken_back() {
        let (_g, dir) = fresh();
        let at = |text: &str, created, chat| Memory { id: 0, created, text: text.into(), chat, ..Default::default() };
        let all = [at("My trip ends March 10", 1000, 0), at("My trip budget is 900 euros", 1500, 0), at("I like jazz", 9000, 0), at("Brightness 0%", 20_000, 5), at("I have a dog", 30_000, 5)];
        write(&all.iter().enumerate().map(|(i, m)| Memory { id: i as u64 + 1, ..m.clone() }).collect::<Vec<_>>()).unwrap();
        let groups: Vec<Vec<u64>> = conversations().iter().map(|g| g.iter().map(|m| m.id).collect()).collect();
        assert_eq!(groups, [vec![1, 2], vec![3], vec![4, 5]]);
        let plan = Tidy { drop: vec![4], merge: vec![(vec![1, 2], "My trip ends March 10 and my budget is 900 euros".into())] };
        assert_eq!(apply_tidy(&plan).unwrap(), (5, 3));
        let texts: Vec<String> = list().into_iter().map(|m| m.text).collect();
        assert_eq!(texts, ["My trip ends March 10 and my budget is 900 euros", "I like jazz", "I have a dog"]);
        add("My sister is called Mia").unwrap();
        assert_eq!(untidy().unwrap(), 6, "what was saved since stays");
        let texts: Vec<String> = list().into_iter().map(|m| m.text).collect();
        assert_eq!(texts[..5], ["My trip ends March 10", "My trip budget is 900 euros", "I like jazz", "Brightness 0%", "I have a dog"]);
        assert!(untidy().is_err());
        let _ = std::fs::remove_dir_all(dir);
    }
}
