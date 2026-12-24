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
}

/// Something the assistant wants to remember by itself.
#[derive(Debug, Clone, PartialEq)]
pub struct NewMemory {
    pub text: String,
    pub quote: String,
    pub tags: Vec<String>,
    /// The memory that is no longer true because of it.
    pub replaces: Option<u64>,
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

/// Save a memory. Saying the same thing again does not add it twice.
pub fn add(text: &str) -> Result<Memory> {
    let text = clean(text)?;
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let key = terms(&text);
    if let Some(existing) = list.iter().find(|m| m.text.eq_ignore_ascii_case(&text) || (terms(&m.text) == key && !key.is_empty())) {
        return Ok(existing.clone());
    }
    let id = list.iter().map(|m| m.id).max().unwrap_or(0) + 1;
    let (tags, summary) = (auto_tags(&text), auto_summary(&text));
    let memory = Memory { id, created: now(), text, summary, tags, ..Default::default() };
    list.push(memory.clone());
    write(&list)?;
    Ok(memory)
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
            let w: HashSet<String> = terms(&m.text).into_iter().collect();
            !words.is_empty() && words.intersection(&w).count() * 10 >= words.union(&w).count() * 8
        };
        if list.iter().any(known) || tombs.iter().any(|t| t.key == key_of(&text)) {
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
        let memory = Memory { id, created, summary: auto_summary(&text), text, tags, auto: true, quote: clip_quote(&n.quote), reviewed: false, was };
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
        kept.extend(m.was.as_deref().cloned());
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
    let lines: Vec<String> = chosen.iter().map(|m| format!("- The user told you{}: \"{}\"", said_on(m), m.gist())).collect();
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
        let new = |text: &str, tag: &str, replaces| NewMemory { text: text.into(), quote: format!("well, {text}"), tags: vec![tag.into(), "made-up".into()], replaces };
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

    use std::time::Instant;

    static ENV: Mutex<()> = Mutex::new(());

    fn fresh() -> (std::sync::MutexGuard<'static, ()>, PathBuf) {
        let guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojp-mem-{}-{}", std::process::id(), Instant::now().elapsed().as_nanos()));
        std::fs::create_dir_all(&dir).unwrap();
        unsafe { std::env::set_var("OJP_MEMORY_FILE", dir.join("memory.jsonl")) };
        (guard, dir)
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
}
