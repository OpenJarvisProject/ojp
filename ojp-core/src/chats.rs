//! Saved chats: one JSON file per chat in `<data dir>/chats/`. With ojpd running, its store is the one
//! every device sees (the app on the computer shares the folder; paired phones reach it over the
//! encrypted link); a phone keeps only what it said while it couldn't reach ojpd, until it hands that over.
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StoredMessage {
    pub from_user: bool,
    pub text: String,
    /// The small grey line under a reply (route, timing).
    #[serde(default)]
    pub meta: String,
    /// When it was said (Unix seconds); 0 in chats kept before this was.
    #[serde(default, skip_serializing_if = "no_time")]
    pub at: u64,
}

fn no_time(n: &u64) -> bool {
    *n == 0
}

impl StoredMessage {
    /// Said just now.
    pub fn new(from_user: bool, text: impl Into<String>, meta: impl Into<String>) -> StoredMessage {
        StoredMessage { from_user, text: text.into(), meta: meta.into(), at: crate::reminders::now() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StoredChat {
    pub id: String,
    pub title: String,
    /// Unix seconds of the last change; the chat list is sorted by this.
    pub updated: u64,
    pub messages: Vec<StoredMessage>,
    /// The user chose the title, so it isn't rebuilt from the first message.
    #[serde(default)]
    pub renamed: bool,
    /// The model's summary of the first `summary_covers` messages, once the chat was compacted (`/compact`,
    /// or by itself when it grew too long): the assistant goes on from the summary and the messages after.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero")]
    pub summary_covers: usize,
    /// Out of the chat list (still kept, and found under Archived).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub archived: bool,
    /// The user's own labels, to sort chats by ("work", "trip").
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// A line of the chat list.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatInfo {
    pub id: String,
    pub title: String,
    pub updated: u64,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub archived: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
}

/// Tags as typed ("Work, #trip,  work"): trimmed, without a leading #, each once (whatever the case), a few
/// short ones.
pub fn clean_tags<S: AsRef<str>>(typed: &[S]) -> Vec<String> {
    let mut tags: Vec<String> = Vec::new();
    for t in typed.iter().flat_map(|t| t.as_ref().split(',')) {
        let t: String = t.trim().trim_start_matches('#').trim().chars().take(24).collect();
        if !t.is_empty() && !tags.iter().any(|k| k.eq_ignore_ascii_case(&t)) && tags.len() < 8 {
            tags.push(t);
        }
    }
    tags
}

/// Changes to the store are read-change-write: one at a time, for every connection of this process.
static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl StoredChat {
    pub fn new() -> StoredChat {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        // The time, and something random so chats started on two devices in the same millisecond differ.
        let mut r = [0u8; 3];
        let _ = getrandom::fill(&mut r);
        let id = format!("{}{:02x}{:02x}{:02x}", now.as_millis(), r[0], r[1], r[2]);
        StoredChat { id, title: String::new(), updated: now.as_secs(), messages: Vec::new(), renamed: false, summary: None, summary_covers: 0, archived: false, tags: Vec::new() }
    }

    /// Title from the first user message, shortened at a word boundary.
    pub fn refresh_title(&mut self) {
        if self.renamed {
            return;
        }
        let Some(first) = self.messages.iter().find(|m| m.from_user) else { return };
        let line = first.text.lines().next().unwrap_or_default().trim();
        self.title = if line.chars().count() <= 40 {
            line.to_string()
        } else {
            let cut: String = line.chars().take(40).collect();
            let cut = cut.rsplit_once(' ').map_or(cut.as_str(), |(head, _)| head).to_string();
            format!("{cut}…")
        };
    }

    /// The whole chat as plain text (with the grey line under each reply: tools used, timing), for pasting elsewhere.
    pub fn transcript(&self, assistant: &str) -> String {
        let mut out = format!("{}\n", if self.title.is_empty() { "Chat" } else { &self.title });
        for m in &self.messages {
            out.push_str(&format!("\n{}: {}\n", if m.from_user { "You" } else { assistant }, m.text.trim()));
            if !m.meta.is_empty() {
                out.push_str(&format!("({})\n", m.meta));
            }
        }
        out
    }

    pub fn touch(&mut self) {
        self.updated = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    }
}

impl Default for StoredChat {
    fn default() -> Self {
        StoredChat::new()
    }
}

#[derive(Clone)]
pub struct ChatStore {
    dir: PathBuf,
    /// Unsent messages, one per chat (`new` for a chat that has no messages yet): `<data dir>/drafts.json`.
    drafts: PathBuf,
}

impl ChatStore {
    pub fn new(data_dir: &std::path::Path) -> ChatStore {
        ChatStore { dir: data_dir.join("chats"), drafts: data_dir.join("drafts.json") }
    }

    fn path(&self, id: &str) -> PathBuf {
        // Ids are generated digits; strip anything else so a crafted id can
        // never point outside the chats directory.
        let safe: String = id.chars().filter(char::is_ascii_alphanumeric).collect();
        self.dir.join(format!("{safe}.json"))
    }

    /// The chat list, newest first.
    pub fn infos(&self) -> Vec<ChatInfo> {
        self.list().into_iter().map(|c| ChatInfo { id: c.id, title: c.title, updated: c.updated, archived: c.archived, tags: c.tags }).collect()
    }

    /// Add messages to chat `id` (a new chat when there is none, or it was deleted meanwhile, perhaps on
    /// another device); returns the chat as saved.
    pub fn append(&self, id: Option<&str>, messages: Vec<StoredMessage>) -> Result<StoredChat> {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut chat = id.and_then(|id| self.load(id).ok()).unwrap_or_default();
        chat.messages.extend(messages);
        chat.refresh_title();
        chat.touch();
        self.save(&chat)?;
        Ok(chat)
    }

    /// Keep a chat another device made while it couldn't reach this one; returns the id it is kept under.
    /// One that continues a chat kept here (the same id, starting with the same messages) replaces it;
    /// one whose id is taken by a different chat (both went on separately) is kept as a new chat.
    pub fn import(&self, mut chat: StoredChat) -> Result<String> {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if chat.messages.is_empty() {
            anyhow::bail!("an empty chat");
        }
        chat.id = chat.id.chars().filter(char::is_ascii_alphanumeric).take(40).collect();
        chat.title = chat.title.chars().take(80).collect();
        if let Ok(here) = self.load(&chat.id)
            && !(chat.messages.len() >= here.messages.len() && chat.messages[..here.messages.len()] == here.messages[..])
        {
            if here.messages.len() > chat.messages.len() && here.messages[..chat.messages.len()] == chat.messages[..] {
                return Ok(here.id); // nothing new in it
            }
            chat.id = StoredChat::new().id;
        }
        if chat.id.is_empty() {
            chat.id = StoredChat::new().id;
        }
        self.save(&chat)?;
        Ok(chat.id)
    }

    /// All saved chats, most recently updated first. Unreadable files are
    /// skipped rather than failing the whole list.
    pub fn list(&self) -> Vec<StoredChat> {
        let Ok(entries) = std::fs::read_dir(&self.dir) else { return Vec::new() };
        let mut chats: Vec<StoredChat> = entries
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| serde_json::from_slice(&std::fs::read(e.path()).ok()?).ok())
            .collect();
        chats.sort_by(|a, b| b.updated.cmp(&a.updated).then(b.id.cmp(&a.id)));
        chats
    }

    pub fn load(&self, id: &str) -> Result<StoredChat> {
        if !id.chars().any(|c| c.is_ascii_alphanumeric()) {
            anyhow::bail!("no such chat");
        }
        let path = self.path(id);
        serde_json::from_slice(&std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?)
            .with_context(|| format!("parsing {}", path.display()))
    }

    /// Save atomically (write a temp file, then rename), so a crash mid-write
    /// never leaves a corrupt chat. Chats with no messages aren't saved.
    pub fn save(&self, chat: &StoredChat) -> Result<()> {
        if chat.messages.is_empty() {
            return Ok(());
        }
        crate::storage::write_atomic(&self.path(&chat.id), &serde_json::to_vec_pretty(chat)?)
    }

    fn read_drafts(&self) -> std::collections::BTreeMap<String, String> {
        crate::storage::load_json(&self.drafts)
    }

    /// The unsent message typed in chat `key` (`new` for a chat with no messages), or "".
    pub fn draft(&self, key: &str) -> String {
        self.read_drafts().remove(key).unwrap_or_default()
    }

    /// Remember (or, when empty, forget) the unsent message of chat `key`.
    pub fn set_draft(&self, key: &str, text: &str) -> Result<()> {
        let mut drafts = self.read_drafts();
        if text.is_empty() {
            if drafts.remove(key).is_none() {
                return Ok(());
            }
        } else {
            drafts.insert(key.to_string(), text.chars().take(20_000).collect());
        }
        crate::storage::write_atomic(&self.drafts, &serde_json::to_vec(&drafts)?)
    }

    /// Give a saved chat a title of the user's choosing (an empty one goes back to the automatic title).
    pub fn rename(&self, id: &str, title: &str) -> Result<()> {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut chat = self.load(id)?;
        let title = title.trim();
        if title.is_empty() {
            chat.renamed = false;
            chat.refresh_title();
        } else {
            chat.renamed = true;
            chat.title = title.chars().take(80).collect();
        }
        self.save(&chat)
    }

    /// Archive a chat (or bring it back) and set its tags. Its place in the list (by last change) stays.
    pub fn organize(&self, id: &str, archived: bool, tags: &[String]) -> Result<()> {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let mut chat = self.load(id)?;
        chat.archived = archived;
        chat.tags = clean_tags(tags);
        self.save(&chat)
    }

    pub fn delete(&self, id: &str) -> Result<()> {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let path = self.path(id);
        if path.exists() {
            std::fs::remove_file(path)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn devices_add_to_one_chat_and_hand_over_offline_ones() {
        let dir = std::env::temp_dir().join(format!("ojp-chats-sync-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::new(&dir);
        let m = |u: bool, t: &str| StoredMessage::new(u, t, "");
        let a = store.append(None, vec![m(true, "hello there")]).unwrap();
        let a = store.append(Some(&a.id), vec![m(false, "hi")]).unwrap();
        assert_eq!((a.messages.len(), a.title.as_str()), (2, "hello there"));
        assert_ne!(StoredChat::new().id, StoredChat::new().id);
        // A deleted chat isn't brought back by a device still in it: that becomes a new chat.
        store.delete(&a.id).unwrap();
        let b = store.append(Some(&a.id), vec![m(true, "more")]).unwrap();
        assert_ne!(b.id, a.id);
        // The phone went on with chat b while away: its longer copy replaces it.
        let mut away = b.clone();
        away.messages.push(m(false, "said offline"));
        assert_eq!(store.import(away.clone()).unwrap(), b.id);
        assert_eq!(store.load(&b.id).unwrap().messages.len(), 2);
        // An old copy changes nothing; one that went another way is kept beside it.
        assert_eq!(store.import(b.clone()).unwrap(), b.id);
        let mut other = b.clone();
        other.messages.push(m(false, "a different reply"));
        let kept = store.import(other).unwrap();
        assert_ne!(kept, b.id);
        assert_eq!(store.load(&b.id).unwrap().messages[1].text, "said offline");
        // Nothing outside the folder, whatever the id.
        let mut evil = b.clone();
        evil.id = "../../x".into();
        evil.messages = vec![m(true, "x")];
        let id = store.import(evil).unwrap();
        assert!(dir.join("chats").join(format!("{id}.json")).exists());
        assert!(store.load("../").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn chats_are_archived_and_tagged_without_losing_them() {
        let dir = std::env::temp_dir().join(format!("ojp-chats-organize-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::new(&dir);
        let a = store.append(None, vec![StoredMessage::new(true, "plan the trip", "")]).unwrap();
        let before = store.load(&a.id).unwrap().updated;
        store.organize(&a.id, true, &["Trip, #work".to_string(), " trip ".to_string(), "".to_string()]).unwrap();
        let info = store.infos().into_iter().find(|c| c.id == a.id).unwrap();
        assert!(info.archived);
        assert_eq!(info.tags, ["Trip", "work"]);
        let kept = store.load(&a.id).unwrap();
        assert_eq!((kept.messages.len(), kept.updated), (1, before));
        store.organize(&a.id, false, &[]).unwrap();
        let back = store.load(&a.id).unwrap();
        assert!(!back.archived && back.tags.is_empty());
        // Chats kept before this read as they were; untouched ones are saved as before.
        let old: StoredChat = serde_json::from_str(r#"{"id":"1","title":"t","updated":1,"messages":[]}"#).unwrap();
        assert!(!old.archived && old.tags.is_empty());
        assert!(!serde_json::to_string(&old).unwrap().contains("tags"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn transcript_has_every_message_and_its_grey_line() {
        let mut c = StoredChat::new();
        c.title = "Wi-Fi".into();
        c.messages.push(StoredMessage::new(true, "hi", ""));
        c.messages.push(StoredMessage::new(false, "hello", "tool: x · 2 s"));
        assert_eq!(c.transcript("Jarvis"), "Wi-Fi\n\nYou: hi\n\nJarvis: hello\n(tool: x · 2 s)\n");
    }

    use super::*;

    fn msg(from_user: bool, text: &str) -> StoredMessage {
        StoredMessage::new(from_user, text, "")
    }

    #[test]
    fn save_list_load_delete_roundtrip() {
        let dir = std::env::temp_dir().join("ojp-chats-test");
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::new(&dir);
        let mut a = StoredChat { id: "1".into(), updated: 10, ..StoredChat::new() };
        a.messages = vec![msg(true, "When was the Roman Empire founded?"), msg(false, "27 BC.")];
        a.refresh_title();
        let mut b = StoredChat { id: "2".into(), updated: 20, ..StoredChat::new() };
        b.messages = vec![msg(true, "hi")];
        store.save(&a).unwrap();
        store.save(&b).unwrap();
        store.save(&StoredChat { id: "3".into(), ..StoredChat::new() }).unwrap(); // empty: not saved
        let ids: Vec<_> = store.list().into_iter().map(|c| c.id).collect();
        assert_eq!(ids, ["2", "1"]);
        assert_eq!(store.load("1").unwrap(), a);
        store.delete("1").unwrap();
        assert_eq!(store.list().len(), 1);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn title_is_shortened_at_a_word() {
        let mut c = StoredChat::new();
        c.messages = vec![msg(true, "Please explain in detail how photosynthesis works in desert plants")];
        c.refresh_title();
        assert_eq!(c.title, "Please explain in detail how…");
    }

    #[test]
    fn ids_cannot_escape_the_directory() {
        let store = ChatStore::new(std::path::Path::new("/data"));
        assert_eq!(store.path("../../etc/passwd"), std::path::Path::new("/data/chats/etcpasswd.json"));
    }

    #[test]
    fn a_renamed_chat_keeps_its_title() {
        let dir = std::env::temp_dir().join("ojp-chats-rename-test");
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::new(&dir);
        let mut chat = StoredChat { id: "7".into(), ..StoredChat::new() };
        chat.messages.push(msg(true, "first words"));
        chat.refresh_title();
        store.save(&chat).unwrap();
        assert_eq!(store.load("7").unwrap().title, "first words");
        store.rename("7", "  Holiday plans ").unwrap();
        let mut loaded = store.load("7").unwrap();
        assert_eq!(loaded.title, "Holiday plans");
        loaded.messages.push(msg(true, "another"));
        loaded.refresh_title();
        assert_eq!(loaded.title, "Holiday plans", "a later message must not overwrite a chosen title");
        store.rename("7", "").unwrap();
        assert_eq!(store.load("7").unwrap().title, "first words");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unsent_messages_are_kept_per_chat() {
        let dir = std::env::temp_dir().join("ojp-drafts-test");
        let _ = std::fs::remove_dir_all(&dir);
        let store = ChatStore::new(&dir);
        assert_eq!(store.draft("new"), "");
        store.set_draft("new", "half a thought").unwrap();
        store.set_draft("123", "another one").unwrap();
        assert_eq!(store.draft("new"), "half a thought");
        assert_eq!(ChatStore::new(&dir).draft("123"), "another one", "survives a restart");
        store.set_draft("new", "").unwrap();
        assert_eq!(store.draft("new"), "");
        assert_eq!(store.draft("123"), "another one");
        assert!(store.list().is_empty(), "drafts are not chats");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
