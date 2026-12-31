//! The user's todo list: one small JSON file, `<data>/ojp/todo.json`. Items keep their number for life,
//! so "check off 3" means the same item however the list changed in between.
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Item {
    pub id: u64,
    pub text: String,
    #[serde(default)]
    pub done: bool,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct List {
    /// The number the next item gets (never reused).
    next: u64,
    items: Vec<Item>,
}

static LOCK: Mutex<()> = Mutex::new(());

fn path() -> PathBuf {
    std::env::var_os("OJP_TODO_FILE").map(PathBuf::from).unwrap_or_else(|| crate::tools::data_dir().join("todo.json"))
}

fn load(path: &Path) -> Result<List> {
    match std::fs::read_to_string(path) {
        // A broken file is an error, not an empty list: saving over it would lose the user's items.
        Ok(t) => serde_json::from_str(&t).with_context(|| format!("{} is damaged", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(List { next: 1, items: Vec::new() }),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

fn save(path: &Path, list: &List) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_vec_pretty(list)?)?;
    std::fs::rename(tmp, path).context("saving the todo list")
}

/// The one item `which` means: its number ("3", "#3"), its exact text, or words only it contains.
fn pick(items: &[Item], which: &str) -> Result<usize> {
    let which = which.trim();
    // "1. renew passport", as the list shows it: item 1, if that is what it says.
    if let Some((n, rest)) = which.split_once(['.', ')']) && let Ok(id) = n.trim().trim_start_matches('#').parse::<u64>() {
        let rest = rest.trim().to_lowercase();
        if let Some(i) = items.iter().position(|i| i.id == id && (rest.is_empty() || i.text.to_lowercase().contains(&rest) || rest.contains(&i.text.to_lowercase()))) {
            return Ok(i);
        }
    }
    if let Ok(id) = which.trim_start_matches('#').parse::<u64>() {
        return items.iter().position(|i| i.id == id).with_context(|| format!("there is no item {id} on the todo list"));
    }
    let want = which.to_lowercase();
    if want.is_empty() {
        bail!("which item? give its number or words from it");
    }
    if let Some(i) = items.iter().position(|i| i.text.to_lowercase() == want) {
        return Ok(i);
    }
    let hits: Vec<usize> = (0..items.len()).filter(|&i| want.split_whitespace().all(|w| items[i].text.to_lowercase().contains(w))).collect();
    match hits[..] {
        [one] => Ok(one),
        [] => bail!("nothing on the todo list matches {which:?}"),
        _ => bail!("several items match {which:?}; use the number: {}", hits.iter().map(|&i| format!("{}. {}", items[i].id, items[i].text)).collect::<Vec<_>>().join("; ")),
    }
}

fn change<T>(f: impl FnOnce(&mut List) -> Result<T>) -> Result<T> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = path();
    let mut list = load(&path)?;
    let out = f(&mut list)?;
    save(&path, &list)?;
    Ok(out)
}

pub fn add(text: &str) -> Result<String> {
    let text = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if text.is_empty() {
        bail!("nothing to add");
    }
    change(|list| {
        if let Some(i) = list.items.iter().find(|i| !i.done && i.text.eq_ignore_ascii_case(&text)) {
            return Ok(format!("Already on the todo list: {}. {}", i.id, i.text));
        }
        let id = list.next.max(list.items.iter().map(|i| i.id + 1).max().unwrap_or(1));
        list.next = id + 1;
        list.items.push(Item { id, text: text.clone(), done: false });
        Ok(format!("Added to the todo list: {id}. {text}"))
    })
}

pub fn done(which: &str) -> Result<String> {
    change(|list| {
        // Words mean an open item first; a number can also name a finished one.
        let open: Vec<Item> = list.items.iter().filter(|i| !i.done).cloned().collect();
        let id = match pick(&open, which) {
            Ok(i) => open[i].id,
            Err(e) => match pick(&list.items, which) {
                Ok(i) if list.items[i].done => return Ok(format!("Already checked off: {}", list.items[i].text)),
                _ => return Err(e),
            },
        };
        let item = list.items.iter_mut().find(|i| i.id == id).context("the item is gone")?;
        item.done = true;
        Ok(format!("Checked off: {}. {}", item.id, item.text))
    })
}

pub fn remove(which: &str) -> Result<String> {
    change(|list| {
        let i = pick(&list.items, which)?;
        let item = list.items.remove(i);
        Ok(format!("Removed from the todo list: {}. {}", item.id, item.text))
    })
}

/// The open items in one line, for the model to know what the user may be talking about. None when there
/// are none (or the file can't be read: the tools report that when they are used).
pub fn context() -> Option<String> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let list = load(&path()).ok()?;
    let open: Vec<String> = list.items.iter().filter(|i| !i.done).take(15).map(|i| format!("{}. {}", i.id, i.text)).collect();
    (!open.is_empty()).then(|| open.join("; "))
}

/// Is this only a report of something already done ("I finished my homework")? Then it is no new task.
pub fn is_report(said: &str) -> bool {
    let lower = said.to_lowercase().replace('’', "'");
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric() && c != '\'').filter(|w| !w.is_empty()).collect();
    let mut start = words.iter().skip_while(|w| matches!(**w, "ok" | "okay" | "hey" | "so" | "and" | "well" | "yay")).copied();
    matches!(start.next(), Some("i" | "i've" | "we" | "we've"))
        && start.find(|w| !matches!(*w, "have" | "just" | "finally" | "already" | "also")).is_some_and(|w| {
            // "renewed", "watered": any regular past tense, and the common irregular ones.
            // Not those that say something is still to be done ("I decided to learn Rust").
            (w.len() > 4 && w.ends_with("ed") && !matches!(w, "decided" | "wanted" | "planned" | "needed" | "started" | "promised" | "hoped" | "tried" | "agreed" | "offered" | "intended" | "managed" | "used" | "seemed" | "noticed" | "realised" | "realized" | "remembered"))
                || matches!(w, "finished" | "did" | "completed" | "done" | "bought" | "called" | "paid" | "cleaned" | "fixed" | "sent" | "made" | "got" | "went" | "washed" | "wrote" | "took" | "gave" | "ran" | "read" | "sold" | "found" | "met" | "brought" | "picked")
        })
        && !words.iter().any(|w| matches!(*w, "add" | "todo" | "list" | "task" | "need" | "remind" | "but" | "now" | "next" | "should" | "must"))
}

/// The open item the user may be saying they finished ("I bought the milk"), for a hint to the model: small
/// models tend to congratulate the user and forget to check it off.
pub fn maybe_done(said: &str) -> Option<(u64, String)> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    finished(&load(&path()).ok()?.items, said).map(|i| (i.id, i.text.clone()))
}

fn finished<'a>(items: &'a [Item], said: &str) -> Option<&'a Item> {
    let lower = said.to_lowercase();
    let words: Vec<&str> = lower.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect();
    if said.contains('?') || words.len() > 25 || words.iter().any(|w| matches!(*w, "add" | "remind" | "need" | "should" | "must" | "tomorrow" | "later" | "not" | "didn" | "haven" | "still" | "will" | "remove" | "delete")) {
        return None;
    }
    let said = crate::memory::terms(&lower);
    let hits: Vec<&Item> = items
        .iter()
        .filter(|i| {
            let item = crate::memory::terms(&i.text);
            // At least half of it; the verb usually changes ("buy", "bought").
            let found = item.iter().filter(|w| said.contains(w)).count();
            !i.done && found > 0 && found * 2 >= item.len()
        })
        .collect();
    if let [one] = hits[..] { Some(one) } else { None }
}

pub fn show() -> Result<String> {
    let list = {
        let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        load(&path())?
    };
    let line = |i: &Item| format!("{}. {}", i.id, i.text);
    let open: Vec<String> = list.items.iter().filter(|i| !i.done).map(line).collect();
    let done: Vec<String> = list.items.iter().rev().filter(|i| i.done).take(5).map(line).collect();
    let mut s = if open.is_empty() { "The todo list has no open items.".to_string() } else { format!("{} open item(s):\n{}", open.len(), open.join("\n")) };
    if !done.is_empty() {
        s.push_str(&format!("\nAlready done:\n{}", done.join("\n")));
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_report_is_not_a_new_task() {
        for yes in ["I finished my homework", "ok I just cleaned the kitchen", "I've finally paid the rent!", "I renewed my passport", "I watered the plants"] {
            assert!(is_report(yes), "{yes}");
        }
        for no in ["add finish my homework", "I need to call Dana", "I bought paint, now I need brushes", "I got a task for my list: call Dana", "buy milk", "I did the sink but the tub is left", "what did I do", "I decided to learn Rust", "I need to renew my passport"] {
            assert!(!is_report(no), "{no}");
        }
    }

    #[test]
    fn a_finished_item_is_noticed() {
        let item = |id, text: &str, done| Item { id, text: text.into(), done };
        let items = [item(1, "buy milk", false), item(2, "call the dentist", false), item(3, "buy bread", true)];
        let id = |said: &str| finished(&items, said).map(|i| i.id);
        assert_eq!(id("I bought the milk"), Some(1));
        assert_eq!(id("ok called the dentist just now"), Some(2));
        for no in ["I finished my homework", "I still need to buy milk", "how much is milk?", "remind me about the milk", "I bought the bread", "I didn't buy milk", "buy milk, call the dentist"] {
            assert_eq!(id(no), None, "{no}");
        }
    }

    #[test]
    fn add_check_off_remove() {
        let _g = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let file = std::env::temp_dir().join(format!("ojp-todo-{}.json", std::process::id()));
        let _ = std::fs::remove_file(&file);
        unsafe { std::env::set_var("OJP_TODO_FILE", &file) };
        assert!(show().unwrap().contains("no open items"));
        assert_eq!(add("Buy milk").unwrap(), "Added to the todo list: 1. Buy milk");
        add("Buy bread").unwrap();
        add("Call Dana").unwrap();
        assert!(add("buy MILK").unwrap().starts_with("Already on"));
        assert!(done("buy").unwrap_err().to_string().contains("several items match"));
        assert_eq!(done("milk").unwrap(), "Checked off: 1. Buy milk");
        assert!(done("1").unwrap().starts_with("Already checked off"));
        assert_eq!(remove("#3").unwrap(), "Removed from the todo list: 3. Call Dana");
        // Numbers are never reused.
        assert!(add("Clean the printer").unwrap().contains("4. "));
        assert_eq!(show().unwrap(), "2 open item(s):\n2. Buy bread\n4. Clean the printer\nAlready done:\n1. Buy milk");
        assert_eq!(context().unwrap(), "2. Buy bread; 4. Clean the printer");
        assert!(done("9").is_err());
        // As the list shows it (seen with the 8B).
        assert_eq!(done("2. Buy bread").unwrap(), "Checked off: 2. Buy bread");
        assert!(done("4) clean the printer").unwrap().starts_with("Checked off: 4."));
        // A damaged file is reported and left alone.
        std::fs::write(&file, "{oops").unwrap();
        assert!(add("x").is_err());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "{oops");
        std::fs::remove_file(&file).unwrap();
        unsafe { std::env::remove_var("OJP_TODO_FILE") };
    }
}
