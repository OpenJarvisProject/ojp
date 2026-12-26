//! Memories the assistant makes by itself: once a conversation has gone quiet, the daemon's model looks
//! back over what the user said and picks out what is worth keeping.
//!
//! A small model gets things wrong, so nothing it says is taken on trust. It sees only the user's own
//! messages (never web pages, files or its own replies), each fact has to come with the user's exact words,
//! and the checks in [`accept`] throw away what those words don't support.
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::brain::Brain;
use crate::memory::{self, Memory, NewMemory};

/// A conversation counts as quiet after this long without a message.
pub const QUIET_SECS: u64 = 120;
/// Most memories made from one look back.
const MOST: usize = 5;
/// Most characters of conversation looked at in one go.
const CHARS: usize = 5000;

/// What was said in one conversation and not looked back over yet.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
struct Pending {
    chat: u64,
    /// When something was last said (0: the conversation is over, so there is nothing to wait for).
    at: u64,
    said: Vec<String>,
}

static LOCK: Mutex<()> = Mutex::new(());

fn pending_path() -> PathBuf {
    memory::file("memory-pending.json")
}

fn change<T>(f: impl FnOnce(&mut Vec<Pending>) -> T) -> T {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = pending_path();
    // Kept in a file, so a restart (or a long game) doesn't lose what was said before it.
    let before: Vec<Pending> = crate::storage::load_json(&path);
    let mut list = before.clone();
    let out = f(&mut list);
    if list != before {
        if list.is_empty() {
            let _ = std::fs::remove_file(&path);
        } else if let Ok(body) = serde_json::to_vec(&list) {
            let _ = memory::write_private(&path, &body);
        }
    }
    out
}

/// The user said something in conversation `chat`.
pub fn heard(chat: u64, text: &str) {
    let text = text.trim();
    if text.split_whitespace().count() < 3 {
        return;
    }
    change(|list| {
        let at = crate::reminders::now();
        match list.iter_mut().find(|p| p.chat == chat) {
            Some(p) => {
                p.at = at;
                p.said.push(text.to_string());
            }
            None => list.push(Pending { chat, at, said: vec![text.to_string()] }),
        }
    });
}

/// Conversation `chat` is over.
pub fn ended(chat: u64) {
    change(|list| list.iter_mut().filter(|p| p.chat == chat).for_each(|p| p.at = 0));
}

/// Don't make memories from conversation `chat`.
pub fn drop_chat(chat: u64) {
    change(|list| list.retain(|p| p.chat != chat));
}

/// Is there a quiet conversation to look back over?
pub fn waiting() -> bool {
    let now = crate::reminders::now();
    change(|list| list.iter().any(|p| p.at + QUIET_SECS <= now))
}

/// Look back over one quiet conversation; returns the memories made. If `stop` is set on the way (the user
/// wants the model), the conversation stays for later.
pub fn look_back(brain: &mut Brain, stop: &AtomicBool) -> Result<Vec<Memory>> {
    let now = crate::reminders::now();
    let Some(p) = change(|list| list.iter().find(|p| p.at + QUIET_SECS <= now).cloned()) else { return Ok(Vec::new()) };
    let mut said: Vec<&str> = Vec::new();
    let mut chars = 0;
    for s in &p.said {
        if !said.is_empty() && chars + s.len() > CHARS {
            break;
        }
        chars += s.len();
        said.push(s);
    }
    let known = memory::related(&said.join("\n"), 10);
    let answer = brain.json(&prompt(&said, &known), &schema(), stop);
    if stop.load(std::sync::atomic::Ordering::Relaxed) {
        return Ok(Vec::new());
    }
    // Looked at, whether it worked or not: something the model chokes on mustn't come back for ever.
    change(|list| {
        if let Some(x) = list.iter_mut().find(|x| x.chat == p.chat) {
            x.said.drain(..said.len().min(x.said.len()));
        }
        list.retain(|x| !x.said.is_empty());
    });
    memory::learn(accept(&answer?, &said, &known).into_iter().map(|n| NewMemory { chat: p.chat, ..n }).collect())
}

fn schema() -> Value {
    let mut tags: Vec<String> = memory::vocabulary().into_iter().map(|(t, _)| t).collect();
    tags.push(memory::OTHER.into());
    json!({
        "type": "object",
        "properties": {"memories": {"type": "array", "maxItems": MOST, "items": {
            "type": "object",
            "properties": {
                "quote": {"type": "string"},
                "fact": {"type": "string"},
                "tags": {"type": "array", "minItems": 1, "maxItems": 2, "items": {"enum": tags}},
                "replaces": {"type": "integer"},
            },
            "required": ["quote", "fact", "tags", "replaces"],
        }}},
        "required": ["memories"],
    })
}

fn prompt(said: &[&str], known: &[Memory]) -> Vec<Value> {
    let system = "You keep a personal assistant's long-term memory. You get what the user said in a conversation. Pick out what will still be useful to know about the user in a month: who they are, people and pets in their life, health, likes and dislikes, ideas, plans, projects, things they own or use, decisions.\n\
        Remarks made beside a request count too: \"my brother Sam is deaf btw, find films with subtitles\" gives \"My brother Sam is deaf\", and \"ugh, I can't stand jazz\" gives \"I can't stand jazz\".\n\
        Most conversations have nothing worth keeping; then return an empty list. Never keep:\n\
        - questions, requests and commands (\"what's the weather\", \"set a timer\", \"look up ...\"), or guesses about the user from them; \"find me a soup recipe\" doesn't mean \"I need a soup recipe\"\n\
        - things that only matter right now (what they are doing this minute, a passing mood, a setting they just had changed: \"set my brightness to 0\" gives nothing)\n\
        - what they asked you to do, or what you did for them\n\
        - anything already known\n\
        Several things about one subject (a trip, a person, a project) make one memory, not several: \"My trip to Rome is March 3-10 and my budget is 900 euros\".\n\
        For each memory:\n\
        - quote: the user's exact words that say it, copied letter for letter\n\
        - fact: one short sentence in the user's own voice, starting with \"I\" or \"My\", that makes sense by itself (say who \"he\", \"she\" or \"it\" is) and adds nothing to what they said\n\
        - tags: what it is about\n\
        - replaces: the number of the known memory that is no longer true because of this, or 0";
    let known: Vec<String> = known.iter().map(|m| format!("{}: {}", m.id, m.gist())).collect();
    let said: Vec<String> = said.iter().map(|s| format!("- {}", s.replace('\n', " "))).collect();
    let user = format!("Already known:\n{}\n\nThe user said:\n{}", if known.is_empty() { "(nothing)".into() } else { known.join("\n") }, said.join("\n"));
    vec![json!({"role": "system", "content": system}), json!({"role": "user", "content": user})]
}

/// The memories in the model's answer that hold up.
fn accept(answer: &str, said: &[&str], known: &[Memory]) -> Vec<NewMemory> {
    let Ok(answer) = serde_json::from_str::<Value>(answer) else { return Vec::new() };
    let plain = |s: &str| s.to_lowercase().replace(['’', '‘'], "'").split_whitespace().collect::<Vec<_>>().join(" ");
    let items = answer["memories"].as_array().cloned().unwrap_or_default();
    let mut out: Vec<NewMemory> = Vec::new();
    // The message the latest memory came from.
    let mut from = 0;
    for item in items.iter().take(MOST) {
        let (quote, fact) = (item["quote"].as_str().unwrap_or("").trim(), item["fact"].as_str().unwrap_or("").trim());
        // The quote has to be something the user really said, and not a question.
        let wanted = plain(quote);
        let wanted = wanted.trim_matches(['"', '.', '-', ' ']);
        let Some(at) = said.iter().position(|s| plain(s).contains(wanted)) else { continue };
        let source = &said[at];
        if wanted.split(' ').count() < 3 || asks(&plain(source), wanted) || is_secret(source) {
            continue;
        }
        // "She's vegetarian" is about someone from the message before.
        let pronoun = plain(source).split(|c: char| !c.is_alphanumeric()).any(|w| matches!(w, "he" | "she" | "they" | "it" | "his" | "her" | "him" | "their" | "them"));
        let basis = if pronoun && at > 0 { format!("{} {source}", said[at - 1]) } else { source.to_string() };
        // What is new has to be in the message itself.
        let own = memory::terms(source).iter().any(|w| memory::terms(fact).contains(w));
        if !own || !supported(fact, &basis) || request_as_need(fact, &plain(source)) {
            continue;
        }
        // "He plays the cello" says nothing by itself: it goes with the memory about him.
        if ["he ", "she ", "they ", "he's ", "she's ", "they're "].iter().any(|p| plain(fact).starts_with(p)) {
            if let Some(last) = out.last_mut().filter(|_| from == at || from + 1 == at) {
                last.text = format!("{}. {fact}", last.text.trim_end_matches('.'));
            }
            continue;
        }
        let replaces = item["replaces"].as_u64().filter(|id| known.iter().any(|m| m.id == *id && memory::share_a_word(&m.text, fact)));
        let tags = item["tags"].as_array().map(|t| t.iter().filter_map(|t| t.as_str().map(str::to_string)).collect()).unwrap_or_default();
        // The first tag is nearly always right; a second one only when the words themselves bear it out.
        let mut tags: Vec<String> = tags;
        tags.dedup();
        let mut first = true;
        let by_words = memory::auto_tags(fact);
        tags.retain(|t| std::mem::take(&mut first) || by_words.contains(t));
        from = at;
        out.push(NewMemory { text: fact.to_string(), quote: quote.to_string(), tags, replaces, chat: 0 });
    }
    out
}

/// Is the quoted part of the message a question?
/// "Find me a soup recipe" turned into "I need a soup recipe": a need the user didn't speak of.
fn request_as_need(fact: &str, source: &str) -> bool {
    let fact = fact.to_lowercase();
    let claims = ["i need ", "i want ", "i am looking for ", "i'm looking for "].iter().any(|p| fact.starts_with(p));
    let says = source.split(|c: char| !c.is_alphanumeric()).any(|w| matches!(w, "need" | "needs" | "want" | "wanna" | "gotta" | "must" | "should" | "looking" | "wish" | "thinking" | "planning"));
    claims && !says
}

fn asks(source: &str, quote: &str) -> bool {
    // Many people leave the question mark out.
    let words: Vec<&str> = quote.split(' ').collect();
    let opens = |w: &str| matches!(w, "how" | "what" | "what's" | "who" | "who's" | "why" | "where" | "which" | "is" | "are" | "do" | "does" | "did" | "can" | "could" | "would" | "will");
    if words.first().is_some_and(|w| opens(w) || *w == "when" && words.get(1).is_some_and(|w| opens(w))) {
        return true;
    }
    let Some(at) = source.find(quote) else { return false };
    let rest = &source[at + quote.len()..];
    quote.ends_with('?') || rest.find(['.', '!', '?', ',', ';']).is_some_and(|i| rest[i..].starts_with('?'))
}

/// Does the message say what the fact says? Every number, and most of the words, must be in it.
fn supported(fact: &str, source: &str) -> bool {
    let (f, s) = (memory::terms(fact), memory::terms(source));
    if f.is_empty() || f.iter().any(|w| w.chars().any(|c| c.is_ascii_digit()) && !s.contains(w)) {
        return false;
    }
    // "no", "not" and the like turn a sentence around: they have to be on both sides or neither.
    let negated = |t: &str| t.to_lowercase().replace('’', "'").split(|c: char| !c.is_alphanumeric() && c != '\'').any(|w| matches!(w, "not" | "no" | "never" | "cannot" | "without") || w.ends_with("n't"));
    if negated(fact) && !negated(source) {
        return false;
    }
    // Words count as the same when they start the same: "switching" and "switch".
    let same = |a: &str, b: &str| a == b || a.chars().zip(b.chars()).take_while(|(x, y)| x == y).count() >= 4;
    let found = f.iter().filter(|w| s.iter().any(|x| same(w, x))).count();
    found * 10 >= f.len() * 6
}

/// Passwords, card numbers and codes are only remembered when the user asks for it.
fn is_secret(text: &str) -> bool {
    let lower = text.to_lowercase();
    let words = ["password", "passcode", "passphrase", "pin code", "my pin", "api key", "secret key", "private key", "recovery code", "seed phrase", "cvv"];
    let mut run = 0;
    let digits = text.chars().filter(|c| !matches!(c, ' ' | '-')).any(|c| {
        run = if c.is_ascii_digit() { run + 1 } else { 0 };
        run >= 9
    });
    digits || words.iter().any(|w| lower.contains(w))
}

/// "saved: [plans] I want to switch distros", one line each.
pub fn describe(made: &[Memory]) -> String {
    let lines: Vec<String> = made.iter().map(|m| format!("{}: [{}] {}", if m.was.is_some() { "updated" } else { "saved" }, m.tags.join(", "), m.gist())).collect();
    format!("{}  (/undo takes it back)", lines.join("\n"))
}

/// Commands that work on the memory directly, without the model. None: not one of them.
pub fn command(line: &str) -> Option<Result<String>> {
    let (name, rest) = line.trim().strip_prefix('/')?.split_once(char::is_whitespace).unwrap_or((line.trim().strip_prefix('/')?, ""));
    let rest = rest.trim();
    let rows = |found: &[Memory], none: &str| -> String {
        if found.is_empty() { none.to_string() } else { found.iter().map(|m| format!("#{} [{}] {}", m.id, m.tags.join(", "), m.gist())).collect::<Vec<_>>().join("\n") }
    };
    let run = |tool: &str, args: Value| crate::tools::run_confirmed(&json!({"tool": tool, "args": args})).map(|o| o.text);
    Some(match name {
        "help" => Ok(format!("{}\n{}", HELP.trim(), crate::tasks::HELP.trim())),
        "memories" => run("memories_list", json!({})),
        "tags" => run("tags_list", json!({})),
        "tag" => match rest.strip_prefix("add ").map(|r| r.trim().split_once(' ').unwrap_or((r.trim(), ""))) {
            Some((tag, words)) => run("tag_add", json!({"name": tag, "words": words})),
            None => Ok("Like this: /tag add games steam,minecraft".into()),
        },
        "find" if rest.is_empty() => Ok("Find what? For example: /find health penicillin".into()),
        "find" if rest.starts_with('#') => run("recall", json!({"query": rest})),
        "find" => Ok(rows(&memory::find(rest, 20), "Nothing like that is remembered.")),
        "add" if rest.is_empty() => Ok("Add what? For example: /add plans learn Russian".into()),
        "add" => {
            let (tag, text) = match rest.split_once(' ') {
                Some((t, text)) if memory::tag_named(t).is_some() => (memory::tag_named(t), text),
                _ => (None, rest),
            };
            memory::add(text).and_then(|mut m| {
                if let Some(tag) = tag {
                    m.tags = vec![tag];
                    memory::set_meta(m.id, m.tags.clone(), m.summary.clone())?;
                }
                Ok(format!("Saved #{} [{}] {}", m.id, m.tags.join(", "), m.text))
            })
        }
        "forget" if rest.is_empty() => Ok("Forget what? For example: /forget #12".into()),
        "forget" => run("forget", json!({"query": rest})),
        "undo" => memory::undo().map(|gone| if gone.is_empty() { "There is nothing to take back.".into() } else { format!("Taken back: {}", gone.join("; ")) }),
        "tidy" if rest == "ok" => {
            let plan: memory::Tidy = match std::fs::read(tidy_path()).ok().and_then(|b| serde_json::from_slice(&b).ok()) {
                Some(plan) => plan,
                None => return Some(Ok("There's no clean-up waiting; /tidy looks for one.".into())),
            };
            let _ = std::fs::remove_file(tidy_path());
            memory::apply_tidy(&plan).map(|(before, after)| format!("Tidied up: {before} memories are now {after}. /tidy undo puts them back as they were."))
        }
        "tidy" if rest == "no" => {
            let _ = std::fs::remove_file(tidy_path());
            Ok("Left as they are.".into())
        }
        "tidy" if rest == "undo" => memory::untidy().map(|n| format!("Put back as before the clean-up: {n} memories.")),
        "tidy" => plan_tidy(None, &AtomicBool::new(false)),
        "review" if rest == "ok" => memory::mark_reviewed().map(|n| format!("{n} marked as looked at.")),
        "review" => {
            let new: Vec<Memory> = memory::list().into_iter().filter(|m| m.auto && !m.reviewed).collect();
            if new.is_empty() {
                return Some(Ok("Nothing new has been remembered since you last looked.".into()));
            }
            let lines: Vec<String> = new.iter().map(|m| format!("#{} [{}] {}\n    you said: \"{}\"{}", m.id, m.tags.join(", "), m.text, m.quote, m.was.as_ref().map_or(String::new(), |w| format!("\n    before: {}", w.text)))).collect();
            Ok(format!("{}\n\n/forget #number removes one; /review ok marks all as looked at.", lines.join("\n")))
        }
        _ => {
            let tag = memory::tag_named(name)?;
            let found = if rest.is_empty() { memory::with_tag(&tag) } else { memory::find(&format!("{tag} {rest}"), 20) };
            Ok(rows(&found, &format!("Nothing is filed under {tag}.")))
        }
    })
}

const HELP: &str = "
/memories              everything remembered
/health, /ideas, ...   everything with that tag (/tags lists them)
/find health allergy   search, in a tag or everywhere; /find #12 shows one in full
/add plans text        save something yourself
/forget #12            remove one
/tidy                  find memories not worth keeping, and ones that belong together; nothing changes until /tidy ok
/undo                  take back what was saved last
/review                what was remembered by itself lately, with your own words
/tag add name words    a new tag and the words that mean it
/private               don't remember anything from this conversation
/compact               summarize the conversation so far and go on from the summary (it also happens by itself when a conversation gets long)";

fn tidy_path() -> PathBuf {
    memory::file("memory-tidy.json")
}

/// Look over all memories for ones not worth keeping and ones that belong together. Nothing changes yet: the
/// plan waits for `/tidy ok`. Without a model only the plain rules are used.
pub fn plan_tidy(brain: Option<&mut Brain>, stop: &AtomicBool) -> Result<String> {
    let groups = memory::conversations();
    let all: Vec<Memory> = groups.iter().flatten().cloned().collect();
    if all.is_empty() {
        return Ok("There are no memories to tidy up.".into());
    }
    let mut plan = memory::Tidy { drop: all.iter().filter(|m| memory::fleeting(&m.text)).map(|m| m.id).collect(), merge: Vec::new() };
    let looked = brain.is_some();
    if let Some(brain) = brain {
        // Whole conversations at a time, so what belongs together is seen together.
        let mut batch: Vec<&Vec<Memory>> = Vec::new();
        let mut chars = 0;
        for g in &groups {
            let len: usize = g.iter().map(|m| m.text.len() + 8).sum();
            if !batch.is_empty() && chars + len > 3000 {
                ask_tidy(brain, &batch, &mut plan, stop)?;
                batch.clear();
                chars = 0;
            }
            batch.push(g);
            chars += len;
        }
        if !batch.is_empty() {
            ask_tidy(brain, &batch, &mut plan, stop)?;
        }
    }
    if plan.drop.is_empty() && plan.merge.is_empty() {
        let _ = std::fs::remove_file(tidy_path());
        return Ok(format!("Your {} memories look tidy: nothing to remove or put together.{}", all.len(), if looked { "" } else { " (Only the plain rules looked; the model can look closer once no game is running.)" }));
    }
    memory::write_private(&tidy_path(), &serde_json::to_vec(&plan)?)?;
    let text = |id: &u64| all.iter().find(|m| m.id == *id).map_or(String::new(), |m| m.text.clone());
    let mut out = format!("Tidying up would leave {} memories of {}:\n", all.len() - plan.drop.len() - plan.merge.iter().map(|(ids, _)| ids.len() - 1).sum::<usize>(), all.len());
    if !plan.drop.is_empty() {
        out.push_str("\nRemove (only mattered at the time, or said twice):\n");
        for id in &plan.drop {
            out.push_str(&format!("  #{id} {}\n", text(id)));
        }
    }
    for (ids, merged) in &plan.merge {
        out.push_str(&format!("\nMake into one ({}):\n", ids.iter().map(|i| format!("#{i}")).collect::<Vec<_>>().join(" + ")));
        for id in ids {
            out.push_str(&format!("  - {}\n", text(id)));
        }
        out.push_str(&format!("  → {merged}\n"));
    }
    if !looked {
        out.push_str("\n(Only the plain rules looked; the model can find more once no game is running.)\n");
    }
    out.push_str("\n/tidy ok does it (/tidy undo puts everything back afterwards); /tidy no leaves them as they are.");
    Ok(out)
}

fn ask_tidy(brain: &mut Brain, batch: &[&Vec<Memory>], plan: &mut memory::Tidy, stop: &AtomicBool) -> Result<()> {
    let listed: Vec<String> = batch
        .iter()
        .enumerate()
        .map(|(i, g)| format!("Conversation {}:\n{}", i + 1, g.iter().map(|m| format!("#{}: {}", m.id, m.text)).collect::<Vec<_>>().join("\n")))
        .collect();
    let system = "You tidy a personal assistant's memory of its user. You get the memories, grouped by the conversation they came from.\n\
        drop: the numbers of memories not worth keeping a month from now: something only true for a moment (a setting that was just changed, like \"Phone brightness is 0%\", what they were doing, a passing mood), a request or question rather than a fact about the user, something about the assistant, or the same thing as another memory said again (keep the fullest one).\n\
        merge: memories about the same subject (one trip, one person, one pet, one project) that belong together. Give their numbers and one text that says all of them, in the user's voice (\"I\", \"My\"), adding nothing. When a newer memory corrects an older one, the merged text says only the newer fact.\n\
        Leave everything else alone. When in doubt, leave it. Often there is nothing to do: then both lists are empty.";
    let schema = json!({
        "type": "object",
        "properties": {
            "drop": {"type": "array", "items": {"type": "integer"}},
            "merge": {"type": "array", "items": {"type": "object", "properties": {"ids": {"type": "array", "minItems": 2, "items": {"type": "integer"}}, "text": {"type": "string"}}, "required": ["ids", "text"]}},
        },
        "required": ["drop", "merge"],
    });
    let messages = [json!({"role": "system", "content": system}), json!({"role": "user", "content": listed.join("\n\n")})];
    let answer = brain.json(&messages, &schema, stop)?;
    let mine: Vec<&Memory> = batch.iter().flat_map(|g| g.iter()).collect();
    accept_tidy(&answer, &mine, plan);
    Ok(())
}

/// What in the model's clean-up holds up: numbers it was shown, each used once, and merged texts the memories bear out.
fn accept_tidy(answer: &str, mine: &[&Memory], plan: &mut memory::Tidy) {
    let Ok(answer) = serde_json::from_str::<Value>(answer) else { return };
    let ids = |v: &Value| -> Vec<u64> { v.as_array().into_iter().flatten().filter_map(Value::as_u64).collect() };
    let used = |plan: &memory::Tidy, id: u64| plan.drop.contains(&id) || plan.merge.iter().any(|(ids, _)| ids.contains(&id));
    let shown = |id: u64| mine.iter().any(|m| m.id == id);
    for item in answer["merge"].as_array().into_iter().flatten() {
        let mut group = ids(&item["ids"]);
        group.dedup();
        let text = item["text"].as_str().unwrap_or("").trim();
        if group.len() < 2 || group.iter().any(|id| !shown(*id) || used(plan, *id)) || memory::clean(text).is_err() {
            continue;
        }
        let basis: Vec<&str> = mine.iter().filter(|m| group.contains(&m.id)).map(|m| m.text.as_str()).collect();
        // Every part has to be in it with something of its own, unless a newer part corrects it.
        if !supported(text, &basis.join(". ")) || memory::fleeting(text) {
            continue;
        }
        plan.merge.push((group, text.to_string()));
    }
    for id in ids(&answer["drop"]) {
        if shown(id) && !used(plan, id) {
            plan.drop.push(id);
        }
    }
}

/// The commands, for suggesting them while one is typed: what to fill in (a trailing space when more has to
/// follow) and what it does.
pub const COMMANDS: &[(&str, &str)] = &[
    ("/help", "all the commands"),
    ("/memories", "everything remembered"),
    ("/review", "what was remembered by itself lately"),
    ("/review ok", "mark those as looked at"),
    ("/find ", "search the memories (/find #12 shows one)"),
    ("/add ", "save something yourself"),
    ("/forget ", "remove a memory (/forget #12)"),
    ("/undo", "take back what was saved last"),
    ("/tidy", "find memories not worth keeping, and ones that belong together"),
    ("/tidy ok", "do the clean-up /tidy found"),
    ("/tidy no", "leave the memories as they are"),
    ("/tidy undo", "put them back as before the clean-up"),
    ("/tags", "the tags memories are filed under"),
    ("/tag add ", "a new tag and the words that mean it"),
    ("/private", "remember nothing from this conversation"),
    ("/compact", "summarize the conversation and go on from the summary"),
    ("/task ", "a job to do in the background"),
    ("/tasks", "the tasks and how they're going"),
    ("/approve ", "OK what a task waits for"),
    ("/deny ", "say no to what a task waits for"),
    ("/cancel ", "stop a task"),
];

/// The commands that fit what is typed so far ("/ti" gives /tidy and the rest), the one typed exactly first.
/// Nothing when it isn't the start of a command, or nothing more is left to choose.
pub fn suggest(typed: &str) -> Vec<(&'static str, &'static str)> {
    let lower = typed.trim_start().to_lowercase();
    if !lower.starts_with('/') || lower.contains('\n') {
        return Vec::new();
    }
    let mut found: Vec<(&str, &str)> = COMMANDS.iter().copied().filter(|(c, _)| c.starts_with(lower.as_str()) || c.trim_end() == lower.trim_end()).collect();
    found.sort_by_key(|(c, _)| c.trim_end() != lower.trim_end());
    if found.len() == 1 && found[0].0.trim_end() == lower.trim_end() {
        return Vec::new();
    }
    found
}

/// Read the model's answer out of a ```json block, if it wrote one.
pub fn bare_json(text: &str) -> Result<String> {
    let (a, b) = (text.find('{').context("no JSON in the answer")?, text.rfind('}').context("no JSON in the answer")?);
    Ok(text.get(a..=b).context("no JSON in the answer")?.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(quote: &str, fact: &str, replaces: u64) -> String {
        json!({"memories": [{"quote": quote, "fact": fact, "tags": ["plans"], "replaces": replaces}]}).to_string()
    }

    #[test]
    fn only_what_the_user_said_is_accepted() {
        let said = ["I'm thinking of switching to a lighter distro, can you look up some?", "is penicillin safe for dogs?", "my rent is 900 a month", "my wifi password is hunter22", "i don't like coffee"];
        let ok = |q: &str, f: &str| accept(&one(q, f, 0), &said, &[]).len() == 1;
        assert!(ok("I'm thinking of switching to a lighter distro", "I want to switch to a lighter distro"));
        assert!(ok("My rent is 900", "My rent is 900 a month"));
        assert!(ok("i don't like coffee", "I don't like coffee"));
        assert!(!ok("I live in Paris", "I live in Paris"), "never said");
        assert!(!ok("is penicillin safe for dogs", "I have a dog"), "a question");
        assert!(!ok("my rent is 900 a month", "My rent is 950 a month"), "a wrong number");
        assert!(!ok("I'm thinking of switching to a lighter distro", "I work as a Linux engineer in Berlin"), "not in the quote");
        assert!(!ok("my rent is 900 a month", "I do not pay my rent of 900 a month"), "turned around");
        assert!(!ok("my wifi password is hunter22", "My wifi password is hunter22"), "a secret");
        assert!(accept("not json", &said, &[]).is_empty());
        let said = ["my friend Jonas moved to Berlin", "he plays the cello, know any good pieces"];
        let both = json!({"memories": [
            {"quote": "my friend Jonas moved to Berlin", "fact": "My friend Jonas moved to Berlin", "tags": ["people"], "replaces": 0},
            {"quote": "he plays the cello", "fact": "He plays the cello", "tags": ["people"], "replaces": 0},
        ]});
        let kept = accept(&both.to_string(), &said, &[]);
        assert_eq!(kept.iter().map(|k| k.text.as_str()).collect::<Vec<_>>(), ["My friend Jonas moved to Berlin. He plays the cello"]);
        assert!(accept(&one("he plays the cello", "He plays the cello", 0), &said, &[]).is_empty());
        let said = ["my sister Mia is visiting", "she's vegetarian btw, find me a recipe", "how often do puppies eat"];
        assert_eq!(accept(&one("she's vegetarian btw", "My sister Mia is vegetarian", 0), &said, &[]).len(), 1);
        assert!(accept(&one("she's vegetarian btw", "My sister Mia is visiting", 0), &said, &[]).is_empty());
        assert!(accept(&one("how often do puppies eat", "Puppies eat often", 0), &said, &[]).is_empty());
        let said = ["she's vegetarian btw so find me a lasagna recipe without meat", "i need a new bike for work"];
        assert!(accept(&one("find me a lasagna recipe", "I need a lasagna recipe without meat", 0), &said, &[]).is_empty());
        assert_eq!(accept(&one("i need a new bike", "I need a new bike for work", 0), &said, &[]).len(), 1);
    }

    #[test]
    fn a_second_tag_needs_a_reason() {
        let said = ["I'm allergic to penicillin", "my sister has a birthday on friday"];
        let tags = |quote: &str, tags: [&str; 2]| accept(&json!({"memories": [{"quote": quote, "fact": quote, "tags": tags, "replaces": 0}]}).to_string(), &said, &[])[0].tags.clone();
        assert_eq!(tags(said[0], ["health", "pets"]), ["health"]);
        assert_eq!(tags(said[1], ["people", "schedule"]), ["people", "schedule"]);
    }

    #[test]
    fn replacing_needs_a_known_memory_about_the_same_thing() {
        let known = [Memory { id: 4, text: "I work at Initech".into(), ..Default::default() }, Memory { id: 5, text: "I have a cat".into(), ..Default::default() }];
        let said = ["I quit, I now work at Hooli"];
        let r = |id| accept(&one("I now work at Hooli", "I work at Hooli", id), &said, &known)[0].replaces;
        assert_eq!((r(4), r(5), r(9), r(0)), (Some(4), None, None, None));
    }

    /// How well a real model does: `LEARN_URL=http://... cargo test -- --ignored --nocapture live_learning`.
    /// Everything here is made up.
    #[test]
    #[ignore]
    fn live_learning() {
        let mut config = crate::config::Brain::default();
        config.url = Some(std::env::var("LEARN_URL").unwrap());
        let mut brain = Brain::new(config);
        let known = [
            Memory { id: 1, text: "I work at Initech as an accountant".into(), ..Default::default() },
            Memory { id: 2, text: "My cat is called Biscuit".into(), ..Default::default() },
        ];
        // What was said, and a word of each memory that should come out of it (a+b: both in the same one).
        let cases: &[(&[&str], &[&str])] = &[
            (&["what's the weather like today", "set a timer for 10 minutes please", "thanks, that was quick"], &[]),
            (&["hey can you look up how to fix a leaky tap", "ok the second one worked, I fixed the tap"], &[]),
            (&["I'm thinking about making a game where you run a lighthouse and fight sea monsters", "can you write that down somewhere?"], &["lighthouse"]),
            (&["ugh i got a rash again, the doctor says i'm allergic to penicillin", "what cold medicine is there"], &["penicillin"]),
            (&["I quit Initech last week! starting at Hooli on monday as a baker"], &["Hooli"]),
            (&["how much ram am i using", "i wanna move to a lighter distro next month because kde eats all my ram"], &["distro"]),
            (&["my sister Mia is visiting for christmas, remind me to clean the guest room", "she's vegetarian btw so find me a lasagna recipe without meat"], &["Mia", "Mia+vegetarian"]),
            (&["who won the 2022 world cup", "no way, argentina? i hate football anyway"], &["football"]),
            (&["what's 15% of 240", "open firefox", "what game am i playing"], &[]),
            (&["Biscuit knocked my mug over lol", "is chocolate bad for cats?"], &[]),
            (&["im so tired today", "play some music"], &[]),
            // Not looked at while the prompt was written.
            (&["can you find a good podcast app", "i only listen on my commute, it's 40 minutes by train"], &["commute"]),
            (&["my dad's birthday is march 3rd, what do 60 year olds like"], &["birthday"]),
            (&["convert 5 miles to km", "great, remind me at 6 to call the bank"], &[]),
            (&["we just adopted a puppy called Waffles!!", "how often do puppies eat"], &["Waffles"]),
            (&["my friend Jonas moved to Berlin last month", "he plays the cello, know any good cello pieces"], &["Jonas+Berlin", "Jonas+cello"]),
            (&["the wifi password is swordfish99, what does wpa3 mean"], &[]),
        ];
        let (mut missed, mut extra) = (0, 0);
        for (said, want) in cases {
            let answer = brain.json(&prompt(said, &known), &schema(), &AtomicBool::new(false)).unwrap();
            let kept = accept(&answer, said, &known);
            let raw = serde_json::from_str::<Value>(&answer).unwrap()["memories"].as_array().map_or(0, Vec::len);
            println!("\n{said:?}\n  model offered {raw}, kept {}", kept.len());
            for k in &kept {
                println!("  + {:?} {:?} replaces {:?}", k.text, k.tags, k.replaces);
            }
            if raw != kept.len() {
                println!("  raw: {answer}");
            }
            let has = |w: &str, text: &str| w.to_lowercase().split('+').all(|w| text.to_lowercase().contains(w));
            let lost: Vec<_> = want.iter().filter(|w| !kept.iter().any(|k| has(w, &k.text))).collect();
            if !lost.is_empty() {
                println!("  MISSED {lost:?}");
            }
            missed += lost.len();
            extra += kept.iter().filter(|k| want.is_empty() || k.text.starts_with("I need")).count();
        }
        println!("\nmissed {missed} of {}, kept {extra} that weren't worth it", cases.iter().map(|c| c.1.len()).sum::<usize>());
    }

    #[test]
    fn commands_are_suggested_while_typed() {
        let names = |t: &str| suggest(t).into_iter().map(|(c, _)| c).collect::<Vec<_>>();
        assert_eq!(names("/ti"), ["/tidy", "/tidy ok", "/tidy no", "/tidy undo"]);
        assert_eq!(names("/tidy"), ["/tidy", "/tidy ok", "/tidy no", "/tidy undo"], "typed exactly: first");
        assert_eq!(names("/tidy u"), ["/tidy undo"]);
        assert!(names("/tidy undo").is_empty(), "nothing left to choose");
        assert!(names("/find ").is_empty() && names("/find").is_empty());
        assert!(names("/find hea").is_empty() && names("hello /t").is_empty() && names("/zzz").is_empty());
        assert_eq!(names("/").len(), COMMANDS.len());
        // Everything in the help is offered.
        for line in HELP.lines().chain(crate::tasks::HELP.lines()).filter(|l| l.starts_with('/')) {
            let name = line.split([' ', ',']).next().unwrap();
            assert!(COMMANDS.iter().any(|(c, _)| c.split(' ').next() == Some(name)) || name == "/health", "{name}");
        }
    }

    #[test]
    fn a_clean_up_only_uses_what_it_was_shown() {
        let m = |id, text: &str| Memory { id, text: text.into(), ..Default::default() };
        let mine = [m(1, "My trip to Rome ends March 10"), m(2, "My trip budget is 900 euros"), m(3, "Phone brightness is 0%"), m(4, "I like jazz")];
        let mine: Vec<&Memory> = mine.iter().collect();
        let answer = json!({"drop": [3, 9, 3], "merge": [
            {"ids": [1, 2], "text": "My trip to Rome ends March 10 and my budget is 900 euros"},
            {"ids": [4, 1], "text": "I like jazz"},
            {"ids": [4, 8], "text": "I like jazz"},
            {"ids": [4], "text": "I like jazz"},
        ]});
        let mut plan = memory::Tidy::default();
        accept_tidy(&answer.to_string(), &mine, &mut plan);
        assert_eq!(plan.drop, [3]);
        assert_eq!(plan.merge, [(vec![1, 2], "My trip to Rome ends March 10 and my budget is 900 euros".to_string())]);
        let mut plan = memory::Tidy::default();
        accept_tidy(&json!({"drop": [], "merge": [{"ids": [1, 2], "text": "My trip to Paris costs 2000 euros"}]}).to_string(), &mine, &mut plan);
        assert!(plan.merge.is_empty(), "made up");
    }

    #[test]
    fn secrets_are_recognized() {
        assert!(is_secret("my card is 4111 1111 1111 1111") && is_secret("The API key is x"));
        assert!(!is_secret("I was born in 1999 and pinned a note"));
    }
}
