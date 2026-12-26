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
    memory::learn(accept(&answer?, &said, &known))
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
        - things that only matter right now (what they are doing this minute, a passing mood)\n\
        - anything already known\n\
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
        out.push(NewMemory { text: fact.to_string(), quote: quote.to_string(), tags, replaces });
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
/undo                  take back what was saved last
/review                what was remembered by itself lately, with your own words
/tag add name words    a new tag and the words that mean it
/private               don't remember anything from this conversation
/compact               summarize the conversation so far and go on from the summary (it also happens by itself when a conversation gets long)";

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
    fn secrets_are_recognized() {
        assert!(is_secret("my card is 4111 1111 1111 1111") && is_secret("The API key is x"));
        assert!(!is_secret("I was born in 1999 and pinned a note"));
    }
}
