//! Jobs the user leaves for later ("/task look through my notes and ..."): ojpd works on them by itself
//! when nobody needs the model and no game runs, one at a time. Nothing that would normally ask "shall I go
//! ahead?" is done in the background; it waits on the task until the user types `/approve`.
use std::path::PathBuf;
use std::sync::Mutex;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    Waiting,
    Running,
    Done,
    Failed,
    Cancelled,
}

/// Something the task wanted to do that needs the user's OK.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ask {
    /// "write 120 characters to ~/plan.txt (create a new file)".
    pub plan: String,
    /// The exact call, run as it is when the user approves it.
    pub call: Value,
    /// None until the user decides.
    #[serde(default)]
    pub yes: Option<bool>,
    #[serde(default)]
    pub result: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: u64,
    pub text: String,
    /// Seconds since 1970.
    pub added: u64,
    pub state: State,
    #[serde(default)]
    pub answer: String,
    /// The tool calls made so far, as shown to the user (kept over interruptions, so they aren't repeated).
    #[serde(default)]
    pub done: Vec<String>,
    #[serde(default)]
    pub asks: Vec<Ask>,
    /// How often it was started; it gives up after a few interruptions.
    #[serde(default)]
    pub tries: u32,
    /// The user has seen how it ended.
    #[serde(default)]
    pub seen: bool,
}

impl Task {
    pub fn open_asks(&self) -> usize {
        self.asks.iter().filter(|a| a.yes.is_none()).count()
    }

    fn line(&self) -> String {
        let asks = match self.open_asks() {
            0 => String::new(),
            n => format!(", {n} thing(s) waiting for your OK"),
        };
        format!("#{} {}: {}{asks}", self.id, short(&self.text, 70), self.state_text())
    }

    /// "done", "waiting for a free moment", "working on it now".
    pub fn state_text(&self) -> String {
        match self.state {
            State::Waiting if self.tries > 0 => "waiting (was interrupted)".to_string(),
            State::Waiting => "waiting for a free moment".to_string(),
            State::Running => "working on it now".to_string(),
            State::Done => "done".to_string(),
            State::Failed => "failed".to_string(),
            State::Cancelled => "cancelled".to_string(),
        }
    }

    /// Everything about it: what was asked, done, answered, and waits for the user.
    pub fn details(&self) -> String {
        let mut out = vec![self.line(), format!("Asked: {}", self.text)];
        if !self.done.is_empty() {
            out.push(format!("Did: {}", self.done.join("; ")));
        }
        if !self.answer.is_empty() {
            out.push(format!("Result:\n{}", self.answer));
        }
        for (i, a) in self.asks.iter().enumerate() {
            let n = i + 1;
            out.push(match a.yes {
                None => format!("Waiting for your OK ({n}): {}\n  /approve {} {n}  or  /deny {} {n}", a.plan, self.id, self.id),
                Some(true) => format!("Approved ({n}): {}: {}", a.plan, short(&a.result, 200)),
                Some(false) => format!("Declined ({n}): {}", a.plan),
            });
        }
        out.join("\n")
    }
}

pub fn short(text: &str, max: usize) -> String {
    let one_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if one_line.chars().count() > max { format!("{}…", one_line.chars().take(max - 1).collect::<String>()) } else { one_line }
}

/// Most tasks that aren't finished at once.
const MAX_OPEN: usize = 20;
/// Interruptions (a game, the user asking something) before a task is given up.
pub const MAX_TRIES: u32 = 4;

static LOCK: Mutex<()> = Mutex::new(());

fn path() -> PathBuf {
    std::env::var_os("OJP_TASKS_FILE").map(PathBuf::from).unwrap_or_else(|| crate::tools::data_dir().join("tasks.json"))
}

fn read() -> Vec<Task> {
    crate::storage::load_json(&path())
}

fn write(list: &[Task]) -> Result<()> {
    let path = path();
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // Finished ones stay for a while, so the user can look back: the newest 50.
    let finished = list.iter().filter(|t| matches!(t.state, State::Done | State::Failed | State::Cancelled) && t.open_asks() == 0).count();
    let mut drop = finished.saturating_sub(50);
    let kept: Vec<&Task> = list
        .iter()
        .filter(|t| {
            let old = drop > 0 && matches!(t.state, State::Done | State::Failed | State::Cancelled) && t.open_asks() == 0;
            drop -= usize::from(old);
            !old
        })
        .collect();
    crate::storage::write_atomic(&path, &serde_json::to_vec_pretty(&kept)?)
}

fn change<T>(f: impl FnOnce(&mut Vec<Task>) -> Result<T>) -> Result<T> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut list = read();
    let out = f(&mut list)?;
    write(&list)?;
    Ok(out)
}

fn find(list: &mut [Task], id: u64) -> Result<&mut Task> {
    list.iter_mut().find(|t| t.id == id).with_context(|| format!("there is no task #{id} (/tasks lists them)"))
}

pub fn add(text: &str) -> Result<Task> {
    let text = text.trim();
    if text.is_empty() {
        bail!("what should be done? For example: /task look through my Documents and list what has a deadline");
    }
    if text.chars().count() > 1000 {
        bail!("that is too long for a task (1000 characters at most)");
    }
    change(|list| {
        if list.iter().filter(|t| matches!(t.state, State::Waiting | State::Running)).count() >= MAX_OPEN {
            bail!("there are already {MAX_OPEN} tasks waiting; cancel some first (/tasks lists them)");
        }
        let task = Task { id: list.iter().map(|t| t.id).max().unwrap_or(0) + 1, text: text.to_string(), added: crate::reminders::now(), state: State::Waiting, answer: String::new(), done: Vec::new(), asks: Vec::new(), tries: 0, seen: false };
        list.push(task.clone());
        Ok(task)
    })
}

pub fn list() -> Vec<Task> {
    let _guard = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    read()
}

/// The oldest task that is waiting, marked as running.
pub fn start_next() -> Option<Task> {
    change(|list| {
        let Some(t) = list.iter_mut().find(|t| t.state == State::Waiting) else { return Ok(None) };
        t.state = State::Running;
        t.tries += 1;
        Ok(Some(t.clone()))
    })
    .ok()
    .flatten()
}

/// Is any task waiting to be worked on?
pub fn any_waiting() -> bool {
    list().iter().any(|t| t.state == State::Waiting)
}

/// After ojpd was stopped in the middle of one: it waits again.
pub fn recover() {
    let _ = change(|list| {
        for t in list.iter_mut().filter(|t| t.state == State::Running) {
            t.state = State::Waiting;
        }
        Ok(())
    });
}

/// Interrupted (a game started, the user wanted the model): try again later, or give up after a few tries.
pub fn interrupted(id: u64, done: Vec<String>, asks: Vec<Ask>) -> Result<Task> {
    change(|list| {
        let t = find(list, id)?;
        t.done.extend(done);
        keep_asks(t, asks);
        if t.state == State::Running {
            t.state = if t.tries >= MAX_TRIES { State::Failed } else { State::Waiting };
            if t.state == State::Failed {
                t.answer = format!("Given up: interrupted {} times (by games or other requests).", t.tries);
            }
        }
        Ok(t.clone())
    })
}

pub fn finish(id: u64, answer: Result<String>, done: Vec<String>, asks: Vec<Ask>) -> Result<Task> {
    change(|list| {
        let t = find(list, id)?;
        t.done.extend(done);
        keep_asks(t, asks);
        if t.state == State::Running {
            (t.state, t.answer) = match answer {
                Ok(a) => (State::Done, a),
                Err(e) => (State::Failed, format!("{e:#}")),
            };
            t.seen = false;
        }
        Ok(t.clone())
    })
}

/// What a run wanted the user's OK for. A task cancelled meanwhile asks for nothing more.
fn keep_asks(t: &mut Task, asks: Vec<Ask>) {
    if t.state != State::Cancelled {
        t.asks.extend(asks);
    }
}

/// Was this task cancelled (while it runs, it then stops)?
pub fn cancelled(id: u64) -> bool {
    read().iter().any(|t| t.id == id && t.state == State::Cancelled)
}

pub fn cancel(id: u64) -> Result<Task> {
    change(|list| {
        let t = find(list, id)?;
        if matches!(t.state, State::Waiting | State::Running) {
            t.state = State::Cancelled;
        }
        for a in t.asks.iter_mut().filter(|a| a.yes.is_none()) {
            a.yes = Some(false);
        }
        t.seen = true;
        Ok(t.clone())
    })
}

/// The user's answer to something waiting for their OK: approved, the exact call is run now.
pub fn decide(id: u64, which: Option<usize>, yes: bool) -> Result<String> {
    let (n, call, plan) = change(|list| {
        let t = find(list, id)?;
        let open: Vec<usize> = (0..t.asks.len()).filter(|i| t.asks[*i].yes.is_none()).collect();
        let n = match (which, open.as_slice()) {
            (_, []) => bail!("task #{id} has nothing waiting for your OK"),
            (None, [one]) => *one,
            (None, _) => bail!("task #{id} has {} things waiting; say which, like /approve {id} 1 (/task {id} shows them)", open.len()),
            (Some(n), _) if open.contains(&(n.wrapping_sub(1))) => n - 1,
            (Some(n), _) => bail!("task #{id} has no open item {n} (/task {id} shows them)"),
        };
        // Taken before it runs, so it can't run twice.
        t.asks[n].yes = Some(yes);
        Ok((n, t.asks[n].call.clone(), t.asks[n].plan.clone()))
    })?;
    if !yes {
        return Ok(format!("Declined: {plan}"));
    }
    let result = crate::tools::run_confirmed(&call).map(|o| o.text).unwrap_or_else(|e| format!("Error: {e:#}"));
    change(|list| {
        find(list, id)?.asks[n].result = result.clone();
        Ok(())
    })?;
    Ok(format!("Done: {plan}\n{}", short(&result, 400)))
}

/// What finished or waits for the user, that they haven't looked at: one line, or None.
pub fn news() -> Option<String> {
    let list = list();
    let finished = list.iter().filter(|t| !t.seen && matches!(t.state, State::Done | State::Failed)).count();
    let asks: usize = list.iter().map(Task::open_asks).sum();
    let mut parts = Vec::new();
    if finished > 0 {
        parts.push(format!("{finished} task(s) finished"));
    }
    if asks > 0 {
        parts.push(format!("{asks} thing(s) waiting for your OK"));
    }
    (!parts.is_empty()).then(|| format!("{}; /tasks shows them", parts.join(", ")))
}

fn mark_seen() {
    let _ = change(|list| {
        list.iter_mut().for_each(|t| t.seen = true);
        Ok(())
    });
}

pub fn overview() -> String {
    let list = list();
    if list.is_empty() {
        return "No tasks. Give one with /task, like: /task look through my Documents and list what has a deadline".into();
    }
    mark_seen();
    let mut lines: Vec<String> = list.iter().rev().take(15).map(Task::line).collect();
    lines.reverse();
    format!("{}\n/task N shows one in full.", lines.join("\n"))
}

/// The task commands typed in a conversation. None: not one of them.
pub fn command(line: &str) -> Option<Result<String>> {
    let line = line.trim().strip_prefix('/')?;
    let (name, rest) = line.split_once(char::is_whitespace).unwrap_or((line, ""));
    let rest = rest.trim();
    let id = |s: &str| s.trim_start_matches('#').parse::<u64>().ok();
    let numbers = || -> Result<(u64, Option<usize>)> {
        let mut parts = rest.split_whitespace();
        let task = parts.next().and_then(id).with_context(|| format!("which task? Like: /{name} 3"))?;
        let which = parts.next().map(|n| n.parse::<usize>().context("the second number is which item of the task")).transpose()?;
        Ok((task, which))
    };
    Some(match name {
        "tasks" => Ok(overview()),
        "task" if rest.is_empty() => Ok("Like this: /task look through my Documents and list what has a deadline\n/tasks lists them, /task 3 shows one, /cancel 3 stops one.".into()),
        "task" if let Some(n) = id(rest) => {
            let found = list().into_iter().find(|t| t.id == n);
            found.map(|t| t.details()).with_context(|| format!("there is no task #{n}"))
        }
        "task" => add(rest).map(|t| format!("Task #{} saved. I'll work on it when the computer is free (no game, nobody asking me anything); /tasks shows how it's going.", t.id)),
        "cancel" => numbers().and_then(|(n, _)| cancel(n)).map(|t| format!("Cancelled task #{}.", t.id)),
        "approve" => numbers().and_then(|(n, which)| decide(n, which, true)),
        "deny" => numbers().and_then(|(n, which)| decide(n, which, false)),
        _ => return None,
    })
}

pub const HELP: &str = "
/task text             a job to do in the background, when the computer is free
/tasks                 the tasks and how they're going; /task 3 shows one in full
/approve 3, /deny 3    what task 3 waits for your OK on (/approve 3 2: its second one)
/cancel 3              stop task 3";

/// "Later, look through my notes and ...", "... in the background": the job, without the words that say it is
/// for later. Reminders ("remind me later") are not tasks.
pub fn for_later(text: &str) -> Option<String> {
    const WHEN: &[&str] = &["later", "later on", "when you have time", "when you get a chance", "when you have a moment", "in the background", "overnight", "while i'm away", "while i am away", "while i'm gone", "while i'm out", "while i sleep", "when i'm away", "when the computer is free"];
    let trimmed = text.trim().trim_end_matches(['.', '!']);
    let lower = trimmed.to_lowercase().replace('\u{2019}', "'");
    // What the user says of themselves ("I'll do it later") isn't a job for the assistant.
    if lower.starts_with("i ") || lower.starts_with("i'") || lower.starts_with("we ") {
        return None;
    }
    if ["remind", "set a timer", "set an alarm", "wake me", "tell me", "talk"].iter().any(|s| lower.starts_with(s)) {
        return None;
    }
    // "Here is a new idle task for you: index my files", "an idle task: ...", "..., as an idle task".
    const NAMED: &[&str] = &["idle task", "background task", "task for you to do", "task for u to do", "task for you", "task for u", "job for you", "job for u"];
    if let Some(at) = NAMED.iter().filter_map(|n| lower.find(n).map(|i| i + n.len())).min() {
        let rest = &trimmed[at..];
        let job = match rest.find([';', ':', '-', ',', '.']) {
            Some(i) if rest[..i].split_whitespace().count() <= 4 => rest[i + 1..].trim(),
            _ => "",
        };
        // Said at the end instead: "index my files as an idle task".
        let job = if job.split_whitespace().count() >= 3 {
            job.to_string()
        } else {
            let start = NAMED.iter().filter_map(|n| lower.find(n)).min().unwrap_or(0);
            trimmed[..start].trim_end().trim_end_matches(" as an").trim_end_matches(" as a").trim_end_matches([',', ' ']).to_string()
        };
        if job.split_whitespace().count() >= 3 {
            return Some(job.chars().next().map(|c| c.to_uppercase().to_string()).unwrap_or_default() + &job.chars().skip(1).collect::<String>());
        }
    }
    let job = WHEN.iter().find_map(|w| {
        // "Later, do this" / "do this, later": the marker at either end, set off from the job.
        let front = lower.strip_prefix(w).filter(|r| r.starts_with([',', ':', '-', ';'])).map(|r| trimmed[trimmed.len() - r.len()..].trim_start_matches([',', ':', '-', ';', ' ']));
        // At the end, one word ("later") needs a comma before it: "do it later" is just talk.
        let back = lower.strip_suffix(w).filter(|r| r.trim_end().ends_with(',') || r.ends_with(' ') && w.contains(' ')).map(|r| trimmed[..r.len()].trim_end_matches([',', ' ', ';']));
        front.or(back)
    })?;
    // Several markers: "later, when you have time, do this".
    let job = for_later(job).unwrap_or_else(|| job.to_string());
    (job.split_whitespace().count() >= 3).then(|| job.chars().next().map(|c| c.to_uppercase().to_string()).unwrap_or_default() + &job.chars().skip(1).collect::<String>())
}

/// The words a task starts with, for the model: it works alone, and what was done before.
pub fn prompt(task: &Task) -> String {
    let mut text = String::from(
        "[A task the user left for you to do on your own while they're away. They can't answer questions now: decide sensibly and say what you assumed. Things that need their OK are put on a list for them; carry on with the rest. Finish with a short report of what you found and did.]",
    );
    if !task.done.is_empty() {
        text += &format!("\n[An earlier try was interrupted after doing: {}. Don't do those again; use what they gave if you need it.]", task.done.join("; "));
    }
    format!("{text}\n{}", task.text)
}

/// A desktop notification, where there is a desktop.
pub fn notify(text: &str) {
    let _ = std::process::Command::new("notify-send").args(["-a", "OpenJarvis", "Task", text]).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn idle_tasks_are_for_later() {
        assert_eq!(for_later("Herr is a new idle task for u to do; do a read only search/index of my computer to get an idea of stuff and what I use.").as_deref(), Some("Do a read only search/index of my computer to get an idea of stuff and what I use"));
        assert_eq!(for_later("index my music folder as an idle task").as_deref(), Some("Index my music folder"));
        assert_eq!(for_later("idle task: tidy up my notes and todo list").as_deref(), Some("Tidy up my notes and todo list"));
        assert_eq!(for_later("what idle task are you doing?"), None);
    }

    fn scratch(name: &str) -> (std::sync::MutexGuard<'static, ()>, PathBuf) {
        let guard = crate::TEST_ENV.lock().unwrap_or_else(|e| e.into_inner());
        let dir = std::env::temp_dir().join(format!("ojp-tasks-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        unsafe {
            std::env::set_var("OJP_TASKS_FILE", dir.join("tasks.json"));
            std::env::set_var("OJP_NOTES_FILE", dir.join("notes.md"));
            // Another test may have left the tools pretending.
            std::env::remove_var("OJP_TOOLS_DRY_RUN");
        }
        (guard, dir)
    }

    #[test]
    fn a_task_goes_from_waiting_to_done_and_survives_interruptions() {
        let (_g, dir) = scratch("life");
        assert!(add(" ").is_err());
        let t = add("look through my notes").unwrap();
        assert_eq!((t.id, t.state), (1, State::Waiting));
        assert!(any_waiting());
        let running = start_next().unwrap();
        assert_eq!((running.state, running.tries), (State::Running, 1));
        assert!(start_next().is_none(), "one at a time");
        let back = interrupted(1, vec!["search_text(query=notes)".into()], Vec::new()).unwrap();
        assert_eq!(back.state, State::Waiting);
        assert!(prompt(&back).contains("Don't do those again") && prompt(&back).ends_with("look through my notes"));
        start_next().unwrap();
        recover();
        assert_eq!(list()[0].state, State::Waiting, "ojpd stopped mid-task: it waits again");
        start_next().unwrap();
        let done = finish(1, Ok("Found 3 notes.".into()), vec!["read_file(path=a)".into()], Vec::new()).unwrap();
        assert_eq!((done.state, done.done.len()), (State::Done, 2));
        assert!(news().unwrap().starts_with("1 task(s) finished"));
        assert!(overview().contains("#1 look through my notes: done"));
        assert_eq!(news(), None, "looked at");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn too_many_interruptions_give_up() {
        let (_g, dir) = scratch("tries");
        add("x").unwrap();
        for _ in 0..MAX_TRIES {
            start_next().unwrap();
            interrupted(1, Vec::new(), Vec::new()).unwrap();
        }
        assert_eq!(list()[0].state, State::Failed);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn a_task_cancelled_while_running_stays_cancelled() {
        let (_g, dir) = scratch("cancel");
        add("back up my photos").unwrap();
        start_next().unwrap();
        assert!(!cancelled(1));
        cancel(1).unwrap();
        assert!(cancelled(1), "the running task sees it and stops");
        let ask = Ask { plan: "write a file".into(), call: json!({"tool": "write_file", "args": {"path": "~/x", "text": "x"}}), yes: None, result: String::new() };
        let t = finish(1, Ok("Done.".into()), Vec::new(), vec![ask.clone()]).unwrap();
        assert_eq!((t.state, t.open_asks()), (State::Cancelled, 0), "no Done, and nothing new to approve");
        assert_eq!(interrupted(1, Vec::new(), vec![ask]).unwrap().state, State::Cancelled);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn only_the_user_approves_and_each_thing_runs_once() {
        let (_g, dir) = scratch("asks");
        add("note things down").unwrap();
        start_next().unwrap();
        let ask = |text: &str| Ask { plan: format!("save the note {text:?}"), call: json!({"tool": "note_add", "args": {"text": text}}), yes: None, result: String::new() };
        finish(1, Ok("Two notes wait for your OK.".into()), Vec::new(), vec![ask("one"), ask("two")]).unwrap();
        assert!(news().unwrap().contains("2 thing(s) waiting for your OK"));
        assert!(decide(1, None, true).unwrap_err().to_string().contains("say which"));
        assert!(command("/approve 1 2").unwrap().unwrap().starts_with("Done: save the note \"two\""));
        assert!(command("/approve 1 2").unwrap().is_err(), "not twice");
        assert!(std::fs::read_to_string(dir.join("notes.md")).unwrap().contains("two"));
        assert!(command("/deny 1").unwrap().unwrap().starts_with("Declined"));
        assert!(!std::fs::read_to_string(dir.join("notes.md")).unwrap().contains("one"));
        assert!(command("/task 1").unwrap().unwrap().contains("Approved (2)"));
        assert!(command("/approve 7").unwrap().is_err());
        assert!(command("/approve").unwrap().is_err());
        assert!(command("/hello").is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn jobs_for_later_are_seen() {
        let job = |t: &str| for_later(t);
        assert_eq!(job("later, when you have time, find my insurance number and remind me before it runs out").as_deref(), Some("Find my insurance number and remind me before it runs out"));
        assert_eq!(job("In the background: sort my Downloads into folders.").as_deref(), Some("Sort my Downloads into folders"));
        assert_eq!(job("go through my notes and list the open questions while I'm away").as_deref(), Some("Go through my notes and list the open questions"));
        assert_eq!(job("summarize every file in Documents, later").as_deref(), Some("Summarize every file in Documents"));
        assert_eq!(job("remind me later to call mum"), None);
        assert_eq!(job("I'll do it later"), None);
        assert_eq!(job("later"), None);
        assert_eq!(job("fix it later"), None);
        assert_eq!(job("we can talk about my budget later, ok"), None);
        assert_eq!(job("what happened later in the war?"), None);
    }

    #[test]
    fn commands_add_list_and_cancel() {
        let (_g, dir) = scratch("commands");
        assert!(command("/task find my old invoices").unwrap().unwrap().starts_with("Task #1 saved"));
        assert!(command("/task").unwrap().unwrap().contains("Like this"));
        assert!(command("/tasks").unwrap().unwrap().contains("#1 find my old invoices: waiting"));
        assert!(command("/task 1").unwrap().unwrap().contains("Asked: find my old invoices"));
        assert_eq!(command("/cancel 1").unwrap().unwrap(), "Cancelled task #1.");
        assert!(start_next().is_none());
        let _ = std::fs::remove_dir_all(dir);
    }
}
