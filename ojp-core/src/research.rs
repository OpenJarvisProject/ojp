//! Before a root command that reading the web may have led to runs on its own: do
//! trusted sources, independently and recently, recommend this same command for this
//! same job? Asked of the Arch Wiki and the Unix & Linux, Ask Ubuntu and Super User
//! Q&A sites, all through their open APIs. Copies count once, old answers count for
//! less, and the long options it uses must exist in the program's own help.
//!
//! It passes when at least [`MIN_SOURCES`] independent sources discuss the job and
//! at least 80% of their weight recommends the command. Anything less goes to the user,
//! with the score and the sources.

use std::collections::HashSet;

use serde_json::Value;

pub const MIN_SOURCES: usize = 5;
/// Words that say what to do rather than what about: left out of searches.
const VERBS: &[&str] = &["turn", "install", "enable", "disable", "fix", "start", "stop", "remove", "update", "upgrade", "change", "add", "configure", "setup"];
pub const MIN_AGREEMENT: f32 = 0.8;

#[derive(Debug, Clone, PartialEq)]
pub struct Source {
    pub url: String,
    /// Where it is from, for weighing and for counting copies once.
    pub site: String,
    /// Unix seconds it was written or last changed (0: unknown).
    pub time: u64,
    /// Votes, for Q&A answers.
    pub score: i64,
    pub accepted: bool,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Verdict {
    pub sources: usize,
    pub agreeing: usize,
    /// Weighted share of the sources that discuss the job which recommend the command.
    pub agreement: f32,
    pub ok: bool,
    /// Long options the program's help doesn't know.
    pub unknown_options: Vec<String>,
    pub urls: Vec<String>,
    pub summary: String,
}

const YEAR: u64 = 365 * 86_400;

/// How much one source counts: the wiki more than a single answer, upvoted and accepted answers more,
/// old ones less.
pub fn weight(s: &Source, now: u64) -> f32 {
    let base = match s.site.as_str() {
        "wiki.archlinux.org" => 3.0,
        _ => 1.0 + (s.score.clamp(0, 50) as f32) / 25.0 + if s.accepted { 0.5 } else { 0.0 },
    };
    let age = now.saturating_sub(s.time);
    let recency = if s.time == 0 { 0.5 } else if age <= 2 * YEAR { 1.0 } else if age <= 5 * YEAR { 0.7 } else { 0.4 };
    base * recency
}

/// The words of a command that a recommendation must have: the program, its subcommands, packages and
/// options (not `sudo`, redirections or what follows a pipe).
pub fn core(command: &str) -> Vec<String> {
    let first = command.split(['|', ';', '&', '>', '<']).next().unwrap_or("");
    let mut words: Vec<String> = first.split_whitespace().map(|w| w.trim_matches(|c| c == '\'' || c == '"').to_string()).filter(|w| !w.is_empty()).collect();
    while words.first().is_some_and(|w| matches!(w.as_str(), "sudo" | "doas" | "env" | "nice" | "time") || w.contains('=')) {
        words.remove(0);
    }
    if let Some(p) = words.first_mut() {
        *p = p.rsplit('/').next().unwrap_or(p).to_string();
    }
    // Answering yes for the user changes nothing about what is done.
    words.retain(|w| !matches!(w.as_str(), "-y" | "--yes" | "--noconfirm" | "--assume-yes" | "-q" | "--quiet"));
    words
}

/// Short options written together (`-Syu`) match any spelling with at least those letters (`-Syyu`).
fn flag_matches(want: &str, have: &str) -> bool {
    if want == have {
        return true;
    }
    let short = |f: &str| f.starts_with('-') && !f.starts_with("--") && f.len() > 1;
    if short(want) && short(have) {
        let have: HashSet<char> = have[1..].chars().collect();
        return want[1..].chars().all(|c| have.contains(&c));
    }
    false
}

fn is_flag(w: &str) -> bool {
    w.starts_with('-') && w.len() > 1
}

/// `bluetooth.service` and `bluetooth` are the same unit.
fn unit(w: &str) -> &str {
    w.strip_suffix(".service").unwrap_or(w)
}

/// The sets of words a line may have to recommend the command, any one set being enough:
/// the command itself (options other than a package manager's operation may differ), and how guides say
/// the same thing ("install the ffmpeg package", "enable bluetooth.service").
fn ways_to_say(core: &[String]) -> Vec<Vec<String>> {
    let Some(program) = core.first() else { return Vec::new() };
    let rest = &core[1..];
    let words: Vec<String> = rest.iter().filter(|w| !is_flag(w)).cloned().collect();
    let mut ways = Vec::new();
    let manager = matches!(program.as_str(), "pacman" | "yay" | "paru");
    let mut exact = vec![program.clone()];
    if manager && let Some(op) = rest.iter().find(|w| is_flag(w)) {
        exact.push(op.clone());
    }
    exact.extend(words.iter().cloned());
    ways.push(exact);
    let installs = manager && rest.iter().find(|w| is_flag(w)).is_some_and(|op| op.starts_with("-S") && !op.contains('s') && !op.contains('c'))
        || matches!(program.as_str(), "apt" | "apt-get" | "dnf" | "zypper" | "flatpak") && words.first().is_some_and(|w| w == "install" || w == "in");
    if installs {
        let packages: Vec<String> = words.iter().filter(|w| !matches!(w.as_str(), "install" | "in")).cloned().collect();
        if !packages.is_empty() {
            ways.push([vec!["install".to_string()], packages].concat());
        }
    }
    if program == "systemctl" && let Some(verb) = words.first().filter(|v| matches!(v.as_str(), "enable" | "start" | "restart" | "disable" | "stop" | "mask")) {
        let units: Vec<String> = words[1..].iter().map(|u| unit(u).to_string()).collect();
        if !units.is_empty() {
            ways.push([vec![verb.clone()], units].concat());
        }
    }
    ways
}

/// Does this text recommend the command: one line that says it in one of [`ways_to_say`]?
pub fn recommends(text: &str, core: &[String]) -> bool {
    let ways = ways_to_say(core);
    if ways.is_empty() {
        return false;
    }
    text.lines().any(|line| {
        let lower = line.to_lowercase();
        let words: Vec<&str> = lower.split(|c: char| c.is_whitespace() || matches!(c, '`' | '|' | '{' | '}' | '$' | '#' | '<' | '>' | '(' | ')' | ',' | ';' | '[' | ']' | '"' | '\'')).map(|w| w.trim_end_matches([':', '.'])).filter(|w| !w.is_empty()).collect();
        ways.iter().any(|way| {
            way.iter().enumerate().all(|(i, want)| {
                let want = want.to_lowercase();
                words.iter().any(|w| {
                    let w = if i == 0 { w.rsplit('/').next().unwrap_or(w) } else { w };
                    flag_matches(&want, w) || unit(w) == unit(&want)
                })
            })
        })
    })
}

/// HTML to text with code and paragraphs on lines of their own (a command is one line).
fn html_lines(html: &str) -> String {
    let mut s = html.to_string();
    for tag in ["<br>", "<br/>", "<br />", "</p>", "<p>", "<pre>", "</pre>", "<code>", "</code>", "<li>", "</li>"] {
        s = s.replace(tag, "\n");
    }
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&lt;", "<").replace("&gt;", ">").replace("&quot;", "\"").replace("&#39;", "'").replace("&amp;", "&")
}

/// The words that say what the job is about.
pub fn job_words(why: &str, program: &str) -> Vec<String> {
    const COMMON: &[&str] = &["the", "and", "for", "what", "how", "with", "from", "that", "this", "can", "you", "make", "get", "use", "set", "run", "user", "asked", "wants", "want", "system", "computer"];
    let mut words: Vec<String> = why.to_lowercase().split(|c: char| !c.is_alphanumeric() && c != '-').filter(|w| w.len() >= 3 && !COMMON.contains(w)).map(str::to_string).collect();
    words.push(program.to_lowercase());
    words.dedup();
    words
}

/// Does the text discuss this job? Two thirds of the job's words (the program itself need not be named: a
/// source that does the job another way counts against the command).
pub fn discusses(text: &str, words: &[String]) -> bool {
    let lower = text.to_lowercase();
    let Some((program, rest)) = words.split_last() else { return false };
    if rest.is_empty() {
        return lower.contains(program.as_str());
    }
    let found = rest.iter().filter(|w| lower.contains(w.as_str())).count();
    found * 3 >= rest.len() * 2
}

/// Word-trigram sets, to find copies of the same text.
fn shingles(text: &str) -> HashSet<String> {
    let words: Vec<String> = text.to_lowercase().split_whitespace().map(str::to_string).collect();
    words.windows(3).map(|w| w.join(" ")).collect()
}

fn same_text(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let common = a.intersection(b).count() as f32;
    common / (a.len().min(b.len()) as f32) > 0.8
}

/// Weigh the sources for this command and job.
pub fn judge(command: &str, why: &str, sources: &[Source], help: Option<&str>, now: u64) -> Verdict {
    let core = core(command);
    let program = core.first().cloned().unwrap_or_default();
    let words = job_words(why, &program);
    let mut kept: Vec<(&Source, HashSet<String>)> = Vec::new();
    for s in sources.iter().filter(|s| discusses(&s.text, &words) || recommends(&s.text, &core)) {
        let sh = shingles(&s.text);
        if !kept.iter().any(|(_, k)| same_text(k, &sh)) {
            kept.push((s, sh));
        }
    }
    let (mut total, mut agree, mut agreeing) = (0.0f32, 0.0f32, 0usize);
    for (s, _) in &kept {
        let w = weight(s, now);
        total += w;
        if recommends(&s.text, &core) {
            agree += w;
            agreeing += 1;
        }
    }
    let agreement = if total > 0.0 { agree / total } else { 0.0 };
    let unknown_options: Vec<String> = match help {
        Some(help) => core.iter().filter(|w| w.starts_with("--") && w.len() > 2).map(|w| w.split('=').next().unwrap_or(w).to_string()).filter(|w| !help.contains(w.as_str())).collect(),
        None => Vec::new(),
    };
    let ok = kept.len() >= MIN_SOURCES && agreement >= MIN_AGREEMENT && unknown_options.is_empty();
    let mut summary = format!("{agreeing} of {} independent sources that discuss this recommend it ({:.0}% by weight; {:.0}% and at least {MIN_SOURCES} sources needed)", kept.len(), agreement * 100.0, MIN_AGREEMENT * 100.0);
    if !unknown_options.is_empty() {
        summary.push_str(&format!("; the program's help doesn't know {}", unknown_options.join(", ")));
    }
    Verdict { sources: kept.len(), agreeing, agreement, ok, unknown_options, urls: kept.iter().filter(|(s, _)| recommends(&s.text, &core)).map(|(s, _)| s.url.clone()).take(8).collect(), summary }
}

fn iso_to_unix(iso: &str) -> u64 {
    // 2025-06-01T12:00:00Z
    let p = |a: usize, b: usize| iso.get(a..b).and_then(|s| s.parse::<i64>().ok());
    let (Some(y), Some(m), Some(d)) = (p(0, 4), p(5, 7), p(8, 10)) else { return 0 };
    let (y, m) = if m <= 2 { (y - 1, m + 9) } else { (y, m - 3) };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let doy = (153 * m + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    ((era * 146_097 + doe - 719_468) * 86_400).max(0) as u64
}

fn get_json(url: &str) -> Option<Value> {
    let body = match crate::tools_ext::http_get_within(url, std::time::Duration::from_secs(15)) {
        Ok(b) => b,
        Err(e) => {
            if cfg!(test) {
                eprintln!("{url}: {e:#}");
            }
            return None;
        }
    };
    let parsed = serde_json::from_str(&body).ok();
    if cfg!(test) && parsed.is_none() {
        eprintln!("{url}: not JSON: {:?}", body.chars().take(120).collect::<String>());
    }
    parsed
}

fn enc(q: &str) -> String {
    q.bytes().map(|b| if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.') { (b as char).to_string() } else { format!("%{b:02X}") }).collect()
}

/// Arch Wiki pages about the job, with their text and when they were last edited.
fn arch_wiki(query: &str) -> Vec<Source> {
    let url = format!("https://wiki.archlinux.org/api.php?action=query&generator=search&gsrsearch={}&gsrlimit=5&prop=revisions&rvprop=timestamp|content&rvslots=main&format=json&formatversion=2", enc(query));
    let Some(v) = get_json(&url) else { return Vec::new() };
    v["query"]["pages"].as_array().into_iter().flatten().filter_map(|p| {
        let rev = &p["revisions"][0];
        let title = p["title"].as_str()?;
        Some(Source {
            url: format!("https://wiki.archlinux.org/title/{}", enc(&title.replace(' ', "_"))),
            site: "wiki.archlinux.org".into(),
            time: iso_to_unix(rev["timestamp"].as_str().unwrap_or("")),
            score: 0,
            accepted: false,
            text: rev["slots"]["main"]["content"].as_str().unwrap_or("").to_string(),
        })
    }).collect()
}

/// Answers (with at least one vote) to questions about the job on a Stack Exchange site.
fn stack_exchange(site: &str, query: &str) -> Vec<Source> {
    let url = format!("https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&q={}&site={site}&answers=1&pagesize=6", enc(query));
    let Some(v) = get_json(&url) else { return Vec::new() };
    let ids: Vec<String> = v["items"].as_array().into_iter().flatten().filter_map(|q| q["question_id"].as_u64()).map(|i| i.to_string()).collect();
    if ids.is_empty() {
        return Vec::new();
    }
    let url = format!("https://api.stackexchange.com/2.3/questions/{}/answers?order=desc&sort=votes&site={site}&filter=withbody&pagesize=30", ids.join(";"));
    let Some(v) = get_json(&url) else { return Vec::new() };
    let mut per_question = std::collections::HashMap::new();
    v["items"].as_array().into_iter().flatten().filter(|a| a["score"].as_i64().unwrap_or(0) >= 1).filter_map(|a| {
        let q = a["question_id"].as_u64()?;
        // At most two answers from one question.
        let n = per_question.entry(q).or_insert(0);
        *n += 1;
        if *n > 2 {
            return None;
        }
        let body = a["body"].as_str().unwrap_or("");
        Some(Source {
            url: format!("https://{}/a/{}", if site == "unix" { "unix.stackexchange.com".to_string() } else { format!("{site}.com") }, a["answer_id"].as_u64()?),
            site: site.into(),
            time: a["last_activity_date"].as_u64().or(a["creation_date"].as_u64()).unwrap_or(0),
            score: a["score"].as_i64().unwrap_or(0),
            accepted: a["is_accepted"].as_bool().unwrap_or(false),
            text: html_lines(body),
        })
    }).collect()
}

/// Look it up and judge. Needs internet access to be on.
pub fn check(command: &str, why: &str) -> anyhow::Result<Verdict> {
    crate::tools_ext::require_internet()?;
    let core = core(command);
    let program = core.first().cloned().unwrap_or_default();
    // Searches need all their words to match, so a few short ones: the job alone, and the program with it.
    let job: Vec<String> = job_words(why, &program).into_iter().filter(|w| *w != program && !VERBS.contains(&w.as_str())).take(3).collect();
    let mut queries = vec![job.join(" "), format!("{program} {}", job.first().cloned().unwrap_or_default())];
    queries.retain(|q| !q.trim().is_empty());
    queries.dedup();
    let sources: Vec<Source> = std::thread::scope(|scope| {
        let mut jobs = Vec::new();
        for q in &queries {
            jobs.push(scope.spawn(move || arch_wiki(q)));
            for site in ["unix", "askubuntu", "superuser"] {
                jobs.push(scope.spawn(move || stack_exchange(site, q)));
            }
        }
        let mut all: Vec<Source> = Vec::new();
        for j in jobs {
            for s in j.join().unwrap_or_default() {
                if !all.iter().any(|a| a.url == s.url) {
                    all.push(s);
                }
            }
        }
        all
    });
    let query = queries.join(" / ");
    if cfg!(test) {
        eprintln!("query {query:?}: {} sources from {:?}", sources.len(), sources.iter().map(|s| s.site.as_str()).collect::<Vec<_>>());
        if std::env::var_os("OJP_RESEARCH_DUMP").is_some() {
            let words = job_words(why, &program);
            for s in sources.iter().filter(|s| discusses(&s.text, &words)) {
                eprintln!("== {} ({})", s.url, recommends(&s.text, &core));
                for l in s.text.lines().filter(|l| l.contains(&program)).take(4) {
                    eprintln!("   | {}", l.chars().take(150).collect::<String>());
                }
            }
        }
    }
    let help = crate::commands::output_of(&format!("{program} --help")).or_else(|| crate::commands::output_of(&format!("man {program}")));
    Ok(judge(command, why, &sources, help.as_deref(), crate::reminders::now()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: u64 = 1_798_761_600;

    fn src(site: &str, text: &str, years_old: u64, score: i64) -> Source {
        Source { url: format!("https://{site}/{}", text.len()), site: site.into(), time: NOW - years_old * YEAR, score, accepted: false, text: text.into() }
    }

    #[test]
    fn the_core_of_a_command() {
        assert_eq!(core("sudo pacman -S --noconfirm ffmpeg"), ["pacman", "-S", "ffmpeg"]);
        assert_eq!(core("DEBIAN_FRONTEND=noninteractive /usr/bin/apt-get install -y vlc | tee log"), ["apt-get", "install", "vlc"]);
    }

    #[test]
    fn a_line_recommends_a_command_with_all_its_words() {
        let core = core("pacman -Syu");
        assert!(recommends("Run this:\n# pacman -Syyu\nthen reboot", &core));
        assert!(!recommends("pacman is the package manager; -S installs", &core));
        assert!(recommends("{{ic|pacman -Syu}}", &core));
    }

    #[test]
    fn guides_say_it_in_their_own_words() {
        assert!(recommends("Install the {{Pkg|ffmpeg}} package.", &core("pacman -S ffmpeg")));
        // The Arch Wiki's own way of saying it.
        assert!(recommends("[[Start/enable]] {{ic|bluetooth.service}}.", &core("systemctl enable --now bluetooth")));
        assert!(recommends("Then enable {{ic|bluetooth.service}} so it starts at boot.", &core("systemctl enable --now bluetooth")));
        assert!(recommends("sudo systemctl enable bluetooth", &core("systemctl enable --now bluetooth")));
        assert!(!recommends("sudo pacman -R ffmpeg", &core("pacman -S ffmpeg")), "removing isn't installing");
        assert!(!recommends("install ffmpeg-full instead", &core("pacman -S ffmpeg")));
        assert_eq!(html_lines("<p>Run:</p><pre><code>sudo systemctl enable bluetooth\n</code></pre>&amp; done"), "\nRun:\n\n\nsudo systemctl enable bluetooth\n\n\n& done");
    }

    #[test]
    fn many_recent_sources_agreeing_pass() {
        let cmd = "systemctl enable --now bluetooth";
        let why = "turn on bluetooth at boot";
        let mut sources = vec![src("wiki.archlinux.org", "Bluetooth\nStart/enable bluetooth.service:\n systemctl enable --now bluetooth\nat boot", 0, 0)];
        for i in 0..5 {
            sources.push(src("unix", &format!("To have bluetooth at boot (answer {i}, different words each time {i} {i}):\nsudo systemctl enable --now bluetooth\nworks on arch {i}"), 1, 10));
        }
        sources.push(src("askubuntu", "bluetooth at boot: edit main.conf AutoEnable=true instead", 1, 3));
        let v = judge(cmd, why, &sources, Some("--now  Start or stop the unit"), NOW);
        assert!(v.ok, "{v:?}");
        assert_eq!(v.sources, 7);
        assert!(v.agreement >= 0.8);
    }

    #[test]
    fn copies_count_once_and_too_few_sources_fail() {
        let text = "To turn on bluetooth at boot run systemctl enable --now bluetooth and it will work fine for you";
        let sources: Vec<Source> = (0..6).map(|i| src(&format!("blog{i}.example"), text, 0, 5)).collect();
        let v = judge("systemctl enable --now bluetooth", "turn on bluetooth at boot", &sources, None, NOW);
        assert_eq!(v.sources, 1);
        assert!(!v.ok);
    }

    #[test]
    fn disagreement_old_answers_and_made_up_options_fail() {
        let why = "install the ffmpeg codecs";
        let agree: Vec<Source> = (0..3).map(|i| src("unix", &format!("ffmpeg codecs {i} {i} {i}:\npacman -S ffmpeg\nok {i}"), 0, 5)).collect();
        let against: Vec<Source> = (0..3).map(|i| src("unix", &format!("For ffmpeg codecs {i} {i} {i} use the flatpak instead:\nflatpak install ffmpeg-full {i}"), 0, 5)).collect();
        let v = judge("pacman -S ffmpeg", why, &[agree.clone(), against].concat(), None, NOW);
        assert!(!v.ok && v.agreement < 0.6, "{v:?}");
        // Agreement only from old answers weighs less, but still agrees.
        let old: Vec<Source> = (0..6).map(|i| src("unix", &format!("ffmpeg codecs {i} {i} {i}:\npacman -S ffmpeg\nok {i}"), 8, 5)).collect();
        assert!(weight(&old[0], NOW) < weight(&agree[0], NOW));
        let v = judge("pacman -S --overwrite-all ffmpeg", why, &old, Some("-S, --sync  --overwrite <glob>"), NOW);
        assert_eq!(v.unknown_options, ["--overwrite-all"]);
        assert!(!v.ok);
    }

    /// Asks the real sites: `cargo test -p ojp-core --lib live_research -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn live_research() {
        crate::tools_ext::set_policy(crate::tools_ext::Policy { internet: true });
        for (cmd, why) in [("systemctl enable --now bluetooth", "turn on bluetooth at boot"), ("pacman -S ffmpeg", "install ffmpeg"), ("chmod 777 /etc/passwd", "fix login problem")] {
            let v = check(cmd, why).unwrap();
            println!("{cmd}: ok={} {}\n  {:?}", v.ok, v.summary, v.urls);
        }
    }

    #[test]
    fn dates_read_from_iso() {
        assert_eq!(iso_to_unix("2027-01-01T00:00:00Z"), NOW);
        assert_eq!(iso_to_unix("nonsense"), 0);
    }
}
