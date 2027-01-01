//! `ojp-root`: the root helper's service and the owner's commands for it.

use std::io::{BufRead, Write};
use std::process::ExitCode;
use std::time::Duration;

use ojp_root::policy::Paths;
use ojp_root::proto::{self, Reply, Request};
use ojp_root::server::{self, Asker, Helper};
use ojp_root::setup;

const HELP: &str = "\
ojp-root: the OpenJarvisProject root helper

  sudo ojp-root init <user>     write /etc/ojp/root.toml for <user>'s ojpd
  sudo ojp-root set-pin         choose the PIN you approve risky things with
  sudo ojp-root serve           run the service (systemd does this)
  ojp-root status               is it on, how many snapshots, free space
  ojp-root snapshots            list snapshots
  ojp-root check <command>      how a command would be treated
  ojp-root plan                 the one-time setup this machine needs
  sudo ojp-root setup           carry it out
  sudo ojp-root snapshot [label]  take one now (--package: for package-manager hooks)
  sudo ojp-root rollback <id>   boot into snapshot <id> from the next boot on
  sudo ojp-root restore <id> <path>  put one file back from snapshot <id>
  sudo ojp-root prune           delete the snapshots the rules don't keep
  ojp-root log [lines]          what the helper did

Turn it off: sudo systemctl stop ojp-root
";

fn root() -> bool {
    unsafe { libc::geteuid() == 0 }
}

/// Root runs things itself; the owner asks the running service.
fn ask(request: Request) -> Result<Reply, String> {
    if root() {
        let mut helper = Helper::load(Paths::system())?;
        return Ok(helper.handle(request, Asker::Root));
    }
    let reached = proto::call(std::path::Path::new(proto::SOCKET), &request, Duration::from_secs(3600));
    match (reached, &request) {
        (Ok(reply), _) => Ok(reply),
        // Looking needs no root: answer here with the default rules.
        (Err(_), Request::Check { .. } | Request::Plan) => Ok(Helper::new(Paths::system(), ojp_root::policy::Policy::default()).handle(request, Asker::Owner)),
        (Err(e), _) => Err(format!("couldn't reach the root helper ({e}). Is it running? systemctl status ojp-root")),
    }
}

fn show(reply: Reply) -> Result<(), String> {
    match reply {
        Reply::Class { class } => println!("{class:?}"),
        Reply::Ran { code, output, snapshot, seconds } => {
            print!("{output}");
            println!("(exit {code}, {seconds}s{})", snapshot.map(|s| format!(", snapshot {s} first")).unwrap_or_default());
        }
        Reply::NeedsPin { why, .. } => return Err(format!("needs the PIN: {why}")),
        Reply::Refused { why } => return Err(format!("refused: {why}")),
        Reply::Status { status: s } => {
            println!("ojp-root {}", s.version);
            if s.snapshots_on {
                println!("Snapshots: on, {} kept", s.snapshot_count);
            } else {
                println!("Snapshots: off ({})", s.snapshots_why_not);
            }
            println!("Free space: {}% (the oldest snapshots go below {}%)", s.free_percent, s.min_free_percent);
            if !s.uncovered.is_empty() {
                println!("Not covered by snapshots: {}", s.uncovered.join(", "));
            }
            println!("PIN: {}", if s.pin_set { "set" } else { "not set (sudo ojp-root set-pin)" });
            if s.pin_locked_for > 0 {
                println!("PIN locked for {} more minutes after wrong tries", s.pin_locked_for.div_ceil(60));
            }
        }
        Reply::Snapshots { snapshots } => {
            for s in snapshots {
                println!("{}  {:?}{}  {}", s.id, s.kind, if s.pinned { " (kept)" } else { "" }, s.label);
            }
        }
        Reply::Plan { plan } => print!("{}", setup::describe(&plan)),
        Reply::Text { text } => println!("{text}"),
        Reply::Lines { lines } => lines.iter().for_each(|l| println!("{l}")),
        Reply::Error { why } => return Err(why),
    }
    Ok(())
}

/// Read a line without showing it.
fn secret(prompt: &str) -> Result<String, String> {
    eprint!("{prompt}");
    let _ = std::io::stderr().flush();
    let mut old: libc::termios = unsafe { std::mem::zeroed() };
    let tty = unsafe { libc::tcgetattr(0, &mut old) } == 0;
    if tty {
        let mut quiet = old;
        quiet.c_lflag &= !libc::ECHO;
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &quiet) };
    }
    let mut line = String::new();
    let read = std::io::stdin().lock().read_line(&mut line);
    if tty {
        unsafe { libc::tcsetattr(0, libc::TCSANOW, &old) };
        eprintln!();
    }
    read.map_err(|e| e.to_string())?;
    Ok(line.trim().to_string())
}

fn uid_of(user: &str) -> Result<u32, String> {
    if let Ok(n) = user.parse() {
        return Ok(n);
    }
    let c = std::ffi::CString::new(user).map_err(|_| "bad user name")?;
    let pw = unsafe { libc::getpwnam(c.as_ptr()) };
    if pw.is_null() {
        return Err(format!("there's no user {user}"));
    }
    Ok(unsafe { (*pw).pw_uid })
}

fn need_root(what: &str) -> Result<(), String> {
    if root() { Ok(()) } else { Err(format!("{what} needs root: sudo ojp-root {what}")) }
}

fn main_inner(args: &[String]) -> Result<(), String> {
    let arg = |i: usize| args.get(i).map(String::as_str);
    match arg(0) {
        None | Some("help" | "--help" | "-h") => {
            print!("{HELP}");
            Ok(())
        }
        Some("--version") => {
            println!("ojp-root {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Some("serve") => {
            need_root("serve")?;
            server::serve(Helper::load(Paths::system())?)
        }
        Some("init") => {
            need_root("init")?;
            let user = arg(1).ok_or("whose ojpd? sudo ojp-root init <user>")?;
            println!("{}", server::init(&Paths::system(), uid_of(user)?)?);
            Ok(())
        }
        Some("set-pin") => {
            need_root("set-pin")?;
            let a = secret("New PIN (6-12 digits): ")?;
            ojp_root::pin::acceptable(&a)?;
            if secret("Again: ")? != a {
                return Err("the two didn't match".into());
            }
            server::set_pin(&Paths::system(), &a)?;
            println!("PIN set. The running helper uses it from now on.");
            Ok(())
        }
        Some("status") => show(ask(Request::Status)?),
        Some("snapshots") => show(ask(Request::Snapshots)?),
        Some("check") => show(ask(Request::Check { command: args[1..].join(" ") })?),
        Some("plan") => show(ask(Request::Plan)?),
        Some("setup") => {
            need_root("setup")?;
            let helper = Helper::load(Paths::system())?;
            let plan = setup::plan(&setup::gather(&helper.paths));
            print!("{}", setup::describe(&plan));
            if plan.steps.is_empty() {
                return Ok(());
            }
            eprint!("\nCarry out these steps? [y/N] ");
            let mut yes = String::new();
            std::io::stdin().lock().read_line(&mut yes).map_err(|e| e.to_string())?;
            if !matches!(yes.trim(), "y" | "Y" | "yes") {
                return Err("nothing was changed".into());
            }
            show(ask(Request::Setup { pin: None })?)
        }
        Some("snapshot") if arg(1) == Some("--package") => {
            need_root("snapshot")?;
            // Never block a package change: a failure is only reported.
            match Helper::load(Paths::system()).and_then(|mut h| h.package_snapshot()) {
                Ok(Some(id)) => println!("ojp-root: snapshot {id} taken"),
                Ok(None) => {}
                Err(e) => eprintln!("ojp-root: no snapshot ({e})"),
            }
            Ok(())
        }
        Some("snapshot") => {
            need_root("snapshot")?;
            show(ask(Request::Snapshot { label: if args.len() > 1 { args[1..].join(" ") } else { "taken by hand".into() } })?)
        }
        Some("rollback") => {
            need_root("rollback")?;
            show(ask(Request::Rollback { id: arg(1).ok_or("which snapshot? ojp-root snapshots lists them")?.into(), pin: None })?)
        }
        Some("restore") => {
            need_root("restore")?;
            let (Some(id), Some(path)) = (arg(1), arg(2)) else { return Err("sudo ojp-root restore <snapshot> <full path>".into()) };
            show(ask(Request::Restore { id: id.into(), path: path.into(), pin: None })?)
        }
        Some("prune") => {
            need_root("prune")?;
            let mut helper = Helper::load(Paths::system())?;
            let gone = helper.prune();
            println!("Deleted {} snapshot(s){}", gone.len(), if gone.is_empty() { String::new() } else { format!(": {}", gone.join(", ")) });
            Ok(())
        }
        Some("log") => show(ask(Request::Log { lines: arg(1).and_then(|n| n.parse().ok()).unwrap_or(30) })?),
        Some(other) => Err(format!("unknown command {other:?}; ojp-root help lists them")),
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match main_inner(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ojp-root: {e}");
            ExitCode::FAILURE
        }
    }
}
