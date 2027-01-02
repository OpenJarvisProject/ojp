//! ojpc: a terminal client for the ojpd assistant daemon.
//!
//!   ojpc                  talk to it (one line per message; /new, /status, /unload, /quit)
//!   ojpc what time is it  ask one thing and exit
//!   ojpc --status         what is loaded, and how much graphics memory is free
//!   ojpc --unload         free the graphics card now
//!   ojpc --watch          just show reminders and other events as they happen
//!   ojpc --to DEVICE ...  use the daemon on another device (or set OJPC_TO=DEVICE)
//!   ojpc --join CODE      pair with a device showing a code from `ojpd --pair`
//!
//! Ctrl-C stops the reply being written; a second Ctrl-C quits.
use std::io::{BufRead, IsTerminal, Write};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::mpsc::{self, Receiver};

use anyhow::{Result, anyhow, bail};
use ojp_core::daemon::{ClientMsg, Connection, DaemonMsg};

static INTERRUPTS: AtomicU32 = AtomicU32::new(0);

extern "C" fn on_interrupt(_: libc::c_int) {
    if INTERRUPTS.fetch_add(1, Ordering::SeqCst) >= 1 {
        std::process::exit(130);
    }
}

fn dim(s: &str) -> String {
    if std::io::stdout().is_terminal() { format!("\x1b[2m{s}\x1b[0m") } else { s.to_string() }
}

fn bold(s: &str) -> String {
    if std::io::stdout().is_terminal() { format!("\x1b[1m{s}\x1b[0m") } else { s.to_string() }
}

/// Show an event (a reminder, game mode) on a line of its own, whatever else is on screen.
fn show_event(kind: &str, text: &str) {
    let line = match kind {
        "reminder" => bold(&format!("⏰ {text}")),
        _ => dim(&format!("  · {text}")),
    };
    if std::io::stdout().is_terminal() {
        // Over the "> " prompt, which is printed again after.
        print!("\r\x1b[2K{line}\n> ");
        let _ = std::io::stdout().flush();
    } else {
        println!("{line}");
    }
    if kind == "reminder" {
        print!("\x07"); // the terminal bell
        let _ = std::io::stdout().flush();
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("ojpc: {e:#}");
        std::process::exit(1);
    }
}

/// The client's side of a connection: messages arrive through `rx` from a reader thread, which shows
/// events itself so they appear even while waiting for typing.
struct Client {
    conn: Connection,
    rx: Receiver<DaemonMsg>,
}

impl Client {
    fn open(remote: Option<&str>, port: u16) -> Result<(Client, String)> {
        let mut conn = match remote {
            Some(device) => Connection::remote(device, port)?,
            None => Connection::open()?,
        };
        let name = match conn.recv()? {
            Some(DaemonMsg::Hello { name, .. }) => name,
            Some(DaemonMsg::Error { text }) => bail!("{text}"),
            None => bail!("lost the connection to ojpd (it stopped, or the network between us went away)"),
            _ => "assistant".into(),
        };
        let mut reader = conn.reader()?;
        let (tx, rx) = mpsc::channel();
        std::thread::spawn(move || {
            while let Ok(Some(msg)) = reader.recv() {
                match msg {
                    DaemonMsg::Event { kind, text } => show_event(&kind, &text),
                    // Chats changed on other devices: nothing to show here.
                    DaemonMsg::ChatChanged { .. } => {}
                    other => {
                        if tx.send(other).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Ok((Client { conn, rx }, name))
    }

    fn recv(&self) -> Result<DaemonMsg> {
        self.rx.recv().map_err(|_| anyhow!("lost the connection to ojpd (it stopped, or the network between us went away)"))
    }
}

fn run() -> Result<()> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if matches!(args.first().map(String::as_str), Some("-V" | "--version")) {
        println!("ojpc {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    if matches!(args.first().map(String::as_str), Some("-h" | "--help")) {
        println!(
            "ojpc [message]          talk to the ojpd assistant (no message: interactive)\n\
             ojpc --status | --unload | --watch | --version\n\
             ojpc --to DEVICE ...    use the daemon on a paired device (or OJPC_TO=DEVICE; --port N if not 47610)\n\
             ojpc --join CODE [ip[:port]] pair with a device running `ojpd --pair`"
        );
        return Ok(());
    }
    if args.first().map(String::as_str) == Some("--join") {
        let typed = args[1..].join(" ");
        let (code, addr) = ojp_core::link::pair::code_and_address(&typed).map_err(|e| anyhow!("{e} (usage: ojpc --join CODE [ip[:port]])"))?;
        let name = Connection::join(&code, addr)?;
        println!("Paired with {name}. Talk to its assistant with:  ojpc --to {name}");
        return Ok(());
    }
    let mut remote = std::env::var("OJPC_TO").ok().filter(|v| !v.is_empty());
    let mut port = 47610;
    while matches!(args.first().map(String::as_str), Some("--to" | "--port")) {
        let flag = args.remove(0);
        let value = if args.is_empty() { bail!("{flag} needs a value") } else { args.remove(0) };
        if flag == "--to" {
            remote = Some(value);
        } else {
            port = value.parse().map_err(|_| anyhow!("--port takes a number"))?;
        }
    }
    if let Some(flag) = args.first().filter(|a| a.starts_with('-') && !matches!(a.as_str(), "--status" | "--unload" | "--watch")) {
        bail!("unknown option {flag} (ojpc --help lists them)");
    }
    let (mut client, name) = Client::open(remote.as_deref(), port)?;
    unsafe {
        libc::signal(libc::SIGINT, on_interrupt as *const () as libc::sighandler_t);
    }
    match args.first().map(String::as_str) {
        Some("--status") => return command(&mut client, ClientMsg::Status),
        Some("--unload") => return command(&mut client, ClientMsg::Unload),
        Some("--watch") => {
            println!("{}", dim("Showing reminders and events; Ctrl-C quits."));
            loop {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if INTERRUPTS.load(Ordering::SeqCst) > 0 {
                    return Ok(());
                }
            }
        }
        Some(_) => return ask(&mut client, &args.join(" ")),
        None => {}
    }
    // Kept by ojpd like the apps' chats, so a conversation here can be read and continued on the phone.
    // (An older ojpd answers with an error: then it simply isn't kept.)
    client.conn.send(&ClientMsg::Open { id: None })?;
    let _ = client.recv()?;
    println!("{}", dim(&format!("Talking to {name}. /new starts over, /status, /unload, /quit.")));
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush()?;
        INTERRUPTS.store(0, Ordering::SeqCst);
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let line = line.trim();
        match line {
            "" => continue,
            "/quit" | "/exit" => return Ok(()),
            "/new" => {
                command(&mut client, ClientMsg::New)?;
                println!("{}", dim("(new conversation)"));
            }
            "/status" => command(&mut client, ClientMsg::Status)?,
            "/unload" => command(&mut client, ClientMsg::Unload)?,
            text => ask(&mut client, text)?,
        }
    }
}

/// Send a command and print its answer.
fn command(client: &mut Client, msg: ClientMsg) -> Result<()> {
    client.conn.send(&msg)?;
    match client.recv()? {
        DaemonMsg::Status { brain, free_vram_mb, game } => {
            println!("brain: {brain}");
            println!("free graphics memory: {}", free_vram_mb.map_or("unknown".into(), |m| format!("{m} MB")));
            if let Some(game) = game {
                println!("game running: {game}");
            }
        }
        DaemonMsg::Error { text } => eprintln!("error: {text}"),
        DaemonMsg::Done { text } if !text.is_empty() => println!("{}", dim(&text)),
        _ => {}
    }
    Ok(())
}

/// Send one message and show everything until it is done.
fn ask(client: &mut Client, text: &str) -> Result<()> {
    client.conn.send(&ClientMsg::Say { text: text.to_string() })?;
    // A Ctrl-C while the reply is written sends Stop.
    let mut stopper = client.conn.sender()?;
    let watcher = std::thread::spawn(move || {
        loop {
            std::thread::sleep(std::time::Duration::from_millis(100));
            match INTERRUPTS.load(Ordering::SeqCst) {
                0 => {}
                u32::MAX => return,
                _ => {
                    let _ = stopper.write_all(b"{\"type\":\"stop\"}\n");
                    return;
                }
            }
        }
    });
    let mut mid_line = false;
    // Answers that come whole (commands like /tasks) aren't streamed first.
    let mut streamed = false;
    let mut out = std::io::stdout();
    let grey = |out: &mut std::io::Stdout, mid: &mut bool, s: String| {
        if *mid {
            let _ = writeln!(out);
            *mid = false;
        }
        let _ = writeln!(out, "{}", dim(&s));
    };
    let result = loop {
        let msg = match client.recv() {
            Ok(m) => m,
            Err(e) => break Err(e),
        };
        match msg {
            DaemonMsg::Text { text } => {
                streamed = true;
                print!("{text}");
                out.flush()?;
                mid_line = !text.ends_with('\n');
            }
            DaemonMsg::Notice { text } => grey(&mut out, &mut mid_line, format!("  · {text}")),
            DaemonMsg::Tool { call } => grey(&mut out, &mut mid_line, format!("  ⚙ {call}")),
            DaemonMsg::ToolResult { text, ok } => {
                let first = text.lines().next().unwrap_or("").chars().take(100).collect::<String>();
                grey(&mut out, &mut mid_line, format!("    {} {first}", if ok { "→" } else { "✗" }));
            }
            DaemonMsg::Ask { question, pin: true, .. } => {
                if mid_line {
                    println!();
                    mid_line = false;
                }
                println!("{question}");
                // Scripted (OJPC_PIN): typed without reading the terminal.
                let typed = match std::env::var("OJPC_PIN") {
                    Ok(p) => p,
                    Err(_) => secret("Your PIN to go ahead (Enter alone = no): ")?,
                };
                let typed = typed.trim().to_string();
                client.conn.send(&ClientMsg::Approve { yes: !typed.is_empty(), always: false, pin: (!typed.is_empty()).then_some(typed) })?;
            }
            DaemonMsg::Ask { question, always, .. } => {
                if mid_line {
                    println!();
                    mid_line = false;
                }
                match &always {
                    Some(what) => print!("{question} [y/N, a = yes and {what}] "),
                    None => print!("{question} [y/N] "),
                }
                out.flush()?;
                let mut answer = String::new();
                // Scripted (OJPC_APPROVE=no or yes): answered without reading a line, which is the next request.
                match std::env::var("OJPC_APPROVE") {
                    Ok(given) if !given.is_empty() => {
                        println!("{given}");
                        answer = given;
                    }
                    _ => {
                        std::io::stdin().lock().read_line(&mut answer)?;
                    }
                }
                let answer = answer.trim().to_lowercase();
                let always = always.is_some() && matches!(answer.as_str(), "a" | "always");
                let yes = always || matches!(answer.as_str(), "y" | "yes" | "ok" | "sure" | "go" | "do it");
                client.conn.send(&ClientMsg::Approve { yes, always, pin: None })?;
            }
            DaemonMsg::Done { text } => {
                if !streamed && !text.is_empty() {
                    println!("{text}");
                }
                break Ok(());
            }
            DaemonMsg::Error { text } => {
                if mid_line {
                    println!();
                    mid_line = false;
                }
                eprintln!("error: {text}");
                break Ok(());
            }
            DaemonMsg::Hello { .. }
            | DaemonMsg::Call { .. }
            | DaemonMsg::Status { .. }
            | DaemonMsg::Event { .. }
            | DaemonMsg::Chats { .. }
            | DaemonMsg::Chat { .. }
            | DaemonMsg::Opened { .. }
            | DaemonMsg::ChatChanged { .. } => {}
        }
    };
    if mid_line {
        println!();
    }
    INTERRUPTS.store(u32::MAX, Ordering::SeqCst);
    let _ = watcher.join();
    if result.is_err() {
        bail!("lost the connection to ojpd (it stopped, or the network between us went away)");
    }
    result
}

/// A line typed without showing it (a PIN).
fn secret(prompt: &str) -> std::io::Result<String> {
    use std::io::{BufRead, Write};
    eprint!("{prompt}");
    std::io::stderr().flush()?;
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
    read.map(|_| line)
}
