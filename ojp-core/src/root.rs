//! Talking to the root helper (`ojp-root`, a separate service the user installs with
//! sudo). ojpd itself never runs as root: it asks the helper, which snapshots first,
//! wants the owner's PIN for what can't be undone, and refuses its own controls.

use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Result, bail};
pub use ojp_root::classify::Class;
pub use ojp_root::proto::{Reply, Request};

fn socket() -> PathBuf {
    std::env::var_os("OJP_ROOT_SOCKET").map(PathBuf::from).unwrap_or_else(|| ojp_root::proto::SOCKET.into())
}

/// Is the helper installed and running? (Its socket is there.)
pub fn available() -> bool {
    socket().exists()
}

pub const NOT_INSTALLED: &str = "the root helper isn't installed or isn't running, so nothing can be run as root. Tell the user: it is installed once with `sudo ./install-ojp-root.sh` from the OJP bundle (or started with `sudo systemctl start ojp-root`).";

pub fn ask(request: &Request, wait: Duration) -> Result<Reply> {
    if !available() {
        bail!(NOT_INSTALLED);
    }
    ojp_root::proto::call(&socket(), request, wait).map_err(|e| anyhow::anyhow!("couldn't reach the root helper: {e}"))
}

pub fn check(command: &str) -> Result<Class> {
    match ask(&Request::Check { command: command.into() }, Duration::from_secs(10))? {
        Reply::Class { class } => Ok(class),
        Reply::Error { why } => bail!(why),
        other => bail!("unexpected answer from the root helper: {other:?}"),
    }
}

/// Run as root; commands may take a while (updates).
pub fn run(command: &str, why: &str, pin: Option<String>) -> Result<Reply> {
    ask(&Request::Run { command: command.into(), why: why.into(), pin }, Duration::from_secs(3 * 3600))
}

/// For the tool registry (a deferred task the user said yes to later): runs only what needs no PIN.
pub fn run_tool(command: &str, why: &str) -> Result<String> {
    match run(command, why, None)? {
        Reply::Ran { code, output, snapshot, .. } => Ok(ran_text(code, &output, snapshot.as_deref())),
        Reply::NeedsPin { why, .. } => bail!("that needs the owner's PIN ({why}), which can only be typed while they're there"),
        Reply::Refused { why } => bail!("the root helper refused: {why}"),
        Reply::Error { why } => bail!(why),
        other => bail!("unexpected answer from the root helper: {other:?}"),
    }
}

/// What a finished root command says back.
pub fn ran_text(code: i32, output: &str, snapshot: Option<&str>) -> String {
    let output = crate::tools::clip(output.trim(), 2500);
    let head = match (code, snapshot) {
        (0, Some(s)) => format!("Done as root (a snapshot, {s}, was taken first, so it can be undone)."),
        (0, None) => "Done as root (no snapshot could be taken first).".to_string(),
        (c, _) => format!("The command failed as root (exit code {c})."),
    };
    // pacman -Sc without --noconfirm: it asked, and no one was there to answer.
    let asked = ["[Y/n]", "[y/N]", "[Y/N]", "Proceed with", "Do you want to continue"].iter().any(|q| output.contains(q));
    let head = if code != 0 && asked {
        format!("{head} It stopped at a question: root commands have no terminal, so nothing can answer. Add --noconfirm (pacman, yay, paru) or -y (apt, dnf) and run it again.")
    } else {
        head
    };
    let head = if output.contains("(nothing freed).") {
        format!("{head} The disk has no more free space than before: nothing was freed, so don't say that space was freed or a cache was cleared.")
    } else {
        head
    };
    if output.is_empty() { head } else { format!("{head} Output:\n{output}") }
}
