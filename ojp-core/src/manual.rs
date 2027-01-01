//! What a program does and how to use it: from tldr, the man page or `--help` on this computer, else from
//! the web. What was found is written down in ~/.local/share/ojp/programs/<name>.txt, so the next time the
//! assistant knows it without looking again (and it can add what it learned by using it).

use std::path::PathBuf;

use anyhow::{Result, bail};

/// Most characters kept of each source.
const KEPT: usize = 1800;

fn notes_dir() -> PathBuf {
    crate::config::desktop_paths().1.join("programs")
}

/// A program's name as typed in a terminal: "ffmpeg", "yt-dlp", "7z". Nothing that a shell would read as more.
fn valid(name: &str) -> bool {
    !name.is_empty() && name.len() <= 40 && !name.starts_with(['-', '.']) && name.chars().all(|c| c.is_ascii_alphanumeric() || "._+-".contains(c))
}

/// The man page's description and the start of its options, without the formatting.
fn man_page(name: &str) -> Option<String> {
    let page = crate::commands::output_of(&format!("MANWIDTH=90 GROFF_NO_SGR=1 man {name} 2>/dev/null | col -bx"))?;
    // Colour codes that got through anyway: ESC [ ... m (col keeps the rest of them without the ESC).
    let page = strip_colour(&page);
    let mut kept = String::new();
    let mut section = "";
    for line in page.lines() {
        if !line.starts_with(' ') && !line.trim().is_empty() {
            section = line.trim();
            if matches!(section, "NAME" | "SYNOPSIS" | "DESCRIPTION" | "OPTIONS" | "EXAMPLES" | "EXAMPLE") {
                kept.push_str(section);
                kept.push('\n');
            }
            continue;
        }
        if matches!(section, "NAME" | "SYNOPSIS" | "DESCRIPTION" | "OPTIONS" | "EXAMPLES" | "EXAMPLE") && !line.trim().is_empty() {
            kept.push_str("  ");
            kept.push_str(line.trim());
            kept.push('\n');
        }
        if kept.len() > KEPT {
            break;
        }
    }
    (!kept.is_empty()).then(|| crate::tools::clip(&kept, KEPT))
}

fn strip_colour(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\u{1b}' {
            if chars.peek() == Some(&'[') {
                chars.next();
            }
            while chars.next().is_some_and(|c| !c.is_ascii_alphabetic()) {}
            continue;
        }
        out.push(c);
    }
    out
}

/// How to use a program, from what was written down before, or looked up now and written down.
pub fn program_help(name: &str) -> Result<String> {
    let name = name.trim().trim_matches('`');
    let name = name.split_whitespace().next().unwrap_or_default();
    if !valid(name) {
        bail!("give just the program's name, such as ffmpeg");
    }
    let file = notes_dir().join(format!("{name}.txt"));
    if let Ok(known) = std::fs::read_to_string(&file) {
        return Ok(format!("What I wrote down about {name} before:\n{known}"));
    }
    let mut found = Vec::new();
    if let Some(t) = crate::commands::output_of(&format!("tldr {name} 2>/dev/null")) {
        found.push(format!("[tldr]\n{}", crate::tools::clip(t.trim(), KEPT)));
    }
    if let Some(m) = man_page(name) {
        found.push(format!("[man page]\n{m}"));
    }
    let installed = crate::commands::output_of(&format!("command -v {name}")).is_some();
    // Its own --help only when nothing else says how: it runs the program (where it can't change anything).
    if found.is_empty()
        && installed
        && let Some(h) = crate::commands::output_of(&format!("{name} --help 2>&1 | head -60"))
    {
        found.push(format!("[{name} --help]\n{}", crate::tools::clip(h.trim(), KEPT)));
    }
    if found.is_empty()
        && crate::tools_ext::internet_on()
        && let Ok(web) = crate::tools_ext::web_search(&format!("{name} linux command usage"))
    {
        found.push(format!("[from the web]\n{}", crate::tools::clip(web.trim(), KEPT)));
    }
    if found.is_empty() {
        bail!("{name}: no tldr page, man page or --help here{}. It may not be installed; say so instead of guessing how it works", if crate::tools_ext::internet_on() { ", and nothing on the web" } else { " (web access is off)" });
    }
    let text = format!("{name} ({}):\n{}", if installed { "installed" } else { "not installed here" }, found.join("\n\n"));
    std::fs::create_dir_all(notes_dir())?;
    std::fs::write(&file, &text)?;
    Ok(format!("{text}\n[Written down in {}, so it is known next time.]", file.display()))
}

#[cfg(test)]
mod tests {
    #[test]
    fn only_plain_program_names() {
        use super::valid;
        assert!(valid("ffmpeg") && valid("yt-dlp") && valid("7z") && valid("g++"));
        assert!(!valid("ls; rm -rf ~") && !valid("-rf") && !valid("../x") && !valid("$(id)") && !valid(""));
    }
}
