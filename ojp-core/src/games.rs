//! Is a game running? Used by the daemon to get its model out of the way of games (game mode).
//!
//! Looks at every process's command line (readable for other users' processes too, so this works when
//! the daemon runs as its own user): Steam starts every game through `reaper SteamLaunch AppId=...`, and
//! `[brain] game_processes` adds names for games started some other way (Heroic, Lutris, itch, native).
use std::path::Path;

/// The name of a running game, if any. `extra` are process names (or parts of a command line) that count
/// as games too.
pub fn running(extra: &[String]) -> Option<String> {
    running_in(Path::new("/proc"), extra)
}

fn running_in(proc: &Path, extra: &[String]) -> Option<String> {
    let entries = std::fs::read_dir(proc).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if !name.to_string_lossy().bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(raw) = std::fs::read(entry.path().join("cmdline")) else { continue };
        let args: Vec<String> = raw.split(|&b| b == 0).filter(|a| !a.is_empty()).map(|a| String::from_utf8_lossy(a).into_owned()).collect();
        if let Some(game) = game_from_args(&args, extra) {
            return Some(game);
        }
    }
    None
}

/// Whether one command line is a game, and its name.
fn game_from_args(args: &[String], extra: &[String]) -> Option<String> {
    let first = args.first()?;
    let program = first.rsplit('/').next().unwrap_or(first);
    if program == "reaper" && args.iter().any(|a| a == "SteamLaunch") {
        // Steam (the "Steam" entry itself, AppId=0... is not a game; neither is the Proton/runtime setup).
        let app = args.iter().find_map(|a| a.strip_prefix("AppId="))?;
        if app == "0" || app.is_empty() {
            return None;
        }
        // The game's folder (steamapps/common/<Name>/...) names it better than the number.
        let name = args.iter().find_map(|a| a.split_once("/steamapps/common/").map(|(_, rest)| rest.split('/').next().unwrap_or(rest).to_string()));
        return Some(name.unwrap_or_else(|| format!("Steam game {app}")));
    }
    let line = args.join(" ");
    extra.iter().filter(|e| !e.trim().is_empty()).find(|e| program == e.as_str() || line.contains(e.as_str())).map(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split('|').map(String::from).collect()
    }

    #[test]
    fn steam_games_are_found_by_their_launcher() {
        let a = args("/home/u/.local/share/Steam/ubuntu12_32/reaper|SteamLaunch|AppId=2282370|--|/mnt/games/steamapps/common/Combat Master/CombatMaster.x86_64");
        assert_eq!(game_from_args(&a, &[]), Some("Combat Master".into()));
        let a = args("/x/reaper|SteamLaunch|AppId=440|--|/x/run");
        assert_eq!(game_from_args(&a, &[]), Some("Steam game 440".into()));
        // Steam itself and ordinary programs are not games.
        assert_eq!(game_from_args(&args("/usr/bin/steam|-silent"), &[]), None);
        assert_eq!(game_from_args(&args("/x/reaper|SteamLaunch|AppId=0"), &[]), None);
        assert_eq!(game_from_args(&args("/usr/bin/firefox"), &[]), None);
    }

    #[test]
    fn configured_names_count_as_games() {
        let extra = vec!["Minecraft".to_string(), "".to_string()];
        assert_eq!(game_from_args(&args("/usr/bin/java|-jar|/opt/Minecraft/launcher.jar"), &extra), Some("Minecraft".into()));
        assert_eq!(game_from_args(&args("/usr/bin/bash"), &extra), None);
    }

    #[test]
    fn scans_a_proc_directory() {
        let dir = std::env::temp_dir().join(format!("ojp-games-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("12")).unwrap();
        std::fs::create_dir_all(dir.join("self")).unwrap();
        std::fs::write(dir.join("12/cmdline"), b"/s/reaper\0SteamLaunch\0AppId=9\0--\0/l/steamapps/common/Foo/foo\0").unwrap();
        assert_eq!(running_in(&dir, &[]), Some("Foo".into()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
