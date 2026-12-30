//! Is a game running? Used by the daemon to get its model out of the way of games (game mode).
//!
//! Looks at every process's command line (readable for other users' processes too, so this works when
//! the daemon runs as its own user): Steam starts every game through `reaper SteamLaunch AppId=...`, and
//! `[brain] game_processes` adds names (in the program's path) for games started some other way (Heroic, Lutris, itch, native).
use std::path::Path;

/// The name of a running game, if any. `extra` are parts of a program's path (or of what Java, Wine
/// and the like were told to run) that count as games too.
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
        return Some(steam_name(args, app).unwrap_or_else(|| format!("Steam game {app}")));
    }
    if program.starts_with("java") && plays_minecraft(args) {
        return Some("Minecraft".into());
    }
    // The program itself. What it was given only counts for programs that run others: an editor with
    // "Minecraft notes.txt" open is not a game.
    let runs_others = ["java", "wine", "python", "mono", "dotnet", "proton", "gamescope", "umu-run", "flatpak", "bwrap"].iter().any(|p| program.starts_with(p));
    let line = if runs_others { args.join(" ") } else { first.clone() };
    extra.iter().filter(|e| !e.trim().is_empty()).find(|e| line.contains(e.as_str())).map(|e| e.to_string())
}

/// Minecraft is Java, started by one of many launchers: known by what Java is told to run. The
/// launcher on its own (picking a version, logging in) isn't the game, and neither is a server.
fn plays_minecraft(args: &[String]) -> bool {
    const SIGNS: [&str; 7] = [
        "net.minecraft.client.main.Main",
        "-Dminecraft.launcher.brand",
        "--assetIndex",
        // Fabric, Quilt (both start the game through their own class)
        "fabricmc.loader.impl.launch.knot.KnotClient",
        "quiltmc.loader.impl.launch.knot.KnotClient",
        // Prism Launcher and MultiMC hand the rest over afterwards, not on the command line
        "org.prismlauncher.EntryPoint",
        "org.multimc.EntryPoint",
    ];
    args.iter().any(|a| SIGNS.iter().any(|s| a.contains(s)))
}

/// A Steam game's name: from Steam's own record of it, else from its folder (steamapps/common/<Name>/...).
/// Most games are started through one of Steam's runtimes or Proton, which are in that folder too.
fn steam_name(args: &[String], app: &str) -> Option<String> {
    let places: Vec<(&str, &str)> = args.iter().filter_map(|a| a.split_once("/steamapps/common/")).collect();
    for (library, _) in &places {
        if let Ok(manifest) = std::fs::read_to_string(format!("{library}/steamapps/appmanifest_{app}.acf"))
            && let Some(name) = manifest.lines().find_map(|l| l.trim().strip_prefix("\"name\"")?.trim().strip_prefix('"')?.strip_suffix('"'))
        {
            return Some(name.to_string());
        }
    }
    places.iter().filter_map(|(_, rest)| rest.split('/').next()).find(|n| !n.starts_with("SteamLinuxRuntime") && !n.starts_with("Proton")).map(str::to_string)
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
        // Started through Steam's runtime, and with nothing but the runtime to go by.
        let a = args("/x/reaper|SteamLaunch|AppId=7|--|/l/steamapps/common/SteamLinuxRuntime_soldier/_v2-entry-point|--|/l/steamapps/common/Proton 9.0/proton|/l/steamapps/common/Foo Game/foo.exe");
        assert_eq!(game_from_args(&a, &[]), Some("Foo Game".into()));
        let a = args("/x/reaper|SteamLaunch|AppId=7|--|/l/steamapps/common/SteamLinuxRuntime_soldier/_v2-entry-point");
        assert_eq!(game_from_args(&a, &[]), Some("Steam game 7".into()));
        // Steam itself and ordinary programs are not games.
        assert_eq!(game_from_args(&args("/usr/bin/steam|-silent"), &[]), None);
        assert_eq!(game_from_args(&args("/x/reaper|SteamLaunch|AppId=0"), &[]), None);
        assert_eq!(game_from_args(&args("/usr/bin/firefox"), &[]), None);
    }

    #[test]
    fn minecraft_is_found_without_being_named() {
        let mc = Some("Minecraft".to_string());
        let a = args("/usr/lib/jvm/java-21/bin/java|-Xmx4G|-Dminecraft.launcher.brand=minecraft-launcher|-cp|x.jar|net.minecraft.client.main.Main|--gameDir|/h/.minecraft");
        assert_eq!(game_from_args(&a, &[]), mc);
        let a = args("/h/.local/share/PrismLauncher/java/bin/java|-Xmx4G|-cp|NewLaunch.jar|org.prismlauncher.EntryPoint");
        assert_eq!(game_from_args(&a, &[]), mc);
        let a = args("java|-cp|y.jar|net.fabricmc.loader.impl.launch.knot.KnotClient|--assetIndex|17");
        assert_eq!(game_from_args(&a, &[]), mc);
        // The launcher, a server, or Java doing something else are not playing it.
        assert_eq!(game_from_args(&args("/usr/bin/prismlauncher"), &[]), None);
        assert_eq!(game_from_args(&args("java|-jar|server.jar|nogui"), &[]), None);
        assert_eq!(game_from_args(&args("java|-jar|tool.jar"), &[]), None);
        assert_eq!(game_from_args(&args("/usr/bin/kate|net.minecraft.client.main.Main"), &[]), None);
    }

    #[test]
    fn configured_names_count_as_games() {
        let extra = vec!["Minecraft".to_string(), "".to_string()];
        assert_eq!(game_from_args(&args("/usr/bin/java|-jar|/opt/Minecraft/launcher.jar"), &extra), Some("Minecraft".into()));
        assert_eq!(game_from_args(&args("/usr/bin/bash"), &extra), None);
        assert_eq!(game_from_args(&args("Z:\\games\\Minecraft\\game.exe"), &extra), Some("Minecraft".into()));
        // Only mentioning one isn't playing it.
        assert_eq!(game_from_args(&args("/usr/bin/kate|/home/u/Minecraft notes.txt"), &extra), None);
        assert_eq!(game_from_args(&args("bash|-c|grep Minecraft config.toml"), &extra), None);
    }

    #[test]
    fn scans_a_proc_directory() {
        let dir = std::env::temp_dir().join(format!("ojp-games-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("12")).unwrap();
        std::fs::create_dir_all(dir.join("self")).unwrap();
        std::fs::write(dir.join("12/cmdline"), b"/s/reaper\0SteamLaunch\0AppId=9\0--\0/l/steamapps/common/Foo/foo\0").unwrap();
        assert_eq!(running_in(&dir, &[]), Some("Foo".into()));
        let lib = dir.join("lib");
        std::fs::create_dir_all(lib.join("steamapps")).unwrap();
        std::fs::write(lib.join("steamapps/appmanifest_9.acf"), "\"AppState\"\n{\n\t\"appid\"\t\t\"9\"\n\t\"name\"\t\t\"Foo: The Game\"\n}\n").unwrap();
        let a = args(&format!("/s/reaper|SteamLaunch|AppId=9|--|{}/steamapps/common/SteamLinuxRuntime_soldier/x", lib.display()));
        assert_eq!(game_from_args(&a, &[]), Some("Foo: The Game".into()));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
