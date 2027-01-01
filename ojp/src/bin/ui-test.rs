//! Headless check of the app's real logic (ui/glue.rs) with Slint's testing backend: flips Settings to the
//! uncensored model on a data folder that has no such model and reports what the chat page then shows.
//!   cargo run -p ojp --no-default-features --features uitest --bin ui-test
slint::include_modules!();

#[path = "../../../ui/glue.rs"]
mod glue;

use slint::Model;
use std::time::Duration;

/// `ui-test service STEP...` drives the app against a running ojpd (OJPD_SOCKET; give it folders of its own
/// with XDG_CONFIG_HOME and XDG_DATA_HOME). A step is a message to send (yes is answered to questions, or no
/// if it starts with "no:"), @new, @open (the newest saved chat),
/// @pair CODE or @wait SECONDS. With OJP_PHONE_TOOLS it plays a phone.
fn service(steps: Vec<String>) -> anyhow::Result<()> {
    let (config_path, data_dir) = ojp_core::config::desktop_paths();
    if ojp_core::tools::phone_mode() {
        // A phone where everything works.
        ojp_core::platform::install(|method, arg| {
            if !matches!(method, "busy" | "notify_reply" | "keepalive_get" | "shizuku_state") {
                println!("   PHONE: {method} {arg}");
            }
            Ok(match method {
                "battery" | "info" => "battery: 63%, not charging".into(),
                "contact" => "Mia: +1 555 0100".into(),
                _ => "ok".into(),
            })
        });
    }
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    let drive = move |ui: slint::Weak<AppWindow>| {
        let wait = |limit: u64| {
            for _ in 0..limit * 5 {
                std::thread::sleep(Duration::from_millis(200));
                let (tx, rx) = std::sync::mpsc::channel();
                let _ = ui.upgrade_in_event_loop(move |ui| {
                    let c = ui.global::<Chat>();
                    let _ = tx.send((c.get_busy(), c.get_question().to_string()));
                });
                match rx.recv_timeout(Duration::from_secs(5)) {
                    Ok((_, q)) if !q.is_empty() => return Some(q),
                    Ok((false, _)) => return None,
                    _ => {}
                }
            }
            println!("   TIMED OUT");
            None
        };
        let show = |from: &'static str| {
            let (tx, rx) = std::sync::mpsc::channel();
            let _ = ui.upgrade_in_event_loop(move |ui| {
                let c = ui.global::<Chat>();
                println!("== {from} | status: {} | chats: {} | download panel: {}", c.get_status(), c.get_chats().row_count(), c.get_download_needed());
                for m in c.get_messages().iter() {
                    println!("   {} {} ({})", if m.from_user { ">" } else { "<" }, m.text, m.meta);
                }
                let _ = tx.send(());
            });
            let _ = rx.recv_timeout(Duration::from_secs(5));
        };
        wait(10);
        show("start");
        for step in steps {
            println!("\n# {step}");
            let (yes, text) = step.strip_prefix("no:").map_or((true, step.as_str()), |t| (false, t));
            if let Some(s) = text.strip_prefix("@wait ") {
                std::thread::sleep(Duration::from_secs(s.parse().unwrap_or(1)));
            } else {
                let text = text.to_string();
                let _ = ui.upgrade_in_event_loop(move |ui| {
                    let c = ui.global::<Chat>();
                    match text.as_str() {
                        "@new" => c.invoke_clear(),
                        t if t.starts_with("@pair ") => ui.global::<Settings>().invoke_pair_join(t[6..].into()),
                        "@open" => c.invoke_open_chat(c.get_chats().row_data(0).map(|c| c.id).unwrap_or_default()),
                        _ => c.invoke_send(text.into()),
                    }
                });
                std::thread::sleep(Duration::from_millis(500));
                while let Some(q) = wait(90) {
                    println!("   ASKED: {q} -> {}", if yes { "yes" } else { "no" });
                    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Chat>().invoke_answer(yes));
                    std::thread::sleep(Duration::from_millis(300));
                }
            }
            if text.starts_with("@pair ") {
                std::thread::sleep(Duration::from_secs(22)); // a pairing that has to look twice
                let _ = ui.upgrade_in_event_loop(|ui| println!("   pairing: {} | brain choice {}", ui.global::<Settings>().get_pair_message(), ui.global::<Settings>().get_brain()));
            }
            show("after");
        }
        let _ = ui.upgrade_in_event_loop(|_| {
            let _ = slint::quit_event_loop();
        });
    };
    glue::run(glue::Setup {
        config,
        config_path,
        data_dir,
        locations: Vec::new(),
        setup_hint: String::new(),
        warning,
        set_dynamic_colors: None,
        set_light_status_bar: None,
        set_back_handler: None,
        set_keyboard_on_return: None,
        test_hook: Some(Box::new(move |ui| {
            std::thread::spawn(move || drive(ui));
        })),
    })
}

/// `ui-test popup-back`: the phone's Back button with a chat's menu open closes only the menu.
fn popup_back() -> anyhow::Result<()> {
    let root = std::env::temp_dir().join(format!("ojp-uitest-{}", std::process::id()));
    let data_dir = root.join("data");
    std::fs::create_dir_all(data_dir.join("chats"))?;
    std::fs::write(data_dir.join("chats").join("a.json"), r#"{"id":"a","title":"A made-up chat","updated":1,"messages":[{"from_user":true,"text":"hi","meta":""}]}"#)?;
    let config_path = root.join("config.toml");
    unsafe {
        std::env::set_var("OJP_LINK_DIR", root.join("link"));
        std::env::set_var("XDG_DATA_HOME", &root);
    }
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    let ok = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let result = ok.clone();
    glue::run(glue::Setup {
        config,
        config_path,
        data_dir,
        locations: Vec::new(),
        setup_hint: String::new(),
        warning,
        set_dynamic_colors: None,
        set_light_status_bar: None,
        set_back_handler: None,
        set_keyboard_on_return: None,
        // Once the event loop runs (the hook comes before it starts). Needs SLINT_EMIT_DEBUG_INFO=1 at build time.
        test_hook: Some(Box::new(move |weak| slint::Timer::single_shot(Duration::from_millis(300), move || {
            let ui = weak.upgrade().unwrap();
            let menu_shown = |ui: &AppWindow| {
                use i_slint_backend_testing::ElementHandle;
                ElementHandle::find_by_element_type_name(ui, "Text").any(|t| t.accessible_label().is_some_and(|l| l == "Rename"))
            };
            let dots = i_slint_backend_testing::ElementHandle::find_by_accessible_label(&ui, "Chat options").next();
            let Some(dots) = dots else {
                println!("no chat row with a menu button");
                let _ = slint::quit_event_loop();
                return;
            };
            // A step at a time, as a person would: Slint runs change handlers between turns of the event loop.
            dots.invoke_accessible_default_action();
            let shown = menu_shown(&ui);
            slint::Timer::single_shot(Duration::from_millis(200), move || {
                let ui = weak.upgrade().unwrap();
                let back = ui.invoke_go_back();
                slint::Timer::single_shot(Duration::from_millis(200), move || {
                    let ui = weak.upgrade().unwrap();
                    let after = menu_shown(&ui);
                    // Opened again, Back is for the menu again: nothing was left counted as open or closed.
                    dots.invoke_accessible_default_action();
                    slint::Timer::single_shot(Duration::from_millis(200), move || {
                        let ui = weak.upgrade().unwrap();
                        let again = menu_shown(&ui);
                        let back2 = ui.invoke_go_back();
                        slint::Timer::single_shot(Duration::from_millis(200), move || {
                            let ui = weak.upgrade().unwrap();
                            let after2 = menu_shown(&ui);
                            println!("menu shown: {shown}; Back handled: {back}; menu after Back: {after}; shown again: {again}; Back handled: {back2}; after: {after2}");
                            ok.store(shown && back && !after && again && back2 && !after2, std::sync::atomic::Ordering::Relaxed);
                            let _ = slint::quit_event_loop();
                        });
                    });
                });
            });
        }))),
    })?;
    println!("{}", if result.load(std::sync::atomic::Ordering::Relaxed) { "PASS" } else { "FAIL" });
    std::process::exit(if result.load(std::sync::atomic::Ordering::Relaxed) { 0 } else { 1 });
}

fn main() -> anyhow::Result<()> {
    i_slint_backend_testing::init_integration_test_with_system_time();
    let mut args = std::env::args().skip(1);
    match args.next().as_deref() {
        Some("service") => return service(args.collect()),
        Some("popup-back") => return popup_back(),
        _ => {}
    }
    let root = std::env::temp_dir().join(format!("ojp-uitest-{}", std::process::id()));
    let data_dir = root.join("data");
    std::fs::create_dir_all(data_dir.join("models"))?;
    // The user's state: classic models present (so nothing is missing), the uncensored one absent.
    for f in ["router.gguf", "main.gguf"] {
        std::fs::write(data_dir.join("models").join(f), b"")?;
    }
    let config_path = root.join("config.toml");
    unsafe {
        std::env::set_var("OJP_LINK_DIR", root.join("link"));
        std::env::set_var("XDG_DATA_HOME", &root);
    }
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    glue::run(glue::Setup {
        config,
        config_path: config_path.clone(),
        data_dir,
        locations: Vec::new(),
        setup_hint: String::new(),
        warning,
        set_dynamic_colors: None,
        set_light_status_bar: None,
        set_back_handler: None,
        set_keyboard_on_return: None,
        test_hook: Some(Box::new(|ui| {
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(3));
                let _ = ui.upgrade_in_event_loop(|ui| {
                    println!("before: download-needed={}", ui.global::<Chat>().get_download_needed());
                    let s = ui.global::<Settings>();
                    s.set_profile(1);
                    s.invoke_changed();
                });
                std::thread::sleep(Duration::from_secs(20));
                let _ = ui.upgrade_in_event_loop(|ui| {
                    let c = ui.global::<Chat>();
                    println!("after:  download-needed={} progress={} targets={}", c.get_download_needed(), c.get_download_progress(), c.get_download_targets().row_count());
                    println!("        text={:?}", c.get_download_text().to_string());
                    println!("        status={:?}", c.get_status().to_string());
                    let _ = slint::quit_event_loop();
                });
            });
        })),
    })?;
    println!("config after:\n{}", std::fs::read_to_string(&config_path).unwrap_or_default().lines().filter(|l| !l.trim_start().starts_with('#') && !l.trim().is_empty()).collect::<Vec<_>>().join("\n"));
    Ok(())
}
