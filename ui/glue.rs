// UI <-> engine glue shared by the desktop and Android apps (each includes
// this file with #[path] and provides AppWindow/Chat/Settings/Message
// through slint::include_modules!). A worker thread owns the engine, the
// saved chats and the settings file, so model loading and generation never
// block the UI; it reports back through slint's event loop.
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use ojp_core::chats::{ChatInfo, ChatStore, StoredChat, StoredMessage, clean_tags};
use ojp_core::download::{self, Item};
use ojp_core::storage::{self, Location};
use ojp_core::{Config, Engine, Event};
use slint::{ComponentHandle, Model, ModelRc, StyledText, VecModel};

mod service;
#[cfg(target_os = "android")]
pub(crate) use service::report;
use service::Service;

use crate::{AppWindow, Block, Chat, ChatSummary, Device, Message, Popups, Settings, Suggestion};

enum Request {
    Ask(String),
    /// Start a new, empty chat.
    NewChat,
    OpenChat(String),
    DeleteChat(String),
    RenameChat(String, String),
    /// Archived or not, and its tags as typed ("work, trip").
    OrganizeChat(String, bool, String),
    /// Download missing models into `Setup::locations[i]`, or into the
    /// current location for a negative index; the bool is "include the
    /// main model".
    Download(i32, bool),
    /// A request from a paired device, to be carried out by the engine.
    Incoming(ojp_core::link::Incoming),
    /// Refresh the list of paired devices (and share memories now and then).
    Devices,
    /// The Shizuku button in Settings.
    ShizukuAction,
    /// Try every phone ability and write the report into the chat; true also flips the switches briefly.
    PhoneCheck(bool),
    /// 0 this device, 1 a paired device's model if this one has none, 2 whenever reachable.
    Brain(i32),
    SetDevice { name: String, chat: bool, ask: i32, notify: bool, sync: bool },
    Unpair(String),
    Settings { profile: i32, theme: i32, dynamic_colors: bool, main_enabled: bool, tts_enabled: bool, tts_mix: ojp_core::tts::MixSlots, tts_speed: i32, tts_engine: i32, tts_moss_voice: i32, tts_clarity: i32 },
    /// Play a sample in the current settings.
    Preview,
    /// Something ojpd announced: a reminder is due, game mode unloaded the model.
    ServiceEvent { kind: String, text: String },
    /// A chat kept by ojpd changed, perhaps on another device: it has `messages` messages now.
    ChatChanged { id: String, messages: usize, deleted: bool },
    /// Copy a chat ojpd keeps (not on this device) to the clipboard.
    CopyChat(String),
    /// The chat list was opened: bring it up to date.
    RefreshList,
    /// The connection to ojpd with this number ended.
    ServiceGone(u64),
    /// Settings was opened: what ojpd has loaded and the tasks, as they are now.
    ServiceRefresh,
    /// Settings' "Free the graphics card now".
    ServiceUnload,
    /// "approve", "deny" or "cancel" for this task (ojpd's /task).
    TaskAction(i32, String),
}

/// Everything the platform-specific `main` provides.
pub struct Setup {
    pub config: Config,
    pub config_path: PathBuf,
    pub data_dir: PathBuf,
    /// Places the user may keep models (phone storage, SD card). With
    /// fewer than two there is nothing to choose.
    pub locations: Vec<Location>,
    /// Shown if no model can be loaded and none can be downloaded.
    pub setup_hint: String,
    /// Shown as the first message (e.g. an unreadable settings file).
    pub warning: Option<String>,
    /// Applies the "dynamic colours" setting; None where unsupported.
    pub set_dynamic_colors: Option<fn(bool)>,
    /// Picks light or dark system status-bar icons; None where unsupported.
    pub set_light_status_bar: Option<fn(bool)>,
    /// Android: lets the app handle the Back button (the handler returns whether it did).
    pub set_back_handler: Option<fn(Box<dyn Fn() -> bool>)>,
    /// Android: whether the keyboard may open by itself when the app comes back to the front.
    pub set_keyboard_on_return: Option<fn(bool)>,
    /// For the headless UI tests only: called once with the window just before it runs.
    pub test_hook: Option<Box<dyn FnOnce(slint::Weak<AppWindow>) + Send>>,
}

/// The model choice in Settings: 0 classic, 1 uncensored 0.8B, 2 uncensored 2B (Developer option).
fn profile_index(profile: &str) -> i32 {
    match profile {
        "uncensored" => 1,
        "uncensored-2b" => 2,
        _ => 0,
    }
}

fn profile_id(index: i32) -> &'static str {
    match index {
        1 => "uncensored",
        2 => "uncensored-2b",
        _ => "classic",
    }
}

fn theme_index(theme: &str) -> i32 {
    match theme {
        "light" => 1,
        "dark" => 2,
        _ => 0,
    }
}

/// Show the window and run until it closes.
pub fn run(mut setup: Setup) -> anyhow::Result<()> {
    let test_hook = setup.test_hook.take();
    let setup_back_handler = setup.set_back_handler;
    // The link keys, memories and reminders live under the app's own folder on Android.
    if cfg!(target_os = "android") && std::env::var_os("XDG_DATA_HOME").is_none() {
        // SAFETY: nothing else is running yet.
        unsafe { std::env::set_var("XDG_DATA_HOME", &setup.data_dir) };
    }
    let ui = AppWindow::new()?;
    let assistant_name = setup.config.persona.name.clone();
    let chat = ui.global::<Chat>();
    chat.set_assistant_name(setup.config.persona.name.clone().into());
    let messages = Rc::new(VecModel::<Message>::default());
    if let Some(warning) = setup.warning.take() {
        messages.push(reply(&warning, "settings"));
    }
    chat.set_messages(messages.clone().into());
    chat.set_busy(true);
    chat.set_status("Loading models…".into());

    let settings = ui.global::<Settings>();
    settings.set_version(env!("CARGO_PKG_VERSION").into());
    settings.set_theme(theme_index(&setup.config.ui.theme));
    settings.set_dynamic_colors(setup.config.ui.dynamic_colors);
    settings.set_material(setup.config.ui.material);
    settings.set_keyboard_on_return(setup.config.ui.keyboard_on_return);
    settings.set_keyboard_on_return_supported(setup.set_keyboard_on_return.is_some());
    if let Some(apply) = setup.set_keyboard_on_return {
        apply(setup.config.ui.keyboard_on_return);
    }
    let apply_keyboard = setup.set_keyboard_on_return;
    settings.on_keyboard_on_return_changed({
        let (weak, path) = (ui.as_weak(), setup.config_path.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                let on = ui.global::<Settings>().get_keyboard_on_return();
                let _ = storage::set_bool(&path, "ui", "keyboard_on_return", on);
                if let Some(apply) = apply_keyboard {
                    apply(on);
                }
            }
        }
    });
    settings.on_material_changed({
        let (weak, path) = (ui.as_weak(), setup.config_path.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                let _ = storage::set_bool(&path, "ui", "material", ui.global::<Settings>().get_material());
            }
        }
    });
    settings.set_dynamic_colors_supported(setup.set_dynamic_colors.is_some());
    settings.set_shizuku_supported(ojp_core::platform::available());
    settings.set_keep_alive(ojp_core::platform::call("keepalive_get", "").is_ok_and(|on| on == "on"));
    settings.set_phone_agent(setup.config.link.phone_agent);
    PHONE_AGENT.store(setup.config.link.phone_agent, std::sync::atomic::Ordering::Relaxed);
    if ojp_core::platform::available() && setup.config.link.phone_agent {
        // Off the UI thread: it goes through Shizuku. Nothing happens without Shizuku or a paired computer.
        std::thread::spawn(|| {
            if ojp_core::platform::shizuku() == ojp_core::platform::Shizuku::Ready {
                let _ = ojp_core::tools_android::start_agent();
            }
        });
    }
    settings.on_phone_agent_changed({
        let (weak, path) = (ui.as_weak(), setup.config_path.clone());
        move || {
            if let Some(ui) = weak.upgrade() {
                let on = ui.global::<Settings>().get_phone_agent();
                PHONE_AGENT.store(on, std::sync::atomic::Ordering::Relaxed);
                let _ = storage::set_bool(&path, "link", "phone_agent", on);
                let weak = weak.clone();
                std::thread::spawn(move || {
                    let done = if on { ojp_core::tools_android::start_agent().map(|_| ()) } else { ojp_core::tools_android::stop_agent() };
                    let text = match done {
                        Ok(()) if on => ojp_core::tools_android::agent_status(),
                        Ok(()) => String::new(),
                        Err(e) => format!("{e:#}"),
                    };
                    let _ = weak.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_phone_agent_text(text.into()));
                });
            }
        }
    });
    settings.on_keep_alive_changed({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                let on = ui.global::<Settings>().get_keep_alive();
                let _ = ojp_core::platform::call("keepalive_set", if on { "on" } else { "off" });
            }
        }
    });
    settings.set_brain(match setup.config.link.brain.as_str() {
        "auto" => 1,
        "remote" => 2,
        "ojpd" => 3,
        _ => 0,
    });
    settings.set_profile(profile_index(&setup.config.models.profile));
    settings.set_main_enabled(setup.config.models.main_enabled);
    settings.set_tts_supported(ojp_core::tts::AVAILABLE);
    settings.set_tts_enabled(ojp_core::tts::AVAILABLE && setup.config.tts.enabled);
    let choices: Vec<slint::SharedString> = std::iter::once("None")
        .chain(ojp_core::tts::VOICES.iter().map(|(_, label)| *label))
        .map(slint::SharedString::from)
        .collect();
    settings.set_tts_voice_choices(ModelRc::new(VecModel::from(choices)));
    let mix = ojp_core::tts::parse_mix(&setup.config.tts_options().voice);
    settings.set_mix_v0(mix[0].0 as i32);
    settings.set_mix_a0(mix[0].1 as f32);
    settings.set_mix_v1(mix[1].0 as i32);
    settings.set_mix_a1(mix[1].1 as f32);
    settings.set_mix_v2(mix[2].0 as i32);
    settings.set_mix_a2(mix[2].1 as f32);
    settings.set_tts_speeds(ModelRc::new(VecModel::from(
        ojp_core::tts::SPEEDS.iter().map(|(_, label)| slint::SharedString::from(*label)).collect::<Vec<_>>(),
    )));
    settings.set_tts_speed(ojp_core::tts::speed_index(setup.config.tts.speed) as i32);
    settings.set_tts_clarities(ModelRc::new(VecModel::from(
        ojp_core::tts::CLARITIES.iter().map(|(_, label)| slint::SharedString::from(*label)).collect::<Vec<_>>(),
    )));
    settings.set_tts_clarity(ojp_core::tts::clarity_index(setup.config.tts.clarity) as i32);
    settings.set_tts_engines(ModelRc::new(VecModel::from(
        ojp_core::tts::Engine::ALL.iter().map(|(_, _, label)| slint::SharedString::from(*label)).collect::<Vec<_>>(),
    )));
    settings.set_tts_engine(ojp_core::tts::Engine::from_id(&setup.config.tts.engine).index() as i32);
    settings.set_tts_moss_voices(ModelRc::new(VecModel::from(
        ojp_core::tts::moss_voice_list(&setup.config.tts.moss_dir)
            .into_iter()
            .map(|(_, label)| slint::SharedString::from(label))
            .collect::<Vec<_>>(),
    )));
    settings.set_tts_moss_voice(
        ojp_core::tts::moss_voice_index(&ojp_core::tts::moss_voice_list(&setup.config.tts.moss_dir), &setup.config.tts.moss_voice) as i32,
    );
    if let Some(apply) = setup.set_light_status_bar {
        // Dark icons on a light theme.
        settings.on_dark_changed(move |dark| apply(!dark));
    }
    if let Some(apply) = setup.set_dynamic_colors {
        apply(setup.config.ui.dynamic_colors);
    }

    let (tx, rx) = mpsc::channel();
    let weak = ui.as_weak();
    // Check the paired devices every few seconds, and share memories every few minutes.
    {
        let tick = tx.clone();
        std::thread::spawn(move || {
            for n in 0u64.. {
                if tick.send(Request::Devices).is_err() {
                    break;
                }
                let _ = n;
                std::thread::sleep(Duration::from_secs(20));
            }
        });
    }
    let worker_tx = tx.clone();
    let (config_path, data_dir) = (setup.config_path.clone(), setup.data_dir.clone());
    ojp_core::cpu::start_governor();
    std::thread::Builder::new().name("ojp-worker".into()).spawn(move || worker(setup, rx, weak, worker_tx)).expect("worker thread");

    let send = move |request: Request| {
        // Anything the user does (opening a chat, a new chat, settings) cuts the background warm-up short instead of
        // waiting behind it; only the periodic device check doesn't.
        if !matches!(request, Request::Devices) {
            ojp_core::model::request_stop_if_warming();
        }
        let _ = tx.send(request);
    };
    // Messages typed while the assistant is busy wait in this list and go out one after another.
    let queue = Rc::new(VecModel::<slint::SharedString>::default());
    chat.set_queued(queue.clone().into());
    let start = {
        let (send, messages, weak) = (send.clone(), messages.clone(), ui.as_weak());
        Rc::new(move |text: slint::SharedString| {
            messages.push(shown(Message { from_user: true, text: text.clone(), time: stamp(ojp_core::reminders::now()), ..Default::default() }));
            messages.push(Message::default());
            if let Some(ui) = weak.upgrade() {
                ui.global::<Chat>().set_busy(true);
                ui.global::<Chat>().set_thinking(true);
                ui.global::<Chat>().set_thinking_stage("Understanding your message".into());
            }
            // A warm-up of the tool list, if one is running, gives way to the message.
            ojp_core::model::request_stop_if_warming();
            send(Request::Ask(text.into()));
        })
    };
    chat.on_send({
        let (start, queue, weak) = (start.clone(), queue.clone(), ui.as_weak());
        move |text| {
            if weak.upgrade().is_some_and(|ui| ui.global::<Chat>().get_busy()) {
                queue.push(text);
            } else {
                start(text);
            }
        }
    });
    chat.on_send_queued({
        let (start, queue) = (start.clone(), queue.clone());
        move || {
            if queue.row_count() > 0 {
                start(queue.remove(0));
            }
        }
    });
    chat.on_unqueue({
        let queue = queue.clone();
        move |i| {
            if (i as usize) < queue.row_count() {
                queue.remove(i as usize);
            }
        }
    });
    chat.on_download({
        let (send, weak) = (send.clone(), ui.as_weak());
        move |index| {
            let include_main = weak.upgrade().is_none_or(|ui| ui.global::<Chat>().get_download_main());
            send(Request::Download(index, include_main));
        }
    });
    chat.on_clear({
        let (send, weak, messages, queue) = (send.clone(), ui.as_weak(), messages.clone(), queue.clone());
        move || {
            queue.set_vec(Vec::new());
            // While an answer is being written, the new chat first cuts it off (the worker is busy with it); the
            // screen is cleared at once, the worker catches up when it has stopped.
            if weak.upgrade().is_some_and(|ui| ui.global::<Chat>().get_thinking()) {
                stop_reply();
                drop_stream();
                EARLIER.set(Vec::new());
                if let Some(ui) = weak.upgrade() {
                    ui.global::<Chat>().set_earlier(0);
                }
                messages.set_vec(Vec::new());
            }
            send(Request::NewChat);
        }
    });
    chat.on_show_earlier({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                show_earlier(&ui);
            }
        }
    });
    chat.on_open_chat({
        let (send, queue) = (send.clone(), queue.clone());
        move |id| {
            queue.set_vec(Vec::new());
            send(Request::OpenChat(id.into()))
        }
    });
    // Copy a whole saved chat to the clipboard. Not through the worker, which may be busy generating.
    chat.on_copy_chat({
        let (weak, store, send) = (ui.as_weak(), ChatStore::new(&data_dir), send.clone());
        let assistant = assistant_name.clone();
        move |id| {
            let (weak, store, assistant, id) = (weak.clone(), store.clone(), assistant.clone(), id.to_string());
            let send = send.clone();
            std::thread::spawn(move || {
                let Ok(saved) = store.load(&id) else {
                    // Kept by ojpd, not on this device: the worker asks it.
                    send(Request::CopyChat(id));
                    return;
                };
                let note = match ojp_core::platform::copy_text(&saved.transcript(&assistant)) {
                    Ok(()) => format!("Copied the chat ({} characters).", saved.transcript(&assistant).chars().count()),
                    Err(e) => format!("Couldn't copy the chat: {e:#}"),
                };
                let _ = weak.upgrade_in_event_loop(move |ui| ui.global::<Chat>().set_status(note.into()));
            });
        }
    });
    chat.on_list_shown({
        let send = send.clone();
        move || send(Request::RefreshList)
    });
    chat.on_delete_chat({
        let send = send.clone();
        move |id| send(Request::DeleteChat(id.into()))
    });
    // What is typed but not sent is kept (per chat) so it is there again after leaving the chat or the app.
    chat.on_reveal({
        let weak = ui.as_weak();
        move |index| {
            let Some(ui) = weak.upgrade() else { return };
            let messages = ui.global::<Chat>().get_messages();
            let Some(mut m) = messages.row_data(index as usize).filter(|m| m.text.contains("||")) else { return };
            m.revealed = !m.revealed;
            messages.set_row_data(index as usize, shown(m));
        }
    });
    // Picking messages to copy: held on a phone, right-click or Ctrl+click on a computer.
    chat.on_select({
        let weak = ui.as_weak();
        move |index| {
            let Some(ui) = weak.upgrade() else { return };
            let chat = ui.global::<Chat>();
            let messages = chat.get_messages();
            let Some(mut m) = messages.row_data(index as usize) else { return };
            m.selected = !m.selected;
            messages.set_row_data(index as usize, m);
            let picked: Vec<Message> = messages.iter().filter(|m| m.selected).collect();
            chat.set_selected_count(picked.len() as i32);
            chat.set_selected_text(picked.first().map(|m| m.text.clone()).unwrap_or_default());
        }
    });
    chat.on_clear_selection({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                unpick(&ui.global::<Chat>());
            }
        }
    });
    chat.on_copy_selected({
        let weak = ui.as_weak();
        move || {
            let Some(ui) = weak.upgrade() else { return };
            let chat = ui.global::<Chat>();
            let picked: Vec<Message> = chat.get_messages().iter().filter(|m| m.selected).collect();
            let text = picked_text(&picked, &chat.get_assistant_name());
            unpick(&chat);
            let note = match ojp_core::platform::copy_text(&text) {
                Ok(()) if picked.len() == 1 => "Copied the message.".to_string(),
                Ok(()) => format!("Copied {} messages.", picked.len()),
                Err(e) => format!("Couldn't copy: {e:#}"),
            };
            chat.set_status(note.into());
        }
    });
    chat.on_draft_changed({
        let (weak, store) = (ui.as_weak(), ChatStore::new(&data_dir));
        move |text| {
            if let Some(ui) = weak.upgrade() {
                // As in Fluxer: formatting shows while typing (here in a line above the box).
                let formatted = ojp_core::chatmark::has_formatting(&text);
                if formatted {
                    let markdown = ojp_core::chatmark::to_slint(&text, true);
                    ui.global::<Chat>().set_draft_preview(StyledText::from_markdown(&markdown).unwrap_or_else(|_| StyledText::from_plain_text(&text)));
                }
                ui.global::<Chat>().set_draft_formatted(formatted);
                let id = ui.global::<Chat>().get_current_chat();
                let _ = store.set_draft(if id.is_empty() { "new" } else { id.as_str() }, &text);
            }
        }
    });
    chat.on_typing({
        let weak = ui.as_weak();
        move |text| {
            let Some(ui) = weak.upgrade() else { return };
            // "/ti": the commands it could be, to tap or Tab.
            let fits: Vec<Suggestion> = ojp_core::learn::suggest(&text).into_iter().map(|(fill, hint)| Suggestion { fill: fill.into(), hint: hint.into() }).collect();
            let shown = ui.global::<Chat>().get_suggestions();
            let same = shown.row_count() == fits.len() && fits.iter().enumerate().all(|(i, f)| shown.row_data(i).is_some_and(|s| s.fill == f.fill));
            if !same {
                ui.global::<Chat>().set_suggestion(0);
                ui.global::<Chat>().set_suggestions(ModelRc::new(VecModel::from(fits)));
            }
        }
    });
    chat.on_rename_chat({
        let send = send.clone();
        move |id, title| send(Request::RenameChat(id.into(), title.into()))
    });
    chat.on_organize_chat({
        let send = send.clone();
        move |id, archived, tags| send(Request::OrganizeChat(id.into(), archived, tags.into()))
    });
    chat.on_has_tag(|typed, tag| clean_tags(&[typed.as_str()]).iter().any(|t| t.eq_ignore_ascii_case(&tag)));
    chat.on_toggle_tag(|typed, tag| {
        let mut tags = clean_tags(&[typed.as_str()]);
        let before = tags.len();
        tags.retain(|t| !t.eq_ignore_ascii_case(&tag));
        if tags.len() == before {
            tags.push(tag.to_string());
        }
        tags.join(", ").into()
    });
    chat.on_filter_changed({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                show_list(&ui.global::<Chat>());
            }
        }
    });
    // Not through the worker: it is the one busy generating, so this only sets the flag it checks.
    chat.on_stop(stop_reply);
    chat.on_answer({
        let weak = ui.as_weak();
        move |yes| {
            if let Some(ui) = weak.upgrade() {
                ui.global::<Chat>().set_question("".into());
                ui.global::<Chat>().set_wants_pin(false);
            }
            service::answer(yes);
        }
    });
    chat.on_answer_pin({
        let weak = ui.as_weak();
        move |pin| {
            if let Some(ui) = weak.upgrade() {
                ui.global::<Chat>().set_question("".into());
                ui.global::<Chat>().set_wants_pin(false);
            }
            service::answer_pin(pin.to_string());
        }
    });
    chat.on_answer_always({
        let weak = ui.as_weak();
        move || {
            if let Some(ui) = weak.upgrade() {
                ui.global::<Chat>().set_question("".into());
                ui.global::<Chat>().set_always("".into());
            }
            service::answer_always();
        }
    });
    settings.on_pair_host({
        let (weak, send) = (ui.as_weak(), send.clone());
        move || pair_in_background(weak.clone(), send.clone(), None)
    });
    settings.on_pair_join({
        let (weak, send) = (ui.as_weak(), send.clone());
        move |code| pair_in_background(weak.clone(), send.clone(), Some(code.to_string()))
    });
    settings.on_phone_check({
        let send = send.clone();
        move |full| send(Request::PhoneCheck(full))
    });
    settings.on_shizuku_action({
        let send = send.clone();
        move || send(Request::ShizukuAction)
    });
    settings.on_brain_changed({
        let send = send.clone();
        move |choice| send(Request::Brain(choice))
    });
    settings.on_opened({
        let send = send.clone();
        move || send(Request::ServiceRefresh)
    });
    settings.on_service_unload({
        let send = send.clone();
        move || send(Request::ServiceUnload)
    });
    settings.on_task_action({
        let send = send.clone();
        move |id, what| send(Request::TaskAction(id, what.to_string()))
    });
    // The worker thread may be busy for minutes (loading or warming up the model that is already in use), so
    // the Settings screen and its download must not queue behind it: the note and the download run on their own.
    settings.on_download_now({
        let (weak, send, config_path, data_dir) = (ui.as_weak(), send.clone(), config_path.clone(), data_dir.clone());
        move || {
            set_download(&weak, true, "Starting the download…".into(), 0.0);
            let (weak, send, config_path, data_dir) = (weak.clone(), send.clone(), config_path.clone(), data_dir.clone());
            std::thread::spawn(move || {
                let (config, _) = Config::load_or_default(&config_path, &data_dir);
                if download_all(&download::missing(&config), &weak) {
                    set_model_note(&weak, "Downloaded. Loading it now…".into(), false);
                    // Nothing is missing now: the worker just loads the models when it is free.
                    send(Request::Download(-1, true));
                }
            });
        }
    });
    settings.on_unpair({
        let send = send.clone();
        move |name| send(Request::Unpair(name.to_string()))
    });
    settings.on_device_changed({
        let send = send.clone();
        move |name, chat, ask, notify, sync| send(Request::SetDevice { name: name.to_string(), chat, ask, notify, sync })
    });
    settings.on_preview({
        let send = send.clone();
        move || send(Request::Preview)
    });
    settings.on_changed({
        let weak = ui.as_weak();
        move || {
            let Some(ui) = weak.upgrade() else { return };
            let s = ui.global::<Settings>();
            // Say at once what the chosen model needs, from the files on disk (the worker may be busy).
            let profile_id = profile_id(s.get_profile());
            if storage::set_str(&config_path, "models", "profile", profile_id).is_ok() {
                let (config, _) = Config::load_or_default(&config_path, &data_dir);
                let (note, needs) = model_note(&config, &download::missing(&config));
                s.set_model_note(note.into());
                s.set_model_needs_download(needs);
            }
            send(Request::Settings {
                profile: s.get_profile(),
                theme: s.get_theme(),
                dynamic_colors: s.get_dynamic_colors(),
                main_enabled: s.get_main_enabled(),
                tts_enabled: s.get_tts_enabled(),
                tts_mix: [
                    (s.get_mix_v0() as usize, s.get_mix_a0().round() as u32),
                    (s.get_mix_v1() as usize, s.get_mix_a1().round() as u32),
                    (s.get_mix_v2() as usize, s.get_mix_a2().round() as u32),
                ],
                tts_speed: s.get_tts_speed(),
                tts_engine: s.get_tts_engine(),
                tts_moss_voice: s.get_tts_moss_voice(),
                tts_clarity: s.get_tts_clarity(),
            });
        }
    });
    if let Some(set_back_handler) = setup_back_handler {
        let weak = ui.as_weak();
        set_back_handler(Box::new(move || {
            if weak.upgrade().is_some_and(|ui| back(&ui)) {
                return true;
            }
            // At the top: with the background service on, leave the app running instead of closing it.
            ojp_core::platform::call("keepalive_get", "").is_ok_and(|on| on == "on") && ojp_core::platform::call("background", "").is_ok()
        }));
    }
    if let Some(hook) = test_hook {
        hook(ui.as_weak());
    }
    ui.run()?;
    Ok(())
}

/// The phone's Back button: an open drop-down closes first (with Escape, the one way to close the platform
/// one), then what go-back() closes.
pub fn back(ui: &AppWindow) -> bool {
    let popups = ui.global::<Popups>();
    if popups.get_combos() > 0 {
        popups.set_combos(0);
        let escape: slint::SharedString = slint::platform::Key::Escape.into();
        ui.window().dispatch_event(slint::platform::WindowEvent::KeyPressed { text: escape.clone() });
        ui.window().dispatch_event(slint::platform::WindowEvent::KeyReleased { text: escape });
        return true;
    }
    ui.invoke_go_back()
}

/// Stop the reply being written, whoever writes it.
fn stop_reply() {
    ojp_core::model::request_stop();
    service::stop();
}

/// Use ojpd from now on, if it is running (and the config doesn't say otherwise).
fn connect_service(setup: &Setup, ui: &slint::Weak<AppWindow>, tx: &mpsc::Sender<Request>, store: &ChatStore, chat: &mut StoredChat) -> Option<Service> {
    // The one on this computer; or, when that is what the user chose, a paired computer's.
    let here = !ojp_core::tools::phone_mode() && setup.config.daemon.app;
    let there = setup.config.link.brain == "ojpd";
    let mut service = here.then(|| Service::connect(tx, false).ok()).flatten().or_else(|| there.then(|| Service::connect(tx, true).ok()).flatten())?;
    if service.synced {
        // Chats this device made while it couldn't reach the computer go to it, and then live only there
        // (so one deleted there can't come back from a copy here). The app on the computer itself shares
        // ojpd's folder: nothing to hand over.
        if !service.device.is_empty() {
            for local in store.list() {
                let old = local.id.clone();
                match service.import(local) {
                    Ok(id) => {
                        let _ = store.delete(&old);
                        if chat.id == old {
                            chat.id = id;
                        }
                    }
                    Err(e) => eprintln!("openjarvis: couldn't hand chat {old} to the computer: {e:#}"),
                }
            }
        }
        let going_on = (!chat.messages.is_empty()).then(|| chat.id.clone());
        match service.open(going_on.as_deref()) {
            Ok(kept) if going_on.is_some() => *chat = kept,
            Ok(_) => {}
            Err(_) => {
                // Deleted on another device meanwhile.
                *chat = StoredChat::new();
                let _ = service.open(None);
            }
        }
        let mut wrapped = Some(service);
        show_chat(ui, store, chat_rows(store, &mut wrapped), chat);
        service = wrapped.expect("just wrapped");
    } else {
        service.set_history(&chat.messages);
    }
    set_download(ui, false, String::new(), -1.0);
    drop_setup_messages(ui);
    set_model_note(ui, "The app uses the assistant service (ojpd) and its model. The choice here is only for when that can't be reached.".into(), false);
    let info = format!("Using the assistant service (ojpd)\nSettings file: {}", setup.config_path.display());
    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_info(info.into()));
    let status = service.status();
    set_state(ui, false, Some(status.unwrap_or_else(|| "ojpd".into())));
    show_service(ui, setup, Some(&mut service));
    Some(service)
}

/// Is ojpd installed for this user, so the app should use it rather than its own small models?
fn service_installed() -> bool {
    let home = PathBuf::from(std::env::var_os("HOME").unwrap_or_default());
    let config = std::env::var_os("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|| home.join(".config"));
    config.join("systemd/user/ojpd.service").exists()
}

/// Start ojpd (installed, but not running) and wait for it to listen: the app is a window onto it.
fn start_service(setup: &Setup, ui: &slint::Weak<AppWindow>, tx: &mpsc::Sender<Request>, store: &ChatStore, chat: &mut StoredChat) -> Option<Service> {
    if ojp_core::tools::phone_mode() || !setup.config.daemon.app || !service_installed() {
        return None;
    }
    set_state(ui, true, Some("Starting the assistant service (ojpd)…".into()));
    let started = std::process::Command::new("systemctl").args(["--user", "start", "ojpd"]).stdin(std::process::Stdio::null()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).status();
    if !started.is_ok_and(|s| s.success()) {
        set_state(ui, false, Some("Couldn't start the assistant service (ojpd)".into()));
        return None;
    }
    for _ in 0..20 {
        if let Some(service) = connect_service(setup, ui, tx, store, chat) {
            return Some(service);
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    set_state(ui, false, Some("The assistant service (ojpd) didn't start; see `journalctl --user -u ojpd`".into()));
    None
}

/// Settings while ojpd on this computer answers: its model, the models it can use, and the tasks.
/// With None (or ojpd on another device) the app's own model choice shows again.
/// Whether the helper that lets the computer use the phone while the app is closed should run (Settings).
static PHONE_AGENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn show_service(ui: &slint::Weak<AppWindow>, setup: &Setup, service: Option<&mut Service>) {
    let Some(service) = service.filter(|s| s.device.is_empty()) else {
        let _ = ui.upgrade_in_event_loop(|ui| {
            let settings = ui.global::<Settings>();
            settings.set_service_here(false);
            settings.set_tasks_waiting(0);
        });
        return;
    };
    let status = match service.details() {
        Some((brain, vram, game)) => {
            let brain = if brain.starts_with("not loaded") { "Nothing loaded: the model loads when you ask something.".to_string() } else { format!("{}{}", brain[..1].to_uppercase(), &brain[1..]) };
            let vram = vram.map_or(String::new(), |mb| format!("\n{mb} MB of graphics memory free."));
            let game = game.map_or(String::new(), |g| format!("\nGame mode: {g} is running."));
            format!("{brain}{vram}{game}")
        }
        None => "Busy right now.".into(),
    };
    let tiers: Vec<String> = setup
        .config
        .brain
        .tiers
        .iter()
        .map(|t| {
            let mut when = Vec::new();
            if t.min_free_vram_mb > 0 {
                when.push(format!("with {} MB of graphics memory free", t.min_free_vram_mb));
            }
            if t.gpu_layers == 0 && !t.name.contains("processor") {
                when.push("on the processor".into());
            }
            if t.min_free_ram_mb > 0 {
                when.push(format!("with {} MB of memory free", t.min_free_ram_mb));
            }
            if !t.while_gaming {
                when.push("not while a game runs".into());
            }
            let model = t.model.file_name().map_or_else(|| t.model.display().to_string(), |n| n.to_string_lossy().into_owned());
            format!("• {} ({model}){}", t.name, if when.is_empty() { String::new() } else { format!(": {}", when.join(", ")) })
        })
        .collect();
    let tiers = if tiers.is_empty() { "No models set up ([brain] tiers in the settings file).".to_string() } else { format!("Models, the first that fits is used:\n{}", tiers.join("\n")) };
    let list = ojp_core::tasks::list();
    let waiting = list.iter().map(|t| t.open_asks()).sum::<usize>() as i32;
    // Newest first; finished ones only while they are recent enough to matter.
    let rows: Vec<crate::TaskRow> = list
        .iter()
        .rev()
        .take(10)
        .map(|t| {
            use ojp_core::tasks::State;
            let asks: Vec<String> = t.asks.iter().filter(|a| a.yes.is_none()).map(|a| format!("• {}", a.plan)).collect();
            crate::TaskRow {
                id: t.id as i32,
                title: ojp_core::tasks::short(&t.text, 90).into(),
                state: t.state_text().into(),
                asks: asks.join("\n").into(),
                answer: ojp_core::tasks::short(&t.answer, 300).into(),
                open: matches!(t.state, State::Waiting | State::Running),
            }
        })
        .collect();
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let settings = ui.global::<Settings>();
        settings.set_service_here(true);
        settings.set_service_status(status.into());
        settings.set_service_tiers(tiers.into());
        settings.set_tasks(Rc::new(VecModel::from(rows)).into());
        settings.set_tasks_waiting(waiting);
    });
}

/// Is the service gone for longer than a restart, or a phone's Wi-Fi dropping out, takes? Counts one look.
fn lost_for(looks: &mut Option<u32>) -> bool {
    let Some(n) = looks else { return false };
    *n += 1;
    let gone = *n >= if ojp_core::tools::phone_mode() { 3 } else { 1 };
    if gone {
        *looks = None;
    }
    gone
}

/// One reply from ojpd, shown as it is written: the answer, and the grey line's parts.
fn ask_service(service: &mut Service, ui: &slint::Weak<AppWindow>, text: &str) -> (anyhow::Result<String>, Vec<String>) {
    use ojp_core::daemon::DaemonMsg;
    let mut meta = Vec::new();
    // Text written before a tool is used isn't the answer; the next text starts over.
    let mut fresh = true;
    let result = service.ask(text, &mut |msg| match msg {
        DaemonMsg::Text { text } => {
            if fresh {
                set_stage(ui, "Writing the answer".into());
            }
            let restart = std::mem::take(&mut fresh);
            stream_last(ui, restart, text);
        }
        DaemonMsg::Notice { text } => {
            set_stage(ui, text.clone());
            meta.push(text);
        }
        DaemonMsg::Tool { call } => {
            fresh = true;
            set_stage(ui, format!("Using {call}"));
            meta.push(call);
        }
        DaemonMsg::ToolResult { ok, text } => {
            set_stage(ui, "Thinking about what that says".into());
            if !ok && let Some(last) = meta.last_mut() {
                last.push_str(if text == "declined" { " (you said no)" } else { " (didn't work)" });
            }
        }
        DaemonMsg::Ask { question, always, pin } => {
            set_stage(ui, if pin { "Waiting for your PIN".into() } else { "Waiting for your yes or no".into() });
            let _ = ui.upgrade_in_event_loop(move |ui| {
                ui.global::<Chat>().set_wants_pin(pin);
                ui.global::<Chat>().set_always(always.unwrap_or_default().into());
                ui.global::<Chat>().set_question(question.into());
            });
        }
        _ => {}
    });
    let shown = result.as_ref().ok().cloned();
    let _ = ui.upgrade_in_event_loop(|ui| {
        ui.global::<Chat>().set_question("".into());
        ui.global::<Chat>().set_always("".into());
        ui.global::<Chat>().set_wants_pin(false);
    });
    if let Some(text) = shown {
        edit_last(ui, move |m| m.text = text.into());
    }
    (result, meta)
}

/// A message's formatting as Fluxer reads it (see `ojp_core::chatmark`), with LaTeX math turned into
/// Unicode first. `reveal`: show what ||spoilers|| hide.
fn render(text: &str, reveal: bool) -> StyledText {
    let markdown = ojp_core::chatmark::to_slint(&ojp_core::format::latex_to_unicode(text), reveal);
    StyledText::from_markdown(&markdown).unwrap_or_else(|_| StyledText::from_plain_text(&ojp_core::format::breakable(text)))
}

/// Fill in how a message is drawn from its text: replies as markdown, the user's own words as typed, and
/// long words in both and in the grey line made breakable, so nothing is wider than the window.
fn shown(mut m: Message) -> Message {
    if m.from_user {
        // The user's own words with their formatting, as in Fluxer; LaTeX stays as typed.
        let markdown = ojp_core::chatmark::to_slint(&m.text, m.revealed);
        m.rendered = StyledText::from_markdown(&markdown).unwrap_or_else(|_| StyledText::from_plain_text(&ojp_core::format::breakable(&m.text)));
    } else {
        m.rendered = render(&m.text, m.revealed);
        m.blocks = blocks(&m.text, m.revealed);
    }
    if m.meta.chars().count() >= 24 {
        m.meta = ojp_core::format::breakable(&m.meta).into();
    }
    m
}

thread_local! {
    /// Typeset formulas by LaTeX source (None = it didn't typeset), so
    /// re-rendering a streaming reply doesn't redo finished formulas.
    static FORMULAS: std::cell::RefCell<std::collections::HashMap<String, Option<slint::Image>>> = Default::default();
}

fn formula_image(latex: &str) -> Option<slint::Image> {
    FORMULAS.with_borrow_mut(|cache| {
        cache
            .entry(latex.to_string())
            .or_insert_with(|| {
                let r = ojp_core::math::render(latex, 18.0)?;
                let pixels = slint::SharedPixelBuffer::<slint::Rgba8Pixel>::clone_from_slice(&r.rgba, r.width, r.height);
                Some(slint::Image::from_rgba8(pixels))
            })
            .clone()
    })
}

/// The pieces of a reply with typeset display math, or none if it has no
/// (complete, valid) display math and `rendered` is all there is.
fn blocks(text: &str, reveal: bool) -> ModelRc<Block> {
    use ojp_core::math::Segment;
    let segments = ojp_core::math::split(text);
    let mut blocks = Vec::new();
    let mut any_image = false;
    for segment in segments {
        match segment {
            Segment::Text(t) if t.trim().is_empty() => {}
            Segment::Text(t) => blocks.push(Block { text: render(&t, reveal), image: Default::default(), is_math: false }),
            // A command or address in \[ ... \] (the model uses it for code) is not a formula.
            Segment::Display(latex) if latex.contains("://") || latex.contains('<') || latex.contains('>') => {
                blocks.push(Block { text: render(&format!("`{}`", latex.trim()), reveal), image: Default::default(), is_math: false })
            }
            Segment::Display(latex) => match formula_image(&latex) {
                Some(image) => {
                    any_image = true;
                    blocks.push(Block { text: Default::default(), image, is_math: true });
                }
                // Didn't typeset: show the Unicode approximation instead.
                None => blocks.push(Block {
                    text: render(&format!("$${latex}$$"), reveal),
                    image: Default::default(),
                    is_math: false,
                }),
            },
        }
    }
    if !any_image {
        blocks.clear();
    }
    ModelRc::new(VecModel::from(blocks))
}

fn reply(text: &str, meta: &str) -> Message {
    shown(Message { text: text.into(), meta: meta.into(), ..Default::default() })
}

fn to_message(m: &StoredMessage) -> Message {
    let time = stamp(m.at);
    if m.from_user {
        shown(Message { from_user: true, text: m.text.as_str().into(), meta: m.meta.as_str().into(), time, ..Default::default() })
    } else {
        Message { time, ..reply(&m.text, &m.meta) }
    }
}

/// Messages picked for copying as text: one is just its words; several say who said each, and when.
fn picked_text(picked: &[Message], assistant: &str) -> String {
    if let [one] = picked {
        return one.text.to_string();
    }
    let said: Vec<String> = picked
        .iter()
        .map(|m| {
            let who = if m.from_user { "You" } else { assistant };
            let when = if m.time.is_empty() { String::new() } else { format!(" ({})", m.time) };
            format!("{who}{when}: {}", m.text)
        })
        .collect();
    said.join("\n\n")
}

fn unpick(chat: &Chat) {
    let messages = chat.get_messages();
    for i in 0..messages.row_count() {
        if let Some(mut m) = messages.row_data(i).filter(|m| m.selected) {
            m.selected = false;
            messages.set_row_data(i, m);
        }
    }
    chat.set_selected_count(0);
}

/// When a message was said, as shown beside it.
fn stamp(at: u64) -> slint::SharedString {
    ojp_core::when::stamp(at, ojp_core::reminders::now()).into()
}

/// Apply `edit` to the newest message (the reply being streamed), then
/// re-render it.
fn edit_last(ui: &slint::Weak<AppWindow>, edit: impl FnOnce(&mut Message) + Send + 'static) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        flush_stream(&ui);
        let messages = ui.global::<Chat>().get_messages();
        if let Some(last) = messages.row_count().checked_sub(1)
            && let Some(mut message) = messages.row_data(last)
        {
            edit(&mut message);
            messages.set_row_data(last, shown(message));
        }
    });
}

/// Streamed words not yet put into the newest message: whether they replace what it says, and the words.
#[derive(Default)]
struct Stream {
    pending: Option<(bool, String)>,
    shown_at: Option<Instant>,
    timer: bool,
}

thread_local! {
    static STREAM: std::cell::RefCell<Stream> = Default::default();
}

/// A piece of the reply being streamed (`restart`: it replaces what was written so far). The newest message
/// takes the words at most every 100 ms: every change to it lays out all of its text again, which for a long
/// reply was most of the work of showing it. `edit_last` puts in what is waiting first.
fn stream_last(ui: &slint::Weak<AppWindow>, restart: bool, piece: String) {
    const EVERY: Duration = Duration::from_millis(100);
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let (now, start_timer) = STREAM.with_borrow_mut(|s| {
            let pending = s.pending.get_or_insert((false, String::new()));
            if restart {
                *pending = (true, String::new());
            }
            pending.1.push_str(&piece);
            let now = restart || s.shown_at.is_none_or(|at| at.elapsed() >= EVERY);
            let start_timer = !now && !std::mem::replace(&mut s.timer, true);
            (now, start_timer)
        });
        if now {
            flush_stream(&ui);
        } else if start_timer {
            let ui = ui.as_weak();
            slint::Timer::single_shot(EVERY, move || {
                STREAM.with_borrow_mut(|s| s.timer = false);
                if let Some(ui) = ui.upgrade() {
                    flush_stream(&ui);
                }
            });
        }
    });
}

/// Put the streamed words that are waiting into the newest message (the reply), formatted.
fn flush_stream(ui: &AppWindow) {
    let Some((restart, words)) = STREAM.with_borrow_mut(|s| {
        s.shown_at = Some(Instant::now());
        s.pending.take()
    }) else {
        return;
    };
    let messages = ui.global::<Chat>().get_messages();
    if let Some(last) = messages.row_count().checked_sub(1)
        && let Some(mut message) = messages.row_data(last)
        && !message.from_user
    {
        message.text = if restart { words.into() } else { format!("{}{words}", message.text).into() };
        messages.set_row_data(last, shown(message));
    }
}

/// Forget streamed words that are waiting (the chat on screen is cleared or another one is opened).
fn drop_stream() {
    STREAM.with_borrow_mut(|s| s.pending = None);
}

/// What the thinking indicator under the chat says the assistant is doing.
fn set_stage(ui: &slint::Weak<AppWindow>, stage: String) {
    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Chat>().set_thinking_stage(stage.into()));
}

fn set_state(ui: &slint::Weak<AppWindow>, busy: bool, status: Option<String>) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let chat = ui.global::<Chat>();
        chat.set_busy(busy);
        if !busy {
            chat.set_thinking(false);
            // The reply just finished: its time is now.
            let messages = chat.get_messages();
            if let Some(last) = messages.row_count().checked_sub(1)
                && let Some(mut m) = messages.row_data(last)
                && !m.from_user
                && m.time.is_empty()
                && !m.text.is_empty()
            {
                m.time = stamp(ojp_core::reminders::now());
                messages.set_row_data(last, m);
            }
        }
        if let Some(status) = status {
            chat.set_status(status.into());
        }
    });
}

fn set_download(ui: &slint::Weak<AppWindow>, needed: bool, text: String, progress: f32) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let chat = ui.global::<Chat>();
        chat.set_download_needed(needed);
        chat.set_download_text(text.into());
        chat.set_download_progress(progress);
    });
}

/// One button per storage location; an empty list shows a single
/// "Download" button that keeps the current location.
fn set_download_targets(ui: &slint::Weak<AppWindow>, targets: Vec<String>) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let targets: Vec<slint::SharedString> = targets.into_iter().map(Into::into).collect();
        ui.global::<Chat>().set_download_targets(Rc::new(VecModel::from(targets)).into());
    });
}

fn push_message(ui: &slint::Weak<AppWindow>, text: String, meta: &'static str) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let messages = ui.global::<Chat>().get_messages();
        let model = messages.as_any().downcast_ref::<VecModel<Message>>().expect("VecModel");
        model.push(reply(&text, meta));
    });
}

/// A small grey line on its own.
fn push_note(ui: &slint::Weak<AppWindow>, meta: String) {
    push_row(ui, move || shown(Message { meta: meta.into(), ..Default::default() }));
}

/// Like `push_message`, for something that came by itself: a question just sent and the empty reply that
/// waits for its answer stay last.
fn push_aside(ui: &slint::Weak<AppWindow>, text: String, meta: &'static str) {
    push_row(ui, move || reply(&text, meta));
}

fn push_row(ui: &slint::Weak<AppWindow>, row: impl FnOnce() -> Message + Send + 'static) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let chat = ui.global::<Chat>();
        let messages = chat.get_messages();
        let model = messages.as_any().downcast_ref::<VecModel<Message>>().expect("VecModel");
        let n = model.row_count();
        model.insert(if chat.get_thinking() && n >= 2 { n - 2 } else { n }, row());
    });
}

/// Show `chat` on screen and refresh the sidebar list.
/// The chat list: ojpd's when it keeps the chats, else this device's.
fn chat_rows(store: &ChatStore, service: &mut Option<Service>) -> Vec<ChatInfo> {
    match service.as_mut().filter(|s| s.synced).map(|s| s.chat_list()) {
        Some(Some(list)) => list,
        Some(None) => Vec::new(),
        None => store.infos(),
    }
}

thread_local! {
    /// Every chat, archived ones too: the list shows those the chosen filter lets through.
    static ALL_CHATS: std::cell::RefCell<Vec<ChatInfo>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The chat list as the filter at its top has it: not archived (all, or one tag), or only archived.
fn set_list(chat: &Chat, list: Vec<ChatInfo>) {
    ALL_CHATS.with(|all| *all.borrow_mut() = list);
    show_list(chat);
}

fn show_list(chat: &Chat) {
    let filter = chat.get_filter().to_string();
    ALL_CHATS.with(|all| {
        let all = all.borrow();
        let gather = |archived_too: bool| {
            let mut tags: Vec<String> = Vec::new();
            for t in all.iter().filter(|c| archived_too || !c.archived).flat_map(|c| &c.tags) {
                if !tags.iter().any(|k| k.eq_ignore_ascii_case(t)) {
                    tags.push(t.clone());
                }
            }
            tags.sort_by_key(|t| t.to_lowercase());
            tags
        };
        let tags = gather(false);
        let known = gather(true);
        let archived = all.iter().any(|c| c.archived);
        // A filter that has nothing left to show goes back to all.
        let filter = if filter == "archived" && archived || tags.iter().any(|t| *t == filter) { filter } else { String::new() };
        let rows: Vec<ChatSummary> = all
            .iter()
            .filter(|c| match filter.as_str() {
                "" => !c.archived,
                "archived" => c.archived,
                tag => !c.archived && c.tags.iter().any(|t| t == tag),
            })
            .map(|c| ChatSummary { id: c.id.as_str().into(), title: c.title.as_str().into(), tags: c.tags.join(", ").into(), archived: c.archived })
            .collect();
        chat.set_filter(filter.into());
        chat.set_tags(Rc::new(VecModel::from(tags.into_iter().map(slint::SharedString::from).collect::<Vec<_>>())).into());
        chat.set_known_tags(Rc::new(VecModel::from(known.into_iter().map(slint::SharedString::from).collect::<Vec<_>>())).into());
        chat.set_has_archived(archived);
        chat.set_chats(Rc::new(VecModel::from(rows)).into());
    });
}

/// Keep a request this device answered by itself, and the answer, in the chat. A chat ojpd keeps gets them
/// there, or they would be gone the next time the chat is shown from ojpd's copy (and the model wouldn't
/// know of them).
fn keep_said(chat: &mut StoredChat, store: &ChatStore, service: &mut Option<Service>, asked: String, answer: String, meta: &str) {
    let said = vec![StoredMessage::new(true, asked, ""), StoredMessage::new(false, answer, meta)];
    chat.messages.extend(said.iter().cloned());
    chat.refresh_title();
    chat.touch();
    let kept = match service.as_mut().filter(|s| s.synced) {
        Some(s) => {
            let noted = s.note(said);
            if let Some(id) = s.take_opened().filter(|_| noted) {
                chat.id = id;
            }
            noted
        }
        None => false,
    };
    // Not synced, the connection dropped (the full check switches Wi-Fi off), or this ojpd can't take notes:
    // kept here, and a synced chat is handed over with the other chats made offline when the app connects again.
    if !kept {
        let _ = store.save(chat);
    }
}

/// How many of a chat's messages are put on screen at first, and then with each "Show earlier messages": every
/// message shown costs memory (about 30 KB) and layout work, and a long chat is read from its end.
const SHOWN_AT_ONCE: usize = 50;

thread_local! {
    /// The older messages of the chat on screen, not shown yet (see `Chat.earlier`).
    static EARLIER: std::cell::RefCell<Vec<StoredMessage>> = Default::default();
}

/// Put the next older messages of the chat on screen above the ones shown.
fn show_earlier(ui: &AppWindow) {
    let more = EARLIER.with_borrow_mut(|earlier| earlier.split_off(earlier.len().saturating_sub(SHOWN_AT_ONCE)));
    let chat = ui.global::<Chat>();
    chat.set_earlier(EARLIER.with_borrow(Vec::len) as i32);
    let model = chat.get_messages();
    let model = model.as_any().downcast_ref::<VecModel<Message>>().expect("VecModel");
    let rows: Vec<Message> = more.iter().map(to_message).chain(model.iter()).collect();
    model.set_vec(rows);
}

fn show_chat(ui: &slint::Weak<AppWindow>, store: &ChatStore, list: Vec<ChatInfo>, chat: &StoredChat) {
    let mut messages: Vec<StoredMessage> = chat.messages.clone();
    let earlier: Vec<StoredMessage> = messages.drain(..messages.len().saturating_sub(SHOWN_AT_ONCE)).collect();
    let id = if chat.messages.is_empty() { String::new() } else { chat.id.clone() };
    let draft = store.draft(if id.is_empty() { "new" } else { &id });
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let chat = ui.global::<Chat>();
        let model = chat.get_messages();
        let model = model.as_any().downcast_ref::<VecModel<Message>>().expect("VecModel");
        drop_stream();
        chat.set_earlier(earlier.len() as i32);
        EARLIER.set(earlier);
        model.set_vec(messages.iter().map(to_message).collect::<Vec<_>>());
        chat.set_selected_count(0);
        chat.set_current_chat(id.into());
        chat.set_shown(chat.get_shown().wrapping_add(1));
        chat.set_draft(draft.into());
        set_list(&chat, list);
    });
}

fn mb(bytes: u64) -> u64 {
    bytes / 1_000_000
}

/// Load whatever models exist. Missing downloadable models are offered
/// through the download panel instead of an error message.
fn load_engine(setup: &Setup, ui: &slint::Weak<AppWindow>) -> Option<Engine> {
    let config = &setup.config;
    set_state(ui, true, Some("Loading models…".into()));
    let missing = download::missing(config);
    // Offer a choice of storage only before one has been made.
    let choose = setup.locations.len() > 1 && config.models.location.is_none();
    let targets = if choose {
        setup
            .locations
            .iter()
            .map(|l| match l.free_bytes() {
                Some(free) => format!("{} ({:.1} GB free)", l.label, free as f64 / 1e9),
                None => l.label.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };
    set_download_targets(ui, targets);
    // Say so at once, before any network call: looking up the file sizes can take a while on a poor connection,
    // and the Download button must not wait for it.
    let (note, needs) = model_note(config, &missing);
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let s = ui.global::<Settings>();
        s.set_model_note(note.into());
        s.set_model_needs_download(needs);
    });
    if !missing.is_empty() {
        // The probes are small files that come with the model they were fitted to: not named as models of their own.
        let named = |role: &str| !role.ends_with("probe");
        let roles: Vec<&str> = missing.iter().map(|m| m.role).filter(|r| named(r)).collect();
        set_download(
            ui,
            true,
            format!(
                "OpenJarvis needs to download its AI models once ({}). They stay on this device, and everything runs offline after that.",
                if roles.is_empty() { "a few small files".to_string() } else { roles.join(", ") }
            ),
            -1.0,
        );
        let sizes: Vec<Option<u64>> = missing.iter().map(|item| download::size(&item.url).ok().flatten()).collect();
        let parts: Vec<String> = missing
            .iter()
            .zip(&sizes)
            .filter(|(item, _)| named(item.role))
            .map(|(item, size)| match size {
                Some(size) => format!("{} model ({} MB)", item.role, mb(*size)),
                None => format!("{} model", item.role),
            })
            .collect();
        let main_size = missing.iter().zip(&sizes).find(|(item, _)| item.role == "main").map(|(_, size)| *size);
        let main_label = match main_size {
            Some(Some(size)) => format!("Also download the main model ({} MB), needed for good answers", mb(size)),
            _ => "Also download the main model, needed for good answers".into(),
        };
        let offer_main = main_size.is_some();
        let _ = ui.upgrade_in_event_loop(move |ui| {
            let chat = ui.global::<Chat>();
            chat.set_offer_main(offer_main);
            chat.set_main_label(main_label.into());
        });
        set_download(
            ui,
            true,
            format!(
                "To answer by itself, OpenJarvis needs to download its AI models once: {}. They stay on this \
                 device, and everything runs offline after that.{}{}",
                if parts.is_empty() { "a few small files for the model".to_string() } else { parts.join(" and ") },
                if choose { " Where should they be stored?" } else { "" },
                if ojp_core::tools::phone_mode() {
                    "\n\nOr skip this and use your computer's assistant: run `ojpd --pair` on the computer, then \
                     Settings > Devices here."
                } else {
                    ""
                }
            ),
            -1.0,
        );
    } else {
        set_download(ui, false, String::new(), -1.0);
    }
    if missing.is_empty() {
        // Loading takes a while, the first time most of all: say so, and drop the old failure notes.
        set_model_note(ui, "Loading the model on this device… the first time can take a minute or two. Chat opens when it is ready.".into(), false);
        set_state(ui, true, Some("Loading the model… (the first time takes a while)".into()));
        drop_setup_messages(ui);
    }
    let started = Instant::now();
    let shown = std::sync::Mutex::new((-1.0f32, String::new()));
    let report_ui = ui.clone();
    let progress: ojp_core::engine::Progress = std::sync::Arc::new(move |fraction, label| {
        // No update that wouldn't move the bar or change the words.
        let Ok(mut last) = shown.lock() else { return };
        if (fraction - last.0).abs() < 0.01 && last.1 == label && fraction < 1.0 {
            return;
        }
        *last = (fraction, label.to_owned());
        let text = progress_text(fraction, label, started.elapsed());
        let _ = report_ui.upgrade_in_event_loop(move |ui| {
            let chat = ui.global::<Chat>();
            chat.set_load_progress(fraction);
            chat.set_load_text(text.clone().into());
            chat.set_status(text.into());
        });
    });
    let loaded = Engine::new_with_progress(config, progress);
    let _ = ui.upgrade_in_event_loop(|ui| ui.global::<Chat>().set_load_progress(-1.0));
    let engine = match loaded {
        Ok(engine) => {
            set_state(ui, false, Some(engine.status.join(" · ")));
            let (ready, verb) = match config.models.profile.as_str() {
                "uncensored" => ("The uncensored model", "is"),
                "uncensored-2b" => ("The uncensored 2B model", "is"),
                _ => ("The models", "are"),
            };
            set_model_note(ui, format!("{ready} {verb} loaded and ready."), false);
            push_message(ui, format!("{ready} {verb} loaded and ready on this device. Say something."), "ready");
            Some(engine)
        }
        Err(e) => {
            if missing.is_empty() {
                set_model_note(ui, "The model is on this device but could not be loaded (see the chat for why).".into(), false);
                push_message(ui, format!("{e:#}\n\n{}", setup.setup_hint), "setup");
            }
            set_state(ui, false, Some("No model loaded yet".into()));
            None
        }
    };
    let base = config.models.location.clone().unwrap_or_else(|| setup.data_dir.clone());
    let info = format!(
        "{}\nModels: {}\nSettings file: {}",
        engine.as_ref().map_or("No model loaded".into(), |e| e.status.join(" · ")),
        base.join("models").display(),
        setup.config_path.display()
    );
    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_info(info.into()));
    engine
}

/// On a phone, read the tool list into the model while nobody is asking for anything, so the first request that
/// needs tools is quick. A message sent meanwhile cuts it short (see `model::request_stop_if_warming`).
fn warm_up(engine: &mut Option<Engine>, ui: &slint::Weak<AppWindow>) {
    if !ojp_core::tools::phone_mode() {
        return;
    }
    let Some(engine) = engine.as_mut() else { return };
    ojp_core::model::clear_stop();
    ojp_core::model::set_warming(true);
    // Nobody asked for this: it steps aside (slow cores, fewer threads) while the phone is in use.
    ojp_core::cpu::set_background(true);
    ojp_core::model::set_eval_hook(Some(Box::new({
        let ui = ui.clone();
        move |done, of| {
            let text = format!("Getting ready for phone tasks… {}% (you can type now)", done * 100 / of.max(1));
            let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Chat>().set_status(text.into()));
        }
    })));
    engine.warm_tools();
    ojp_core::model::set_eval_hook(None);
    ojp_core::model::set_warming(false);
    ojp_core::cpu::set_background(false);
    ojp_core::model::clear_stop();
    // Only the line under the title: a message the user sent meanwhile has already made the app busy.
    let status = engine.status.join(" · ");
    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Chat>().set_status(status.into()));
}

/// "Reading the tool list… 42% · about 20 s left". The time left is the pace since the files were opened,
/// so it only appears once there is a pace to go by.
fn progress_text(fraction: f32, label: &str, elapsed: Duration) -> String {
    let percent = (fraction * 100.0).round() as u32;
    let opened = ojp_core::engine::OPENED_AT;
    if fraction <= opened + 0.03 || fraction >= 1.0 {
        return format!("{label}… {percent}%");
    }
    let left = elapsed.as_secs_f32() * (1.0 - fraction) / fraction;
    let left = if left < 90.0 { format!("about {} s left", (left / 5.0).ceil() as u32 * 5) } else { format!("about {} min left", (left / 60.0).ceil() as u32) };
    format!("{label}… {percent}% · {left}")
}

fn set_model_note(ui: &slint::Weak<AppWindow>, note: String, needs_download: bool) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let s = ui.global::<Settings>();
        s.set_model_note(note.into());
        s.set_model_needs_download(needs_download);
    });
}

/// Remove earlier "no model" setup notes from the chat; they stop being true once a model loads.
fn drop_setup_messages(ui: &slint::Weak<AppWindow>) {
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let messages = ui.global::<Chat>().get_messages();
        let Some(model) = messages.as_any().downcast_ref::<VecModel<Message>>() else { return };
        for i in (0..model.row_count()).rev() {
            if model.row_data(i).is_some_and(|m| m.meta == "setup") {
                model.remove(i);
            }
        }
    });
}

/// What Settings says about the chosen model's files: whether they are here, and if not, that they need downloading.
fn model_note(config: &Config, missing: &[Item]) -> (String, bool) {
    let (name, verb) = match config.models.profile.as_str() {
        "uncensored" => ("The uncensored model", "is"),
        "uncensored-2b" => ("The uncensored 2B model", "is"),
        _ => ("The classic models", "are"),
    };
    if missing.is_empty() {
        return (format!("{name} {verb} on this device."), false);
    }
    // The probes come with the model they were fitted to: not named as files of their own.
    let roles: Vec<&str> = missing.iter().map(|m| m.role).filter(|r| !r.ends_with("probe")).collect();
    let what = if roles.is_empty() { "a few small files for it".to_string() } else { roles.join(", ") };
    (format!("Not on this device yet ({what}). Tap Download; it resumes if interrupted, and everything works offline afterwards."), true)
}

/// Fetch every missing model, showing overall progress. Returns false
/// (with the error shown in the panel) if anything failed.
fn download_all(items: &[Item], ui: &slint::Weak<AppWindow>) -> bool {
    let sizes: Vec<u64> = items.iter().map(|item| download::size(&item.url).ok().flatten().unwrap_or(0)).collect();
    let total: u64 = sizes.iter().sum();
    let mut finished = 0;
    for (item, size) in items.iter().zip(&sizes) {
        let mut last_update = Instant::now() - Duration::from_secs(1);
        let result = download::fetch(item, &mut |done, item_total| {
            if last_update.elapsed() < Duration::from_millis(200) {
                return;
            }
            last_update = Instant::now();
            let item_total = item_total.unwrap_or(*size);
            let progress = if total > 0 { (finished + done) as f32 / total as f32 } else { 0.0 };
            let text = format!("Downloading the {} model… {} of {} MB", item.role, mb(done), mb(item_total));
            set_download(ui, true, text, progress);
        });
        if let Err(e) = result {
            set_download(ui, true, format!("Download failed: {e:#}. Tap Download to retry (it resumes)."), -1.0);
            return false;
        }
        finished += size;
    }
    set_download(ui, false, String::new(), -1.0);
    true
}

/// Re-read config.toml after the host changed it.
fn reload_config(setup: &mut Setup) -> anyhow::Result<()> {
    let (config, warning) = Config::load_or_default(&setup.config_path, &setup.data_dir);
    if let Some(warning) = warning {
        anyhow::bail!(warning);
    }
    setup.config = config;
    Ok(())
}

/// Save the chosen storage location and reload the config so model paths
/// point there.
fn choose_location(setup: &mut Setup, location: &Location) -> anyhow::Result<()> {
    std::fs::create_dir_all(&location.path)?;
    storage::save_location(&setup.config_path, &location.path)?;
    reload_config(setup)
}

/// Pair with another device without blocking the window: show a code and wait for the other
/// device (`None`), or enter the code shown there.
fn pair_in_background(ui: slint::Weak<AppWindow>, send: impl Fn(Request) + Send + 'static, code: Option<String>) {
    let _ = ui.upgrade_in_event_loop(|ui| {
        let s = ui.global::<Settings>();
        s.set_pair_busy(true);
        s.set_pair_code("".into());
        s.set_pair_message("".into());
    });
    std::thread::spawn(move || {
        use ojp_core::link::{self, net::DEFAULT_PORT};
        let result = link::Identity::load_or_create().and_then(|me| match &code {
            None => link::pair::host(&me, DEFAULT_PORT, Duration::from_secs(120), &mut |offer| {
                let shown = offer.code.clone();
                let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_pair_code(shown.into()));
            }),
            Some(typed) => link::pair::code_and_address(typed).and_then(|(code, addr)| link::pair::join(&me, &code, DEFAULT_PORT, addr)),
        });
        let message = match result {
            // A computer running ojpd: use its assistant from now on. It may need a moment to save the pairing.
            Ok(peer) if code.is_some() && (0..4).any(|i| {
                std::thread::sleep(Duration::from_millis(700 * i));
                service::answers(&peer.name)
            }) =>
            {
                send(Request::Brain(3));
                let _ = ui.upgrade_in_event_loop(|ui| ui.global::<Settings>().set_brain(3));
                format!("Paired with {}. This app now uses its assistant.", peer.name)
            }
            Ok(peer) => format!("Paired with {} ({}).", peer.name, peer.kind),
            Err(e) => format!("Couldn't pair: {e:#}"),
        };
        let _ = ui.upgrade_in_event_loop(move |ui| {
            let s = ui.global::<Settings>();
            s.set_pair_busy(false);
            s.set_pair_code("".into());
            s.set_pair_message(message.into());
        });
        send(Request::Devices);
    });
}

fn device_rows(handle: &ojp_core::engine::LinkHandle) -> Vec<Device> {
    use ojp_core::link::AskLevel;
    handle
        .status()
        .into_iter()
        .map(|(peer, state)| {
            let status = match state {
                Some(s) => format!("{} · online{}", peer.kind, if s.main { " · has a big model" } else { "" }),
                None => format!("{} · not reachable right now", peer.kind),
            };
            Device {
                name: peer.name.into(),
                status: status.into(),
                chat: peer.perms.chat,
                ask: match peer.perms.ask {
                    AskLevel::Off => 0,
                    AskLevel::Basic => 1,
                    AskLevel::Full => 2,
                    AskLevel::Everything => 3,
                },
                notify: peer.perms.notify,
                sync: peer.perms.sync,
            }
        })
        .collect()
}

fn worker(mut setup: Setup, rx: mpsc::Receiver<Request>, ui: slint::Weak<AppWindow>, tx: mpsc::Sender<Request>) {
    let store = ChatStore::new(&setup.data_dir);
    let mut chat = StoredChat::new();
    show_chat(&ui, &store, chat_rows(&store, &mut None), &chat);
    let mut service = connect_service(&setup, &ui, &tx, &store, &mut chat).or_else(|| start_service(&setup, &ui, &tx, &store, &mut chat));
    // Looks since the service was lost, until the app's own models have stepped in.
    let mut service_lost: Option<u32> = None;
    let mut engine = if service.is_some() { None } else { load_engine(&setup, &ui) };
    warm_up(&mut engine, &ui);
    // The device link: one server for the life of the app (engines come and go as models change).
    let caps: std::sync::Arc<ojp_core::link::net::Caps> = Default::default();
    let mut server = None;
    let mut ticks = 0u64;
    // Loaded the first time a reply is spoken, dropped when speech is turned off.
    let mut tts: Option<ojp_core::tts::Tts> = None;

    for request in rx {
        // Keep the shared link state in step with the engine (it may have been reloaded).
        if let Some(engine) = engine.as_mut()
            && let Some(link) = engine.link()
        {
            if server.is_none() {
                let (itx, irx) = mpsc::channel();
                let forward = tx.clone();
                std::thread::spawn(move || {
                    for incoming in irx {
                        if forward.send(Request::Incoming(incoming)).is_err() {
                            break;
                        }
                    }
                });
                server = link.start_server_with(caps.clone(), itx).ok();
            }
            engine.share_caps(&caps);
        } else {
            caps.chat.store(false, std::sync::atomic::Ordering::Relaxed);
        }
        // Whatever is being said stops when the user does anything.
        if let Some(tts) = &tts {
            tts.stop();
        }
        // ojpd was started, or came back, since the last look.
        // A question doesn't wait for a computer out of reach when this device can answer it.
        if service.is_none() && (matches!(request, Request::Devices) || matches!(request, Request::Ask(_)) && (engine.is_none() || setup.config.link.brain != "ojpd")) {
            service = connect_service(&setup, &ui, &tx, &store, &mut chat);
            if service.is_some() {
                engine = None;
                if matches!(request, Request::Ask(_)) {
                    let _ = ui.upgrade_in_event_loop(|ui| {
                        ui.global::<Chat>().set_busy(true);
                        ui.global::<Chat>().set_thinking(true);
                    });
                }
            } else if matches!(request, Request::Devices) && engine.is_none() && lost_for(&mut service_lost) {
                // It is gone for longer than a restart takes: start it again. Only if that can't be done do
                // the app's own small models step in.
                service = start_service(&setup, &ui, &tx, &store, &mut chat);
                if service.is_none() && download::missing(&setup.config).is_empty() {
                    engine = load_engine(&setup, &ui);
                    if let Some(engine) = engine.as_mut() {
                        engine.set_history(chat.messages.iter().map(|m| (m.from_user, m.text.clone())));
                    }
                }
            }
        }
        match request {
            Request::ServiceEvent { kind, text } => {
                if kind == "memory" || kind == "task" || kind == "problem" {
                    push_note(&ui, text);
                } else if kind == "reminder" {
                    push_aside(&ui, text, "reminder");
                } else if let Some(status) = service.as_mut().and_then(|s| s.status()) {
                    set_state(&ui, false, Some(format!("{status} · {text}")));
                }
            }
            Request::ChatChanged { id, messages, deleted } => {
                let Some(s) = service.as_mut().filter(|s| s.synced) else { continue };
                if id == chat.id && deleted {
                    chat = StoredChat::new();
                    let _ = s.open(None);
                    push_note(&ui, "This chat was deleted on another device.".into());
                    show_chat(&ui, &store, chat_rows(&store, &mut service), &chat);
                } else if id == chat.id && messages > chat.messages.len() {
                    // Another device went on with the chat on screen.
                    if let Ok(kept) = s.open(Some(&id)) {
                        chat = kept;
                    }
                    show_chat(&ui, &store, chat_rows(&store, &mut service), &chat);
                } else {
                    refresh_list(&ui, chat_rows(&store, &mut service), &chat);
                }
            }
            Request::RefreshList => refresh_list(&ui, chat_rows(&store, &mut service), &chat),
            Request::CopyChat(id) => {
                let got = match service.as_mut().filter(|s| s.synced) {
                    Some(s) => s.get(&id),
                    None => store.load(&id),
                };
                let note = match got.map(|c| c.transcript(&setup.config.persona.name)).and_then(|t| ojp_core::platform::copy_text(&t).map(|_| t)) {
                    Ok(text) => format!("Copied the chat ({} characters).", text.chars().count()),
                    Err(e) => format!("Couldn't copy the chat: {e:#}"),
                };
                let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Chat>().set_status(note.into()));
            }
            Request::ServiceGone(id) => {
                if service.as_ref().is_some_and(|s| s.id == id) {
                    service = None;
                    service_lost = Some(0);
                    show_service(&ui, &setup, None);
                    set_state(&ui, false, Some("Lost the assistant service (ojpd); trying again".into()));
                }
            }
            Request::Download(index, include_main) => {
                if !include_main
                    && let Err(e) = storage::save_skip_main(&setup.config_path).and_then(|_| reload_config(&mut setup))
                {
                    set_download(&ui, true, format!("Couldn't save the router-only choice: {e:#}"), -1.0);
                    continue;
                }
                if let Some(location) = usize::try_from(index).ok().and_then(|i| setup.locations.get(i)).cloned()
                    && let Err(e) = choose_location(&mut setup, &location)
                {
                    set_download(&ui, true, format!("Couldn't use {}: {e:#}", location.label), -1.0);
                    continue;
                }
                set_download_targets(&ui, Vec::new());
                set_state(&ui, true, Some("Downloading models…".into()));
                let items = download::missing(&setup.config);
                if download_all(&items, &ui) {
                    engine = load_engine(&setup, &ui);
                    if let Some(engine) = engine.as_mut() {
                        engine.set_history(chat.messages.iter().map(|m| (m.from_user, m.text.clone())));
                    }
                    warm_up(&mut engine, &ui);
                } else {
                    set_state(&ui, false, Some("Download failed".into()));
                }
            }
            Request::Incoming(incoming) => {
                match engine.as_mut() {
                    Some(engine) => {
                        engine.handle_incoming(incoming);
                        for (title, text) in engine.take_inbox() {
                            push_message(&ui, format!("{title}: {text}"), "device");
                        }
                    }
                    None => incoming.reply.err("no model is loaded on this device yet"),
                }
            }
            Request::Brain(choice) => {
                let brain = ["local", "auto", "remote", "ojpd"].get(choice as usize).copied().unwrap_or("local");
                if let Err(e) = storage::set_str(&setup.config_path, "link", "brain", brain) {
                    push_message(&ui, format!("Couldn't save that setting: {e:#}"), "settings");
                }
                let _ = reload_config(&mut setup);
                if let Some(engine) = engine.as_mut() {
                    engine.set_brain(brain);
                }
                if brain == "ojpd" && service.is_none() {
                    service = connect_service(&setup, &ui, &tx, &store, &mut chat);
                    if service.is_some() {
                        engine = None;
                    } else if let Err(e) = Service::connect(&tx, true) {
                        push_message(&ui, format!("Couldn't reach a paired computer's assistant: {e:#}. I'll keep trying, and answer with this device's own model until then."), "settings");
                    }
                } else if brain != "ojpd" && service.as_ref().is_some_and(|s| !s.device.is_empty()) {
                    service = None;
                    engine = load_engine(&setup, &ui);
                    if let Some(engine) = engine.as_mut() {
                        engine.set_history(chat.messages.iter().map(|m| (m.from_user, m.text.clone())));
                    }
                }
            }
            Request::ShizukuAction => {
                use ojp_core::platform::{self, Shizuku};
                // Ask for access when Shizuku is running; otherwise open its app (the original or a fork).
                let result = match platform::shizuku() {
                    Shizuku::NeedsPermission => platform::call("shizuku_request", ""),
                    Shizuku::Ready => Ok("ready".into()),
                    // Shizuku won't show its question: take the user to its list of authorized apps.
                    _ => platform::call("open_shizuku", "").map(|_| "opened".into()),
                };
                match result.as_deref() {
                    // Asked, but the state changed between looking and asking.
                    Ok("denied") => {
                        let _ = platform::call("open_shizuku", "");
                    }
                    Ok(_) => {}
                    Err(e) => push_message(&ui, format!("{e:#}. Any Shizuku app works (the original or a fork): install one and start it."), "settings"),
                }
                // Whether it was allowed in the dialog or in Shizuku's own screen, pick the new state up when it changes.
                let later = tx.clone();
                std::thread::spawn(move || {
                    for _ in 0..90 {
                        std::thread::sleep(Duration::from_secs(1));
                        if platform::shizuku() == Shizuku::Ready {
                            break;
                        }
                    }
                    let _ = later.send(Request::Devices);
                });
                let _ = tx.send(Request::Devices);
            }
            Request::ServiceRefresh => show_service(&ui, &setup, service.as_mut()),
            Request::ServiceUnload => {
                if let Some(s) = service.as_mut() {
                    s.unload();
                }
                show_service(&ui, &setup, service.as_mut());
                if let Some(status) = service.as_mut().and_then(|s| s.status()) {
                    set_state(&ui, false, Some(status));
                }
            }
            Request::TaskAction(id, what) => {
                let Some(s) = service.as_mut() else { continue };
                let line = format!("/{what} {id}");
                match s.ask(&line, &mut |_| {}) {
                    Ok(text) => push_note(&ui, text),
                    Err(e) => push_note(&ui, format!("{line}: {e:#}")),
                }
                show_service(&ui, &setup, service.as_mut());
            }
            Request::Devices => {
                show_service(&ui, &setup, service.as_mut());
                if ojp_core::platform::available() {
                    // Settings is open: the helper started (Shizuku may have been allowed or started since), and how it is.
                    let agent = if !PHONE_AGENT.load(std::sync::atomic::Ordering::Relaxed) {
                        String::new()
                    } else if ojp_core::platform::shizuku() == ojp_core::platform::Shizuku::Ready {
                        match ojp_core::tools_android::start_agent() {
                            Ok(_) => ojp_core::tools_android::agent_status(),
                            Err(e) => format!("{e:#}."),
                        }
                    } else {
                        "Needs Shizuku.".into()
                    };
                    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_phone_agent_text(agent.into()));
                    let (text, button) = (ojp_core::tools_android::shizuku_text(), ojp_core::tools_android::shizuku_button());
                    let _ = ui.upgrade_in_event_loop(move |ui| {
                        ui.global::<Settings>().set_shizuku_text(text.into());
                        ui.global::<Settings>().set_shizuku_button(button.into());
                    });
                    let push = ojp_core::platform::call("push_status", "").unwrap_or_else(|e| format!("{e:#}"));
                    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_push_text(push.into()));
                }
                if let Some(link) = engine.as_ref().and_then(|e| e.link()) {
                    let rows = device_rows(link);
                    let _ = ui.upgrade_in_event_loop(move |ui| ui.global::<Settings>().set_devices(Rc::new(VecModel::from(rows)).into()));
                    ticks += 1;
                    if ticks % 12 == 1 {
                        link.sync_soon();
                    }
                }
            }
            Request::SetDevice { name, chat, ask, notify, sync } => {
                let mut peers = ojp_core::link::Peers::load();
                if let Some(p) = peers.peers.iter_mut().find(|p| p.name == name) {
                    p.perms = ojp_core::link::Perms {
                        chat,
                        ask: match ask {
                            0 => ojp_core::link::AskLevel::Off,
                            1 => ojp_core::link::AskLevel::Basic,
                            2 => ojp_core::link::AskLevel::Full,
                            _ => ojp_core::link::AskLevel::Everything,
                        },
                        notify,
                        sync,
                        daemon: p.perms.daemon,
                    };
                    let _ = peers.save();
                }
            }
            Request::Unpair(name) => {
                let mut peers = ojp_core::link::Peers::load();
                if peers.remove(&name) {
                    let _ = peers.save();
                }
                let _ = tx.send(Request::Devices);
            }
            Request::NewChat => {
                chat = StoredChat::new();
                if let Some(service) = service.as_mut() {
                    if service.synced {
                        let _ = service.open(None);
                    } else {
                        service.set_history(&[]);
                    }
                }
                if let Some(engine) = engine.as_mut() {
                    engine.clear();
                }
                show_chat(&ui, &store, chat_rows(&store, &mut service), &chat);
            }
            Request::OpenChat(id) => {
                let opened = match service.as_mut().filter(|s| s.synced) {
                    Some(s) => s.open(Some(&id)),
                    None => store.load(&id),
                };
                match opened {
                    Ok(loaded) => {
                        chat = loaded;
                        if let Some(service) = service.as_mut().filter(|s| !s.synced) {
                            service.set_history(&chat.messages);
                        }
                        if let Some(engine) = engine.as_mut() {
                            engine.set_history(chat.messages.iter().map(|m| (m.from_user, m.text.clone())));
                        }
                        show_chat(&ui, &store, chat_rows(&store, &mut service), &chat);
                    }
                    Err(e) => {
                        push_message(&ui, format!("Couldn't open that chat: {e:#}"), "error");
                        refresh_list(&ui, chat_rows(&store, &mut service), &chat);
                    }
                }
            }
            Request::PhoneCheck(full) => {
                set_state(&ui, true, Some("Checking what the phone lets me do…".into()));
                let report = ojp_core::tools_android::self_check(full, false);
                let asked = if full { "Run the full phone check" } else { "Run the phone check" };
                keep_said(&mut chat, &store, &mut service, asked.into(), report, "phone check");
                show_chat(&ui, &store, chat_rows(&store, &mut service), &chat);
                set_state(&ui, false, Some(String::new()));
            }
            Request::RenameChat(id, title) => {
                let renamed = match service.as_mut().filter(|s| s.synced) {
                    Some(s) => s.rename(&id, &title).map(|_| ()),
                    None => store.rename(&id, &title),
                };
                if let Err(e) = renamed {
                    push_message(&ui, format!("Couldn't rename the chat: {e:#}"), "settings");
                }
                refresh_list(&ui, chat_rows(&store, &mut service), &chat);
            }
            Request::OrganizeChat(id, archived, tags) => {
                let tags = ojp_core::chats::clean_tags(&[tags]);
                let done = match service.as_mut().filter(|s| s.synced) {
                    Some(s) => s.organize(&id, archived, tags).map(|_| ()),
                    None => store.organize(&id, archived, &tags),
                };
                if let Err(e) = done {
                    push_message(&ui, format!("Couldn't change the chat: {e:#}"), "settings");
                }
                refresh_list(&ui, chat_rows(&store, &mut service), &chat);
            }
            Request::DeleteChat(id) => {
                match service.as_mut().filter(|s| s.synced) {
                    Some(s) => {
                        if let Err(e) = s.delete(&id) {
                            push_message(&ui, format!("Couldn't delete the chat: {e:#}"), "settings");
                        }
                    }
                    None => {
                        let _ = store.delete(&id);
                    }
                }
                let _ = store.set_draft(&id, "");
                if id == chat.id {
                    chat = StoredChat::new();
                    if let Some(service) = service.as_mut() {
                        if service.synced {
                            let _ = service.open(None);
                        } else {
                            service.set_history(&[]);
                        }
                    }
                    if let Some(engine) = engine.as_mut() {
                        engine.clear();
                    }
                }
                show_chat(&ui, &store, chat_rows(&store, &mut service), &chat);
            }
            Request::Settings { profile, theme, dynamic_colors, main_enabled, tts_enabled, tts_mix, tts_speed, tts_engine, tts_moss_voice, tts_clarity } => {
                let voice_id = ojp_core::tts::mix_string(&tts_mix);
                let voice_id = voice_id.as_str();
                let speed = ojp_core::tts::SPEEDS.get(tts_speed as usize).map_or(1.0, |(v, _)| *v);
                let clarity = ojp_core::tts::CLARITIES.get(tts_clarity as usize).map_or(0.65, |(v, _)| *v);
                let engine_id = ojp_core::tts::Engine::ALL.get(tts_engine as usize).map_or("kokoro", |(_, id, _)| *id);
                let moss_voices = ojp_core::tts::moss_voice_list(&setup.config.tts.moss_dir);
                let moss_voice = moss_voices.get(tts_moss_voice as usize).map_or("Bella", |(id, _)| id.as_str());
                let theme = ["system", "light", "dark"].get(theme as usize).copied().unwrap_or("system");
                let path = &setup.config_path;
                let profile_id = profile_id(profile);
                let saved = storage::set_str(path, "models", "profile", profile_id)
                    .and_then(|_| storage::set_str(path, "ui", "theme", theme))
                    .and_then(|_| storage::set_bool(path, "ui", "dynamic_colors", dynamic_colors))
                    // The uncensored profile forces this off in memory; don't persist that.
                    .and_then(|_| if profile != 0 { Ok(()) } else { storage::set_bool(path, "models", "main_enabled", main_enabled) })
                    .and_then(|_| storage::set_bool(path, "tts", "enabled", tts_enabled))
                    .and_then(|_| storage::set_str(path, "tts", "voice", voice_id))
                    .and_then(|_| storage::set_f64(path, "tts", "speed", speed as f64))
                    .and_then(|_| storage::set_f64(path, "tts", "clarity", clarity as f64))
                    .and_then(|_| storage::set_str(path, "tts", "engine", engine_id))
                    .and_then(|_| storage::set_str(path, "tts", "moss_voice", moss_voice));
                if let Err(e) = saved {
                    push_message(&ui, format!("Couldn't save settings: {e:#}"), "settings");
                }
                if let Some(apply) = setup.set_dynamic_colors {
                    apply(dynamic_colors);
                }
                let main_changed = main_enabled != setup.config.models.main_enabled || profile_id != setup.config.models.profile;
                let tts_changed = tts_enabled != setup.config.tts.enabled || engine_id != setup.config.tts.engine;
                let _ = reload_config(&mut setup);
                if let Some(tts) = &tts
                    && !tts_changed
                {
                    tts.set_voice(&setup.config.tts_options().voice);
                    tts.set_speed(speed);
                    tts.set_clarity(clarity);
                }
                if tts_changed {
                    tts = None;
                    if tts_enabled && !enable_tts(&mut setup, &ui, &mut tts) {
                        let _ = storage::set_bool(&setup.config_path, "tts", "enabled", false);
                        let _ = reload_config(&mut setup);
                    }
                }
                if main_changed && service.is_none() {
                    // Free the old models before loading the new set.
                    drop(engine.take());
                    engine = load_engine(&setup, &ui);
                    if let Some(engine) = engine.as_mut() {
                        engine.set_history(chat.messages.iter().map(|m| (m.from_user, m.text.clone())));
                    }
                    warm_up(&mut engine, &ui);
                }
            }
            Request::Preview => {
                if setup.config.tts.enabled {
                    if tts.is_none() {
                        enable_tts(&mut setup, &ui, &mut tts);
                    }
                    if let Some(tts) = &tts {
                        // Not the persona's name: Kokoro slurs "Jarvis" into the words around it.
                        tts.set_voice(&setup.config.tts_options().voice);
                        tts.set_speed(setup.config.tts.speed);
                        tts.set_clarity(setup.config.tts.clarity);
                        tts.speak("Hello. I am your AI assistant. This is how I sound.");
                    }
                }
            }
            Request::Ask(_) if engine.is_none() && service.is_none() => {
                let text = if setup.config.link.brain == "ojpd" {
                    "I can't reach your computer's assistant right now, and this device has no model of its own. Check that the computer is on and on the same network, or download a model in Settings."
                } else if ojp_core::tools::phone_mode() {
                    "No model is loaded yet. Use the Download button, or pair this phone with a computer running ojpd (Settings, Devices)."
                } else {
                    "No model is loaded. Start the assistant service (`systemctl --user start ojpd`), or download a model in Settings."
                };
                edit_last(&ui, move |m| {
                    m.text = text.into();
                    m.meta = "".into();
                });
                set_state(&ui, false, None);
            }
            Request::Ask(text) if ojp_core::tools::phone_mode() && ojp_core::tools_android::phone_check_request(&text).is_some() => {
                // "Test everything" is answered by the real check, not by a model guessing which steps to take.
                let full = ojp_core::tools_android::phone_check_request(&text).unwrap_or(false);
                set_stage(&ui, "Checking what the phone lets me do".into());
                let report = ojp_core::tools_android::self_check(full, ojp_core::tools_android::shizuku_only(&text));
                let shown = report.clone();
                edit_last(&ui, move |m| {
                    m.text = shown.into();
                    m.meta = "phone check".into();
                });
                keep_said(&mut chat, &store, &mut service, text, report, "phone check");
                refresh_list(&ui, chat_rows(&store, &mut service), &chat);
                set_state(&ui, false, None);
            }
            Request::Ask(text) => {
                let start = Instant::now();
                let asked_at = ojp_core::reminders::now();
                let mut meta = Vec::new();
                ojp_core::model::clear_stop();
                ojp_core::model::reset_stats();
                let result = if let Some(service) = service.as_mut() {
                    let (result, parts) = ask_service(service, &ui, &text);
                    meta = parts;
                    result
                } else {
                    let engine = engine.as_mut().expect("checked above");
                    // Reading a long prompt (the first message of a chat, a tool list) can take a while on a phone: say so.
                    ojp_core::model::set_eval_hook(Some(Box::new({
                        let ui = ui.clone();
                        move |done, of| set_stage(&ui, format!("Reading the conversation… {}%", done * 100 / of.max(1)))
                    })));
                    let mut wrote = false;
                    // Keep the processor awake while the reply is written, even with the screen off (Android only).
                    let _ = ojp_core::platform::call("busy", "1");
                    let result = engine.ask(&text, &mut |event| match event {
                        Event::Routed { route, ms } => {
                            meta.push(format!("{} ({ms} ms)", route.label()));
                            set_stage(&ui, match route.label() {
                                "device_control" => "Working with your device (choosing and running tools)".into(),
                                "coding" => "Writing code".into(),
                                "reasoning" => "Thinking it through".into(),
                                _ => "Writing the answer".into(),
                            });
                        }
                        Event::Token(token) => {
                            if !wrote {
                                wrote = true;
                                set_stage(&ui, "Writing the answer".into());
                            }
                            stream_last(&ui, false, token)
                        }
                        Event::Notice(notice) => meta.push(notice),
                    });
                    ojp_core::model::set_eval_hook(None);
                    result
                };
                let stats = ojp_core::model::stats();
                let stopped = ojp_core::model::stop_requested();
                ojp_core::model::clear_stop();
                match &result {
                    Err(_) if stopped => meta.push("stopped".into()),
                    Err(e) => meta.push(format!("error: {e:#}")),
                    Ok(_) if stopped => meta.push("stopped".into()),
                    Ok(_) => {}
                }
                meta.push(format!("{:.1} s", start.elapsed().as_secs_f32()));
                if stats.read_tokens + stats.gen_tokens > 0 {
                    let rate = |n: u64, ms: u64| if ms == 0 { 0.0 } else { n as f64 * 1000.0 / ms as f64 };
                    meta.push(format!(
                        "read {} tokens in {:.1} s ({:.0}/s), wrote {} in {:.1} s ({:.1}/s)",
                        stats.read_tokens,
                        stats.read_ms as f64 / 1000.0,
                        rate(stats.read_tokens, stats.read_ms),
                        stats.gen_tokens,
                        stats.gen_ms as f64 / 1000.0,
                        rate(stats.gen_tokens, stats.gen_ms)
                    ));
                }
                let meta = meta.join(" · ");

                chat.messages.push(StoredMessage { at: asked_at, ..StoredMessage::new(true, text, "") });
                chat.messages.push(StoredMessage::new(
                    false,
                    match result {
                        Ok(text) => text,
                        Err(_) if stopped => "(stopped)".into(),
                        Err(_) => String::new(),
                    },
                    meta.clone(),
                ));
                chat.refresh_title();
                chat.touch();
                // ojpd keeps the chat when it can (for every device); otherwise this device does.
                let synced = service.as_mut().filter(|s| s.synced).map(|s| s.take_opened());
                if let Some(opened) = synced {
                    if let Some(id) = opened {
                        chat.id = id;
                    }
                    meta_note(&ui, meta);
                } else if let Err(e) = store.save(&chat) {
                    meta_note(&ui, format!("{meta} · not saved: {e:#}"));
                } else {
                    meta_note(&ui, meta);
                }
                refresh_list(&ui, chat_rows(&store, &mut service), &chat);
                let status = service.as_mut().and_then(|s| s.status());
                set_state(&ui, false, status);
                let _ = ojp_core::platform::call("busy", "0");
                if let Some(reply) = chat.messages.last().filter(|m| !m.from_user && !m.text.is_empty() && !service::pushing()) {
                    // A notification if the app isn't in front (Android only), unless the computer sends them.
                    let _ = ojp_core::platform::call("notify_reply", &reply.text);
                }
                if setup.config.tts.enabled {
                    if tts.is_none() {
                        // Loaded at startup was skipped; do it now. If it
                        // can't be, say so once, not after every reply.
                        if !enable_tts(&mut setup, &ui, &mut tts) {
                            let _ = storage::set_bool(&setup.config_path, "tts", "enabled", false);
                            setup.config.tts.enabled = false;
                        }
                    }
                    if let (Some(tts), Some(reply)) = (&tts, chat.messages.last()) {
                        tts.speak(&reply.text);
                    }
                }
            }
        }
    }
}

/// Turn speech on: download the voice if needed, then load it into `tts`.
/// Reports problems in the chat and returns false if it couldn't.
fn enable_tts(setup: &mut Setup, ui: &slint::Weak<AppWindow>, tts: &mut Option<ojp_core::tts::Tts>) -> bool {
    let fail = |ui: &slint::Weak<AppWindow>, why: String| {
        push_message(ui, format!("Couldn't turn on speech: {why}"), "voice");
        let weak = ui.clone();
        let _ = weak.upgrade_in_event_loop(|ui| ui.global::<Settings>().set_tts_enabled(false));
        false
    };
    let items = if setup.config.tts_options().engine == ojp_core::tts::Engine::Kokoro {
        download::tts_missing(&setup.config)
    } else {
        Vec::new()
    };
    if !items.is_empty() {
        set_state(ui, true, Some("Downloading the voice…".into()));
        let ok = download_all(&items, ui);
        set_state(ui, false, Some(if ok { "Ready".into() } else { "Download failed".into() }));
        if !ok {
            return fail(ui, "the voice download failed (try again from Settings)".into());
        }
    }
    set_state(ui, true, Some("Loading the voice…".into()));
    let result = ojp_core::tts::Tts::start(setup.config.tts_options());
    set_state(ui, false, Some("Ready".into()));
    match result {
        Ok(started) => {
            *tts = Some(started);
            true
        }
        Err(e) => fail(ui, format!("{e:#}")),
    }
}

fn meta_note(ui: &slint::Weak<AppWindow>, meta: String) {
    edit_last(ui, move |m| m.meta = meta.into());
}

fn refresh_list(ui: &slint::Weak<AppWindow>, list: Vec<ChatInfo>, chat: &StoredChat) {
    let id = chat.id.clone();
    let _ = ui.upgrade_in_event_loop(move |ui| {
        let c = ui.global::<Chat>();
        set_list(&c, list);
        c.set_current_chat(id.into());
    });
}

#[cfg(test)]
mod chatmark_in_slint {
    /// What chatmark makes, Slint's own parser takes without an error (or the message falls back to plain text).
    #[test]
    fn slint_takes_every_kind_of_formatting() {
        for text in [
            "**bold** *it* __u__ ~~s~~ ||sp|| `c` [l](https://x.y) https://a.b ***bi***",
            "# h\n## h2\n-# sub\n> q *i*\n>>> rest\nmore",
            "- a\n* b\n+ c\n1. d\n  - e",
            "```\ncode `with` ticks\n  indented\n```",
            "<b>html</b> & <u>not ours</u> {} [x](y) ![img](https://i) 1) a",
            "a * b ** c *** d _ e __ f ~~ g || h ` i",
            "| t | a |\n|---|:-:|\n| 1 | 2 |",
            "***",
            "> ",
            "text\n---\nmore",
            "__*nested* **in** ~~u~~__ ||**bold spoiler**||",
            "averyveryveryverylongwordwithoutanyspacesinitatall**bold**",
        ] {
            for reveal in [false, true] {
                let md = ojp_core::chatmark::to_slint(text, reveal);
                if let Err(e) = slint::StyledText::from_markdown(&md) {
                    panic!("{text:?} became {md:?}: {e}");
                }
            }
        }
    }
}
