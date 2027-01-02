//! ojp desktop app: the shared chat UI plus the engine, configured from
//! ~/.config/ojp/config.toml with models under ~/.local/share/ojp.
slint::include_modules!();

#[path = "../../ui/glue.rs"]
mod glue;

fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("-V" | "--version") => {
            println!("openjarvis {}", env!("CARGO_PKG_VERSION"));
            return Ok(());
        }
        Some("-h" | "--help") => {
            println!("openjarvis              the OpenJarvis desktop app (uses ojpd while that runs)\nopenjarvis --version    print the version");
            return Ok(());
        }
        _ => {}
    }
    // Slint's software renderer, unless SLINT_BACKEND says otherwise (winit-femtovg for OpenGL): it redraws
    // only what changed, and saves the graphics driver, ~35 MB against ~170 MB resident under Mesa.
    if std::env::var_os("SLINT_BACKEND").is_none() {
        let _ = slint::BackendSelector::new().backend_name("winit".into()).renderer_name("software".into()).select();
    }
    let (config_path, data_dir) = ojp_core::config::desktop_paths();
    ojp_core::config::protect_data_dir();
    let (config, warning) = ojp_core::Config::load_or_default(&config_path, &data_dir);
    let hint = format!(
        "To get started, put a GGUF model at {}/models/main.gguf (and optionally a small one at \
         models/router.gguf), or point main_url at an Ollama/llama-server instance in {}.",
        data_dir.display(),
        config_path.display()
    );
    glue::run(glue::Setup { config, config_path, data_dir, locations: Vec::new(), setup_hint: hint, warning, set_dynamic_colors: None, set_light_status_bar: None, set_back_handler: None, set_keyboard_on_return: None, test_hook: None })
}
