# Phone control on Android

The assistant on the phone has tools (`ojp-core/src/tools_android.rs`, Java in `ojp-android/android/java/`).

**Without anything extra** (plain Android APIs, no helper app): volume and mute, media keys, open an app by the name
under its icon, open a web link or a page of the system settings, reminders and timers (an alarm that posts a
notification, even with the app closed; Android 13+ asks once to allow notifications), alarms in the clock app,
the flashlight, calls and texts (the dialer or messages app opens with the number or text filled in and the user presses
call or send; a contact's name is looked up after a one-time contacts permission), brightness (after the one-time
"modify system settings" page), battery, and `phone_read` lookups of Wi-Fi (band, signal, speed; the network name needs a
one-time location permission because Android hides it otherwise), IP address, storage, Android version, phone model,
uptime, installed apps and `settings get` values. Plus the tools that need no device access (time, calculator, notes,
memory, web).

**With Shizuku (optional):** Wi-Fi, Bluetooth and airplane mode flipped by the assistant itself (without Shizuku the
tool opens that settings page and says to tap the switch: Android doesn't let apps do it), screenshots and `adb_shell`,
any shell command with adb's rights. `adb_shell` always asks first. `phone_read` is the lookup tool: the assistant picks
a read-only command itself (for example `cmd wifi status`, `ip -f inet addr show wlan0`, `dumpsys battery`, `getprop`)
and it runs without asking, but only if it passes a read-only check (no redirects, chaining, or anything that changes
settings, packages or files); everything else goes through `adb_shell`. With Shizuku the command really runs; without it
the common ones are answered from what Android gives any app (`tools_android::without_shizuku`) and the rest say they
need Shizuku. Shizuku is a separate free app; start it once (wireless debugging, no PC needed on Android 11+), then
Settings > Phone control > *Allow with Shizuku*. Nothing in OJP needs it.

**Phone check:** Settings > Phone control > *Check what works* / *Full check* (or typing "test everything", "run a phone
check") runs `tools_android::self_check`: every lookup, volume, flashlight, and with Shizuku the shell, app info,
screenshot and (full check only) Wi-Fi, Bluetooth and airplane mode switched off and back to how they were. The report
lists OK / FAILED / skipped per item and is saved as a chat message. The small model is not asked to plan this: given
"test everything" it ran three steps and the answer sounded as if all were done. The answer step is also told what was
actually run and not to claim anything else. A `phone_read` call whose command isn't a read-only lookup becomes an
`adb_shell` call (asks first). *Copy chat* in a chat's three-dot menu puts the whole chat, with each reply's grey line, on
the clipboard.

**Messages while it is busy:** typing while the assistant works shows a *Queue* button (and *Stop*); queued messages wait
under the chat ("Waiting: ...", tap to remove) and go out one after another. Stop cuts off only the current answer; New
chat or opening another chat empties the queue.

**Tool-list warm-up:** on a phone the app reads the tool list into the model right after loading (status line: "Getting
ready for phone tasks... 27%") and keeps it on disk, so the first request that needs tools isn't the slow one (about 3 min
on a real phone, 16 tokens/s). Sending a message cuts the warm-up short within a few seconds and what was read is kept.
The saved cache is no longer keyed on the app version (every update used to throw it away), and older caches of the same
model are deleted.

**Good neighbour (`cpu.rs`):** on a phone the model runs on the fast cores when the user is waiting for it or the screen is
off, and background work (the tool-list warm-up; later, tasks the assistant starts itself) is kept on the slow cores with
fewer threads while another app is in front, the phone is hot or battery saver is on. The user's own requests are never
slowed. The phone's activity is read every 2 s (`PhoneActions "activity"`: app / phone / idle + hot, saver). Cores are told
apart by `cpu_capacity` (else max frequency); on a computer it is off unless `OJP_GOVERNOR=1`. Each change is printed to the
log as `[cpu] Fast|Polite: cores ..., threads N` (logcat tag RustStdoutStderr). A coming "do it ASAP" request would simply
not be marked background.

**Running in the background:** Settings > Phone control > *Keep running in the background* (off by default since
0.1.0-dev.17: with a computer, its UnifiedPush notifications and the Shizuku helper below need nothing of the app running) starts a
foreground service (`KeepAliveService`, type `specialUse`, one silent low-priority notification with a Stop button).
The Back button at the top of the app then moves the app to the background instead of closing it, so the loaded model
stays in memory and reopening is instant; replies keep being written with the screen off (a partial wake lock is held
while one is written, at most 10 minutes), and a notification shows when a reply finishes while the app isn't in front.
It does not start at boot (the model lives in the app's process, which only starts when the app opens). Swiping the
app out of the recent apps list leaves the service (and so the process) running; reopening was quick in the emulator,
not yet checked on a real phone.

Another device can ask the phone for these things ("turn off the wifi on my phone") within the permission
level you gave it (see devices.md); `adb_shell` and `phone_read` need the *Everything* level and your yes on the asking device.

How it is wired: `ojp_core::platform` holds one `(method, argument) -> text` function that the app points at
`PhoneActions.invoke`, so ojp-core has no JNI. The Shizuku API classes (Apache-2.0) are fetched by
`scripts/fetch-shizuku-api.sh` with pinned checksums.

Not done / not tested on a device yet: file tools on Android, clipboard (Android blocks background reads),
reading the screen and tapping (a UI-automation tool set), the tool-choice probe knows only the desktop tool
names (new phone tools are chosen by the planner, slower), alarms don't survive a reboot.

## The computer using the phone, also with the app closed

A phone paired with a computer's `ojpd` lends it the phone's tools (`tools` with `lend`): asked on the
computer ("set my phone's brightness to 30%"), the computer's assistant uses them.

While the app runs, the app lends them. With Shizuku, a helper does it also while the app is closed:
`ojp-agent`, a small program shipped in the APK as `libojp_agent.so`. The app starts it through Shizuku with
adb's rights, in a session of its own, so it lives on when Android closes the app. After a restart or an
update the app's `AgentBoot` receiver starts it again through Shizuku without the app being opened (no
activity, no service, no notification): the app keeps the start script in its own files while the helper is
switched on, and tries every minute for 15 minutes in case Shizuku comes up later (Shizuku started over
wireless debugging has to be started by hand after a restart; with root it starts by itself). It copies itself and the phone's pairing files to
`/data/local/tmp/ojp-agent` (0700: only adb and root can read it) and writes `status` there. It is only
restarted when the app's version or the pairing changed. It lends what works from a shell: brightness,
Wi-Fi, Bluetooth, airplane mode, volume, media keys, apps, alarms, screenshots, look-ups. Not the flashlight
(no shell command), calls and texts (they need a yes from someone holding the phone) or reminders (they live
in the app). Settings > Phone control > "Computer can use this phone when the app is closed" switches it off,
which also deletes the copy of the keys.

From the computer, turning the phone's Wi-Fi off or airplane mode on is refused: it would cut the phone off.

### More than one phone

Each phone pairs under its model name ("Google Pixel 8"; phones paired before 0.1.0-dev.11 are called
"phone"). With two or more connected, the phone tools get a `phone` argument naming which, and the
model is told which phones there are; a request naming one ("dim my Moto", "my other phone") goes to it,
anything else to the main phone: the one paired first. On the computer, `ojpd --devices` lists them,
`ojpd --rename NAME NEW` renames one ("work phone") and `ojpd --main NAME` makes one the main phone.
