package org.openjarvisproject.ojp;

import android.app.AlarmManager;
import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.os.SystemClock;
import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import rikka.shizuku.Shizuku;

/**
 * Starts the phone helper (ojp-agent) again after the phone restarts or the app is updated, through
 * Shizuku, without the app being opened: nothing of the app keeps running, no notification. The app
 * leaves the start script in its own files when the helper is switched on (and removes it when it is
 * switched off). Shizuku may come up after the phone has started (or be started by hand over wireless
 * debugging), so it tries again every minute for a while.
 */
public class AgentBoot extends BroadcastReceiver {
    static final String RETRY = "org.openjarvisproject.ojp.AGENT_RETRY";
    private static final int TRIES = 15;

    static File script(Context c) {
        return new File(c.getFilesDir(), "agent-start.sh");
    }

    /** Called by the app: the script to start the helper with, or "" when it is switched off. */
    static String keep(Context c, String text) throws Exception {
        File f = script(c);
        if (text.isEmpty()) {
            f.delete();
            return "removed";
        }
        Files.write(f.toPath(), text.getBytes(StandardCharsets.UTF_8));
        return "kept";
    }

    @Override
    public void onReceive(Context c, Intent intent) {
        String action = intent.getAction();
        if (!Intent.ACTION_BOOT_COMPLETED.equals(action) && !Intent.ACTION_MY_PACKAGE_REPLACED.equals(action) && !RETRY.equals(action)) return;
        File f = script(c);
        if (!f.exists()) return;
        int tries = intent.getIntExtra("tries", 0);
        Context app = c.getApplicationContext();
        PendingResult result = goAsync();
        new Thread(() -> {
            try {
                if (!start(app, f)) later(app, tries + 1);
            } finally {
                result.finish();
            }
        }).start();
    }

    /** Waits a few seconds for Shizuku, then runs the script. False when Shizuku isn't there (yet). */
    private static boolean start(Context c, File f) {
        for (int i = 0; i < 16; i++) {
            try {
                if (Shizuku.pingBinder()) {
                    if (Shizuku.checkSelfPermission() != PackageManager.PERMISSION_GRANTED) return true; // switched off in Shizuku: don't keep trying
                    String text = new String(Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8);
                    // The app's own libraries move when it is updated.
                    text = text.replace("@LIB@", c.getApplicationInfo().nativeLibraryDir);
                    String out = ShizukuBridge.run(text);
                    return out.startsWith("exit=0");
                }
            } catch (Throwable ignored) {
            }
            SystemClock.sleep(500);
        }
        return false;
    }

    private static void later(Context c, int tries) {
        if (tries >= TRIES) return;
        AlarmManager am = (AlarmManager) c.getSystemService(Context.ALARM_SERVICE);
        Intent again = new Intent(c, AgentBoot.class).setAction(RETRY).putExtra("tries", tries);
        PendingIntent pi = PendingIntent.getBroadcast(c, 5150, again, PendingIntent.FLAG_IMMUTABLE | PendingIntent.FLAG_UPDATE_CURRENT);
        am.set(AlarmManager.ELAPSED_REALTIME, SystemClock.elapsedRealtime() + 60_000, pi);
    }
}
