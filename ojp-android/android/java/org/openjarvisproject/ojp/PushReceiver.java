package org.openjarvisproject.ojp;

import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.util.Log;

/**
 * What the UnifiedPush distributor sends this app: its address for notifications, and the notifications.
 * Only broadcasts carrying this app's token are looked at, and a message is shown only if it decrypts
 * with this phone's keys (see {@link Push}).
 */
public class PushReceiver extends BroadcastReceiver {
    @Override
    public void onReceive(Context c, Intent intent) {
        String token = intent.getStringExtra("token");
        if (token == null || !token.equals(Push.token(c)) || intent.getAction() == null) return;
        switch (intent.getAction()) {
            case Push.NEW_ENDPOINT:
                Push.gotEndpoint(c, intent.getStringExtra("endpoint"));
                break;
            case Push.REGISTRATION_FAILED:
                Push.failed(c, intent.getStringExtra("reason"));
                break;
            case Push.UNREGISTERED:
                Push.unregistered(c);
                break;
            case Push.MESSAGE:
                try {
                    Push.show(c, Push.decrypt(c, intent.getByteArrayExtra("bytesMessage")));
                } catch (Exception e) {
                    // Not from the paired computer (or damaged): nothing to show.
                    Log.w("ojp", "dropped a push message: " + e);
                }
                Push.ack(c, intent.getStringExtra("id"));
                break;
            default:
                break;
        }
    }
}
