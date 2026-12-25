package org.openjarvisproject.ojp;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.content.pm.ResolveInfo;
import android.util.Base64;

import org.json.JSONObject;

import java.math.BigInteger;
import java.nio.charset.StandardCharsets;
import java.security.KeyFactory;
import java.security.KeyPair;
import java.security.KeyPairGenerator;
import java.security.PrivateKey;
import java.security.PublicKey;
import java.security.SecureRandom;
import java.security.interfaces.ECPublicKey;
import java.security.spec.ECGenParameterSpec;
import java.security.spec.ECPoint;
import java.security.spec.ECPublicKeySpec;
import java.security.spec.PKCS8EncodedKeySpec;
import java.security.spec.X509EncodedKeySpec;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;

import javax.crypto.Cipher;
import javax.crypto.KeyAgreement;
import javax.crypto.Mac;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.SecretKeySpec;

/**
 * Notifications from the computer (ojpd) while the app is closed, through whichever UnifiedPush distributor
 * the user has installed (Undertow, ntfy, ...). Nothing of ours runs in the background: the distributor
 * wakes {@link PushReceiver}, which decrypts the message here and shows it.
 *
 * The app makes its own Web Push keys (a P-256 key pair and a 16-byte secret, kept in the app's private
 * storage) and hands them to ojpd over the paired, encrypted link. ojpd encrypts every message for this
 * phone alone (RFC 8291), so the push server and the distributor only see unreadable bytes; a message
 * that wasn't made with the secret fails to decrypt and is dropped.
 */
final class Push {
    static final String REGISTER = "org.unifiedpush.android.distributor.REGISTER";
    static final String MESSAGE_ACK = "org.unifiedpush.android.distributor.MESSAGE_ACK";
    static final String NEW_ENDPOINT = "org.unifiedpush.android.connector.NEW_ENDPOINT";
    static final String REGISTRATION_FAILED = "org.unifiedpush.android.connector.REGISTRATION_FAILED";
    static final String MESSAGE = "org.unifiedpush.android.connector.MESSAGE";
    static final String UNREGISTERED = "org.unifiedpush.android.connector.UNREGISTERED";

    private static final int B64 = Base64.URL_SAFE | Base64.NO_WRAP | Base64.NO_PADDING;
    /** When registering was last asked for in this process: once a minute at most. */
    private static long lastAsked;

    private Push() {}

    private static SharedPreferences prefs(Context c) {
        return c.getSharedPreferences("ojp_push", Context.MODE_PRIVATE);
    }

    static String token(Context c) {
        SharedPreferences p = prefs(c);
        String t = p.getString("token", null);
        if (t == null) {
            t = UUID.randomUUID().toString();
            p.edit().putString("token", t).apply();
        }
        return t;
    }

    /** The installed distributors (package names), not counting this app. */
    static List<String> distributors(Context c) {
        List<String> out = new ArrayList<>();
        for (ResolveInfo r : c.getPackageManager().queryBroadcastReceivers(new Intent(REGISTER), 0)) {
            String pkg = r.activityInfo.packageName;
            if (!pkg.equals(c.getPackageName()) && !out.contains(pkg)) out.add(pkg);
        }
        return out;
    }

    /** The distributor to use: the one used before while it is installed, else the first one. */
    private static String distributor(Context c) {
        List<String> all = distributors(c);
        String saved = prefs(c).getString("distributor", null);
        if (saved != null && all.contains(saved)) return saved;
        return all.isEmpty() ? null : all.get(0);
    }

    private static synchronized void ensureKeys(Context c) throws Exception {
        SharedPreferences p = prefs(c);
        if (p.contains("private") && p.contains("public") && p.contains("auth")) return;
        KeyPairGenerator g = KeyPairGenerator.getInstance("EC");
        g.initialize(new ECGenParameterSpec("secp256r1"));
        KeyPair kp = g.generateKeyPair();
        byte[] auth = new byte[16];
        new SecureRandom().nextBytes(auth);
        p.edit()
                .putString("private", Base64.encodeToString(kp.getPrivate().getEncoded(), B64))
                .putString("public", Base64.encodeToString(kp.getPublic().getEncoded(), B64))
                .putString("auth", Base64.encodeToString(auth, B64))
                .apply();
    }

    /** This phone's public key as Web Push wants it: an uncompressed point, 65 bytes. */
    private static byte[] rawPublic(ECPublicKey k) {
        byte[] out = new byte[65];
        out[0] = 4;
        put32(k.getW().getAffineX(), out, 1);
        put32(k.getW().getAffineY(), out, 33);
        return out;
    }

    private static void put32(BigInteger n, byte[] out, int at) {
        byte[] b = n.toByteArray();
        int len = Math.min(b.length, 32);
        System.arraycopy(b, b.length - len, out, at + 32 - len, len);
    }

    private static ECPublicKey myPublic(Context c) throws Exception {
        byte[] x509 = Base64.decode(prefs(c).getString("public", ""), B64);
        return (ECPublicKey) KeyFactory.getInstance("EC").generatePublic(new X509EncodedKeySpec(x509));
    }

    /**
     * What ojpd needs to send notifications here, as JSON {endpoint, p256dh, auth}; "" until a distributor
     * gave an address (registering is started here when needed).
     */
    static String info(Context c) throws Exception {
        ensureKeys(c);
        SharedPreferences p = prefs(c);
        String endpoint = p.getString("endpoint", null);
        String used = p.getString("distributor", null);
        boolean stillThere = used != null && distributors(c).contains(used);
        if (endpoint == null || !stillThere) {
            if (endpoint != null) p.edit().remove("endpoint").apply();
            register(c);
            return "";
        }
        JSONObject o = new JSONObject();
        o.put("endpoint", endpoint);
        o.put("p256dh", Base64.encodeToString(rawPublic(myPublic(c)), B64));
        o.put("auth", p.getString("auth", ""));
        return o.toString();
    }

    /** Ask the distributor for an address (it answers {@link PushReceiver} with NEW_ENDPOINT). */
    static synchronized void register(Context c) {
        long now = System.currentTimeMillis();
        if (now - lastAsked < 60_000) return;
        lastAsked = now;
        String d = distributor(c);
        if (d == null) return;
        prefs(c).edit().putString("distributor", d).remove("failed").apply();
        // The distributor learns who is asking from this PendingIntent (UnifiedPush AND_3).
        PendingIntent pi = PendingIntent.getBroadcast(c, 0, new Intent("org.unifiedpush.dummy_app").setPackage(c.getPackageName()), PendingIntent.FLAG_IMMUTABLE);
        c.sendBroadcast(new Intent(REGISTER).setPackage(d)
                .putExtra("token", token(c))
                .putExtra("application", c.getPackageName())
                .putExtra("message", "OpenJarvis")
                .putExtra("features", new String[] {"org.unifiedpush.android.distributor.feature.BYTES_MESSAGE"})
                .putExtra("pi", pi));
    }

    static void gotEndpoint(Context c, String endpoint) {
        if (endpoint == null || endpoint.isEmpty() || endpoint.length() > 2048) return;
        prefs(c).edit().putString("endpoint", endpoint).remove("failed").apply();
    }

    static void failed(Context c, String reason) {
        prefs(c).edit().remove("endpoint").putString("failed", reason == null ? "unknown" : reason).apply();
    }

    static void unregistered(Context c) {
        prefs(c).edit().remove("endpoint").apply();
    }

    /** For the settings page: how notifications reach this phone. */
    static String status(Context c) {
        SharedPreferences p = prefs(c);
        String d = distributor(c);
        if (d == null) return "none: install a UnifiedPush app such as Undertow or ntfy";
        String name = label(c, d);
        if (p.getString("endpoint", null) != null && d.equals(p.getString("distributor", null))) return "through " + name;
        String failed = p.getString("failed", null);
        if (failed != null) return name + " said no (" + failed + "); open it to finish setting it up";
        return "waiting for " + name;
    }

    private static String label(Context c, String pkg) {
        try {
            PackageManager pm = c.getPackageManager();
            return pm.getApplicationLabel(pm.getApplicationInfo(pkg, 0)).toString();
        } catch (PackageManager.NameNotFoundException e) {
            return pkg;
        }
    }

    private static byte[] hmac(byte[] key, byte[]... parts) throws Exception {
        Mac m = Mac.getInstance("HmacSHA256");
        m.init(new SecretKeySpec(key, "HmacSHA256"));
        for (byte[] p : parts) m.update(p);
        return m.doFinal();
    }

    private static byte[] concat(byte[]... parts) {
        int n = 0;
        for (byte[] p : parts) n += p.length;
        byte[] out = new byte[n];
        int at = 0;
        for (byte[] p : parts) {
            System.arraycopy(p, 0, out, at, p.length);
            at += p.length;
        }
        return out;
    }

    /** Open a Web Push message (RFC 8291, one aes128gcm record); throws if it wasn't made for this phone. */
    static byte[] decrypt(Context c, byte[] body) throws Exception {
        if (body == null || body.length < 21 + 65 + 17 || body.length > 8192) throw new Exception("not a push message");
        int idlen = body[20] & 0xff;
        if (idlen != 65 || body[21] != 4) throw new Exception("not a push message");
        byte[] salt = Arrays.copyOfRange(body, 0, 16);
        byte[] asPublic = Arrays.copyOfRange(body, 21, 86);
        byte[] sealed = Arrays.copyOfRange(body, 86, body.length);

        SharedPreferences p = prefs(c);
        KeyFactory kf = KeyFactory.getInstance("EC");
        PrivateKey mine = kf.generatePrivate(new PKCS8EncodedKeySpec(Base64.decode(p.getString("private", ""), B64)));
        ECPublicKey myPub = myPublic(c);
        ECPoint w = new ECPoint(new BigInteger(1, Arrays.copyOfRange(asPublic, 1, 33)), new BigInteger(1, Arrays.copyOfRange(asPublic, 33, 65)));
        PublicKey theirs = kf.generatePublic(new ECPublicKeySpec(w, myPub.getParams()));
        KeyAgreement ka = KeyAgreement.getInstance("ECDH");
        ka.init(mine);
        ka.doPhase(theirs, true);
        byte[] shared = ka.generateSecret();

        byte[] auth = Base64.decode(p.getString("auth", ""), B64);
        byte[] info = concat("WebPush: info\0".getBytes(StandardCharsets.US_ASCII), rawPublic(myPub), asPublic);
        byte[] ikm = hmac(hmac(auth, shared), info, new byte[] {1});
        byte[] prk = hmac(salt, ikm);
        byte[] key = Arrays.copyOf(hmac(prk, "Content-Encoding: aes128gcm\0".getBytes(StandardCharsets.US_ASCII), new byte[] {1}), 16);
        byte[] nonce = Arrays.copyOf(hmac(prk, "Content-Encoding: nonce\0".getBytes(StandardCharsets.US_ASCII), new byte[] {1}), 12);
        Cipher aes = Cipher.getInstance("AES/GCM/NoPadding");
        aes.init(Cipher.DECRYPT_MODE, new SecretKeySpec(key, "AES"), new GCMParameterSpec(128, nonce));
        byte[] plain = aes.doFinal(sealed);
        int end = plain.length;
        while (end > 0 && plain[end - 1] == 0) end--;
        if (end == 0 || plain[end - 1] != 2) throw new Exception("not a whole push message");
        return Arrays.copyOf(plain, end - 1);
    }

    /** Show a decrypted message: {kind, title, text, chat}. */
    static void show(Context c, byte[] plain) throws Exception {
        JSONObject o = new JSONObject(new String(plain, StandardCharsets.UTF_8));
        String kind = o.optString("kind", "reply");
        String title = o.optString("title", "OpenJarvis");
        String text = o.optString("text", "");
        String chat = o.optString("chat", "");
        NotificationManager nm = (NotificationManager) c.getSystemService(Context.NOTIFICATION_SERVICE);
        nm.createNotificationChannel(new NotificationChannel("computer", "From your computer", NotificationManager.IMPORTANCE_HIGH));
        Intent open = c.getPackageManager().getLaunchIntentForPackage(c.getPackageName());
        PendingIntent pi = PendingIntent.getActivity(c, 0, open, PendingIntent.FLAG_IMMUTABLE);
        int icon = kind.equals("ask") || kind.equals("problem") ? android.R.drawable.ic_dialog_alert : android.R.drawable.ic_dialog_info;
        Notification n = new Notification.Builder(c, "computer")
                .setSmallIcon(icon)
                .setContentTitle(title)
                .setContentText(text)
                .setStyle(new Notification.BigTextStyle().bigText(text))
                .setContentIntent(pi)
                .setAutoCancel(true)
                .build();
        // A newer reply in the same chat takes the place of the older one; questions are one at a time.
        if (kind.equals("ask")) {
            nm.notify(ASK_TAG, 1, n);
            return;
        }
        int id = chat.isEmpty() ? (int) (System.currentTimeMillis() & 0x7fffffff) : (kind + ":" + chat).hashCode();
        nm.notify("computer", id, n);
    }

    private static final String ASK_TAG = "computer-ask";

    /** The app is in front: a question shown as a notification is answered there, so the notification goes. */
    static void clearAsk(Context c) {
        ((NotificationManager) c.getSystemService(Context.NOTIFICATION_SERVICE)).cancel(ASK_TAG, 1);
    }

    /** Tell the distributor a message arrived (UnifiedPush AND_2; ignored by those that don't need it). */
    static void ack(Context c, String id) {
        String d = prefs(c).getString("distributor", null);
        if (d == null || id == null) return;
        c.sendBroadcast(new Intent(MESSAGE_ACK).setPackage(d).putExtra("token", token(c)).putExtra("id", id));
    }
}
