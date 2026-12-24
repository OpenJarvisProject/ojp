#!/usr/bin/env python3
# Puts a test ojpd through what several devices do to it: two at once, a client gone in the middle of a
# reply, a question or a phone call, junk and huge lines, many connections, the model server dying.
#
#   Usage: stress-ojpd.py SOCKET PID [scenario...]
#
# Run it against a test ojpd, never your real one: its own XDG_CONFIG_HOME/XDG_DATA_HOME/XDG_RUNTIME_DIR,
# with scripts/fake-llama.py as the model server (a [brain] server = script that runs it) and remote off
# or on a free port. model_dies kills every fake-llama.py of yours.
import json, os, socket, sys, threading, time

SOCK, PID = sys.argv[1], int(sys.argv[2])
only = sys.argv[3:]
results = []


class C:
    def __init__(self):
        self.s = socket.socket(socket.AF_UNIX)
        self.s.settimeout(60)
        self.s.connect(SOCK)
        self.f = self.s.makefile("r")
        hello = self.recv()
        assert hello and hello["type"] == "hello", hello

    def send(self, **m):
        self.s.sendall((json.dumps(m) + "\n").encode())

    def raw(self, b):
        self.s.sendall(b)

    def recv(self, timeout=60):
        self.s.settimeout(timeout)
        line = self.f.readline()
        return json.loads(line) if line else None

    def until(self, kinds, timeout=60):
        seen = []
        end = time.time() + timeout
        while time.time() < end:
            m = self.recv(max(0.1, end - time.time()))
            if m is None:
                return None, seen
            seen.append(m)
            if m["type"] in kinds:
                return m, seen
        return None, seen

    def close(self):
        try:
            self.s.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.s.close()


def fds():
    return len(os.listdir(f"/proc/{PID}/fd"))


def threads():
    return len(os.listdir(f"/proc/{PID}/task"))


def alive():
    return os.path.exists(f"/proc/{PID}")


def check(name, fn):
    if only and name not in only:
        return
    t = time.time()
    try:
        fn()
        results.append((name, "ok", ""))
    except Exception as e:
        results.append((name, "FAIL", f"{type(e).__name__}: {e}"))
    print(f"{results[-1][1]:4} {name} ({time.time() - t:.1f} s) {results[-1][2]}", flush=True)
    assert alive(), "ojpd died"


def works():
    c = C()
    c.send(type="say", text="hello")
    m, seen = c.until({"done", "error"}, 60)
    c.close()
    assert m and m["type"] == "done" and m["text"], f"plain hello failed: {seen[-3:]}"


def two_at_once():
    a, b = C(), C()
    a.send(type="say", text="slow")
    time.sleep(0.5)
    b.send(type="say", text="hello")
    got = {}

    def wait(name, c):
        got[name] = c.until({"done", "error"}, 60)

    ts = [threading.Thread(target=wait, args=(n, c)) for n, c in (("a", a), ("b", b))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    a.close(); b.close()
    for n in "ab":
        m, seen = got[n]
        assert m and m["type"] == "done", f"{n}: {seen[-3:]}"
    assert "word39" in got["a"][0]["text"], got["a"][0]["text"][-80:]


def status_while_busy():
    a, b = C(), C()
    a.send(type="say", text="slow")
    time.sleep(1)
    t = time.time()
    b.send(type="status")
    m, seen = b.until({"status"}, 10)
    assert m, f"no status while busy: {seen}"
    assert time.time() - t < 2, f"status took {time.time() - t:.1f} s"
    a.close(); b.close()


def gone_mid_reply():
    a = C()
    a.send(type="say", text="slow")
    a.until({"text"}, 20)
    a.close()
    t = time.time()
    works()
    assert time.time() - t < 15, f"next request waited {time.time() - t:.1f} s for the dead one"


def gone_while_asked():
    a = C()
    a.send(type="say", text="switch to dark mode")
    m, seen = a.until({"ask"}, 30)
    assert m, f"no question: {seen[-3:]}"
    a.close()
    t = time.time()
    works()
    assert time.time() - t < 15, f"next request waited {time.time() - t:.1f} s behind an unanswered question"


def stop_mid_reply():
    a = C()
    a.send(type="say", text="slow")
    a.until({"text"}, 20)
    a.send(type="stop")
    m, seen = a.until({"done", "error"}, 10)
    assert m, f"stop didn't end the reply: {seen[-3:]}"
    a.send(type="say", text="hello")
    m, seen = a.until({"done", "error"}, 30)
    a.close()
    assert m and m["type"] == "done" and "word" not in m["text"], f"after stop: {seen[-3:]}"


def phone_tool_never_answers():
    a = C()
    a.send(type="tools", tools=[{"type": "function", "function": {"name": "phone_test", "description": "a test", "parameters": {"type": "object", "properties": {}}}}])
    a.send(type="say", text="phonetool")
    m, seen = a.until({"call"}, 30)
    assert m, f"no call: {seen[-3:]}"
    t = time.time()
    m, seen = a.until({"done", "error"}, 180)
    a.close()
    assert m, f"waited forever for the phone: {seen[-3:]}"
    print(f"     (gave up on the phone after {time.time() - t:.0f} s: {m['text'][:90]!r})")


def phone_gone_mid_call():
    a = C()
    a.send(type="tools", tools=[{"type": "function", "function": {"name": "phone_test", "description": "a test", "parameters": {"type": "object", "properties": {}}}}])
    a.send(type="say", text="phonetool")
    m, seen = a.until({"call"}, 30)
    assert m, f"no call: {seen[-3:]}"
    a.close()
    t = time.time()
    works()
    assert time.time() - t < 15, f"next request waited {time.time() - t:.1f} s behind a phone call"


def junk():
    a = C()
    for b in (b"not json\n", b'{"type":"nope"}\n', b"\x00\xff\xfe\n", b"[1,2,3]\n", b'{"type":"say"}\n', b"\n\n"):
        a.raw(b)
    a.send(type="say", text="hello")
    m, seen = a.until({"done"}, 30)
    a.close()
    assert m, f"session broken after junk: {seen[-3:]}"
    errors = sum(x["type"] == "error" for x in seen)
    assert errors == 5, f"{errors} errors for 5 bad lines: {seen}"


def huge_line():
    a = C()
    before = rss()
    try:
        a.raw(b'{"type":"say","text":"' + b"x" * (64 << 20))
        a.raw(b'"}\n')
    except OSError as e:
        print(f"     (connection closed while sending: {e})")
    time.sleep(2)
    a.close()
    grew = rss() - before
    print(f"     (memory grew {grew >> 20} MB)")
    works()
    assert grew < 200 << 20, f"memory grew {grew >> 20} MB for one line"


def rss():
    for line in open(f"/proc/{PID}/status"):
        if line.startswith("VmRSS"):
            return int(line.split()[1]) * 1024


def many_clients():
    f0, t0 = fds(), threads()
    for _ in range(200):
        c = C()
        c.close()
    cs = [C() for _ in range(50)]
    for c in cs:
        c.send(type="status")
    for c in cs:
        assert c.until({"status"}, 20)[0]
    [c.close() for c in cs]
    time.sleep(2)
    f1, t1 = fds(), threads()
    print(f"     (open files {f0} -> {f1}, threads {t0} -> {t1})")
    assert f1 <= f0 + 2 and t1 <= t0 + 2, "leak"


def model_dies():
    a = C()
    a.send(type="say", text="slow")
    a.until({"text"}, 20)
    os.system("pkill -u $USER -f fake-llama.py")
    m, seen = a.until({"done", "error"}, 30)
    assert m, f"no end after the model died: {seen[-3:]}"
    print(f"     (got {m['type']}: {m['text'][:100]!r})")
    a.send(type="say", text="hello")
    m, seen = a.until({"done", "error"}, 60)
    a.close()
    assert m and m["type"] == "done", f"didn't recover: {seen[-4:]}"


def chatty():
    # Many turns in one conversation: history must not make it slow or break.
    a = C()
    t = time.time()
    for i in range(30):
        a.send(type="say", text=f"list {i}")
        m, seen = a.until({"done", "error"}, 30)
        assert m and m["type"] == "done", f"turn {i}: {seen[-3:]}"
    a.close()
    print(f"     (30 turns in {time.time() - t:.1f} s)")


for name, fn in [("works", works), ("two_at_once", two_at_once), ("status_while_busy", status_while_busy),
                 ("gone_mid_reply", gone_mid_reply), ("gone_while_asked", gone_while_asked), ("stop_mid_reply", stop_mid_reply),
                 ("phone_gone_mid_call", phone_gone_mid_call), ("phone_tool_never_answers", phone_tool_never_answers),
                 ("junk", junk), ("many_clients", many_clients), ("chatty", chatty), ("model_dies", model_dies), ("huge_line", huge_line)]:
    check(name, fn)
print(f"\n{sum(r[1] == 'ok' for r in results)}/{len(results)} passed")
