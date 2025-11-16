import sys, time, json, signal
import pyautogui
import win32api, win32con

def record(out_path: str):
    screen_w, screen_h = pyautogui.size()
    data = {"screen": {"w": screen_w, "h": screen_h}, "events": []}
    last_pos = pyautogui.position()
    last_l = win32api.GetAsyncKeyState(win32con.VK_LBUTTON) & 0x8000
    last_r = win32api.GetAsyncKeyState(win32con.VK_RBUTTON) & 0x8000
    start = time.time()

    def flush_and_exit(*_):
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f)
        finally:
            sys.exit(0)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, flush_and_exit)
        except Exception:
            pass

    while True:
        if win32api.GetAsyncKeyState(win32con.VK_ESCAPE) & 0x8000:
            break
        pos = pyautogui.position()
        if abs(pos.x - last_pos.x) > 2 or abs(pos.y - last_pos.y) > 2:
            data["events"].append({"t": time.time() - start, "type": "move", "x": pos.x, "y": pos.y})
            last_pos = pos
        cur_l = win32api.GetAsyncKeyState(win32con.VK_LBUTTON) & 0x8000
        cur_r = win32api.GetAsyncKeyState(win32con.VK_RBUTTON) & 0x8000
        if cur_l != last_l:
            data["events"].append({"t": time.time() - start, "type": "down" if cur_l else "up", "button": "left"})
            last_l = cur_l
        if cur_r != last_r:
            data["events"].append({"t": time.time() - start, "type": "down" if cur_r else "up", "button": "right"})
            last_r = cur_r
        time.sleep(0.01)

    flush_and_exit()

def play(in_path: str):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    rec_w, rec_h = data["screen"]["w"], data["screen"]["h"]
    cur_w, cur_h = pyautogui.size()
    sx, sy = cur_w / rec_w, cur_h / rec_h
    events = sorted(data["events"], key=lambda e: e["t"])
    start = time.time()
    for e in events:
        dt = e["t"] - (time.time() - start)
        if dt > 0:
            time.sleep(dt)
        if e["type"] == "move":
            x, y = int(e["x"] * sx), int(e["y"] * sy)
            pyautogui.moveTo(x, y)
        elif e["type"] == "down":
            pyautogui.mouseDown(button=e["button"])
        elif e["type"] == "up":
            pyautogui.mouseUp(button=e["button"])

if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in ("record", "play"):
        print("Usage: python mouse_recorder.py record <out.json> | play <in.json>")
        sys.exit(1)
    if sys.argv[1] == "record":
        record(sys.argv[2])
    else:
        play(sys.argv[2])