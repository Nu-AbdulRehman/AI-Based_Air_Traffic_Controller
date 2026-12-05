"""2D overlay of the desktop viewer, drawn with Dear ImGui (p3dimgui): aircraft labels, traffic list, flight
panel, runway chip, event ticker, playback bar and (live runs) the intervention panel.
Same content and palette as the three.js page, so the two views read the same."""
from pathlib import Path

from imgui_bundle import imgui

from ..view3d import common as CM

FONTS = Path(__file__).parent / "fonts"
SPEEDS = (5, 10, 30, 60, 120)
BLOCK_CLASSES = ("debris", "ground_vehicle", "aircraft")
EMERGENCIES = (("Engine out", "engine_out"), ("Fire", "fire"), ("Medical", "medical"), ("Hydraulic", "hydraulic"),
               ("NORDO", "nordo"), ("Low fuel", "low_fuel"))


def rgba(h, a=1.0):
    return imgui.ImVec4(((h >> 16) & 255) / 255, ((h >> 8) & 255) / 255, (h & 255) / 255, a)


def u32(h, a=1.0):
    return imgui.color_convert_float4_to_u32(rgba(h, a))


INK, MUTED, FAINT = 0xdfe4ea, 0x8b949e, 0x5d656e
OK, WARN, BAD, INFO = 0x46d17d, 0xf0a73a, 0xff5a52, 0x9fb4c7
PANEL = 0x0f1115
KIND = {"ok": OK, "warn": WARN, "bad": BAD, "info": INFO}


def fmt_t(s):
    s = max(0, round(s))
    h, m, ss = s // 3600, (s % 3600) // 60, s % 60
    return f"{h}:{m:02d}:{ss:02d}" if h else f"{m}:{ss:02d}"


def V2(x, y):
    return imgui.ImVec2(x, y)


class Hud:
    def __init__(self, app):
        self.app = app
        io = imgui.get_io()
        io.set_ini_filename("")
        self.f_sans = self._font("DejaVuSans.ttf", 15)
        self.f_bold = self._font("DejaVuSans-Bold.ttf", 15)
        self.f_mono = self._font("JetBrainsMono-Regular.ttf", 14)
        self.f_monob = self._font("JetBrainsMono-Bold.ttf", 14)
        self._style()
        self.hits = []                 # label rectangles for click picking: (x0, y0, x1, y1, fid)
        self.blk_seg, self.blk_cls, self.blk_min = 1, 0, 5.0
        self.show_intervene = not getattr(app.src, "next_episode", None)   # collapsed when watching training
        self._intervene_bottom = 0.0

    def _font(self, name, size):
        p = FONTS / name
        if p.exists():
            return imgui.get_io().fonts.add_font_from_file_ttf(str(p), size)
        return None

    def _style(self):
        s = imgui.get_style()
        s.window_rounding, s.frame_rounding, s.grab_rounding, s.child_rounding = 8, 5, 5, 6
        s.window_border_size, s.frame_border_size = 1, 0
        s.window_padding, s.frame_padding, s.item_spacing = V2(12, 10), V2(8, 5), V2(6, 6)
        C = imgui.Col_
        for k, v in ((C.window_bg, rgba(PANEL, 0.80)), (C.border, rgba(0xffffff, 0.09)), (C.text, rgba(INK)),
                     (C.text_disabled, rgba(MUTED)), (C.button, rgba(0xffffff, 0.07)), (C.button_hovered, rgba(0xffffff, 0.14)),
                     (C.button_active, rgba(0xffffff, 0.22)), (C.header, rgba(0xffffff, 0.12)), (C.header_hovered, rgba(0xffffff, 0.08)),
                     (C.header_active, rgba(0xffffff, 0.16)), (C.frame_bg, rgba(0xffffff, 0.08)), (C.frame_bg_hovered, rgba(0xffffff, 0.12)),
                     (C.frame_bg_active, rgba(0xffffff, 0.16)), (C.slider_grab, rgba(INK)), (C.slider_grab_active, rgba(0xffffff)),
                     (C.popup_bg, rgba(0x16191d, 0.97)), (C.separator, rgba(0xffffff, 0.09)), (C.check_mark, rgba(INK))):
            s.set_color_(k, v)

    # ------------------------------------------------------------------ helpers
    def _push(self, f, size=None):
        imgui.push_font(f, size or 0.0) if f is not None else imgui.push_font(None, size or 15)

    def _text(self, txt, col=INK, a=1.0):
        imgui.text_colored(rgba(col, a), txt)

    def _panel(self, name, pos, pivot=(0, 0), width=0, extra=0):
        imgui.set_next_window_pos(V2(*pos), imgui.Cond_.always, V2(*pivot))
        if width:
            imgui.set_next_window_size(V2(width, 0), imgui.Cond_.always)
        F = imgui.WindowFlags_
        flags = (F.no_title_bar | F.no_resize | F.no_move | F.no_collapse | F.no_saved_settings | F.always_auto_resize
                 | F.no_focus_on_appearing | F.no_scrollbar | extra)
        return imgui.begin(name, None, flags)

    def _chip(self, dl, x, y, txt, col, font=None, size=12.5):
        self._push(font or self.f_monob, size)
        sz = imgui.calc_text_size(txt)
        dl.add_rect_filled(V2(x, y), V2(x + sz.x + 8, y + sz.y + 2), u32(col, 0.92), 3)
        dl.add_text(V2(x + 4, y + 1), u32(0x0f1115), txt)
        imgui.pop_font()
        return sz.x + 8

    # ------------------------------------------------------------------ frame
    def draw(self):
        app = self.app
        W, H = app.win_size()
        self._push(self.f_sans, 15)
        self.hits = []
        self._labels(W, H)
        self._traffic()
        self._top_chip(W)
        self._flight(W)
        self._intervene_bottom = H - 74
        if app.training:
            self._intervene_bottom -= self._training(W, H) + 8
        if app.src.live:
            self._intervene(W, H)
        self._ticker(H)
        self._bar(W, H)
        imgui.pop_font()

    # aircraft labels, ring labels, runway labels (background draw list = under the panels)
    def _labels(self, W, H):
        app = self.app
        dl = imgui.get_background_draw_list()
        self._push(self.f_mono, 12.5)
        for R, p in app.scene.ring_labels:
            s = app.to_screen(p)
            if s and 0 < s[0] < W and 0 < s[1] < H:
                dl.add_text(V2(s[0], s[1]), u32(MUTED, 0.75), f"{R} NM")
        for lab, p, col in app.runway_labels:
            s = app.to_screen(p)
            if s:
                self._push(self.f_monob, 12.5)
                sz = imgui.calc_text_size(lab)
                x, y = s[0] - sz.x / 2 - 6, s[1] - 38
                dl.add_rect_filled(V2(x, y), V2(x + sz.x + 12, y + sz.y + 6), u32(0x0f1115, 0.85), 4)
                dl.add_rect(V2(x, y), V2(x + sz.x + 12, y + sz.y + 6), u32(col, 0.9), 4)
                dl.add_text(V2(x + 6, y + 3), u32(col), lab)
                imgui.pop_font()
        imgui.pop_font()
        boxes = []
        items = sorted(app.items, key=lambda it: (it["fid"] != app.selected, it["ld"]))
        for it in items:
            st, fid = it["st"], it["fid"]
            sel = fid == app.selected
            outcome = st.outcome
            tag = "CRASH" if outcome == "crash" else st.tag
            sub = outcome or f"{round(it['alt'] / 100):03d} · {it['spd']} kt"
            name = ("◂ " if it["off"] == "L" else "") + fid + (" ▸" if it["off"] == "R" else "")
            self._push(self.f_monob, 13)
            w1 = imgui.calc_text_size(name).x
            imgui.pop_font()
            self._push(self.f_mono, 12)
            w2 = imgui.calc_text_size(sub).x
            imgui.pop_font()
            tw = 0
            if tag:
                self._push(self.f_monob, 10.5)
                tw = imgui.calc_text_size(tag).x + 14
                imgui.pop_font()
            w, h = max(w1 + tw, w2) + 16, 34
            x, y = it["lx"], it["ly"]
            if it["off"] == "R":
                x = min(x, W - w - 8)
            for _ in range(6):
                hit = next((b for b in boxes if x < b[0] + b[2] and x + w > b[0] and y < b[1] + h and y + h > b[1]), None)
                if not hit:
                    break
                y = hit[1] - h - 2
            boxes.append((x, y, w))
            a = max(0.25, st.opacity)
            edge = OK if outcome == "landed" else BAD if outcome == "crash" else (INK if sel else MUTED)
            dl.add_rect_filled(V2(x, y), V2(x + w, y + h), u32(0xdfe4ea if sel else PANEL, (0.92 if sel else 0.74) * a), 3)
            dl.add_rect_filled(V2(x, y), V2(x + 2, y + h), u32(edge, a))
            if not it["off"]:
                sx, sy = it["sx"], it["sy"]
                dl.add_line(V2(sx, sy), V2(x, y + h), u32(MUTED, 0.45 * a), 1.0)
            fg = 0x0f1115 if sel else INK
            self._push(self.f_monob, 13)
            dl.add_text(V2(x + 8, y + 3), u32(fg, a), name)
            imgui.pop_font()
            if tag:
                kind = CM.tag_kind(tag)
                self._chip(dl, x + 8 + w1 + 6, y + 4, tag, KIND[kind], self.f_monob, 10.5)
            self._push(self.f_mono, 12)
            dl.add_text(V2(x + 8, y + 18), u32(0x3a3f46 if sel else (OK if outcome == "landed" else MUTED), a), sub)
            imgui.pop_font()
            self.hits.append((x, y, x + w, y + h, fid))
            if sel and not it["off"]:                       # corner brackets around the selected plane
                sx, sy, r, k = it["sx"], it["sy"], 14, 7
                c = u32(0xffffff)
                for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
                    cx, cy = sx + dx * r, sy + dy * r
                    dl.add_line(V2(cx, cy), V2(cx - dx * k, cy), c, 1.5)
                    dl.add_line(V2(cx, cy), V2(cx, cy - dy * k), c, 1.5)

    def _traffic(self):
        app = self.app
        air = [it for it in app.active if not it["st"].outcome]
        air.sort(key=lambda it: it["thr"])
        if not self._panel("traffic", (12, 12), width=340):
            imgui.end()
            return
        self._push(self.f_monob, 12)
        self._text("TRAFFIC", MUTED)
        imgui.same_line(300)
        self._text(f"{len(air):>3}" if air else "", MUTED)
        imgui.pop_font()
        self._push(self.f_mono, 13.5)
        if not air:
            self._text("No aircraft in the sector", FAINT)
        for it in air[:16]:
            st, fid = it["st"], it["fid"]
            tag = st.tag
            row = f"  {fid:<8} {round(it['alt'] / 100):03d}  {it['spd']:>3}  {(st.phase.replace('_', ' ') + (' · ' + tag if tag else ''))[:16]}"
            p = imgui.get_cursor_screen_pos()
            if imgui.selectable(f"{row}##{fid}", fid == app.selected)[0]:
                app.select(fid)
            if tag:
                imgui.get_window_draw_list().add_circle_filled(V2(p.x + 5, p.y + 9), 3.5, u32(KIND[CM.tag_kind(tag)]))
        if len(air) > 16:
            self._text(f"  + {len(air) - 16} more", FAINT)
        imgui.pop_font()
        imgui.end()

    def _top_chip(self, W):
        app = self.app
        blocked, unknown = app.rwy
        first = next((i for i, b in enumerate(blocked) if b), -1)
        if first >= 0:
            segs = " + ".join(CM.SEG_NAMES[i].replace("_", " ") for i, b in enumerate(blocked) if b)
            txt, col = f"RWY 09 · {segs.upper()} BLOCKED ({blocked[first].replace('_', ' ')})", WARN
        elif unknown:
            txt, col = "RWY 09 · CAMERA STATUS UNKNOWN", INFO
        else:
            txt, col = "RWY 09 · CLEAR", OK
        c = app.counts
        if not self._panel("chip", (W / 2, 12), (0.5, 0)):
            imgui.end()
            return
        self._push(self.f_monob, 13)
        dl = imgui.get_window_draw_list()
        p = imgui.get_cursor_screen_pos()
        dl.add_circle_filled(V2(p.x + 5, p.y + 8), 4, u32(col))
        imgui.dummy(V2(12, 1))
        imgui.same_line()
        self._text(txt, col if col != OK else INK)
        imgui.same_line(0, 18)
        imgui.pop_font()
        self._push(self.f_mono, 13)
        self._text(f"{c['air']} airborne · {c['landed']} landed · {c['div']} diverted ·", MUTED)
        imgui.same_line()
        self._text(f"{c['crash']} crashes", BAD if c["crash"] else MUTED)
        if app.data.modified:
            imgui.same_line(0, 14)
            self._text("MODIFIED TRUTH", WARN)
        imgui.pop_font()
        imgui.end()

    def _flight(self, W):
        app = self.app
        if not self._panel("flight", (W - 12, 12), (1, 0), width=330):
            imgui.end()
            return
        self._push(self.f_monob, 12)
        self._text("FLIGHT", MUTED)
        if app.selected:
            imgui.same_line(232)
            self._text("ESC TO CLEAR", FAINT)
        imgui.pop_font()
        fid = app.selected
        tr = app.data.flights.get(fid) if fid else None
        if tr is None:
            self._text("Click an aircraft, its label, or a", MUTED)
            self._text("row in the traffic list.", MUTED)
            imgui.end()
            return
        t = app.t
        i = tr.index(t)
        st = app.states.get(fid)
        res = tr.res if tr.res and t >= tr.res[0] else None
        out = res[1] if res else ""
        tag = "LANDED" if out == "TOUCHDOWN" else "DIVERTED" if out == "DIVERT" else "CRASH" if out in CM.CRASH_TYPES else \
            (CM.tag(tr.phase[i], tr.em[i], tr.fs[i]) if i >= 0 else "")
        self._push(self.f_monob, 20)
        imgui.text(fid)
        imgui.pop_font()
        if tag:
            imgui.same_line(0, 10)
            col = OK if tag == "LANDED" else KIND[CM.tag_kind(tag)]
            dl = imgui.get_window_draw_list()
            p = imgui.get_cursor_screen_pos()
            self._chip(dl, p.x, p.y + 4, tag, col, self.f_monob, 12)
            imgui.new_line()
        if i < 0:
            rows = [("Status", f"enters at {fmt_t(tr.t[0])}")]
        else:
            ph = {"TOUCHDOWN": "landed", "DIVERT": "diverted"}.get(out, "crashed" if out else (st.phase.replace("_", " ") if st else "out of sector"))
            rows = [("Phase", ph), ("Altitude", f"{0 if st and st.rolling else round(tr.a[i]):,} ft"), ("Speed", f"{round(tr.s[i])} kt"),
                    ("Fuel", f"{tr.f[i]:.1f} min"), ("To threshold", f"{(tr.x[i] ** 2 + tr.y[i] ** 2) ** 0.5:.1f} NM"),
                    ("Emergency", tr.em[i].replace("_", " ")), ("Fuel state", tr.fs[i].replace("_", " ")), ("Weight", tr.weight or "–")]
        ins = [r for r in app.data.instr_by.get(fid, []) if r[0] <= t]
        slot = ins[-1][3] if ins else None
        if slot is not None and not out and i >= 0:
            rows.append(("Target slot", f"{fmt_t(slot)}" + (f" (in {fmt_t(slot - t)})" if slot > t else "")))
        for k, v in rows:
            self._text(k, MUTED)
            imgui.same_line(110)
            self._push(self.f_mono, 13.5)
            imgui.text(v)
            imgui.pop_font()
        imgui.separator()
        self._push(self.f_mono, 12.5)
        if not ins:
            self._text("No instructions yet", MUTED)
        for r in reversed(ins[-3:]):
            self._text(fmt_t(r[0]), MUTED)
            imgui.same_line()
            imgui.push_text_wrap_pos(imgui.get_cursor_pos_x() + 250)
            imgui.text_wrapped(r[2])
            imgui.pop_text_wrap_pos()
        imgui.pop_font()
        imgui.end()

    def _intervene(self, W, H):
        app, src = self.app, self.app.src
        if not self._panel("intervene", (W - 12, self._intervene_bottom), (1, 1), width=330):
            imgui.end()
            return
        self._push(self.f_monob, 12)
        self._text("INTERVENE", MUTED)
        imgui.same_line(250)
        if imgui.small_button("hide" if self.show_intervene else "show"):
            self.show_intervene = not self.show_intervene
        imgui.pop_font()
        if not self.show_intervene:
            imgui.end()
            return
        self._push(self.f_sans, 13)
        self._text("Changes the scenario: the run is marked modified.", MUTED)
        imgui.pop_font()
        if app.data.finished:
            self._text("Run finished.", MUTED)
            imgui.end()
            return
        imgui.set_next_item_width(120)
        _, self.blk_seg = imgui.combo("##seg", self.blk_seg, [s.replace("_", " ") for s in CM.SEG_NAMES])
        imgui.same_line()
        imgui.set_next_item_width(160)
        _, self.blk_cls = imgui.combo("##cls", self.blk_cls, [c.replace("_", " ") for c in BLOCK_CLASSES])
        imgui.set_next_item_width(120)
        _, self.blk_min = imgui.slider_float("##min", self.blk_min, 1.0, 15.0, "%.0f min")
        imgui.same_line()
        if imgui.button("Block runway", V2(160, 0)):
            src.inject_block(CM.SEG_NAMES[self.blk_seg], BLOCK_CLASSES[self.blk_cls], round(self.blk_min))
        if imgui.button("Camera: status unknown 3 min", V2(-1, 0)):
            src.inject_unknown(3)
        fid = app.selected
        airborne = fid in set(src.airborne_ids()) if fid else False
        imgui.separator()
        if airborne:
            self._text(f"Emergency for {fid}:", INK)
            for k, (lab, typ) in enumerate(EMERGENCIES):
                if k % 3:
                    imgui.same_line()
                if imgui.button(lab, V2(98, 0)):
                    src.inject_emergency(fid, typ)
        else:
            self._text("Select an airborne aircraft to give it", MUTED)
            self._text("an emergency or low fuel.", MUTED)
        if not app.training:
            imgui.separator()
            if imgui.button("Finish run and save", V2(-1, 0)):
                app.finish_now()
        imgui.end()

    def on_new_episode(self):
        self.hits = []

    def _training(self, W, H):
        """Watch-training panel (bottom right). Returns its height so the intervention panel can sit above it."""
        import time
        import numpy as np
        app, src = self.app, self.app.src
        p = src.progress or {}
        self._panel("training", (W - 12, H - 74), (1, 1), width=330)
        self._push(self.f_monob, 12)
        self._text("TRAINING (PPO FROM SCRATCH)", MUTED)
        imgui.pop_font()
        age = time.time() - p.get("time", time.time())
        proc = getattr(src, "proc", None)
        if p.get("done"):
            state, col = "finished", OK
        elif proc is not None and proc.poll() is not None:
            state, col = f"training process stopped (exit {proc.returncode})", BAD
        elif age > 90:
            state, col = f"no new snapshot for {age:.0f} s", WARN
        else:
            state, col = "running", OK
        self._push(self.f_mono, 13)
        dl = imgui.get_window_draw_list()
        c = imgui.get_cursor_screen_pos()
        dl.add_circle_filled(V2(c.x + 5, c.y + 8), 4, u32(col))
        imgui.dummy(V2(10, 1))
        imgui.same_line()
        self._text(state, col if col != OK else INK)
        nst = len(p.get("stages", [0]))
        stage_i = (p.get("stages", [0]).index(p["stage"]) + 1) if p.get("stage") in p.get("stages", []) else 1
        step, total = p.get("step", 0), max(1, p.get("total", 1))
        self._text(f"stage {p.get('stage', 0)} ({stage_i} of {nst}) · {step:,} / {total:,} steps", INK)
        imgui.push_style_color(imgui.Col_.plot_histogram, u32(INFO))
        imgui.progress_bar(min(1.0, step / total), V2(-1, 6), "")
        imgui.pop_style_color()
        self._text(f"newest snapshot #{p.get('snapshot', 0)}, {max(0, age):.0f} s ago", MUTED)
        s = src.pol_snapshot or {}
        self._text(f"this episode: snapshot #{s.get('n', 0)} (step {s.get('step', 0):,})", MUTED)
        self._text("actions: sampled, like training (trial and error)" if src.explore else "actions: most likely only (--greedy)", MUTED)
        hist = p.get("history", [])
        if len(hist) >= 2:
            ret = np.array([h["ret"] for h in hist], np.float32)
            land = np.array([h["landed"] * 100 for h in hist], np.float32)
            imgui.push_style_color(imgui.Col_.plot_lines, u32(INFO))
            imgui.push_style_color(imgui.Col_.frame_bg, u32(0xffffff, 0.04))
            imgui.plot_lines("##ret", ret, overlay_text=f"episode return {ret[-1]:.1f}", graph_size=V2(-1, 44))
            imgui.push_style_color(imgui.Col_.plot_lines, u32(OK))
            imgui.plot_lines("##land", land, overlay_text=f"landed {land[-1]:.0f} %", scale_min=0, scale_max=100, graph_size=V2(-1, 36))
            imgui.pop_style_color(3)
            h = hist[-1]
            self._text("recent training episodes (all flights):", MUTED)
            self._text(f"  landed {h['landed']:.0%}", OK)
            imgui.same_line()
            self._text(f"· diverted {h['diverted']:.0%}", INFO)
            imgui.same_line()
            self._text(f"· crashed {h['crashed']:.0%}", BAD if h["crashed"] > 0.02 else MUTED)
        else:
            self._text("learning curve appears after 2 snapshots", FAINT)
        imgui.pop_font()
        self._push(self.f_sans, 12.5)
        self._text("The next episode flies the newest snapshot.", FAINT)
        imgui.pop_font()
        h = imgui.get_window_size().y
        imgui.end()
        return h

    def _ticker(self, H):
        app = self.app
        rows = [r for r in app.data.ticker if r[0] <= app.t]
        items = []
        for r in reversed(rows):
            if len(items) >= 4:
                break
            if r[1].endswith("entered the sector") and len(items) >= 2:
                continue
            items.append(r)
        dl = imgui.get_background_draw_list()
        y = H - 76 - len(items) * 28
        self._push(self.f_mono, 13)
        for t, txt, kind, _ in reversed(items):
            a = max(0.35, 1 - (app.t - t) / 600)
            line = f"{fmt_t(t)}  {txt}"
            w = imgui.calc_text_size(line).x + 20
            dl.add_rect_filled(V2(12, y), V2(12 + w, y + 24), u32(PANEL, 0.8 * a), 4)
            dl.add_rect_filled(V2(12, y), V2(14, y + 24), u32(KIND[kind], a))
            dl.add_text(V2(22, y + 4), u32(MUTED, a), fmt_t(t))
            dl.add_text(V2(22 + imgui.calc_text_size(fmt_t(t) + "  ").x, y + 4), u32(INK, a), txt)
            y += 28
        imgui.pop_font()

    def _bar(self, W, H):
        app = self.app
        imgui.set_next_window_pos(V2(0, H), imgui.Cond_.always, V2(0, 1))
        imgui.set_next_window_size(V2(W, 60), imgui.Cond_.always)
        F = imgui.WindowFlags_
        imgui.push_style_var(imgui.StyleVar_.window_rounding, 0)
        imgui.push_style_color(imgui.Col_.window_bg, u32(0x0a0c0e, 0.9))
        imgui.begin("bar", None, F.no_title_bar | F.no_resize | F.no_move | F.no_saved_settings | F.no_scrollbar | F.no_focus_on_appearing)
        imgui.set_cursor_pos_y(14)
        self._push(self.f_bold, 18)
        if imgui.button("❚❚" if app.playing else "▶", V2(44, 32)):
            app.toggle_play()
        imgui.pop_font()
        d = app.data
        dl = imgui.get_window_draw_list()
        wp = imgui.get_window_pos()
        self._push(self.f_mono, 14)
        x0, y0 = wp.x + 70, wp.y + 21
        dl.add_text(V2(x0, y0), u32(INK), fmt_t(app.t))
        x1 = x0 + imgui.calc_text_size(fmt_t(app.t) + " ").x
        if app.src.live:
            dl.add_text(V2(x1, y0), u32(WARN if not d.finished else OK), "LIVE" if not d.finished else "done")
        else:
            dl.add_text(V2(x1, y0), u32(MUTED), f"/ {fmt_t(d.t_end)}")
        imgui.pop_font()
        right = 380
        imgui.same_line(200)
        imgui.set_cursor_pos_y(20)
        if app.src.live:
            msg = d.title
            if d.finished and d.out_dir:
                msg = f"Saved to {d.out_dir}"
            elif d.finished:
                msg = "Run finished (start with --out to save it)"
            self._push(self.f_mono, 13)
            self._text(msg, OK if d.out_dir else MUTED)
            imgui.pop_font()
        else:
            imgui.set_next_item_width(W - 200 - right - 20)
            ch, v = imgui.slider_float("##scrub", float(app.t), float(d.t0), float(d.t_end), "")
            if ch:
                app.seek(v)
        imgui.same_line(W - right)
        imgui.set_cursor_pos_y(16)
        self._push(self.f_mono, 13)
        for s in SPEEDS:
            on = s == app.speed
            if on:
                imgui.push_style_color(imgui.Col_.button, u32(INK))
                imgui.push_style_color(imgui.Col_.text, u32(0x0f1115))
            if imgui.button(f"{s}×", V2(48, 28)):
                app.speed = s
            if on:
                imgui.pop_style_color(2)
            imgui.same_line(0, 4)
        imgui.same_line(0, 14)
        imgui.set_cursor_pos_y(22)
        self._text(f"{app.fps:.0f} fps", FAINT)
        imgui.pop_font()
        imgui.end()
        imgui.pop_style_color()
        imgui.pop_style_var()
        # legend above the bar, right side
        dl = imgui.get_background_draw_list()
        self._push(self.f_sans, 12)
        lg = f"True scale within {CM.VIEW['D0']} NM, compressed beyond · rings = true NM · altitude ×{CM.VIEW['ZEX']}"
        w = imgui.calc_text_size(lg).x
        x = W - w - 24 - (0 if not app.src.live else 350)
        dl.add_rect_filled(V2(x - 8, H - 88), V2(x + w + 8, H - 66), u32(PANEL, 0.6), 4)
        dl.add_text(V2(x, H - 85), u32(MUTED), lg)
        imgui.pop_font()
