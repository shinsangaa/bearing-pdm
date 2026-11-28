# -*- coding: utf-8 -*-
r"""
bearing-pdm 시연 영상 자동 촬영 스크립트

앱을 자동으로 조작하면서 가짜 마우스 커서, 클릭 효과, 자막, 확대, 강조 테두리,
시작/끝 타이틀 화면을 입혀 영상(.mp4, 1920x1080)으로 저장합니다.
인트로는 5초, 전체 길이는 1분 30초 이내로 맞추고, 로딩을 기다린 구간은 자동으로 잘라냅니다.

준비 (처음 한 번만, 프로젝트 폴더의 PowerShell에서):
    .\.venv\Scripts\python.exe -m pip install playwright imageio-ffmpeg
    .\.venv\Scripts\python.exe -m playwright install chromium

실행:
    .\.venv\Scripts\python.exe record_demo.py

창은 뜨지 않고 뒤에서 조용히 촬영합니다(2~4분). 화면 크기와 상관없이 항상 1920x1080 을
꽉 채워 찍습니다. 끝나면 같은 폴더에 bearing_pdm_demo.mp4 가 생깁니다.
촬영 과정을 눈으로 보고 싶으면 뒤에 --show 를 붙이세요(이때는 화면이 작으면 영상이 잘릴 수 있음).
"""
import argparse
import contextlib
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

# ───────────────────────── 여기만 고치면 문구가 바뀝니다 ─────────────────────────
APP_URL = "https://bearing-pdm.streamlit.app/"
OUTPUT = "bearing_pdm_demo.mp4"
INTRO_SECONDS = 5.0   # 시작 타이틀 화면 길이(초)
MAX_SECONDS = 90.0    # 영상 전체 길이 상한(초)

INTRO = {
    "kicker": "PORTFOLIO DEMO",
    "title": "NASA IMS 베어링 예지보전",
    "sub": "RMS 경보 시뮬레이션 · FFT 워터폴 · RUL 예측 실험",
    "note": "과거 실측 기록을 재생하는 시연입니다 (실시간 설비 연동 아님)",
}
OUTRO = {
    "kicker": "THANK YOU",
    "title": "bearing-pdm.streamlit.app",
    "sub": "Python · Streamlit · Plotly · scikit-learn",
    "note": "",  # 예: "신상아 · github.com/아이디/bearing-pdm"
}
CAPTIONS = {
    "case": "결함 사례 선택 — NASA IMS 3rd Test · Bearing 3 (외륜 결함)",
    "start": "실측 RMS 기록을 순서대로 재생하며 임계선 초과를 감시합니다",
    "alarm": "임계선을 연속 3회 넘으면 경보 확정 — 재생을 멈춥니다",
    "full_rms": "전체 RMS 추이와 Warning · Alarm · Critical 임계선",
    "alert": "경보 시각 · RMS · 임계값을 함께 기록합니다",
    "waterfall": "경보 직전 구간의 실제 진동 원본으로 계산한 FFT 워터폴 (3D)",
    "home": "Home — 저장된 Ridge 회귀 RUL 예측 결과",
    "slider": "측정 시점을 옮기면 예측 RUL과 대리 RUL을 비교할 수 있습니다",
    "limit": "예측 한계(R² −0.86)도 화면에 그대로 표시했습니다",
    "rms_all": "네 베어링의 RMS 추이 비교",
}
# ────────────────────────────────────────────────────────────────────────────────

# 화면은 1536x864 로 그리고 1.25배 선명도로 찍어 1920x1080 영상이 됩니다.
VIEW_W, VIEW_H, SCALE = 1536, 864, 1.25

OVERLAY_JS = r"""
(() => {
  if (window.top !== window || window.__demo) return;
  const CFG = __CFG__;
  const FONT = '"Pretendard","Malgun Gothic","Apple SD Gothic Neo","Noto Sans KR","Noto Sans CJK KR",sans-serif';
  const CSS = `
    #demo-root, #demo-root * { box-sizing: border-box; pointer-events: none !important; }
    #demo-root { position: fixed; inset: 0; z-index: 2147483647; font-family: ${FONT}; }
    #demo-card { position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
      background: linear-gradient(135deg, #0b1220 0%, #12264a 100%); color: #fff; opacity: 0;
      transition: opacity 600ms ease; text-align: center; }
    #demo-card.demo-show { opacity: 1; }
    .demo-kicker { font-size: 17px; letter-spacing: .32em; color: #7fb0ff; font-weight: 700; margin-bottom: 22px; }
    .demo-title { font-size: 58px; font-weight: 800; letter-spacing: -.02em; line-height: 1.2; }
    .demo-sub { font-size: 25px; margin-top: 20px; color: #d6e2f5; font-weight: 500; }
    .demo-note { font-size: 18px; margin-top: 34px; color: #9fb2cf; }
    .demo-bar { width: 72px; height: 4px; border-radius: 2px; background: #3b82f6; margin: 26px auto 0; }
    #demo-caption { position: absolute; left: 50%; bottom: 40px; max-width: 84%;
      transform: translate(-50%, 14px); opacity: 0; transition: opacity 320ms ease, transform 320ms ease;
      background: rgba(13, 20, 36, .9); color: #fff; padding: 14px 26px 15px; border-radius: 14px;
      font-size: 24px; font-weight: 600; line-height: 1.35; white-space: nowrap;
      box-shadow: 0 10px 34px rgba(0,0,0,.28); display: flex; align-items: center; gap: 14px; }
    #demo-caption.demo-show { opacity: 1; transform: translate(-50%, 0); }
    .demo-step { font-size: 15px; font-weight: 800; color: #0d1424; background: #7fb0ff;
      border-radius: 999px; padding: 3px 11px; letter-spacing: .04em; }
    #demo-spot { position: absolute; border: 3px solid #f59e0b; border-radius: 12px; opacity: 0;
      box-shadow: 0 0 0 9999px rgba(8, 13, 25, .42), 0 0 22px rgba(245,158,11,.55);
      transition: opacity 350ms ease; }
    #demo-spot.demo-show { opacity: 1; }
    #demo-cursor { position: absolute; left: 0; top: 0; width: 30px; height: 30px; opacity: 0;
      transition: opacity 250ms ease; filter: drop-shadow(0 2px 3px rgba(0,0,0,.45)); will-change: transform; }
    #demo-cursor.demo-show { opacity: 1; }
    #demo-cursor svg { display: block; transition: transform 90ms ease; transform-origin: 4px 3px; }
    #demo-cursor.demo-down svg { transform: scale(.82); }
    .demo-ripple { position: absolute; width: 16px; height: 16px; margin: -8px 0 0 -8px; border-radius: 50%;
      border: 3px solid rgba(37, 99, 235, .95); background: rgba(59, 130, 246, .28);
      animation: demo-ripple 620ms ease-out forwards; }
    .demo-ripple.demo-r2 { animation-delay: 120ms; background: transparent; opacity: 0; }
    @keyframes demo-ripple { 0% { transform: scale(.4); opacity: 1; } 100% { transform: scale(5.2); opacity: 0; } }
  `;
  const el = (tag, cls, id) => { const e = document.createElement(tag); if (cls) e.className = cls; if (id) e.id = id; return e; };
  let root, card, cap, capStep, capText, cur, spot, parts = {};
  let zoomed = null;

  function build() {
    try {
      const sheet = new CSSStyleSheet(); sheet.replaceSync(CSS);
      document.adoptedStyleSheets = [...document.adoptedStyleSheets, sheet];
    } catch (e) {
      const s = document.createElement('style'); s.textContent = CSS; (document.head || document.documentElement).appendChild(s);
    }
    root = el('div', '', 'demo-root');
    spot = el('div', '', 'demo-spot'); root.appendChild(spot);
    cap = el('div', '', 'demo-caption');
    capStep = el('span', 'demo-step'); capText = el('span');
    cap.appendChild(capStep); cap.appendChild(capText); root.appendChild(cap);
    cur = el('div', '', 'demo-cursor');
    const NS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(NS, 'svg');
    svg.setAttribute('width', '30'); svg.setAttribute('height', '30'); svg.setAttribute('viewBox', '0 0 30 30');
    const p = document.createElementNS(NS, 'path');
    p.setAttribute('d', 'M4 3 L4 23 L9.4 18.2 L13 26.2 L16.4 24.7 L12.9 16.9 L20 16.9 Z');
    p.setAttribute('fill', '#111827'); p.setAttribute('stroke', '#ffffff'); p.setAttribute('stroke-width', '1.8');
    p.setAttribute('stroke-linejoin', 'round');
    svg.appendChild(p); cur.appendChild(svg); root.appendChild(cur);
    card = el('div', '', 'demo-card');
    const inner = el('div');
    for (const k of ['kicker', 'title', 'bar', 'sub', 'note']) { parts[k] = el('div', 'demo-' + k); inner.appendChild(parts[k]); }
    card.appendChild(inner); root.appendChild(card);
    setCard(CFG.intro); if (CFG.startCard) card.classList.add('demo-show');
  }
  function setCard(t) { if (!t) return; for (const k of ['kicker', 'title', 'sub', 'note']) parts[k].textContent = t[k] || ''; }
  function mount() {
    if (!document.documentElement) return;
    if (!root) build();
    if (!root.isConnected) document.documentElement.appendChild(root);
  }
  mount();
  try { new MutationObserver(mount).observe(document, { childList: true }); } catch (e) {}
  document.addEventListener('DOMContentLoaded', mount);
  setInterval(mount, 400);

  function bigFrame() {
    let best = null, area = 0;
    for (const f of document.querySelectorAll('iframe')) {
      const r = f.getBoundingClientRect(); const a = r.width * r.height;
      if (a > area) { area = a; best = f; }
    }
    return area > innerWidth * innerHeight * 0.5 ? best : null;
  }

  window.__demo = {
    cursor(x, y) { mount(); cur.style.transform = `translate(${x - 4}px, ${y - 3}px)`; },
    showCursor(on) { mount(); cur.classList.toggle('demo-show', !!on); },
    press(on) { cur.classList.toggle('demo-down', !!on); },
    ripple(x, y) {
      for (const c of ['', ' demo-r2']) {
        const r = el('div', 'demo-ripple' + c); r.style.left = x + 'px'; r.style.top = y + 'px';
        root.insertBefore(r, cur); setTimeout(() => r.remove(), 900);
      }
    },
    caption(step, text) {
      mount();
      if (!text) { cap.classList.remove('demo-show'); return; }
      capStep.textContent = step || ''; capStep.style.display = step ? '' : 'none';
      capText.textContent = text; cap.classList.add('demo-show');
    },
    card(on, t) { mount(); if (t) setCard(t); card.classList.toggle('demo-show', !!on); },
    spot(x, y, w, h) {
      mount();
      if (x == null) { spot.classList.remove('demo-show'); return; }
      const pad = 8;
      spot.style.left = (x - pad) + 'px'; spot.style.top = (y - pad) + 'px';
      spot.style.width = (w + pad * 2) + 'px'; spot.style.height = (h + pad * 2) + 'px';
      spot.classList.add('demo-show');
    },
    zoom(scale, x, y, ms) {
      const f = zoomed || bigFrame(); if (!f) return false;
      if (!scale || scale === 1) {
        f.style.transition = `transform ${ms || 700}ms cubic-bezier(.3,.1,.2,1)`; f.style.transform = 'scale(1)';
        zoomed = null; return true;
      }
      const r = f.getBoundingClientRect();
      f.style.transformOrigin = `${x - r.left}px ${y - r.top}px`;
      f.style.transition = `transform ${ms || 800}ms cubic-bezier(.3,.1,.2,1)`;
      f.style.transform = `scale(${scale})`;
      zoomed = f; return true;
    },
  };
})();
"""

SCROLL_JS = r"""
(el, [targetY, ms]) => new Promise(resolve => {
  let sc = el.parentElement;
  while (sc) {
    const st = getComputedStyle(sc);
    if (sc.scrollHeight > sc.clientHeight + 4 && /(auto|scroll|overlay)/.test(st.overflowY)) break;
    sc = sc.parentElement;
  }
  sc = sc || document.scrollingElement || document.documentElement;
  const from = sc.scrollTop;
  const max = sc.scrollHeight - sc.clientHeight;
  const to = Math.max(0, Math.min(max, from + el.getBoundingClientRect().top - targetY));
  if (Math.abs(to - from) < 3) return resolve(0);
  const t0 = performance.now();
  const ease = t => t < .5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  (function tick(now) {
    const t = Math.min(1, (now - t0) / ms);
    sc.scrollTop = from + (to - from) * ease(t);
    if (t < 1) requestAnimationFrame(tick); else resolve(to - from);
  })(t0);
})
"""


def log(msg):
    print(f"[demo] {msg}", flush=True)


def ease(t):
    return 4 * t * t * t if t < 0.5 else 1 - pow(-2 * t + 2, 3) / 2


class Director:
    """가짜 커서·자막·확대 등 화면 연출을 맡는다."""

    def __init__(self, page):
        self.page = page
        self.x, self.y = VIEW_W * 0.62, VIEW_H * 0.6
        self.step = 0
        self.t0 = time.time()      # 녹화 시작 시각
        self.cut_from = 0.0        # 완성본에서 잘라낼 앞부분(초)
        self.t_content = None      # 인트로가 끝난 시각
        self.t_outro = None        # 끝 타이틀 화면이 뜨기 시작한 시각
        self.t_end = None          # 촬영이 끝난 시각
        self.est = 0.0             # 지금까지 찍은 장면들의 예상 길이 합
        self.act = 0.0             # 지금까지 찍은 장면들의 실제 길이 합
        self.cuts = []             # 완성본에서 잘라낼 '기다린 구간' (녹화 시작 기준 초)

    def mark_cut(self, a, b, lead=0.35, tail=0.25):
        """실제 시각 a~b 사이의 기다린 시간을 완성본에서 잘라내도록 표시한다."""
        a, b = a + lead, b - tail
        if b - a >= 0.4:
            self.cuts.append((a - self.t0, b - self.t0))

    @contextlib.contextmanager
    def cutting(self):
        """이 블록 안에서 기다린 시간은 영상에서 빠진다."""
        a = time.time()
        try:
            yield
        finally:
            self.mark_cut(a, time.time())

    def cut_total(self):
        return sum(b - a for a, b in self.cuts)

    def remaining(self):
        """끝 화면을 넣고도 제한 시간 안에 들어오려면 남은 시간(초)."""
        if self.t_content is None:
            return MAX_SECONDS
        used = (time.time() - self.t_content) - self.cut_total()
        return MAX_SECONDS - INTRO_SECONDS - used - OUTRO_COST - 1.0

    # ── 오버레이 호출 ──
    def fx(self, name, *args):
        try:
            return self.page.evaluate(
                "([n, a]) => window.__demo ? window.__demo[n](...a) : null", [name, list(args)])
        except Exception:
            return None

    def wait(self, seconds):
        self.page.wait_for_timeout(int(seconds * 1000))

    def caption(self, key, numbered=True):
        if numbered:
            self.step += 1
        self.fx("caption", f"{self.step:02d}" if numbered else "", CAPTIONS[key])

    def clear_caption(self):
        self.fx("caption", "", "")

    # ── 커서 ──
    def move(self, x, y, seconds=0.8):
        x0, y0 = self.x, self.y
        steps = max(10, int(seconds * 40))
        for i in range(1, steps + 1):
            e = ease(i / steps)
            cx, cy = x0 + (x - x0) * e, y0 + (y - y0) * e
            self.page.mouse.move(cx, cy)
            self.fx("cursor", cx, cy)
            self.page.wait_for_timeout(int(seconds * 1000 / steps * 0.55))
        self.x, self.y = x, y

    def box(self, locator, timeout=6000):
        with self.cutting():
            locator.wait_for(state="visible", timeout=timeout)
        b = locator.bounding_box()
        if not b:
            raise RuntimeError("화면에서 요소 위치를 찾지 못했습니다")
        return b

    def move_to(self, locator, fx=0.5, fy=0.5, seconds=0.8):
        b = self.box(locator)
        self.move(b["x"] + b["width"] * fx, b["y"] + b["height"] * fy, seconds)
        return b

    def click(self, locator, seconds=0.9):
        """커서를 가운데로 옮기고 클릭 효과를 낸 뒤 실제로 클릭한다."""
        self.move_to(locator, seconds=seconds)
        self.wait(0.15)
        self.fx("press", True)
        self.fx("ripple", self.x, self.y)
        self.wait(0.09)
        with self.cutting():
            locator.click(timeout=10000)
        self.fx("press", False)

    def drag(self, x1, y1, x2, y2, seconds=1.6, approach=0.8):
        self.move(x1, y1, approach)
        self.wait(0.15)
        self.fx("press", True)
        self.fx("ripple", x1, y1)
        self.page.mouse.down()
        self.move(x2, y2, seconds)
        self.wait(0.1)
        self.page.mouse.up()
        self.fx("press", False)

    # ── 화면 ──
    def scroll_to(self, locator, target_y=110, seconds=1.1):
        with self.cutting():
            locator.wait_for(state="attached", timeout=6000)
        locator.evaluate(SCROLL_JS, [target_y, int(seconds * 1000)])
        self.wait(0.25)

    def spotlight(self, locator, hold=2.6):
        b = self.box(locator)
        self.fx("spot", b["x"], b["y"], b["width"], b["height"])
        self.wait(hold)
        self.fx("spot", None)
        self.wait(0.35)

    def zoom_on(self, locator, scale=1.35, hold=2.6, fx=0.5, fy=0.5):
        b = self.box(locator)
        self.fx("showCursor", False)
        ok = self.fx("zoom", scale, b["x"] + b["width"] * fx, b["y"] + b["height"] * fy, 850)
        self.wait(0.85 + hold if ok else hold * 0.5)
        if ok:
            self.fx("zoom", 1, 0, 0, 750)
            self.wait(0.85)
        self.fx("showCursor", True)


def find_app(page, timeout=300):
    """Streamlit 앱이 그려진 프레임을 찾는다. 잠든 앱이면 깨우기 버튼을 누른다."""
    deadline = time.time() + timeout
    told = False
    while time.time() < deadline:
        frames = [f for f in page.frames if f != page.main_frame] + [page.main_frame]
        for fr in frames:
            try:
                if fr.locator('[data-testid="stSidebar"]').count() > 0:
                    return fr
            except Exception:
                pass
        try:
            wake = page.get_by_role("button", name=re.compile("get this app back up", re.I))
            if wake.count() > 0 and wake.first.is_visible():
                if not told:
                    log("앱이 잠들어 있어서 깨우는 중입니다. 1~3분 걸릴 수 있어요...")
                    told = True
                wake.first.click()
        except Exception:
            pass
        page.wait_for_timeout(700)
    raise RuntimeError("앱 화면을 찾지 못했습니다. 주소와 인터넷 연결을 확인하세요.")


def wait_idle(fr, page, max_seconds=30, settle=0.7):
    """Streamlit의 '실행 중' 표시가 사라질 때까지 기다린다."""
    end = time.time() + max_seconds
    quiet_since = None
    while time.time() < end:
        try:
            busy = fr.locator('[data-testid="stStatusWidget"]').count() > 0
        except Exception:
            busy = False
        if busy:
            quiet_since = None
        elif quiet_since is None:
            quiet_since = time.time()
        elif time.time() - quiet_since >= settle:
            return
        page.wait_for_timeout(150)


OUTRO_HOLD = 3.6  # 끝 타이틀 화면을 보여주는 시간(초)
OUTRO_COST = OUTRO_HOLD + 0.8


def beat(d, name, fn, cost):
    """한 장면을 실행한다. 실패해도 촬영은 계속하고, 제한 시간을 넘길 것 같으면 건너뛴다."""
    slow = max(1.0, d.act / d.est) if d.est >= 5 else 1.2  # 실제 앱이 예상보다 얼마나 느린지
    if d.remaining() < cost * slow:
        log(f"장면: {name} (길이 제한 때문에 생략)")
        return False
    log(f"장면: {name}")
    t, c = time.time(), d.cut_total()
    try:
        fn()
        return True
    except Exception as exc:  # noqa: BLE001 - 한 장면이 실패해도 영상은 끝까지 찍는다
        log(f"  (건너뜀) {name}: {str(exc).splitlines()[0][:160]}")
        return False
    finally:
        d.act += (time.time() - t) - (d.cut_total() - c)
        d.est += cost


def shoot(page, d):
    fr = find_app(page, timeout=180)
    chart_title = fr.get_by_text("실측 진동 데이터 경보 시뮬레이션").first
    chart_title.wait_for(state="visible", timeout=120000)
    start_btn = fr.get_by_role("button", name=re.compile("시뮬레이션 시작")).first
    start_btn.wait_for(state="visible", timeout=120000)
    wait_idle(fr, page, 40)

    # ── 인트로: 타이틀 화면이 정확히 INTRO_SECONDS 만큼만 남도록 앞부분을 잘라낸다 ──
    fade = 0.6
    solid = INTRO_SECONDS - fade
    d.wait(max(0.4, solid - (time.time() - d.t0)))
    d.cut_from = max(0.0, (time.time() - d.t0) - solid)
    d.fx("cursor", d.x, d.y)
    d.fx("card", False)
    d.wait(fade + 0.2)
    d.t_content = time.time() - 0.2
    d.fx("showCursor", True)

    # ── 1. 결함 사례 선택 ──
    def scene_case():
        d.caption("case")
        select = fr.locator('[data-testid="stSelectbox"]').filter(has_text="결함 사례").first
        target = select.locator('[data-baseweb="select"]').first
        d.click(target)
        d.wait(1.2)
        option = fr.locator('[role="option"]').filter(has_text=re.compile(r"3rd_test\s*/\s*Bearing 3")).first
        try:
            d.click(option, seconds=0.6)
        except Exception:
            page.keyboard.press("Escape")
            raise
        d.wait(0.8)

    beat(d, "결함 사례 선택", scene_case, 5)
    wait_idle(fr, page, 15)

    # ── 2. 시뮬레이션 시작 (핵심 장면: 실패하면 중단) ──
    log("장면: 시뮬레이션 시작")
    d.caption("start")
    d.wait(0.5)
    d.click(start_btn)
    d.move(VIEW_W * 0.80, VIEW_H * 0.30, 0.7)
    result_title = fr.get_by_text("경보 발생 후 실제 FFT 워터폴").first
    result_title.wait_for(state="visible", timeout=150000)  # 재생 장면은 그대로 보여준다
    with d.cutting():
        wait_idle(fr, page, 60)
    d.wait(0.5)

    plots = fr.locator('[data-testid="stPlotlyChart"]')

    # ── 3. 경보 확정 ──
    def scene_alarm():
        d.caption("alarm")
        replay_chart = plots.first
        d.scroll_to(replay_chart, 250, 0.9)
        d.zoom_on(replay_chart, scale=1.32, hold=2.2, fx=0.62, fy=0.35)

    beat(d, "경보 확정 확대", scene_alarm, 6)

    # ── 4. 전체 RMS ──
    def scene_full_rms():
        d.caption("full_rms")
        d.scroll_to(result_title, 90, 1.2)
        chart = plots.nth(1)
        b = d.box(chart)
        d.move(b["x"] + b["width"] * 0.18, b["y"] + b["height"] * 0.55, 0.8)
        d.move(b["x"] + b["width"] * 0.9, b["y"] + b["height"] * 0.45, 2.2)
        d.wait(0.4)

    beat(d, "전체 RMS 차트", scene_full_rms, 6)

    # ── 5. 경보 기록 강조 ──
    def scene_alert():
        alert = fr.locator('[data-testid="stAlert"]').filter(has_text="경보 단계").first
        d.scroll_to(alert, 300, 1.0)
        d.caption("alert")
        d.spotlight(alert, 2.2)

    beat(d, "경보 기록 강조", scene_alert, 5)

    # ── 6. FFT 워터폴 회전 ──
    def scene_waterfall():
        surface = plots.last
        d.scroll_to(surface, 70, 1.3)
        d.caption("waterfall")
        d.wait(1.0)
        b = d.box(surface)
        cx, cy = b["x"] + b["width"] * 0.5, b["y"] + b["height"] * 0.55
        d.drag(cx - b["width"] * 0.10, cy, cx + b["width"] * 0.12, cy - b["height"] * 0.07, 2.0)
        d.wait(0.7)
        d.drag(cx + b["width"] * 0.08, cy - b["height"] * 0.02, cx - b["width"] * 0.07, cy + b["height"] * 0.08, 1.8, 0.5)
        d.wait(0.8)

    beat(d, "FFT 워터폴 회전", scene_waterfall, 10)

    # ── 7. Home ──
    home_ready = {"ok": False}

    def scene_home():
        d.clear_caption()
        nav = fr.locator(".st-key-nav_home button").first
        if nav.count() == 0:
            nav = fr.get_by_role("button", name=re.compile(r"Home")).first
        d.click(nav, seconds=0.9)
        with d.cutting():  # Home 화면이 뜰 때까지 기다린 시간은 잘라낸다
            fr.get_by_text("설비 예지보전 모니터링 대시보드").first.wait_for(state="visible", timeout=90000)
            fr.locator('[data-testid="stSlider"]').first.wait_for(state="visible", timeout=90000)
            wait_idle(fr, page, 40)
        d.caption("home")
        d.wait(1.3)
        home_ready["ok"] = True

    beat(d, "Home 이동", scene_home, 6)

    if home_ready["ok"]:
        # ── 8. 슬라이더 ──
        def scene_slider():
            slider = fr.locator('[data-testid="stSlider"]').first
            d.scroll_to(slider, 120, 0.7)
            d.caption("slider")
            thumb = slider.locator('[role="slider"]').first
            track = d.box(slider)
            metric = fr.locator('[data-testid="stMetric"]').nth(2)
            try:
                before = metric.inner_text(timeout=2000)
            except Exception:
                before = None
            t = d.box(thumb)
            tx, ty = t["x"] + t["width"] / 2, t["y"] + t["height"] / 2
            d.drag(tx, ty, track["x"] + track["width"] * 0.4, ty, 1.2, 0.6)
            with d.cutting():  # 값이 바뀔 때까지 기다린 시간은 잘라낸다
                end = time.time() + 15
                while before is not None and time.time() < end:
                    try:
                        if metric.inner_text(timeout=1000) != before:
                            break
                    except Exception:
                        pass
                    page.wait_for_timeout(150)
                wait_idle(fr, page, 15, settle=0.5)
            d.wait(0.5)
            d.zoom_on(metric, scale=1.3, hold=1.5, fx=0.9)

        beat(d, "슬라이더로 시점 이동", scene_slider, 8)

        # ── 9. 한계 표시 강조 ──
        def scene_limit():
            warn = fr.locator('[data-testid="stAlert"]').filter(has_text="주의").first
            d.scroll_to(warn, 560, 0.9)
            chart = fr.locator('[data-testid="stPlotlyChart"]').first
            b = d.box(chart)
            d.move(b["x"] + b["width"] * 0.3, b["y"] + b["height"] * 0.5, 0.6)
            d.move(b["x"] + b["width"] * 0.8, b["y"] + b["height"] * 0.55, 1.3)
            d.caption("limit")
            d.spotlight(warn, 2.0)

        beat(d, "예측 한계 강조", scene_limit, 6)

        # ── 10. 베어링별 RMS ──
        def scene_rms_all():
            title = fr.get_by_text("전체 베어링 진동 추이").first
            d.scroll_to(title, 90, 0.7)
            d.caption("rms_all")
            try:
                b = d.box(fr.locator('[data-testid="stVegaLiteChart"]').first, timeout=2000)
                d.move(b["x"] + b["width"] * 0.7, b["y"] + b["height"] * 0.45, 1.0)
                d.wait(0.5)
            except Exception:
                d.wait(1.3)

        beat(d, "베어링별 RMS 비교", scene_rms_all, 3)

    # ── 아웃트로 ──
    d.clear_caption()
    d.fx("showCursor", False)
    d.wait(0.3)
    d.t_outro = time.time()
    d.fx("card", True, OUTRO)
    d.wait(OUTRO_HOLD)
    d.t_end = time.time()


def keep_ranges(start, end, cuts):
    """[start, end] 에서 잘라낼 구간(cuts)을 뺀, 남길 구간 목록."""
    ranges, cur = [], start
    for a, b in sorted(cuts):
        a, b = max(a, start), min(b, end)
        if b <= cur:
            continue
        if a > cur:
            ranges.append((cur, a))
        cur = max(cur, b)
    if end > cur:
        ranges.append((cur, end))
    return [(a, b) for a, b in ranges if b - a > 0.05]


def limit_total(ranges, limit):
    """남길 구간의 합이 limit 초를 넘으면 뒤쪽부터 덜어낸다."""
    out, left = [], max(0.0, limit)
    for a, b in ranges:
        if left <= 0.05:
            break
        b = min(b, a + left)
        out.append((a, b))
        left -= b - a
    return out


def probe_duration(ffmpeg, path):
    """녹화 파일의 실제 길이(초). 알 수 없으면 None."""
    try:
        text = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True).stderr
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", text)
        return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3)) if m else None
    except Exception:
        return None


def find_ffmpeg():
    """영상을 자르고 mp4로 바꿔 줄 ffmpeg를 찾는다."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def main():
    global MAX_SECONDS
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="bearing-pdm 시연 영상 자동 촬영")
    ap.add_argument("--url", default=APP_URL)
    ap.add_argument("--out", default=OUTPUT)
    ap.add_argument("--max", type=float, default=MAX_SECONDS, help="영상 최대 길이(초)")
    ap.add_argument("--show", action="store_true", help="촬영 과정을 창으로 보여준다(화면이 작으면 영상이 잘릴 수 있음)")
    ap.add_argument("--headless", action="store_true", help=argparse.SUPPRESS)  # 예전 옵션(이제 기본값)
    args = ap.parse_args()

    MAX_SECONDS = args.max
    out = Path(args.out).resolve()
    tmp = out.parent / "_demo_video_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    overlay = OVERLAY_JS.replace("__CFG__", json.dumps({"intro": INTRO, "startCard": True}, ensure_ascii=False))
    view = {"width": VIEW_W, "height": VIEW_H}
    common = dict(viewport=view, device_scale_factor=SCALE, locale="ko-KR",
                  timezone_id="Asia/Seoul", color_scheme="light")

    with sync_playwright() as p:
        flags = [
            "--disable-backgrounding-occluded-windows",
            "--disable-renderer-backgrounding",
            "--disable-background-timer-throttling",
            "--hide-scrollbars",
            "--ignore-gpu-blocklist", "--enable-webgl", "--enable-unsafe-swiftshader",  # 3D 그래프용
        ]
        browser = None
        if not args.show:
            try:  # 창 없는 모드: 모니터 크기에 상관없이 정해진 크기 그대로 찍힌다
                browser = p.chromium.launch(headless=True, channel="chromium", args=flags)
            except Exception:
                browser = p.chromium.launch(headless=True, args=flags)
        else:
            browser = p.chromium.launch(headless=False, args=flags + [f"--window-size={VIEW_W + 16},{VIEW_H + 140}"])

        # 1) 촬영 전 예열: 잠든 앱을 깨우고 데이터를 미리 읽혀 둔다 (녹화 안 함).
        log("촬영 전 준비: 앱을 미리 불러옵니다...")
        warm = browser.new_context(**common)
        wp = warm.new_page()
        wp.goto(args.url, wait_until="domcontentloaded", timeout=120000)
        wfr = find_app(wp, timeout=420)
        wfr.get_by_role("button", name=re.compile("시뮬레이션 시작")).first.wait_for(
            state="visible", timeout=180000)
        wait_idle(wfr, wp, 40)
        try:
            has_gl = wp.evaluate("() => { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')); }")
        except Exception:
            has_gl = True
        if not has_gl:
            log("주의: 이 모드에서는 3D 그래프(WebGL)가 안 그려질 수 있습니다. 워터폴이 비어 보이면 --show 를 붙여 다시 찍으세요.")
        warm.close()

        # 2) 본 촬영
        log("촬영 시작 (1~3분). " + ("뜬 창은 건드리지 말고 기다려 주세요." if args.show else "창 없이 진행되니 그냥 기다리면 됩니다."))
        ctx = browser.new_context(record_video_dir=str(tmp),
                                  record_video_size={"width": 1920, "height": 1080}, **common)
        ctx.add_init_script(overlay)
        page = ctx.new_page()
        video = page.video
        failed = None
        d = Director(page)
        try:
            page.goto(args.url, wait_until="domcontentloaded", timeout=120000)
            shoot(page, d)
        except Exception as exc:  # noqa: BLE001 - 실패해도 찍힌 데까지는 저장한다
            failed = exc
        finally:
            if d.t_end is None:
                d.t_end = time.time()
            ctx.close()  # 닫아야 영상 파일이 완성된다
            t_closed = time.time()
            src = Path(video.path())
            browser.close()

    ffmpeg = find_ffmpeg()
    # 녹화 파일의 시간축이 실제 시각과 얼마나 어긋났는지 보정한다(파일 끝을 기준으로 맞춤).
    shift = 0.0
    video_len = probe_duration(ffmpeg, src) if ffmpeg else None
    if video_len:
        shift = min(3.0, max(0.0, (t_closed - d.t0) - video_len))
    fix = lambda t: max(0.0, t - d.t0 - shift)  # noqa: E731
    cuts = [(max(0.0, a - shift), max(0.0, b - shift)) for a, b in d.cuts]
    if d.t_outro:
        outro = (fix(d.t_outro), fix(d.t_end))
        body = keep_ranges(max(0.0, d.cut_from - shift), outro[0], cuts)
        body = limit_total(body, MAX_SECONDS - (outro[1] - outro[0]))
        ranges = body + [outro]
    else:
        ranges = limit_total(keep_ranges(max(0.0, d.cut_from - shift), fix(d.t_end), cuts), MAX_SECONDS)
    length = sum(b - a for a, b in ranges)
    if ffmpeg and ranges and out.suffix.lower() != ".webm":
        log(f"마무리: 인트로 앞부분과 기다린 구간 {d.cut_total():.0f}초를 잘라내고 mp4로 변환합니다...")
        keep = "+".join(f"between(t,{a:.3f},{b:.3f})" for a, b in ranges)
        done = subprocess.run([
            ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
            "-vf", f"select='{keep}',setpts=N/FRAME_RATE/TB",
            "-t", f"{MAX_SECONDS + 0.5:.2f}", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out),
        ], capture_output=True, text=True)
        if done.returncode != 0:
            log(f"변환 실패: {done.stderr.strip()[:300]}")
            ffmpeg = None
    else:
        ffmpeg = None
    if ffmpeg:
        shutil.rmtree(tmp, ignore_errors=True)
    else:
        out = out.with_suffix(".webm")
        if out.exists():
            out.unlink()
        shutil.move(str(src), str(out))
        shutil.rmtree(tmp, ignore_errors=True)
        log("편집 도구(imageio-ffmpeg)가 없어 자르지 않은 원본을 저장했습니다.")
        log("  python -m pip install imageio-ffmpeg  를 실행한 뒤 다시 촬영하면 5초 인트로·1분 30초 제한이 적용됩니다.")
    if failed:
        log(f"중간에 멈췄습니다: {str(failed).splitlines()[0][:200]}")
        log(f"찍힌 데까지 저장했습니다: {out}")
        sys.exit(1)
    log(f"완료! 영상 저장: {out}" + (f" (길이 약 {length:.0f}초)" if ffmpeg else ""))


if __name__ == "__main__":
    main()
