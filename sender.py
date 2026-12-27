#!/usr/bin/env python3
"""
Mango TV (glb.m.mgtv.com) international OTP sender — Termux edition (colored).

Flow reverse-engineered from glb.m.mgtv.com.har:

  1. POST https://nuc.glb.mgtv.com/v4/GetMobileCode
       -> code 52010 "Please complete verification code interaction!"
          + data.reqId / data.suid  (slider captcha required)
  2. POST https://risk.glb.mgtv.com/captcha/risk-captcha/create/app
       -> SLIDE_NEW slider captcha (originX, percentageY, images)
  3. POST https://risk.glb.mgtv.com/captcha/risk-captcha/check/app
       -> result="<x>:<y>"  -> data.token (JWT riskToken)
       Slider bypass: the notch is a piece-shaped transparent hole in the
       shade image's alpha channel. We locate its left edge and compute
       x = (hole_left_edge - 2) / image_width * 1.01, y = percentageY from
       create — reproducing the site client's drag formula.
  4. POST https://nuc.glb.mgtv.com/v4/GetMobileCode  (with riskToken)
       -> code 200, OTP SMS sent.

Termux setup:
  pkg update && pkg install python clang libjpeg-turbo libpng freetype
  pip install requests pillow numpy

Usage:
  python mgtv_otp_sender.py
  python mgtv_otp_sender.py --file ~/numbers.txt --threads 5
  python mgtv_otp_sender.py --no-proxy 393354448670
"""

import argparse
import hashlib
import io
import os
import random
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

# ---------------------------------------------------------------------------
# Dependency check (Termux-friendly error messages)
# ---------------------------------------------------------------------------
try:
    import numpy as np
    import requests
    from PIL import Image
    from requests.adapters import HTTPAdapter
except ImportError as _imp_err:
    sys.stderr.write(
        "\n\033[1;31mMissing Python dependency:\033[0m %s\n\n"
        "On Termux, install them with:\n"
        "  pkg update && pkg install python clang libjpeg-turbo libpng freetype\n"
        "  pip install requests pillow numpy\n\n" % _imp_err
    )
    raise SystemExit(1)


# ---------------------------------------------------------------------------
# Colors (ANSI). Disabled automatically when stdout is not a TTY or NO_COLOR
# is set, so logs stay clean when piped/redirected.
# ---------------------------------------------------------------------------
class C:
    _on = sys.stdout.isatty() and not os.environ.get("NO_COLOR")

    RESET = "\033[0m"
    BOLD = "\033[1m"
    DIM = "\033[2m"
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    MAGENTA = "\033[35m"
    CYAN = "\033[36m"
    GRAY = "\033[90m"
    BOLD_RED = "\033[1;31m"
    BOLD_GREEN = "\033[1;32m"
    BOLD_YELLOW = "\033[1;33m"
    BOLD_CYAN = "\033[1;36m"

    @classmethod
    def _wrap(cls, code, text):
        if not cls._on:
            return text
        return f"{code}{text}{cls.RESET}"

    @classmethod
    def bold(cls, t):        return cls._wrap(cls.BOLD, t)
    @classmethod
    def dim(cls, t):         return cls._wrap(cls.DIM, t)
    @classmethod
    def red(cls, t):         return cls._wrap(cls.RED, t)
    @classmethod
    def green(cls, t):       return cls._wrap(cls.GREEN, t)
    @classmethod
    def yellow(cls, t):      return cls._wrap(cls.YELLOW, t)
    @classmethod
    def blue(cls, t):        return cls._wrap(cls.BLUE, t)
    @classmethod
    def magenta(cls, t):     return cls._wrap(cls.MAGENTA, t)
    @classmethod
    def cyan(cls, t):        return cls._wrap(cls.CYAN, t)
    @classmethod
    def gray(cls, t):        return cls._wrap(cls.GRAY, t)
    @classmethod
    def bold_red(cls, t):    return cls._wrap(cls.BOLD_RED, t)
    @classmethod
    def bold_green(cls, t):  return cls._wrap(cls.BOLD_GREEN, t)
    @classmethod
    def bold_yellow(cls, t): return cls._wrap(cls.BOLD_YELLOW, t)
    @classmethod
    def bold_cyan(cls, t):   return cls._wrap(cls.BOLD_CYAN, t)


SECRET_KEY = "8658e88dafc78f2e"
DEBUG = False

BASE_PARAMS = {
    "src": "intelmgtv",
    "appVersion": "1.2.1",
    "osType": "android",
    "device": "android",
    "abroad": "10",
    "invoker": "msite-intel",
}

GET_MOBILE_CODE_URL = "https://nuc.glb.mgtv.com/v4/GetMobileCode"
CAPTCHA_CREATE_URL = "https://risk.glb.mgtv.com/captcha/risk-captcha/create/app"
CAPTCHA_CHECK_URL = "https://risk.glb.mgtv.com/captcha/risk-captcha/check/app"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Linux; Android 14; SM-A556B) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/161.0.0.0 Mobile Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": "https://glb.m.mgtv.com",
    "Referer": "https://glb.m.mgtv.com/",
    "Content-Type": "application/x-www-form-urlencoded",
}


def make_sign(mobile, operation, req_time, invoker=BASE_PARAMS["invoker"]):
    """Replicates the site's sign(): md5 of sorted k=v pairs + secret key."""
    option = {
        "invoker": invoker,
        "mobile": str(mobile),
        "operation": operation,
        "reqTime": str(req_time),
    }
    payload = "&".join(f"{k}={option[k]}" for k in sorted(option))
    payload += "&secret_key=" + SECRET_KEY
    return hashlib.md5(payload.lower().encode()).hexdigest()


def normalize_number(raw, country_code):
    """Split a raw number into (mobile, smscode), stripping the country code."""
    digits = "".join(ch for ch in raw if ch.isdigit())
    if country_code and digits.startswith(country_code) and len(digits) > len(country_code) + 3:
        return digits[len(country_code):], country_code
    return digits, country_code


def _sobel(g):
    """Sobel gradient magnitude, padded back to the input shape."""
    k = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], float)
    from numpy.lib.stride_tricks import sliding_window_view
    w = sliding_window_view(g, (3, 3))
    gx = (w * k.T).sum(axis=(2, 3))
    gy = (w * k).sum(axis=(2, 3))
    return np.pad(np.hypot(gx, gy), 1, mode="constant", constant_values=0)


def _ncc_profile(bg_band, tpl, mask):
    """Normalized cross-correlation of tpl sliding over bg_band (rows fixed)."""
    h, w = tpl.shape
    tpl_c = (tpl - tpl.mean()) * mask
    denom_t = np.sqrt((tpl_c ** 2).sum())
    scores = []
    for x in range(bg_band.shape[1] - w + 1):
        win = bg_band[:, x:x + w]
        win_c = (win - win.mean()) * mask
        den = np.sqrt((win_c ** 2).sum()) * denom_t
        scores.append(float((tpl_c * win_c).sum() / den) if den > 1e-9 else -2.0)
    return np.array(scores)


def detect_notch_x(shade_bytes, cutout_bytes, notch_y=None):
    """Locate the slider notch and return (notch_x, image_width)."""
    try:
        shade_img = Image.open(io.BytesIO(shade_bytes)).convert("RGBA")
    except Exception:
        return None, None
    shade = np.asarray(shade_img).astype(float)
    W = shade_img.width

    alpha = shade[..., 3]
    mask = alpha < 250
    if mask.any():
        _, xs = np.where(mask)
        notch_x = max(0, int(xs.min()) - 2)
        return notch_x, W

    try:
        cutout = np.asarray(Image.open(io.BytesIO(cutout_bytes)).convert("RGBA")).astype(float)
    except Exception:
        return None, None
    bg_lum = 0.299 * shade[..., 0] + 0.587 * shade[..., 1] + 0.114 * shade[..., 2]
    piece_alpha = cutout[..., 3] / 255.0
    h, w = piece_alpha.shape
    H = bg_lum.shape[0]
    if h > H or w > W:
        return None, None
    if notch_y is not None and 0 <= notch_y <= H - h:
        band = bg_lum[notch_y:notch_y + h, :]
    else:
        band = bg_lum
    edge_prof = _ncc_profile(_sobel(band), _sobel(piece_alpha * 255.0), np.ones((h, w)))
    return int(np.argmax(edge_prof)), W


class MGTVOTPClient:
    def __init__(self, proxy=None, timeout=30, net_retries=2, pool_size=10):
        self.timeout = timeout
        self.net_retries = net_retries
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        if proxy:
            self.session.proxies.update({"http": proxy, "https": proxy})
        adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

    def _post(self, url, data):
        last_err = None
        for _ in range(self.net_retries + 1):
            try:
                resp = self.session.post(url, data=data, timeout=self.timeout)
                resp.raise_for_status()
                return resp.json()
            except (requests.RequestException, ValueError) as err:
                last_err = err
                time.sleep(2)
        raise RuntimeError(f"network error posting to {url}: {last_err}")

    def _get_image(self, url):
        if not url:
            return None
        resp = self.session.get(url, timeout=self.timeout)
        resp.raise_for_status()
        return resp.content

    def _get_mobile_code(self, base, mobile, smscode, risk_token=None,
                         suid=None, req_id=None):
        req_time = int(time.time())
        data = dict(base)
        data.update({
            "reqTime": req_time,
            "mobile": mobile,
            "operation": "mobilecodelogin",
            "smscode": smscode,
        })
        if risk_token:
            data["riskToken"] = risk_token
            data["suid"] = suid
            data["reqId"] = req_id
        data["sign"] = make_sign(mobile, "mobilecodelogin", req_time)
        return self._post(GET_MOBILE_CODE_URL, data)

    def send_otp(self, mobile, smscode, device_id=None, captcha_attempts=3):
        device_id = device_id or str(uuid.uuid4())
        base = dict(BASE_PARAMS, did=device_id, deviceid=device_id)
        result = {"mobile": mobile, "smscode": smscode, "deviceid": device_id}

        resp = self._get_mobile_code(base, mobile, smscode)
        code = resp.get("code")
        if code == 200:
            result.update(ok=True, message=resp.get("msg", ""), detail=resp)
            return result
        if code != 52010:
            result.update(ok=False,
                          error=f"GetMobileCode returned code {code}: {resp.get('msg')}")
            return result

        req_id = resp["data"]["reqId"]
        suid = resp["data"]["suid"]
        result["reqId"] = req_id
        result["suid"] = suid

        token = None
        last_check = None
        for attempt in range(1, captcha_attempts + 1):
            cap = dict(base, appid=5, type="SLIDE_NEW", suid=suid, reqId=req_id)
            try:
                cap_resp = self._post(CAPTCHA_CREATE_URL, cap)
            except RuntimeError as err:
                last_check = str(err)
                continue
            if cap_resp.get("code") != 200:
                last_check = f"captcha create code {cap_resp.get('code')}"
                continue

            cap_data = cap_resp.get("data") or {}
            pct_y = cap_data.get("percentageY")
            notch_y = cap_data.get("y")
            if DEBUG:
                print(C.gray(f"    [debug] create: type={cap_data.get('type')} y={notch_y} "
                             f"originX={cap_data.get('originX')} percentageY={pct_y}"))

            x = None
            try:
                shade_bytes = self._get_image(cap_data.get("shadeImage"))
                cutout_bytes = self._get_image(cap_data.get("cutoutImage"))
                if shade_bytes and cutout_bytes:
                    notch_x, img_w = detect_notch_x(shade_bytes, cutout_bytes, notch_y)
                    if notch_x is not None:
                        x = round(notch_x / img_w * 1.01, 6)
            except Exception:
                x = None
            if x is None:
                x = round(min(0.9, max(0.1, 0.5 + 0.05 * (attempt - 1))), 6)
            elif attempt > 1:
                jitter = (0.05, -0.05, 0.10, -0.10, 0.15, -0.15)
                x = round(min(0.98, max(0.02, x + jitter[(attempt - 2) % len(jitter)])), 6)

            y = pct_y if pct_y is not None else 0.5
            check = dict(cap, result=f"{x}:{y}")
            if DEBUG:
                print(C.gray(f"    [debug] attempt {attempt}: x={x} y={y}"))

            try:
                chk_resp = self._post(CAPTCHA_CHECK_URL, check)
            except RuntimeError as err:
                last_check = str(err)
                continue
            last_check = f"captcha check code {chk_resp.get('code')}: {chk_resp.get('msg')}"
            if DEBUG:
                print(C.gray(f"    [debug] check: {last_check}"))
            if chk_resp.get("code") == 200 and (chk_resp.get("data") or {}).get("token"):
                token = chk_resp["data"]["token"]
                break

        if not token:
            result.update(ok=False, error=f"slider captcha not solved ({last_check})")
            return result

        resp = self._get_mobile_code(base, mobile, smscode, risk_token=token,
                                     suid=suid, req_id=req_id)
        code = resp.get("code")
        if code == 200:
            data = resp.get("data") or {}
            remaining = data.get("num")
            msg = resp.get("msg", "")
            result.update(ok=True,
                          message=f"OTP sent ({msg}"
                                  + (f", {remaining} sends left)" if remaining is not None else ")"),
                          detail=resp)
        else:
            result.update(ok=False,
                          error=f"GetMobileCode with riskToken returned code {code}: {resp.get('msg')}")
        return result


NUMBERS_TEMPLATE = """# Mango TV OTP sender — phone number list
# One number per line, with or without the country code.
# Blank lines and lines starting with '#' are ignored.
# Examples:
#   393354448670
#   +39 335 444 8670
#   3354448670
"""


def _is_tty():
    return sys.stdin.isatty()


def expand_path(path):
    return os.path.abspath(os.path.expanduser(os.path.expandvars(path)))


def default_numbers_path():
    home = os.path.expanduser("~")
    if home and home != "~":
        return os.path.join(home, "numbers.txt")
    return os.path.abspath("numbers.txt")


def ask_path(default):
    if not _is_tty():
        return default
    while True:
        raw = input(C.bold_cyan(f"Path to numbers file [{default}]: ")).strip()
        if raw == "":
            return default
        return expand_path(raw)


def ask_threads(default=10):
    if not _is_tty():
        return default
    while True:
        raw = input(C.bold_cyan(f"Threads to use [1-100, default {default}]: ")).strip()
        if raw == "":
            return default
        try:
            value = int(raw)
        except ValueError:
            print(C.yellow("  please enter a whole number."))
            continue
        if 1 <= value <= 100:
            return value
        print(C.yellow("  must be between 1 and 100."))


def ensure_numbers_file(path):
    if os.path.exists(path):
        return False
    parent = os.path.dirname(path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(NUMBERS_TEMPLATE)
    return True


def load_numbers(path, extra):
    if ensure_numbers_file(path):
        print(C.yellow(f"note: '{path}' did not exist — created it for you."))
        print(C.dim(f"      Add one phone number per line, then run again."))

    numbers = []
    try:
        with open(path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    numbers.append(line)
    except FileNotFoundError:
        pass

    numbers += list(extra)
    return numbers


def send_one(client, mobile, smscode, attempts, delay):
    if delay > 0:
        time.sleep(random.uniform(0, delay))
    try:
        return client.send_otp(mobile, smscode, captcha_attempts=attempts)
    except Exception as err:  # noqa: BLE001
        return {"ok": False, "error": f"{type(err).__name__}: {err}"}


def main():
    parser = argparse.ArgumentParser(
        description="Mango TV international OTP sender (Termux-friendly, pure API)")
    parser.add_argument("numbers", nargs="*",
                        help="extra phone numbers (optional; the numbers file is read too)")
    parser.add_argument("--file", "-f", default=None,
                        help="numbers file path (omit to be prompted; default ~/numbers.txt)")
    parser.add_argument("--threads", "-t", type=int, default=None,
                        help="concurrent worker threads, 1-100 (omit to be prompted)")
    parser.add_argument("--country-code", default="39",
                        help="country code stripped from numbers / sent as smscode (default: 39 = Italy)")
    parser.add_argument("--proxy", default=None,
                        help="proxy URL (e.g. http://user:pass@host:port); omit for direct")
    parser.add_argument("--no-proxy", action="store_true",
                        help="force direct connection (overrides --proxy)")
    parser.add_argument("--delay", type=float, default=2.0,
                        help="max random stagger (seconds) before each number's request (default: 2)")
    parser.add_argument("--attempts", type=int, default=3,
                        help="captcha solve attempts per number (default: 3)")
    parser.add_argument("--debug", action="store_true",
                        help="print captcha solving details")
    args = parser.parse_args()

    global DEBUG
    DEBUG = args.debug

    # Banner
    print()
    print(C.bold_cyan("╔══════════════════════════════════════════════════════╗"))
    print(C.bold_cyan("║") + C.bold("        Mango TV OTP Sender — Termux Edition        ") + C.bold_cyan("║"))
    print(C.bold_cyan("╚══════════════════════════════════════════════════════╝"))
    print()

    # ---- Resolve numbers file path (prompt if not supplied) ----
    if args.file is None:
        args.file = ask_path(default_numbers_path())
    else:
        args.file = expand_path(args.file)

    # ---- Resolve thread count (prompt if not supplied) ----
    if args.threads is None:
        args.threads = ask_threads(default=10)
    if not (1 <= args.threads <= 100):
        parser.error("--threads must be between 1 and 100")

    numbers = load_numbers(args.file, args.numbers)
    if not numbers:
        raise SystemExit(C.bold_red(f"no phone numbers found in '{args.file}' — add some and run again."))

    proxy = None if args.no_proxy else args.proxy
    client = MGTVOTPClient(proxy=proxy, pool_size=args.threads)

    total = len(numbers)
    print()
    print(C.bold("Configuration:"))
    print(f"  {C.cyan('Numbers')}      : {C.bold(str(total))}")
    print(f"  {C.cyan('Threads')}      : {C.bold(str(args.threads))}")
    print(f"  {C.cyan('Source')}       : {args.file}")
    print(f"  {C.cyan('Proxy')}        : "
          + (C.green("direct") if proxy is None else C.magenta(proxy.split('@')[-1])))
    print(f"  {C.cyan('Country code')} : {C.bold('+' + args.country_code)}")
    print(C.dim("─" * 64))
    print()

    ok_count = 0
    with ThreadPoolExecutor(max_workers=args.threads) as executor:
        future_to_label = {}
        for i, raw in enumerate(numbers, 1):
            mobile, smscode = normalize_number(raw, args.country_code)
            label = f"{C.dim(f'[{i:02d}/{total:02d}]')} {C.cyan('+' + smscode)} {C.bold(mobile)}"
            fut = executor.submit(send_one, client, mobile, smscode,
                                  args.attempts, args.delay)
            future_to_label[fut] = label

        for fut in as_completed(future_to_label):
            label = future_to_label[fut]
            res = fut.result()
            if res.get("ok"):
                ok_count += 1
                print(f"{label}  {C.bold_green('OK')}    {C.green(res.get('message', ''))}")
            else:
                print(f"{label}  {C.bold_red('FAIL')}  {C.red(res.get('error', 'unknown error'))}")
            sys.stdout.flush()

    print()
    print(C.dim("─" * 64))
    all_ok = ok_count == total
    summary_color = C.bold_green if all_ok else (C.bold_yellow if ok_count else C.bold_red)
    print(summary_color(f"Summary: {ok_count}/{total} OTP(s) sent successfully"))
    print()
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
