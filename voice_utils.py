# voice_utils.py
import os
import re
import uuid
import json
import base64
import requests
from config import BYTEDANCE_TTS_APPID, BYTEDANCE_TTS_ACCESS_TOKEN, BYTEDANCE_TTS_CLUSTER, TTS_VOICE_TYPE

# 语音输出目录：基于本文件位置，确保无论从哪个工作目录启动都能找到
VOICE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voice")

# 文本最大长度（字节跳动 TTS 限制约 1024 字节）
MAX_TEXT_LENGTH = 1000

# ===== 口型（viseme）时间轴：把文本转成「发音→嘴型开合」序列，用于数字人唇形同步 =====
try:
    from pypinyin import pinyin, Style
    _HAS_PINYIN = True
except Exception:
    _HAS_PINYIN = False

# 主要元音对应的口型开合度（0=闭口，1=张到最大）
_VOWEL_OPEN = {"a": 1.0, "o": 0.85, "e": 0.8, "i": 0.45, "u": 0.5, "v": 0.45}
# 双唇音：发这些声母时嘴唇是闭合/收拢的
_BILABIAL = set("b p m f")
_HAN = re.compile(r"[\u4e00-\u9fff]")


def _char_openness(ch: str):
    """返回 (口型开合度 0~1, 时长权重, 元音 shape)。
    shape 用于前端选择不同嘴型（a 张大 / o,u,v 收圆 / e 中 / i 窄 / bilabial 双唇闭合 / space 停顿 / other 其它）。
    """
    if not _HAS_PINYIN or not _HAN.match(ch):
        return 0.05, 0.0, "space"  # 非汉字（标点/数字/字母）：闭口 + 作为停顿
    py = pinyin(ch, style=Style.TONE3, heteronym=False)[0][0].lower()
    m = re.match(r"^([bcdfghjklmnpqrstwxyz]+)", py)
    initial = m.group(1) if m else ""
    if initial in _BILABIAL:
        return 0.18, 1.0, "bilabial"  # 双唇音：闭唇
    open_val = 0.6
    shape = "mid"
    if "a" in py:
        open_val, shape = _VOWEL_OPEN["a"], "a"
    elif "o" in py:
        open_val, shape = _VOWEL_OPEN["o"], "o"
    elif "e" in py:
        open_val, shape = _VOWEL_OPEN["e"], "e"
    elif "i" in py:
        open_val, shape = _VOWEL_OPEN["i"], "i"
    elif "u" in py:
        open_val, shape = _VOWEL_OPEN["u"], "u"
    elif "v" in py:
        open_val, shape = _VOWEL_OPEN["v"], "v"
    return open_val, 1.0 + open_val * 0.5, shape  # 开口大的元音时长略长


def build_visemes(text: str, duration_ms: int):
    """
    根据文本与时长估算口型时间轴。
    :param text: 原文（中文为主）
    :param duration_ms: TTS 返回的总时长（毫秒）；为 0 时自动估算
    :return: [{"start","end","open","pause"}] 或 None
    """
    if not duration_ms or duration_ms <= 0:
        han = [c for c in text if _HAN.match(c)]
        duration_ms = max(1, len(han)) * 260
    duration_ms = int(duration_ms)

    segs = []
    for ch in text:
        if _HAN.match(ch) or ch.strip() == "":
            if ch.strip() == "":
                segs.append((0.05, 0.6, True, "space"))  # 空白/标点：闭口停顿
            else:
                op, w, sh = _char_openness(ch)
                segs.append((op, max(w, 0.2), False, sh))
        else:
            # 拉丁字母/数字等：按字符给一点时长，闭口
            segs.append((0.1, 0.4, False, "other"))

    if not segs:
        return None
    total_w = sum(s[1] for s in segs) or 1
    visemes = []
    t = 0
    for op, w, is_pause, sh in segs:
        dur = int(duration_ms * w / total_w)
        if dur < 1:
            dur = 1
        visemes.append({"start": t, "end": t + dur, "open": round(op, 3),
                        "pause": is_pause, "shape": sh})
        t += dur
    if visemes:
        visemes[-1]["end"] = duration_ms  # 对齐总时长
    return visemes


def text_to_speech(text: str, emotion: str, output_dir: str = VOICE_DIR) -> dict:
    """
    将文本转为语音并保存为 MP3 文件；同时生成口型时间轴旁注文件。
    :return: {"path": mp3路径, "timing": 时间轴旁注路径(无则为"")}
    """
    os.makedirs(output_dir, exist_ok=True)
    output_dir = os.path.abspath(output_dir)  # 转为绝对路径，避免工作目录不一致

    # 截断过长文本，避免超出 TTS API 限制
    if len(text) > MAX_TEXT_LENGTH:
        text = text[:MAX_TEXT_LENGTH]
        print(f"[TTS] 文本过长，已截断至 {MAX_TEXT_LENGTH} 字符")

    host = "openspeech.bytedance.com"
    api_url = f"https://{host}/api/v1/tts"
    header = {"Authorization": f"Bearer;{BYTEDANCE_TTS_ACCESS_TOKEN}"}

    uid = str(uuid.uuid4().int)[:15]

    request_json = {
        "app": {
            "appid": BYTEDANCE_TTS_APPID,
            "token": "access_token",
            "cluster": BYTEDANCE_TTS_CLUSTER
        },
        "user": {
            "uid": uid
        },
        "audio": {
            "voice_type": TTS_VOICE_TYPE,
            "encoding": "mp3",
            "speed_ratio": 1.0,
            "volume_ratio": 1.0,
            "pitch_ratio": 1.0,
            "emotion": emotion,
        },
        "request": {
            "reqid": str(uuid.uuid4()),
            "text": text,
            "text_type": "plain",
            "operation": "query",
            "with_frontend": 1,
            "frontend_type": "unitTson"
        }
    }

    result = {"path": "", "timing": ""}
    try:
        resp = requests.post(api_url, json.dumps(request_json), headers=header)
        resp_data = resp.json()

        if "data" in resp_data:
            data = resp_data["data"]
            filename = f"voice_{uuid.uuid4().hex[:8]}_{emotion}.mp3"
            file_path = os.path.join(output_dir, filename)
            with open(file_path, "wb") as f:
                f.write(base64.b64decode(data))
                f.flush()
                os.fsync(f.fileno())
            if os.path.exists(file_path):
                file_size = os.path.getsize(file_path)
                duration = resp_data.get("addition", {}).get("duration", "?")
                print(f"[TTS] 已保存: {file_path}  ({file_size} bytes, 时长 {int(duration)/1000:.1f}s, emotion={emotion})")
                result["path"] = file_path
                # 生成口型时间轴旁注
                try:
                    dur_ms = int(duration) if str(duration).isdigit() else 0
                    visemes = build_visemes(text, dur_ms)
                    if visemes:
                        timing_path = file_path + ".timing.json"
                        with open(timing_path, "w", encoding="utf-8") as tf:
                            json.dump({"duration_ms": dur_ms, "visemes": visemes}, tf, ensure_ascii=False)
                        result["timing"] = timing_path
                        print(f"[TTS] 口型时间轴: {timing_path} ({len(visemes)} 段)")
                except Exception as ve:
                    print(f"[TTS] 口型时间轴生成失败(不影响语音): {ve}")
            else:
                print(f"[TTS] 警告: 文件写入后未找到 {file_path}")
            return result
        else:
            print(f"[TTS] 失败: code={resp_data.get('code')}, message={resp_data.get('message')}")
            return result
    except Exception as e:
        print(f"[TTS] 语音生成失败: {e}")
        return result
