import os
import requests
import base64
import json
import uuid
# 填写平台申请的appid, access_token以及cluster（从环境变量读取，勿硬编码）
appid = os.getenv("BYTEDANCE_TTS_APPID", "4134721566")
access_token = os.getenv("BYTEDANCE_TTS_ACCESS_TOKEN", "YOUR_BYTEDANCE_TTS_ACCESS_TOKEN")
cluster = "volcano_tts"

voice_type = "zh_male_yuanboxiaoshu_uranus_bigtts"
host = "openspeech.bytedance.com"
api_url = f"https://{host}/api/v1/tts"

header = {"Authorization": f"Bearer;{access_token}"}

request_json = {
    "app": {
        "appid": appid,
        "token": "access_token",
        "cluster": cluster
    },
    "user": {
        "uid": "388808087185088"
    },
    "audio": {
        "voice_type": voice_type,
        "emotion": "happy",
        "encoding": "mp3",
        "speed_ratio": 1.0,
        "volume_ratio": 1.0,
        "pitch_ratio": 1.0,
    },
    "request": {
        "reqid": str(uuid.uuid4()),
        "text": "字节跳动语音合成",
        "text_type": "plain",
        "operation": "query",
        "with_frontend": 1,
        "frontend_type": "unitTson"

    }
}

if __name__ == '__main__':
    try:
        resp = requests.post(api_url, json.dumps(request_json), headers=header)
        print(f"resp body: \n{resp.json()}")
        if "data" in resp.json():
            data = resp.json()["data"]
            file_to_save = open("test_submit.mp3", "wb")
            file_to_save.write(base64.b64decode(data))
    except Exception as e:
        e.with_traceback()

# ===== 在控制台获取您的API Key（必填，从环境变量读取，勿硬编码） =====
api_key = os.getenv("VOLCENGINE_ACCESS_KEY", "YOUR_VOLCENGINE_ACCESS_KEY")
