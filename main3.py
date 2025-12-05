import cv2
import mediapipe as mp
import joblib
import spotipy
from spotipy.oauth2 import SpotifyOAuth
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from collections import deque


# ---------------- Spotify API ----------------
from dotenv import load_dotenv
import os

load_dotenv()  # 讀取 .env

client_id = os.getenv("SPOTIFY_CLIENT_ID")
client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
redirect_uri = os.getenv("SPOTIFY_REDIRECT_URI")

sp = spotipy.Spotify(auth_manager=SpotifyOAuth(
    client_id=client_id,
    client_secret=client_secret,
    redirect_uri=redirect_uri,
    scope="user-modify-playback-state user-read-playback-state"
))

#字體設定
font = ImageFont.truetype("NotoSansJP-Regular.ttf", 24)

def get_current_song():
    playback = sp.current_playback()
    if playback and playback["item"]:
        name = playback["item"]["name"]
        artist = playback["item"]["artists"][0]["name"]
        return f"{name} - {artist}"
    return "No Song Playing"

def toggle_play():
    playback = sp.current_playback()
    if playback and playback['is_playing']:
        sp.pause_playback()
        return "pause"
    else:
        sp.start_playback()
        return "play"

def next_song():
    sp.next_track()
    return "next song"

def prev_song():
    sp.previous_track()
    return "previous song"

def volume_up():
    current = sp.current_playback()['device']['volume_percent']
    sp.volume(min(100, current + 10))
    return "volume up"

def volume_down():
    current = sp.current_playback()['device']['volume_percent']
    sp.volume(max(0, current - 10))
    return "volume down"


gesture_history = deque(maxlen=5)

def get_stable_gesture(gesture):
    gesture_history.append(gesture)
    if gesture_history.count(gesture) >= 3:
        return gesture
    return None

# ---------------- 手勢模型 ----------------
model = joblib.load("gesture_model.pkl")
label_encoder = joblib.load("label_encoder.pkl")

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.8)
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def get_gesture(frame):
    result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if not result.multi_hand_landmarks:
        return None
    
    mp_drawing.draw_landmarks(
    frame,
    result.multi_hand_landmarks[0],
    mp_hands.HAND_CONNECTIONS,
    mp_styles.get_default_hand_landmarks_style(),
    mp_styles.get_default_hand_connections_style()
)

    lm = result.multi_hand_landmarks[0]

    row = []
    for p in lm.landmark:
        row += [p.x, p.y]

    gesture_id = model.predict([row])[0]
    gesture = label_encoder.inverse_transform([gesture_id])[0]
    return gesture


# ---------------- 主程式 ----------------
cap = cv2.VideoCapture(0)


print("🎵 Spotify 手勢控制啟動（含手勢 + 動作顯示）")

allow_trigger = True
last_action = "（尚未觸發動作）"
show_guide = False   # 初始不顯示

while True:
    ret, frame = cap.read()
    if not ret:
        break
    

    gesture = get_gesture(frame)

    # 手不在 → 重置
    if gesture is None:
        allow_trigger = True
        display_gesture = "未偵測到手"
    else:
        display_gesture = gesture

    gesture = get_stable_gesture(gesture)

    

    # 當手勢有偵測 & 尚未觸發 → 動作觸發
    if gesture and allow_trigger:
        allow_trigger = False

        if "palm" in gesture: #手掌合併
            last_action=toggle_play()
        elif "index" in gesture: #食指比 1 往 2 點鐘方向
            last_action=next_song()
        elif "thumb" in gesture: #大拇指往左比讚
            last_action=prev_song() 
        elif "l" in gesture: #手正著比7
            last_action=volume_up()
        elif "fist" in gesture: #握拳
            last_action=volume_down()
        else:
            last_action = "none"

        print(f"手勢：{gesture} -> 動作：{last_action}")

    # ---------------- Unicode 顯示 ----------------
    song = get_current_song()
    frame = cv2.flip(frame, 1)
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    draw.text((10, 10), f"Gesture: {display_gesture}", font=font, fill=(0, 255, 0))
    draw.text((10, 40), "(按 i 顯示/關閉動作指引)", font=font, fill=(0, 255, 0))
    draw.text((10, 70), f"Action: {last_action}", font=font, fill=(255, 150, 0))
    draw.text((10, 100), f"Song: {song}", font=font, fill=(255, 255, 0))



    frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    #顯示 guide 圖片
    if show_guide:
        guide = cv2.imread("guide.png")
        if guide is not None:
            fixed_height = 200  # 固定高度
            h0, w0 = guide.shape[:2]
            scale = fixed_height / h0
            new_width = int(w0 * scale)

            guide = cv2.resize(guide, (new_width, fixed_height))
            gh, gw = guide.shape[:2]

            h, w, _ = frame.shape
            x1 = w - gw - 10
            y1 = 10
            x2 = x1 + gw
            y2 = y1 + gh

            frame[y1:y2, x1:x2] = guide
        else:
            print("⚠ guide.png 找不到！")

    cv2.imshow("Spotify Gesture Control", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('i'):
        show_guide = not show_guide   # 按 i 切換顯示/收回
    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
