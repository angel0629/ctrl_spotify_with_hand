import cv2
import mediapipe as mp
import os
import csv

DATA_DIR = "dataset"
OUTPUT_FILE = "landmarks.csv"

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=True,
    max_num_hands=1,
    model_complexity=1,
    min_detection_confidence=0.5
)

def normalize_landmarks(landmarks):
    # 以 wrist (landmark[0]) 當基準
    base_x = landmarks[0].x
    base_y = landmarks[0].y

    norm = []
    for lm in landmarks:
        nx = lm.x - base_x
        ny = lm.y - base_y
        norm.append(nx)
        norm.append(ny)
    return norm


with open(OUTPUT_FILE, "w", newline="") as f:
    writer = csv.writer(f)
    header = ["label"]

    for i in range(21):
        header += [f"x{i}", f"y{i}"]

    writer.writerow(header)

    for session in os.listdir(DATA_DIR):
        session_path = os.path.join(DATA_DIR, session)
        if not os.path.isdir(session_path):
            continue

        for gesture_folder in os.listdir(session_path):
            gesture_path = os.path.join(session_path, gesture_folder)
            if not os.path.isdir(gesture_path):
                continue

            label = gesture_folder

            for img_file in os.listdir(gesture_path):
                img_path = os.path.join(gesture_path, img_file)

                img = cv2.imread(img_path)

                # 圖片讀不到就跳過
                if img is None:
                    print("⚠ 無法讀取圖片:", img_path)
                    continue

                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                result = hands.process(img_rgb)

                # 新版 mediapipe：multi_hand_landmarks
                if not result.multi_hand_landmarks:
                    continue

                lm = result.multi_hand_landmarks[0]

                if label in ["08_palm_moved"]:
                    label = "01_palm"
                if label in ["04_fist_moved"]:
                    label = "03_fist"

                row = [label]
                for p in lm.landmark:
                    row += [p.x, p.y]

                writer.writerow(row)

print("✔ Landmarks extracted to landmarks.csv!")
