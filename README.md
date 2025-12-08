# ctrl_spotify_with_hand
ncnu im AI final project

## Usage

- 先申請獲得 [Spotify API](https://developer.spotify.com/)
- 如果已經有`gesture_model.pkl`、`label_encoder.pkl`檔案
    - 只要執行 main3.py
- 如果沒有
    - 請先下載 [dataset](https://www.kaggle.com/datasets/gti-upm/leapgestrecog)
    - 執行 `extract_landmarks1.py` 會產出 `landmarks.csv`
    - 執行 `train_model2.py` 會產出 `gesture_model.pkl`、`label_encoder.pkl`
    - 執行 `main3.py` 即可執行
