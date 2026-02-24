# Korean STT (faster-whisper + large-v3)

한국어 음성 인식 프로젝트

## 설치

```bash
pip install -r requirements.txt
```

> PyAudio 설치 실패 시: `pip install pipwin && pipwin install pyaudio`

## 사용법

### 1. 파일 인식
```bash
python stt_file.py recording.mp3
```

### 2. 실시간 마이크 인식
```bash
python stt_realtime.py
```

### 3. REST API 서버
```bash
python stt_server.py
curl -X POST -F "file=@audio.wav" http://localhost:8090/transcribe
```
