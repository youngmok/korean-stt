"""
실시간 마이크 한국어 음성 인식 (faster-whisper + large-v3)
사용법: python stt_realtime.py
"""

import io
import os
import time
import threading
import queue
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel


def _setup_cuda_dll():
    """Windows 환경에서 NVIDIA CUDA DLL 경로를 등록한다."""
    if os.name != "nt":
        return
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia.cublas")
        if spec and spec.submodule_search_locations:
            cublas_bin = os.path.join(spec.submodule_search_locations[0], "bin")
            if os.path.isdir(cublas_bin):
                os.add_dll_directory(cublas_bin)
        spec = importlib.util.find_spec("nvidia.cudnn")
        if spec and spec.submodule_search_locations:
            cudnn_bin = os.path.join(spec.submodule_search_locations[0], "bin")
            if os.path.isdir(cudnn_bin):
                os.add_dll_directory(cudnn_bin)
    except Exception:
        pass


_setup_cuda_dll()

# 오디오 설정
SAMPLE_RATE = 16000
CHANNELS = 1
CHUNK_DURATION = 5  # 초 단위 청크 (5초마다 인식)


class RealtimeSTT:
    """실시간 마이크 음성 인식 클래스"""

    def __init__(self, model_size: str = "large-v3"):
        self.model_size = model_size
        self.audio_queue = queue.Queue()
        self.is_running = False
        self.model = None

    def load_model(self):
        """모델을 로딩한다."""
        print(f"[모델 로딩 중] {self.model_size} ...")
        start = time.time()

        try:
            self.model = WhisperModel(
                self.model_size, device="cuda", compute_type="float16"
            )
            print("[장치] CUDA (GPU)")
        except Exception:
            self.model = WhisperModel(
                self.model_size, device="cpu", compute_type="int8"
            )
            print("[장치] CPU (int8 양자화)")

        print(f"[모델 로딩 완료] {time.time() - start:.1f}초")

    def record_audio(self):
        """마이크에서 오디오를 녹음하여 큐에 넣는다."""
        import pyaudio

        pa = pyaudio.PyAudio()
        stream = pa.open(
            format=pyaudio.paFloat32,
            channels=CHANNELS,
            rate=SAMPLE_RATE,
            input=True,
            frames_per_buffer=SAMPLE_RATE,  # 1초 단위 버퍼
        )

        print("[녹음 시작] 말씀하세요... (Ctrl+C로 종료)")
        buffer = []
        chunk_samples = SAMPLE_RATE * CHUNK_DURATION

        while self.is_running:
            try:
                data = stream.read(SAMPLE_RATE, exception_on_overflow=False)
                audio_array = np.frombuffer(data, dtype=np.float32)
                buffer.append(audio_array)

                # 청크 단위로 큐에 전달
                total_samples = sum(len(chunk) for chunk in buffer)
                if total_samples >= chunk_samples:
                    combined = np.concatenate(buffer)
                    self.audio_queue.put(combined)
                    buffer = []
            except Exception as e:
                print(f"[녹음 오류] {e}")
                break

        stream.stop_stream()
        stream.close()
        pa.terminate()

    def transcribe_loop(self):
        """큐에서 오디오를 가져와 음성 인식을 수행한다."""
        segment_count = 0

        while self.is_running:
            try:
                audio_data = self.audio_queue.get(timeout=1)
            except queue.Empty:
                continue

            # 무음 감지: RMS가 임계값 이하면 건너뛰기
            rms = np.sqrt(np.mean(audio_data**2))
            if rms < 0.01:
                continue

            segment_count += 1

            # numpy 배열을 WAV 바이트로 변환
            wav_buffer = io.BytesIO()
            sf.write(wav_buffer, audio_data, SAMPLE_RATE, format="WAV")
            wav_buffer.seek(0)

            start = time.time()
            segments, info = self.model.transcribe(
                wav_buffer,
                language="ko",
                beam_size=5,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=300),
            )

            text_parts = []
            for seg in segments:
                text_parts.append(seg.text.strip())

            elapsed = time.time() - start

            if text_parts:
                text = " ".join(text_parts)
                print(f"  [{segment_count}] ({elapsed:.1f}s) {text}")

    def start(self):
        """실시간 음성 인식을 시작한다."""
        self.load_model()
        self.is_running = True

        # 녹음 스레드
        record_thread = threading.Thread(target=self.record_audio, daemon=True)
        record_thread.start()

        print(f"[설정] {CHUNK_DURATION}초 단위 인식")
        print("=" * 60)

        try:
            self.transcribe_loop()
        except KeyboardInterrupt:
            print("\n[종료] 음성 인식을 종료합니다.")
            self.is_running = False


if __name__ == "__main__":
    stt = RealtimeSTT(model_size="large-v3")
    stt.start()
