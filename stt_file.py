"""
파일 기반 한국어 음성 인식 (faster-whisper + large-v3)
사용법: python stt_file.py <오디오파일경로>
"""

import sys
import os
import time
from faster_whisper import WhisperModel


def _setup_cuda_dll():
    """Windows 환경에서 NVIDIA CUDA DLL 경로를 등록한다."""
    if os.name != "nt":
        return
    try:
        import importlib.util
        spec = importlib.util.find_spec("nvidia.cublas")
        if spec and spec.submodule_search_locations:
            cublas_dir = spec.submodule_search_locations[0]
            cublas_bin = os.path.join(cublas_dir, "bin")
            if os.path.isdir(cublas_bin):
                os.add_dll_directory(cublas_bin)
        spec = importlib.util.find_spec("nvidia.cudnn")
        if spec and spec.submodule_search_locations:
            cudnn_dir = spec.submodule_search_locations[0]
            cudnn_bin = os.path.join(cudnn_dir, "bin")
            if os.path.isdir(cudnn_bin):
                os.add_dll_directory(cudnn_bin)
    except Exception:
        pass


_setup_cuda_dll()


def transcribe_file(file_path: str, model_size: str = "large-v3"):
    """오디오 파일을 한국어로 변환한다."""

    print(f"[모델 로딩 중] {model_size} ...")
    start = time.time()

    # GPU 사용 가능하면 cuda, 아니면 cpu 자동 선택
    # compute_type: float16(GPU), int8(CPU 최적화)
    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        print("[장치] CUDA (GPU)")
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("[장치] CPU (int8 양자화)")

    load_time = time.time() - start
    print(f"[모델 로딩 완료] {load_time:.1f}초")

    print(f"[음성 인식 중] {file_path}")
    start = time.time()

    segments, info = model.transcribe(
        file_path,
        language="ko",           # 한국어 강제 지정
        beam_size=5,             # 빔 서치 크기 (정확도 향상)
        vad_filter=True,         # 무음 구간 자동 제거
        vad_parameters=dict(
            min_silence_duration_ms=500,  # 0.5초 이상 무음 제거
        ),
    )

    print(f"[감지 언어] {info.language} (확률: {info.language_probability:.2%})")
    print(f"[오디오 길이] {info.duration:.1f}초")
    print("-" * 60)

    full_text = []
    for segment in segments:
        timestamp = f"[{segment.start:.1f}s → {segment.end:.1f}s]"
        print(f"{timestamp} {segment.text.strip()}")
        full_text.append(segment.text.strip())

    elapsed = time.time() - start
    print("-" * 60)
    print(f"[처리 시간] {elapsed:.1f}초 (배속: {info.duration / elapsed:.1f}x)")
    print()
    print("[전체 텍스트]")
    print(" ".join(full_text))

    return " ".join(full_text)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python stt_file.py <오디오파일경로>")
        print("지원 형식: mp3, wav, m4a, flac, ogg, webm 등")
        print()
        print("예시:")
        print("  python stt_file.py recording.mp3")
        print("  python stt_file.py interview.wav")
        sys.exit(1)

    transcribe_file(sys.argv[1])
