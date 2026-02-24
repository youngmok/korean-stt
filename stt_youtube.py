"""
YouTube 영상 한국어 음성 인식 (yt-dlp + faster-whisper + large-v3)
사용법: python stt_youtube.py <유튜브URL>
"""

import sys
import os
import time
import tempfile
import glob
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


def download_audio(url: str, output_dir: str) -> str:
    """YouTube 영상에서 오디오를 다운로드한다."""
    import yt_dlp

    output_path = os.path.join(output_dir, "audio")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path + ".%(ext)s",
        "quiet": False,
        "no_warnings": False,
        # ffmpeg 없이도 동작하는 설정
        "postprocessors": [],
    }

    # ffmpeg가 있으면 mp3 변환 추가
    if _has_ffmpeg():
        ydl_opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }]

    print(f"[다운로드 중] {url}")
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        title = info.get("title", "알 수 없음")
        duration = info.get("duration", 0)
        print(f"[영상 제목] {title}")
        print(f"[영상 길이] {duration // 60}분 {duration % 60}초")

    # 다운로드된 파일 찾기
    downloaded = glob.glob(output_path + ".*")
    if not downloaded:
        raise FileNotFoundError("오디오 다운로드 실패")

    audio_file = downloaded[0]
    size_mb = os.path.getsize(audio_file) / (1024 * 1024)
    print(f"[다운로드 완료] {audio_file} ({size_mb:.1f}MB)")
    return audio_file


def _has_ffmpeg() -> bool:
    """ffmpeg 설치 여부를 확인한다."""
    import shutil
    return shutil.which("ffmpeg") is not None


def load_model(model_size: str = "large-v3") -> WhisperModel:
    """Whisper 모델을 로딩한다."""
    print(f"[모델 로딩 중] {model_size} ...")
    start = time.time()

    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        print("[장치] CUDA (GPU)")
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("[장치] CPU (int8 양자화)")

    print(f"[모델 로딩 완료] {time.time() - start:.1f}초")
    return model


def transcribe_audio(model: WhisperModel, audio_path: str, output_path: str = None):
    """오디오 파일을 한국어로 변환한다."""
    print(f"[음성 인식 중] {audio_path}")
    start = time.time()

    segments, info = model.transcribe(
        audio_path,
        language="ko",
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(
            min_silence_duration_ms=500,
        ),
    )

    print(f"[감지 언어] {info.language} (확률: {info.language_probability:.2%})")
    print(f"[오디오 길이] {info.duration:.1f}초")
    print("-" * 60)

    results = []
    full_text = []
    for segment in segments:
        ts = f"[{_fmt_time(segment.start)} → {_fmt_time(segment.end)}]"
        text = segment.text.strip()
        results.append(f"{ts} {text}")
        full_text.append(text)
        # 실시간 출력
        print(f"  {ts} {text}")

    elapsed = time.time() - start
    speed = info.duration / elapsed if elapsed > 0 else 0
    print("-" * 60)
    print(f"[처리 시간] {elapsed:.1f}초 (배속: {speed:.1f}x)")

    combined_text = " ".join(full_text)

    # 결과 파일 저장
    if output_path is None:
        output_path = os.path.splitext(audio_path)[0] + "_transcript.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"언어: {info.language} (확률: {info.language_probability:.2%})\n")
        f.write(f"오디오 길이: {info.duration:.1f}초\n")
        f.write(f"처리 시간: {elapsed:.1f}초 (배속: {speed:.1f}x)\n")
        f.write("=" * 60 + "\n\n")

        f.write("[타임스탬프별 텍스트]\n")
        f.write("-" * 60 + "\n")
        for r in results:
            f.write(r + "\n")
        f.write("-" * 60 + "\n\n")

        f.write("[전체 텍스트]\n")
        f.write(combined_text + "\n")

    print(f"\n[저장 완료] {output_path}")
    return combined_text


def _fmt_time(seconds: float) -> str:
    """초를 MM:SS 형식으로 변환한다."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


def main():
    if len(sys.argv) < 2:
        print("사용법: python stt_youtube.py <유튜브URL>")
        print()
        print("예시:")
        print("  python stt_youtube.py https://youtu.be/xxxxx")
        print("  python stt_youtube.py https://www.youtube.com/watch?v=xxxxx")
        sys.exit(1)

    url = sys.argv[1]

    # 모델 크기: 인자로 지정 가능 (기본 large-v3)
    model_size = sys.argv[2] if len(sys.argv) > 2 else "large-v3"

    # 오디오를 프로젝트 폴더에 저장 (임시 디렉토리 대신)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(script_dir, "downloads")
    os.makedirs(audio_dir, exist_ok=True)

    audio_path = download_audio(url, audio_dir)

    # 모델 로딩
    model = load_model(model_size)

    # 결과 저장 경로
    output_path = os.path.join(script_dir, "youtube_transcript.txt")

    # 음성 인식
    transcribe_audio(model, audio_path, output_path)


if __name__ == "__main__":
    main()
