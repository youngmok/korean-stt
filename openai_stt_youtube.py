"""
OpenAI 최신 모델로 YouTube 영상 음성 인식 (gpt-4o-transcribe)
사용법:
  python openai_stt_youtube.py <유튜브URL>
  python openai_stt_youtube.py <유튜브URL> --model whisper-1
"""

import sys
import os
import time
import glob
from openai import OpenAI

MODELS = {
    "gpt-4o-transcribe": "GPT-4o Transcribe (최신, 최고 정확도)",
    "gpt-4o-mini-transcribe": "GPT-4o Mini Transcribe (경량, 저비용)",
    "whisper-1": "Whisper v2 (레거시)",
}
DEFAULT_MODEL = "gpt-4o-transcribe"


def download_audio(url: str, output_dir: str) -> str:
    """YouTube 영상에서 오디오를 다운로드한다."""
    import yt_dlp
    import shutil

    output_path = os.path.join(output_dir, "audio")

    # 기존 파일 삭제 (캐시 방지)
    for old in glob.glob(output_path + ".*"):
        os.remove(old)

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path + ".%(ext)s",
        "quiet": False,
        "no_warnings": False,
        "postprocessors": [],
    }

    if shutil.which("ffmpeg"):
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

    downloaded = glob.glob(output_path + ".*")
    if not downloaded:
        raise FileNotFoundError("오디오 다운로드 실패")

    audio_file = downloaded[0]
    size_mb = os.path.getsize(audio_file) / (1024 * 1024)
    print(f"[다운로드 완료] {os.path.basename(audio_file)} ({size_mb:.1f}MB)")
    return audio_file


def transcribe_with_openai(file_path: str, output_path: str, model: str = DEFAULT_MODEL):
    """OpenAI API로 음성을 인식한다."""
    client = OpenAI()
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)

    # 25MB 초과 시 분할 처리
    if file_size_mb > 25:
        print(f"[분할 필요] 파일 크기 {file_size_mb:.1f}MB > 25MB 제한")
        return transcribe_chunks(client, file_path, output_path, model)

    print(f"[음성 인식 중] {model} ({file_size_mb:.1f}MB)")
    start = time.time()

    params = dict(
        model=model,
        file=open(file_path, "rb"),
        language="ko",
        response_format="verbose_json",
    )
    # whisper-1만 timestamp_granularities 지원
    if model == "whisper-1":
        params["timestamp_granularities"] = ["segment"]

    response = client.audio.transcriptions.create(**params)
    params["file"].close()

    elapsed = time.time() - start
    print(f"[모델] {model}")
    print(f"[처리 시간] {elapsed:.1f}초")

    duration = getattr(response, "duration", 0) or 0
    if duration:
        print(f"[오디오 길이] {duration:.1f}초")

    # 세그먼트 추출
    segments = []
    if hasattr(response, "segments") and response.segments:
        for seg in response.segments:
            segments.append({
                "start": getattr(seg, "start", 0),
                "end": getattr(seg, "end", 0),
                "text": getattr(seg, "text", "").strip(),
            })

    # 결과 저장
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"모델: OpenAI {model}\n")
        f.write(f"언어: ko\n")
        if duration:
            f.write(f"오디오 길이: {duration:.1f}초\n")
        f.write(f"처리 시간: {elapsed:.1f}초\n")
        f.write("=" * 60 + "\n\n")

        if segments:
            f.write("[타임스탬프별 텍스트]\n")
            f.write("-" * 60 + "\n")
            for seg in segments:
                ts = f"[{_fmt_time(seg['start'])} → {_fmt_time(seg['end'])}]"
                line = f"{ts} {seg['text']}"
                f.write(line + "\n")
                print(f"  {line}")
            f.write("-" * 60 + "\n\n")

        f.write("[전체 텍스트]\n")
        f.write(response.text + "\n")

    print(f"\n[저장 완료] {output_path}")
    return response.text


def transcribe_chunks(client: OpenAI, file_path: str, output_path: str, model: str):
    """대용량 파일을 분할하여 처리한다."""
    from pydub import AudioSegment

    audio = AudioSegment.from_file(file_path)
    chunk_ms = 10 * 60 * 1000  # 10분 단위
    chunks = [audio[i:i + chunk_ms] for i in range(0, len(audio), chunk_ms)]

    print(f"[분할] {len(chunks)}개 청크 (10분 단위)")

    import tempfile
    all_text = []
    all_segments = []
    offset = 0.0

    for i, chunk in enumerate(chunks):
        chunk_duration = len(chunk) / 1000
        print(f"\n[청크 {i + 1}/{len(chunks)}] {chunk_duration:.0f}초")

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            chunk.export(tmp.name, format="mp3")
            tmp_path = tmp.name

        try:
            params = dict(
                model=model,
                file=open(tmp_path, "rb"),
                language="ko",
                response_format="verbose_json",
            )
            if model == "whisper-1":
                params["timestamp_granularities"] = ["segment"]

            response = client.audio.transcriptions.create(**params)
            params["file"].close()

            if hasattr(response, "segments") and response.segments:
                for seg in response.segments:
                    all_segments.append({
                        "start": getattr(seg, "start", 0) + offset,
                        "end": getattr(seg, "end", 0) + offset,
                        "text": getattr(seg, "text", "").strip(),
                    })

            all_text.append(response.text)
            offset += chunk_duration
        finally:
            os.unlink(tmp_path)

    # 결과 저장
    combined_text = " ".join(all_text)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"모델: OpenAI {model} (분할 처리)\n")
        f.write(f"언어: ko\n")
        f.write(f"총 오디오 길이: {offset:.1f}초\n")
        f.write(f"청크 수: {len(chunks)}\n")
        f.write("=" * 60 + "\n\n")

        if all_segments:
            f.write("[타임스탬프별 텍스트]\n")
            f.write("-" * 60 + "\n")
            for seg in all_segments:
                ts = f"[{_fmt_time(seg['start'])} → {_fmt_time(seg['end'])}]"
                line = f"{ts} {seg['text']}"
                f.write(line + "\n")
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
        print("사용법: python openai_stt_youtube.py <유튜브URL> [--model <모델명>]")
        print()
        print("사용 가능한 모델:")
        for name, desc in MODELS.items():
            default = " (기본)" if name == DEFAULT_MODEL else ""
            print(f"  {name:30s} — {desc}{default}")
        print()
        print("환경변수 OPENAI_API_KEY 설정 필요")
        print()
        print("예시:")
        print("  python openai_stt_youtube.py https://youtu.be/xxxxx")
        print("  python openai_stt_youtube.py https://youtu.be/xxxxx --model whisper-1")
        sys.exit(1)

    url = sys.argv[1]

    selected_model = DEFAULT_MODEL
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            selected_model = sys.argv[idx + 1]

    script_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(script_dir, "downloads")
    os.makedirs(audio_dir, exist_ok=True)

    audio_path = download_audio(url, audio_dir)

    output_path = os.path.join(script_dir, "openai_youtube_transcript.txt")
    transcribe_with_openai(audio_path, output_path, model=selected_model)


if __name__ == "__main__":
    main()
