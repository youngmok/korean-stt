"""
OpenAI Whisper API로 YouTube 영상 음성 인식
사용법: python openai_stt_youtube.py <유튜브URL>
"""

import sys
import os
import time
import glob
from openai import OpenAI


def download_audio(url: str, output_dir: str) -> str:
    """YouTube 영상에서 오디오를 다운로드한다."""
    import yt_dlp
    import shutil

    output_path = os.path.join(output_dir, "audio")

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


def transcribe_with_openai(file_path: str, output_path: str):
    """OpenAI Whisper API로 음성을 인식한다."""
    client = OpenAI()
    file_size_mb = os.path.getsize(file_path) / (1024 * 1024)

    # 25MB 초과 시 분할 처리
    if file_size_mb > 25:
        print(f"[분할 필요] 파일 크기 {file_size_mb:.1f}MB > 25MB 제한")
        return transcribe_chunks(client, file_path, output_path)

    print(f"[음성 인식 중] OpenAI Whisper API ({file_size_mb:.1f}MB)")
    start = time.time()

    with open(file_path, "rb") as f:
        response = client.audio.transcriptions.create(
            model="whisper-1",
            file=f,
            language="ko",
            response_format="verbose_json",
            timestamp_granularities=["segment"],
        )

    elapsed = time.time() - start
    print(f"[처리 시간] {elapsed:.1f}초")
    print(f"[오디오 길이] {response.duration:.1f}초")

    # 결과 저장
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"모델: OpenAI Whisper API (whisper-1)\n")
        f.write(f"언어: ko\n")
        f.write(f"오디오 길이: {response.duration:.1f}초\n")
        f.write(f"처리 시간: {elapsed:.1f}초\n")
        f.write("=" * 60 + "\n\n")

        f.write("[타임스탬프별 텍스트]\n")
        f.write("-" * 60 + "\n")
        for seg in response.segments:
            ts = f"[{_fmt_time(seg['start'])} → {_fmt_time(seg['end'])}]"
            line = f"{ts} {seg['text'].strip()}"
            f.write(line + "\n")
            print(f"  {line}")
        f.write("-" * 60 + "\n\n")

        f.write("[전체 텍스트]\n")
        f.write(response.text + "\n")

    print(f"\n[저장 완료] {output_path}")
    return response.text


def transcribe_chunks(client: OpenAI, file_path: str, output_path: str):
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
            with open(tmp_path, "rb") as f:
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="ko",
                    response_format="verbose_json",
                    timestamp_granularities=["segment"],
                )

            for seg in response.segments:
                adjusted_seg = {
                    "start": seg["start"] + offset,
                    "end": seg["end"] + offset,
                    "text": seg["text"],
                }
                all_segments.append(adjusted_seg)

            all_text.append(response.text)
            offset += chunk_duration
        finally:
            os.unlink(tmp_path)

    # 결과 저장
    combined_text = " ".join(all_text)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("=" * 60 + "\n")
        f.write(f"모델: OpenAI Whisper API (whisper-1) - 분할 처리\n")
        f.write(f"언어: ko\n")
        f.write(f"총 오디오 길이: {offset:.1f}초\n")
        f.write(f"청크 수: {len(chunks)}\n")
        f.write("=" * 60 + "\n\n")

        f.write("[타임스탬프별 텍스트]\n")
        f.write("-" * 60 + "\n")
        for seg in all_segments:
            ts = f"[{_fmt_time(seg['start'])} → {_fmt_time(seg['end'])}]"
            line = f"{ts} {seg['text'].strip()}"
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
        print("사용법: python openai_stt_youtube.py <유튜브URL>")
        print()
        print("환경변수 OPENAI_API_KEY 설정 필요")
        print()
        print("예시:")
        print("  python openai_stt_youtube.py https://youtu.be/xxxxx")
        sys.exit(1)

    url = sys.argv[1]
    script_dir = os.path.dirname(os.path.abspath(__file__))
    audio_dir = os.path.join(script_dir, "downloads")
    os.makedirs(audio_dir, exist_ok=True)

    audio_path = download_audio(url, audio_dir)

    output_path = os.path.join(script_dir, "openai_youtube_transcript.txt")
    transcribe_with_openai(audio_path, output_path)


if __name__ == "__main__":
    main()
