"""
OpenAI Whisper API 기반 한국어 음성 인식
사용법:
  python openai_stt.py <오디오파일경로>
  python openai_stt.py <오디오파일경로> --timestamps
"""

import sys
import os
import time
from openai import OpenAI


def transcribe_file(file_path: str, timestamps: bool = False):
    """오디오 파일을 OpenAI Whisper API로 한국어 변환한다."""

    client = OpenAI()  # OPENAI_API_KEY 환경변수 사용

    file_size = os.path.getsize(file_path) / (1024 * 1024)
    print(f"[파일] {file_path} ({file_size:.1f}MB)")

    # OpenAI Whisper API 제한: 최대 25MB
    if file_size > 25:
        print("[경고] 파일이 25MB를 초과합니다. 분할 처리합니다.")
        return transcribe_large_file(client, file_path, timestamps)

    print("[음성 인식 중] OpenAI Whisper API ...")
    start = time.time()

    with open(file_path, "rb") as audio_file:
        if timestamps:
            # 타임스탬프 포함 (verbose_json)
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="ko",
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
            elapsed = time.time() - start
            print(f"[처리 시간] {elapsed:.1f}초")
            print(f"[오디오 길이] {response.duration:.1f}초")
            print("-" * 60)

            for seg in response.segments:
                ts = f"[{_fmt_time(seg['start'])} → {_fmt_time(seg['end'])}]"
                print(f"  {ts} {seg['text'].strip()}")

            print("-" * 60)
            print(f"\n[전체 텍스트]\n{response.text}")
            return response.text
        else:
            # 텍스트만 반환
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                language="ko",
                response_format="text",
            )
            elapsed = time.time() - start
            print(f"[처리 시간] {elapsed:.1f}초")
            print(f"\n[결과]\n{response}")
            return response


def transcribe_large_file(client: OpenAI, file_path: str, timestamps: bool):
    """25MB 초과 파일을 분할하여 처리한다."""
    from pydub import AudioSegment

    print("[분할 처리] 10분 단위로 분할합니다.")
    audio = AudioSegment.from_file(file_path)
    chunk_ms = 10 * 60 * 1000  # 10분
    chunks = [audio[i:i + chunk_ms] for i in range(0, len(audio), chunk_ms)]

    full_text = []
    for i, chunk in enumerate(chunks):
        print(f"\n[청크 {i + 1}/{len(chunks)}] {len(chunk) / 1000:.0f}초")

        # 임시 파일로 저장
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            chunk.export(tmp.name, format="mp3")
            tmp_path = tmp.name

        try:
            with open(tmp_path, "rb") as f:
                response = client.audio.transcriptions.create(
                    model="whisper-1",
                    file=f,
                    language="ko",
                    response_format="text",
                )
            print(f"  {response[:100]}...")
            full_text.append(response)
        finally:
            os.unlink(tmp_path)

    combined = " ".join(full_text)
    print("\n" + "=" * 60)
    print("[전체 텍스트]")
    print(combined)
    return combined


def _fmt_time(seconds: float) -> str:
    """초를 MM:SS 형식으로 변환한다."""
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("사용법: python openai_stt.py <오디오파일경로> [--timestamps]")
        print()
        print("환경변수 OPENAI_API_KEY 설정 필요")
        print()
        print("예시:")
        print("  python openai_stt.py recording.mp3")
        print("  python openai_stt.py recording.mp3 --timestamps")
        sys.exit(1)

    file_path = sys.argv[1]
    use_timestamps = "--timestamps" in sys.argv
    transcribe_file(file_path, timestamps=use_timestamps)
