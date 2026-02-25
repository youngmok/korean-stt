"""
OpenAI 최신 모델 기반 한국어 음성 인식 (gpt-4o-transcribe)
사용법:
  python openai_stt.py <오디오파일경로>
  python openai_stt.py <오디오파일경로> --timestamps
  python openai_stt.py <오디오파일경로> --model whisper-1
"""

import sys
import os
import time
from openai import OpenAI

# 사용 가능한 STT 모델 (정확도 순)
MODELS = {
    "gpt-4o-transcribe": "GPT-4o Transcribe (최신, 최고 정확도, $0.006/분)",
    "gpt-4o-mini-transcribe": "GPT-4o Mini Transcribe (경량, 저비용, $0.003/분)",
    "whisper-1": "Whisper v2 (레거시, $0.006/분)",
}
DEFAULT_MODEL = "gpt-4o-transcribe"


def transcribe_file(file_path: str, model: str = DEFAULT_MODEL, timestamps: bool = False):
    """오디오 파일을 OpenAI API로 한국어 변환한다."""

    client = OpenAI()  # OPENAI_API_KEY 환경변수 사용

    file_size = os.path.getsize(file_path) / (1024 * 1024)
    print(f"[파일] {file_path} ({file_size:.1f}MB)")
    print(f"[모델] {model} — {MODELS.get(model, '')}")

    # OpenAI API 제한: 최대 25MB
    if file_size > 25:
        print("[경고] 파일이 25MB를 초과합니다. 분할 처리합니다.")
        return transcribe_large_file(client, file_path, model, timestamps)

    print("[음성 인식 중] ...")
    start = time.time()

    with open(file_path, "rb") as audio_file:
        if timestamps:
            # gpt-4o-transcribe 계열은 verbose_json 미지원 → json 사용
            resp_format = "verbose_json" if model == "whisper-1" else "json"
            params = dict(
                model=model,
                file=audio_file,
                language="ko",
                response_format=resp_format,
            )
            if model == "whisper-1":
                params["timestamp_granularities"] = ["segment"]

            response = client.audio.transcriptions.create(**params)
            elapsed = time.time() - start
            print(f"[처리 시간] {elapsed:.1f}초")

            if hasattr(response, "duration") and response.duration:
                print(f"[오디오 길이] {response.duration:.1f}초")
            print("-" * 60)

            # gpt-4o-transcribe는 logprobs 포함 세그먼트 반환
            if hasattr(response, "segments") and response.segments:
                for seg in response.segments:
                    start_t = getattr(seg, "start", 0)
                    end_t = getattr(seg, "end", 0)
                    text = getattr(seg, "text", "").strip()
                    ts = f"[{_fmt_time(start_t)} → {_fmt_time(end_t)}]"
                    print(f"  {ts} {text}")

            print("-" * 60)
            print(f"\n[전체 텍스트]\n{response.text}")
            return response.text
        else:
            response = client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                language="ko",
                response_format="text",
            )
            elapsed = time.time() - start
            print(f"[처리 시간] {elapsed:.1f}초")
            print(f"\n[결과]\n{response}")
            return response


def transcribe_large_file(client: OpenAI, file_path: str, model: str, timestamps: bool):
    """25MB 초과 파일을 분할하여 처리한다."""
    from pydub import AudioSegment

    print("[분할 처리] 10분 단위로 분할합니다.")
    audio = AudioSegment.from_file(file_path)
    chunk_ms = 10 * 60 * 1000  # 10분
    chunks = [audio[i:i + chunk_ms] for i in range(0, len(audio), chunk_ms)]

    full_text = []
    for i, chunk in enumerate(chunks):
        print(f"\n[청크 {i + 1}/{len(chunks)}] {len(chunk) / 1000:.0f}초")

        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            chunk.export(tmp.name, format="mp3")
            tmp_path = tmp.name

        try:
            with open(tmp_path, "rb") as f:
                response = client.audio.transcriptions.create(
                    model=model,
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
        print("사용법: python openai_stt.py <오디오파일경로> [옵션]")
        print()
        print("옵션:")
        print("  --timestamps        타임스탬프 포함 출력")
        print("  --model <모델명>    STT 모델 선택 (기본: gpt-4o-transcribe)")
        print()
        print("사용 가능한 모델:")
        for name, desc in MODELS.items():
            default = " (기본)" if name == DEFAULT_MODEL else ""
            print(f"  {name:30s} — {desc}{default}")
        print()
        print("환경변수 OPENAI_API_KEY 설정 필요")
        print()
        print("예시:")
        print("  python openai_stt.py recording.mp3")
        print("  python openai_stt.py recording.mp3 --timestamps")
        print("  python openai_stt.py recording.mp3 --model gpt-4o-mini-transcribe")
        sys.exit(1)

    file_path = sys.argv[1]
    use_timestamps = "--timestamps" in sys.argv

    selected_model = DEFAULT_MODEL
    if "--model" in sys.argv:
        idx = sys.argv.index("--model")
        if idx + 1 < len(sys.argv):
            selected_model = sys.argv[idx + 1]

    transcribe_file(file_path, model=selected_model, timestamps=use_timestamps)
