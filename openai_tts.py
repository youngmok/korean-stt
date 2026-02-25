"""
OpenAI TTS API 기반 한국어 텍스트 → 음성 변환
사용법:
  python openai_tts.py "안녕하세요" output.mp3
  python openai_tts.py --file input.txt output.mp3
  python openai_tts.py "안녕하세요" output.mp3 --voice shimmer --model tts-1-hd
"""

import sys
import os
import time
import argparse
from openai import OpenAI

# 사용 가능한 음성 목록
VOICES = ["alloy", "ash", "ballad", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]
MODELS = ["gpt-4o-mini-tts", "tts-1", "tts-1-hd"]


def text_to_speech(
    text: str,
    output_path: str,
    voice: str = "nova",
    model: str = "gpt-4o-mini-tts",
    speed: float = 1.0,
):
    """텍스트를 음성 파일로 변환한다."""

    client = OpenAI()  # OPENAI_API_KEY 환경변수 사용

    print(f"[모델] {model}")
    print(f"[음성] {voice}")
    print(f"[속도] {speed}x")
    print(f"[텍스트] {text[:100]}{'...' if len(text) > 100 else ''}")
    print(f"[텍스트 길이] {len(text)}자")

    # OpenAI TTS 제한: 최대 4096자
    if len(text) > 4096:
        print("[경고] 텍스트가 4096자를 초과합니다. 분할 처리합니다.")
        return tts_large_text(client, text, output_path, voice, model, speed)

    print("[변환 중] OpenAI TTS API ...")
    start = time.time()

    response = client.audio.speech.create(
        model=model,
        voice=voice,
        input=text,
        speed=speed,
        response_format="mp3",
    )

    response.stream_to_file(output_path)

    elapsed = time.time() - start
    file_size = os.path.getsize(output_path) / 1024
    print(f"[완료] {output_path} ({file_size:.1f}KB, {elapsed:.1f}초)")
    return output_path


def tts_large_text(
    client: OpenAI,
    text: str,
    output_path: str,
    voice: str,
    model: str,
    speed: float,
):
    """4096자 초과 텍스트를 분할하여 처리한다."""
    from pydub import AudioSegment

    # 문장 단위로 분할 (마침표, 물음표, 느낌표 기준)
    chunks = _split_text(text, max_length=4000)
    print(f"[분할] {len(chunks)}개 청크")

    import tempfile
    audio_parts = []

    for i, chunk in enumerate(chunks):
        print(f"  [{i + 1}/{len(chunks)}] {len(chunk)}자: {chunk[:50]}...")

        response = client.audio.speech.create(
            model=model,
            voice=voice,
            input=chunk,
            speed=speed,
            response_format="mp3",
        )

        tmp_path = tempfile.mktemp(suffix=".mp3")
        response.stream_to_file(tmp_path)
        audio_parts.append(tmp_path)

    # 오디오 파일 합치기
    print("[합치기] 오디오 파일 병합 중...")
    combined = AudioSegment.empty()
    for part_path in audio_parts:
        combined += AudioSegment.from_mp3(part_path)
        os.unlink(part_path)

    combined.export(output_path, format="mp3")
    file_size = os.path.getsize(output_path) / 1024
    print(f"[완료] {output_path} ({file_size:.1f}KB)")
    return output_path


def _split_text(text: str, max_length: int = 4000) -> list[str]:
    """텍스트를 문장 단위로 분할한다."""
    import re
    sentences = re.split(r'(?<=[.?!。])\s*', text)

    chunks = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) > max_length:
            if current:
                chunks.append(current.strip())
            current = sentence
        else:
            current += " " + sentence if current else sentence

    if current:
        chunks.append(current.strip())

    return chunks


def list_voices():
    """사용 가능한 음성 목록을 출력한다."""
    print("사용 가능한 음성:")
    print("-" * 40)
    descriptions = {
        "alloy": "중성적, 균형 잡힌 톤",
        "ash": "차분하고 명확한 남성 음성",
        "ballad": "부드럽고 따뜻한 톤",
        "coral": "밝고 친근한 여성 음성",
        "echo": "깊고 울림 있는 남성 음성",
        "fable": "이야기하듯 자연스러운 톤",
        "nova": "젊고 활기찬 여성 음성 (한국어 추천)",
        "onyx": "깊고 권위 있는 남성 음성",
        "sage": "지적이고 차분한 톤",
        "shimmer": "밝고 또렷한 여성 음성",
    }
    for voice in VOICES:
        desc = descriptions.get(voice, "")
        print(f"  {voice:10s} — {desc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenAI TTS - 한국어 텍스트 → 음성 변환")
    parser.add_argument("text", nargs="?", help="변환할 텍스트 (또는 --file 사용)")
    parser.add_argument("output", nargs="?", default="output.mp3", help="출력 파일 경로 (기본: output.mp3)")
    parser.add_argument("--file", "-f", help="텍스트 파일 경로")
    parser.add_argument("--voice", "-v", default="nova", choices=VOICES, help="음성 선택 (기본: nova)")
    parser.add_argument("--model", "-m", default="gpt-4o-mini-tts", choices=MODELS, help="모델 선택 (기본: gpt-4o-mini-tts)")
    parser.add_argument("--speed", "-s", type=float, default=1.0, help="속도 (0.25~4.0, 기본: 1.0)")
    parser.add_argument("--list-voices", action="store_true", help="사용 가능한 음성 목록")

    args = parser.parse_args()

    if args.list_voices:
        list_voices()
        sys.exit(0)

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            text = f.read().strip()
    elif args.text:
        text = args.text
    else:
        parser.print_help()
        print("\n환경변수 OPENAI_API_KEY 설정 필요")
        print("\n예시:")
        print('  python openai_tts.py "안녕하세요" output.mp3')
        print('  python openai_tts.py --file input.txt output.mp3 --voice shimmer')
        print("  python openai_tts.py --list-voices")
        sys.exit(1)

    text_to_speech(text, args.output, voice=args.voice, model=args.model, speed=args.speed)
