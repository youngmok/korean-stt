"""
REST API 기반 한국어 음성 인식 서버 (faster-whisper + large-v3)
사용법: python stt_server.py
API:  POST /transcribe (multipart/form-data, file 필드)
"""

import io
import time
import tempfile
import os
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import parse_qs
import json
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

HOST = "0.0.0.0"
PORT = 8090

# 전역 모델 (서버 시작 시 1회 로딩)
model = None


def load_model(model_size: str = "large-v3"):
    """모델을 로딩한다."""
    global model
    print(f"[모델 로딩 중] {model_size} ...")
    start = time.time()

    try:
        model = WhisperModel(model_size, device="cuda", compute_type="float16")
        print("[장치] CUDA (GPU)")
    except Exception:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        print("[장치] CPU (int8 양자화)")

    print(f"[모델 로딩 완료] {time.time() - start:.1f}초")


def transcribe(audio_bytes: bytes, language: str = "ko") -> dict:
    """오디오 바이트를 텍스트로 변환한다."""
    # 임시 파일에 저장 (faster-whisper는 파일 경로 또는 ndarray 입력)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        start = time.time()
        segments, info = model.transcribe(
            tmp_path,
            language=language,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
        )

        results = []
        full_text = []
        for seg in segments:
            results.append({
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip(),
            })
            full_text.append(seg.text.strip())

        elapsed = time.time() - start

        return {
            "success": True,
            "language": info.language,
            "language_probability": round(info.language_probability, 4),
            "duration": round(info.duration, 2),
            "processing_time": round(elapsed, 2),
            "speed_ratio": round(info.duration / elapsed, 1) if elapsed > 0 else 0,
            "text": " ".join(full_text),
            "segments": results,
        }
    finally:
        os.unlink(tmp_path)


class STTHandler(BaseHTTPRequestHandler):
    """HTTP 요청 핸들러"""

    def do_GET(self):
        """상태 확인 엔드포인트"""
        if self.path == "/health":
            self._send_json(200, {"status": "ok", "model": "large-v3"})
        else:
            self._send_json(200, {
                "message": "한국어 음성 인식 서버",
                "endpoints": {
                    "POST /transcribe": "오디오 파일 업로드 (multipart/form-data)",
                    "GET /health": "서버 상태 확인",
                },
                "example": 'curl -X POST -F "file=@audio.wav" http://localhost:8090/transcribe',
            })

    def do_POST(self):
        """음성 인식 엔드포인트"""
        if self.path != "/transcribe":
            self._send_json(404, {"error": "Not Found"})
            return

        content_type = self.headers.get("Content-Type", "")
        content_length = int(self.headers.get("Content-Length", 0))

        if content_length == 0:
            self._send_json(400, {"error": "파일이 비어있습니다."})
            return

        if content_length > 100 * 1024 * 1024:  # 100MB 제한
            self._send_json(413, {"error": "파일이 너무 큽니다. (최대 100MB)"})
            return

        body = self.rfile.read(content_length)

        # multipart/form-data 파싱
        if "multipart/form-data" in content_type:
            audio_bytes = self._parse_multipart(body, content_type)
        else:
            # raw 바이너리로 전송된 경우
            audio_bytes = body

        if not audio_bytes:
            self._send_json(400, {"error": "오디오 데이터를 찾을 수 없습니다."})
            return

        print(f"[요청] {len(audio_bytes):,} bytes")

        try:
            result = transcribe(audio_bytes)
            print(f"[결과] {result['text'][:80]}...")
            self._send_json(200, result)
        except Exception as e:
            print(f"[오류] {e}")
            self._send_json(500, {"error": str(e)})

    def _parse_multipart(self, body: bytes, content_type: str) -> bytes | None:
        """multipart/form-data에서 파일 데이터를 추출한다."""
        boundary = content_type.split("boundary=")[-1].encode()
        parts = body.split(b"--" + boundary)

        for part in parts:
            if b"filename=" in part:
                # 헤더와 본문을 분리
                header_end = part.find(b"\r\n\r\n")
                if header_end != -1:
                    return part[header_end + 4:].rstrip(b"\r\n--")
        return None

    def _send_json(self, status: int, data: dict):
        """JSON 응답을 전송한다."""
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8"))

    def log_message(self, format, *args):
        """기본 로그를 간소화한다."""
        pass


def main():
    load_model("large-v3")

    server = HTTPServer((HOST, PORT), STTHandler)
    print(f"[서버 시작] http://{HOST}:{PORT}")
    print(f"[사용법] curl -X POST -F \"file=@audio.wav\" http://localhost:{PORT}/transcribe")
    print("=" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[종료] 서버를 종료합니다.")
        server.server_close()


if __name__ == "__main__":
    main()
