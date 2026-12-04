"""RunPod Serverless 워커 — GPU에서 영상 분석을 실행한다.

배포: backend/Dockerfile.worker 로 이미지를 빌드해 RunPod Serverless 엔드포인트에 올린다
(RunPod 콘솔에서 GitHub 저장소를 연결하면 이 Dockerfile로 직접 빌드할 수 있다).
백엔드는 runpod_service가 작업을 제출하고, 상태를 조회할 때 완료된 결과를 가져가 DB에 저장한다.

입력 (job["input"])
  video_url   : 영상 URL (R2 공개 URL 등)
  config      : AnalysisConfig 필드 (팀 색, 보정, 공격 방향, quality 등)
  result_key  : 결과를 올릴 R2 객체 키 (예: results/12/<uuid>.json.gz). 워커에 R2 환경변수가 있을 때만 쓴다.
출력
  {"status": "done", "result_key": "...", "summary": {...}}          — R2에 올린 경우 (권장, 큰 결과도 안전)
  {"status": "done", "result_gz": <gzip+base64 JSON>}                — R2가 없을 때(작은 결과만)
  {"status": "failed", "error": "..."}

워커 환경변수: R2_ENDPOINT, R2_ACCESS_KEY_ID, R2_SECRET_ACCESS_KEY, R2_BUCKET (결과 업로드용)
"""

import gzip
import json
import logging
import os
import tempfile

import requests
import runpod

from app.vision.pipeline import AnalysisConfig, analyze_video, json_default, pack_result

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("worker")


def _download(url: str, dest: str) -> None:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                f.write(chunk)


def _r2_client():
    keys = ("R2_ENDPOINT", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY")
    if not all(os.environ.get(k) for k in keys):
        return None
    import boto3
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"], region_name="auto",
                        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
                        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"])


def _summary(result) -> dict:
    meta = result.get("meta") or {}
    return {"players": len(result.get("players", [])), "events": len(result.get("events", [])),
            "ball_detected_pct": meta.get("ball_detected_pct"), "duration_s": meta.get("duration_s")}


def train_ball_job(job, inp) -> dict:
    """공 모델 추가 학습: R2의 prefix/ball_dataset.zip으로 학습하고 best.onnx·best.pt·metrics.json을 prefix에 올린다."""
    s3 = _r2_client()
    if s3 is None:
        return {"status": "failed", "error": "워커에 R2 설정이 없습니다"}
    prefix = inp.get("prefix") or ""
    if not prefix.startswith("balltrain/") or ".." in prefix:
        return {"status": "failed", "error": "학습 데이터 위치가 올바르지 않습니다"}
    bucket = os.environ.get("R2_BUCKET", "soccer-videos")
    work = tempfile.mkdtemp(prefix="balltrain_")
    try:
        runpod.serverless.progress_update(job, {"percent": 2, "message": "학습 데이터 받는 중"})
        data_zip = os.path.join(work, "ball_dataset.zip")
        s3.download_file(bucket, prefix + "ball_dataset.zip", data_zip)
        base = None
        base_key = inp.get("base_key") or ""
        if base_key:   # 이어서 학습할 모델 (우리 R2 balltrain/ 아래의 .pt만)
            if not base_key.startswith("balltrain/") or ".." in base_key or not base_key.endswith(".pt"):
                return {"status": "failed", "error": "출발 모델 위치가 올바르지 않습니다"}
            base = os.path.join(work, "base.pt")
            s3.download_file(bucket, base_key, base)
        from train_ball import train
        runpod.serverless.progress_update(job, {"percent": 5, "message": "공 모델 학습 중"})
        out = train(data_zip, work, epochs=int(inp.get("epochs", 60)), batch=int(inp.get("batch", 8)),
                    imgsz=int(inp.get("imgsz", 1280)), mosaic=float(inp.get("mosaic", 0.3)),
                    patience=int(inp.get("patience", 15)), base=base, lr0=float(inp.get("lr0", 0.002)),
                    cos_lr=bool(inp.get("cos_lr", False)), scale=float(inp.get("scale", 0.2)))
        s3.upload_file(out["pt"], bucket, prefix + "best.pt")   # 변환이 실패해도 학습 결과는 남긴다
        if out.get("onnx"):
            s3.upload_file(out["onnx"], bucket, prefix + "best.onnx")
        metrics = {k: v for k, v in out.items() if k not in ("onnx", "pt")}
        s3.put_object(Bucket=bucket, Key=prefix + "metrics.json", Body=json.dumps(metrics).encode(),
                      ContentType="application/json")
        return {"status": "done", "prefix": prefix, "metrics": metrics}
    except Exception as e:
        logger.exception("공 모델 학습 실패")
        return {"status": "failed", "error": str(e)}


def ball_overrides(inp: dict, fetch=None) -> dict:
    """이 작업에만 쓸 공 모델·기준값을 환경변수로 건다. 돌려주는 값은 되돌릴 원래 값({이름: 값 또는 None}).

    시험용: 새 공 모델을 운영 이미지에 넣기 전에 같은 영상으로 비교 분석하기 위한 것. 지정하지 않으면 아무것도 바꾸지 않는다.
      ball_model_key : R2 balltrain/ 아래의 .onnx (fetch(key) → 로컬 경로)
      ball_conf_new  : 새 궤적을 시작할 최소 신뢰도 (YOLO_BALL_CONF_NEW)
      dump_ball_debug: true면 공 후보·선수 발 위치를 result_key 옆(.ball_debug.json.gz)에 따로 저장
    """
    new = {}
    key = inp.get("ball_model_key") or ""
    if key:
        if not key.startswith("balltrain/") or ".." in key or not key.endswith(".onnx"):
            raise ValueError("공 모델 위치가 올바르지 않습니다")
        new["YOLO_BALL_MODEL"] = fetch(key)
    if inp.get("dump_ball_debug"):
        new["BALL_DEBUG_DUMP"] = "1"     # 공 후보·선수 발 위치를 결과와 따로 저장 (GPU 없이 공 고르기 규칙 시험용)
    if inp.get("ball_conf_new") is not None:
        v = float(inp["ball_conf_new"])
        if not 0.05 <= v <= 0.9:
            raise ValueError("공 기준값이 범위를 벗어났습니다")
        new["YOLO_BALL_CONF_NEW"] = str(v)
    old = {k: os.environ.get(k) for k in new}
    os.environ.update(new)
    return old


def restore_env(old: dict) -> None:
    for k, v in old.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def _fetch_ball_model(key: str) -> str:
    s3 = _r2_client()
    if s3 is None:
        raise ValueError("워커에 R2 설정이 없습니다")
    fd, dest = tempfile.mkstemp(suffix=".onnx")
    os.close(fd)
    s3.download_file(os.environ.get("R2_BUCKET", "soccer-videos"), key, dest)
    return dest


def handler(job):
    inp = job.get("input") or {}
    if inp.get("mode") == "train_ball":
        return train_ball_job(job, inp)
    url = inp.get("video_url")
    if not url:
        return {"status": "failed", "error": "video_url이 없습니다"}
    try:
        old_env = ball_overrides(inp, _fetch_ball_model)
    except Exception as e:  # noqa: BLE001 — 잘못된 시험 설정은 분석을 시작하지 않는다
        return {"status": "failed", "error": str(e)}
    try:
        return _analyze_job(job, inp, url)
    finally:
        restore_env(old_env)   # 워커가 다음 작업에 재사용될 때 운영 설정으로 돌아가야 한다


def _analyze_job(job, inp, url):
    cfg = AnalysisConfig.from_dict(inp.get("config") or {})

    def progress(pct: float, msg: str):
        try:
            runpod.serverless.progress_update(job, {"percent": round(pct, 1), "message": msg})
        except Exception:  # 진행률 보고 실패는 분석을 막지 않는다
            pass

    fd, path = tempfile.mkstemp(suffix=os.path.splitext(url.split("?")[0])[1] or ".mp4")
    os.close(fd)
    try:
        progress(1, "영상 내려받는 중")
        _download(url, path)
        result = analyze_video(path, cfg, progress=progress)
        debug = result.pop("_ball_debug", None)
        logger.info("분석 완료: 선수 %d명, 이벤트 %d개", len(result["players"]), len(result["events"]))
        key = inp.get("result_key")
        s3 = _r2_client()
        if key and s3 is not None:
            progress(99, "결과 저장 중")
            body = gzip.compress(json.dumps(result, ensure_ascii=False, default=json_default).encode(), 6)
            s3.put_object(Bucket=os.environ.get("R2_BUCKET", "soccer-videos"), Key=key, Body=body,
                          ContentType="application/json", ContentEncoding="gzip")
            if debug is not None:
                s3.put_object(Bucket=os.environ.get("R2_BUCKET", "soccer-videos"),
                              Key=key.replace(".json.gz", "") + ".ball_debug.json.gz",
                              Body=gzip.compress(json.dumps(debug).encode(), 6),
                              ContentType="application/json", ContentEncoding="gzip")
            return {"status": "done", "result_key": key, "summary": _summary(result)}
        return {"status": "done", "result_gz": pack_result(result), "summary": _summary(result)}
    except Exception as e:
        logger.exception("분석 실패")
        return {"status": "failed", "error": str(e)}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
