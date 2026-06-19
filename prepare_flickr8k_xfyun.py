from __future__ import annotations

import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List

from xfyun_scores import parse_xfyun_xml


WAV_NAME_RE = re.compile(r"^(?P<image_id>.+)_(?P<caption_index>\d+)$")
WINDOWS_DRIVE_RE = re.compile(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$")


def resolve_path(raw_path: str) -> Path:
    text = os.path.expandvars(os.path.expanduser(str(raw_path).strip()))
    match = WINDOWS_DRIVE_RE.match(text)
    if os.name != "nt" and match:
        text = f"/mnt/{match.group('drive').lower()}/{match.group('rest').replace(chr(92), '/')}"
    return Path(os.path.abspath(text))


def read_metadata(path: Path) -> Iterable[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        yield from csv.DictReader(handle)


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def build_rows(args: argparse.Namespace) -> Iterable[Dict[str, Any]]:
    score_root = resolve_path(args.score_root)
    audio_root = resolve_path(args.audio_root)
    image_root = resolve_path(args.image_root)
    metadata_path = score_root / "metadata.csv"
    for index, metadata in enumerate(read_metadata(metadata_path)):
        if args.limit > 0 and index >= args.limit:
            break
        key = str(metadata.get("key") or "").strip()
        if not key:
            continue
        xml_path = score_root / "xml" / f"{key}.xml"
        wav_path = audio_root / f"{key}.wav"
        match = WAV_NAME_RE.match(key)
        image_id = (
            str(metadata.get("image_id") or "").strip()
            or (match.group("image_id") if match else "")
        )
        image_path = image_root / f"{image_id}.jpg"
        if not xml_path.is_file() or not wav_path.is_file() or not image_path.is_file():
            continue
        score_row = parse_xfyun_xml(
            xml_path,
            fallback_text=str(metadata.get("annotation") or ""),
        )
        yield {
            "key": key,
            "wavfile": wav_path.name,
            "wav_path": str(wav_path),
            "image_id": image_id,
            "image_path": str(image_path),
            "caption_index": int(
                metadata.get("caption_index")
                or (match.group("caption_index") if match else 0)
            ),
            **score_row,
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build MultiPA Flickr8k manifests from raw iFlytek ISE XML."
    )
    parser.add_argument(
        "--score-root",
        default=r"D:\研究生\数据集\flickr_audio\_xfyun_ise_flickr8k",
    )
    parser.add_argument(
        "--audio-root",
        default=r"D:\研究生\数据集\flickr_audio\flickr_audio\wavs",
    )
    parser.add_argument(
        "--image-root",
        default=r"D:\研究生\数据集\Images",
    )
    parser.add_argument(
        "--output-jsonl",
        default=r"D:\研究生\数据集\flickr_audio\_xfyun_ise_flickr8k\multipa_manifest.jsonl",
    )
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    score_root = resolve_path(args.score_root)
    for required in (
        score_root / "metadata.csv",
        score_root / "xml",
        resolve_path(args.audio_root),
        resolve_path(args.image_root),
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    output_path = resolve_path(args.output_jsonl)
    count = write_jsonl(output_path, build_rows(args))
    print(f"[DONE] rows={count} manifest={output_path}")


if __name__ == "__main__":
    main()
