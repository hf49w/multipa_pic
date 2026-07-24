from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union


_SCORE_CACHE: Dict[str, Dict[str, Any]] = {}


def attach_manifest_path(row: Dict[str, Any], manifest_path: Union[str, Path]) -> Dict[str, Any]:
    row = dict(row)
    row["_manifest_path"] = str(Path(manifest_path).expanduser().resolve())
    return row


def resolve_relative_to_manifest(raw_path: str, manifest_path: Optional[Union[str, Path]]) -> Path:
    path = Path(os.path.expanduser(str(raw_path)))
    if path.is_absolute():
        return path
    if manifest_path is None:
        return path.resolve()
    manifest = Path(manifest_path).expanduser().resolve()
    for parent in [manifest.parent, *manifest.parents]:
        candidate = parent / path
        if candidate.exists():
            return candidate
    return (manifest.parent / path).resolve()


def _load_scores_json(path: Path) -> Dict[str, Any]:
    resolved = str(path.expanduser().resolve())
    if resolved not in _SCORE_CACHE:
        with open(resolved, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            data = {str(item.get("key")): item for item in data}
        _SCORE_CACHE[resolved] = data
    return _SCORE_CACHE[resolved]


def _normalize_phone_rows(word: Dict[str, Any]) -> List[Dict[str, Any]]:
    phones = word.get("phones", [])
    if not phones:
        return []
    if phones and isinstance(phones[0], dict):
        return [
            {
                "text": str(phone.get("text", "")).upper(),
                "accuracy": float(phone.get("accuracy", 0.0)),
                **(
                    {
                        "start_sec": float(phone["start_sec"]),
                        "end_sec": float(phone["end_sec"]),
                    }
                    if "start_sec" in phone and "end_sec" in phone
                    else {}
                ),
            }
            for phone in phones
        ]
    phone_scores = word.get("phones-accuracy", [])
    rows = []
    for index, phone in enumerate(phones):
        accuracy = phone_scores[index] if index < len(phone_scores) else 0.0
        rows.append({"text": str(phone).upper(), "accuracy": float(accuracy)})
    return rows


def _normalize_words(words: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normalized = []
    for word in words:
        phone_rows = _normalize_phone_rows(word)
        normalized.append(
            {
                "text": str(word.get("text", "")).upper(),
                "accuracy_internal": float(
                    word.get("accuracy_internal", word.get("accuracy", word.get("total", 0.0)))
                ),
                "total": float(word.get("total", 0.0)),
                "stress": float(word.get("stress", 0.0)) if word.get("stress", "") != "" else 0.0,
                "phones": phone_rows,
            }
        )
    return normalized


def speechocean_like_from_manifest_row(row: Dict[str, Any]) -> Dict[str, Any]:
    if "utterance" in row and "words" in row:
        return {
            "utterance": row["utterance"],
            "words": _normalize_words(row.get("words", [])),
            "text": str(row.get("text", "")),
        }

    xfyun = row.get("xfyun_ise")
    if not isinstance(xfyun, dict) or not xfyun.get("available", False):
        raise KeyError("manifest row has neither utterance/words nor available xfyun_ise scores")

    key = str(row.get("key") or Path(str(row.get("wav_path", ""))).stem)
    scores_path = resolve_relative_to_manifest(
        str(xfyun["scores_path"]),
        row.get("_manifest_path"),
    )
    scores = _load_scores_json(scores_path)
    item = scores[key]
    utterance = {
        "accuracy": float(item.get("accuracy", xfyun["summary_0_10"].get("accuracy", 0.0))),
        "completeness": float(
            item.get("completeness", xfyun["summary_0_10"].get("completeness", 0.0))
        ),
        "fluency": float(item.get("fluency", xfyun["summary_0_10"].get("fluency", 0.0))),
        "prosodic": float(item.get("prosodic", xfyun["summary_0_10"].get("prosodic", 0.0))),
        "total": float(item.get("total", xfyun["summary_0_10"].get("total", 0.0))),
    }
    return {
        "utterance": utterance,
        "words": _normalize_words(item.get("words", [])),
        "text": str(item.get("text", xfyun.get("text", row.get("annotation", "")))),
    }


def manifest_audio_filename(row: Dict[str, Any]) -> str:
    return str(
        row.get("wavfile")
        or row.get("wav_filename")
        or os.path.basename(str(row["wav_path"]))
    )
