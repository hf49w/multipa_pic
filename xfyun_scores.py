from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


XFYUN_POSITION_SECONDS = 0.01


def clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def scale_0_5_to_0_10(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    return float(value) * 2.0


def gwpp_to_phone_accuracy(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    return clip(2.0 + float(value) / 5.0, 0.0, 2.0)


def _attr(element: ET.Element, name: str, default: str = "") -> str:
    return element.attrib.get(name, default)


def _find_first(root: ET.Element, tag_name: str) -> ET.Element | None:
    for element in root.iter():
        if element.tag.split("}")[-1] == tag_name:
            return element
    return None


def _position_seconds(value: Any) -> float:
    if value is None or value == "":
        return 0.0
    return float(value) * XFYUN_POSITION_SECONDS


def parse_xfyun_xml(xml_path: str | Path, fallback_text: str = "") -> Dict[str, Any]:
    root = ET.parse(xml_path).getroot()
    chapter = _find_first(root, "read_chapter")
    sentence = _find_first(root, "sentence")
    if chapter is None or sentence is None:
        raise RuntimeError(f"Missing read_chapter/sentence nodes in {xml_path}")

    words: List[Dict[str, Any]] = []
    for word_element in sentence:
        if word_element.tag.split("}")[-1] != "word":
            continue
        text = " ".join(_attr(word_element, "content").strip().upper().split())
        phone_elements = [
            element
            for element in word_element.iter()
            if element.tag.split("}")[-1] == "phone"
        ]
        if text == "SIL" and not phone_elements:
            continue
        phone_rows = [
            {
                "text": " ".join(_attr(element, "content").strip().upper().split()),
                "accuracy": gwpp_to_phone_accuracy(_attr(element, "gwpp")),
                "start_sec": _position_seconds(_attr(element, "beg_pos")),
                "end_sec": _position_seconds(_attr(element, "end_pos")),
            }
            for element in phone_elements
        ]
        if phone_rows:
            word_accuracy = (
                sum(phone["accuracy"] for phone in phone_rows) / len(phone_rows) * 5.0
            )
        else:
            word_accuracy = scale_0_5_to_0_10(_attr(word_element, "total_score"))
        words.append(
            {
                "text": text,
                "accuracy_internal": word_accuracy,
                "total": scale_0_5_to_0_10(_attr(word_element, "total_score")),
                "start_sec": _position_seconds(_attr(word_element, "beg_pos")),
                "end_sec": _position_seconds(_attr(word_element, "end_pos")),
                "phones": phone_rows,
            }
        )

    return {
        "utterance": {
            "accuracy": scale_0_5_to_0_10(_attr(chapter, "accuracy_score")),
            "completeness": scale_0_5_to_0_10(_attr(chapter, "integrity_score")),
            "fluency": scale_0_5_to_0_10(_attr(chapter, "fluency_score")),
            "prosodic": scale_0_5_to_0_10(_attr(chapter, "standard_score")),
            "total": scale_0_5_to_0_10(_attr(chapter, "total_score")),
        },
        "text": " ".join(
            (_attr(chapter, "content") or fallback_text).strip().upper().split()
        ),
        "words": words,
    }


def flatten_phone_rows(words: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        dict(phone)
        for word in words
        for phone in word.get("phones", [])
    ]


def align_phone_scores_by_time(
    target_phones: Sequence[Sequence[Any]],
    reference_phones: Sequence[Dict[str, Any]],
) -> Tuple[List[float], List[bool]]:
    if reference_phones and (
        "start_sec" not in reference_phones[0] or "end_sec" not in reference_phones[0]
    ):
        scores = []
        mask = []
        for index, _ in enumerate(target_phones):
            if index < len(reference_phones):
                scores.append(float(reference_phones[index].get("accuracy", 0.0)))
                mask.append(True)
            else:
                scores.append(0.0)
                mask.append(False)
        return scores, mask

    scores: List[float] = []
    mask: List[bool] = []
    for target_phone in target_phones:
        start = float(target_phone[0])
        end = float(target_phone[1])
        weighted_score = 0.0
        overlap_total = 0.0
        for reference_phone in reference_phones:
            ref_start = float(reference_phone["start_sec"])
            ref_end = float(reference_phone["end_sec"])
            overlap = max(0.0, min(end, ref_end) - max(start, ref_start))
            if overlap <= 0.0:
                continue
            weighted_score += overlap * float(reference_phone["accuracy"])
            overlap_total += overlap
        if overlap_total > 0.0:
            scores.append(weighted_score / overlap_total)
            mask.append(True)
        else:
            scores.append(0.0)
            mask.append(False)
    return scores, mask


def completeness_from_alignment(
    aligned_words: Sequence[Sequence[Any]],
    duration_threshold: float = 0.07,
    output_scale: float = 10.0,
) -> float:
    if len(aligned_words) == 0:
        return 0.0
    complete = sum(
        float(word[1]) - float(word[0]) > duration_threshold
        for word in aligned_words
    )
    return complete / len(aligned_words) * output_scale
