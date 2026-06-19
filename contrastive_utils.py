from __future__ import annotations

import re
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from Levenshtein import ratio

from utils_assessment import (
    cmudict_dict,
    get_phone_features_from_wordlist,
    get_roberta_word_embed,
)


WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)?$")


def normalize_candidate_word(word: str) -> str:
    return str(word).strip().lower()


def phoneme_edit_distance(left: Sequence[str], right: Sequence[str]) -> int:
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for left_index, left_phone in enumerate(left, start=1):
        current = [left_index]
        for right_index, right_phone in enumerate(right, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[right_index] + 1,
                    previous[right_index - 1] + (left_phone != right_phone),
                )
            )
        previous = current
    return previous[-1]


class PhoneticNeighborIndex:
    def __init__(self, pronunciations: Optional[Dict[str, Sequence[str]]] = None):
        self.pronunciations = pronunciations or cmudict_dict
        self.by_phone_count: Dict[int, List[Tuple[str, Tuple[str, ...]]]] = defaultdict(list)
        for word, phones in self.pronunciations.items():
            normalized = normalize_candidate_word(word)
            if not WORD_RE.match(normalized) or not phones:
                continue
            phone_tuple = tuple(phones)
            self.by_phone_count[len(phone_tuple)].append((normalized, phone_tuple))

    def neighbors(
        self,
        word: str,
        limit: int = 2,
        max_distance: int = 2,
        excluded: Iterable[str] = (),
    ) -> List[str]:
        normalized = normalize_candidate_word(word)
        target_phones = self.pronunciations.get(normalized)
        if not target_phones or limit <= 0:
            return []

        excluded_words = {normalize_candidate_word(item) for item in excluded}
        excluded_words.add(normalized)
        ranked: List[Tuple[int, int, str]] = []
        min_length = max(1, len(target_phones) - max_distance)
        max_length = len(target_phones) + max_distance
        for phone_count in range(min_length, max_length + 1):
            for candidate, candidate_phones in self.by_phone_count.get(phone_count, ()):
                if candidate in excluded_words:
                    continue
                distance = phoneme_edit_distance(target_phones, candidate_phones)
                if distance <= max_distance:
                    ranked.append(
                        (
                            distance,
                            abs(len(candidate) - len(normalized)),
                            candidate,
                        )
                    )
        ranked.sort()
        output: List[str] = []
        seen = set()
        for _, _, candidate in ranked:
            if candidate in seen:
                continue
            seen.add(candidate)
            output.append(candidate)
            if len(output) >= limit:
                break
        return output


def select_aligned_asr_word(aligned_words: Sequence[str]) -> Optional[str]:
    normalized = [
        normalize_candidate_word(word)
        for word in aligned_words
        if WORD_RE.match(normalize_candidate_word(word))
    ]
    if len(normalized) != 1:
        return None
    return normalized[0]


def build_competitor_specs(
    target_words: Sequence[str],
    aligned_asr_words: Sequence[Sequence[str]],
    neighbor_index: PhoneticNeighborIndex,
    max_competitors_per_word: int = 3,
    num_dictionary_neighbors: int = 2,
    max_phoneme_distance: int = 2,
) -> List[Dict[str, Any]]:
    specs: List[Dict[str, Any]] = []
    for target_index, target_word in enumerate(target_words):
        target = normalize_candidate_word(target_word)
        if not WORD_RE.match(target):
            continue

        selected: List[Tuple[str, str, bool]] = []
        asr_word = select_aligned_asr_word(aligned_asr_words[target_index])
        if asr_word and asr_word != target:
            selected.append((asr_word, "asr", True))

        dictionary_words = neighbor_index.neighbors(
            target,
            limit=num_dictionary_neighbors,
            max_distance=max_phoneme_distance,
            excluded=[word for word, _, _ in selected],
        )
        selected.extend((word, "dictionary", False) for word in dictionary_words)

        for competitor_word, source, is_asr in selected[:max_competitors_per_word]:
            specs.append(
                {
                    "target_index": target_index,
                    "target_word": target,
                    "competitor_word": competitor_word,
                    "source": source,
                    "is_asr": is_asr,
                }
            )
    return specs


def build_competitor_feature_rows(
    specs: Sequence[Dict[str, Any]],
    aligned_asr_words: Sequence[Sequence[str]],
    features_w: np.ndarray,
    word_model: Any,
) -> Dict[str, Any]:
    if not specs:
        return empty_competitor_features()

    embeddings = []
    word_features = []
    phonevectors = []
    target_indices = []
    is_asr = []
    words = []
    sources = []

    for spec in specs:
        target_index = int(spec["target_index"])
        competitor_word = str(spec["competitor_word"])
        asr_words = list(aligned_asr_words[target_index])
        phone_distance, phonevector, phone_count = get_phone_features_from_wordlist(
            [[competitor_word]],
            [asr_words],
        )

        candidate_features_w = np.asarray(features_w[target_index]).copy()
        candidate_features_w[0] = ratio(competitor_word, " ".join(asr_words)) * 10
        candidate_features_w[6] = phone_distance[0, 0]
        candidate_features_w[7] = phone_count[0, 0]

        competitor_embedding = get_roberta_word_embed(
            [[competitor_word]],
            1,
            word_model,
        )[0]
        embeddings.append(competitor_embedding)
        word_features.append(candidate_features_w)
        phonevectors.append(phonevector[0])
        target_indices.append(target_index)
        is_asr.append(bool(spec["is_asr"]))
        words.append(competitor_word)
        sources.append(str(spec["source"]))

    return {
        "target_indices": torch.tensor(target_indices, dtype=torch.long),
        "word_embed": torch.tensor(np.asarray(embeddings), dtype=torch.float32),
        "features_w": torch.tensor(np.asarray(word_features), dtype=torch.float32),
        "phonevector": torch.tensor(np.asarray(phonevectors), dtype=torch.float32),
        "is_asr": torch.tensor(is_asr, dtype=torch.bool),
        "visual_word_score": torch.zeros(len(specs), dtype=torch.float32),
        "clip_text_embedding": torch.empty((len(specs), 0), dtype=torch.float32),
        "words": words,
        "sources": sources,
    }


def empty_competitor_features() -> Dict[str, Any]:
    return {
        "target_indices": torch.empty(0, dtype=torch.long),
        "word_embed": torch.empty((0, 768), dtype=torch.float32),
        "features_w": torch.empty((0, 10), dtype=torch.float32),
        "phonevector": torch.empty((0, 142), dtype=torch.float32),
        "is_asr": torch.empty(0, dtype=torch.bool),
        "visual_word_score": torch.empty(0, dtype=torch.float32),
        "clip_text_embedding": torch.empty((0, 0), dtype=torch.float32),
        "words": [],
        "sources": [],
    }


def aggregate_competitor_diagnostics(
    target_words: Sequence[str],
    target_scores: Sequence[float],
    competitor_features: Dict[str, Any],
    competitor_scores: Sequence[float],
    t_good: float = 8.0,
    margin: float = 1.0,
) -> Dict[str, Any]:
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    target_indices = competitor_features["target_indices"].detach().cpu().tolist()
    is_asr = competitor_features["is_asr"].detach().cpu().tolist()
    words = competitor_features["words"]
    sources = competitor_features["sources"]
    for index, score in enumerate(competitor_scores):
        grouped[int(target_indices[index])].append(
            {
                "word": words[index],
                "source": sources[index],
                "is_asr": bool(is_asr[index]),
                "score": float(score),
            }
        )

    word_diagnostics = []
    for target_index, target_word in enumerate(target_words):
        target_score = float(target_scores[target_index])
        candidates = sorted(
            grouped.get(target_index, []),
            key=lambda item: item["score"],
            reverse=True,
        )
        best = candidates[0] if candidates else None
        if (
            target_score < t_good
            and best is not None
            and best["score"] > target_score + margin
        ):
            diagnosis = f"{target_word} may be pronounced like {best['word']}"
        elif target_score < t_good:
            diagnosis = f"{target_word} needs improvement"
        else:
            diagnosis = "good"
        word_diagnostics.append(
            {
                "target_word": target_word,
                "target_score": target_score,
                "best_competitor": best,
                "competitors": candidates,
                "diagnosis": diagnosis,
            }
        )

    sentence_score = (
        float(np.mean(np.asarray(target_scores, dtype=np.float32)))
        if target_scores
        else 0.0
    )
    return {
        "sentence_target_accuracy": sentence_score,
        "word_diagnostics": word_diagnostics,
    }
