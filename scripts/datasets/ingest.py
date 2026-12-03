"""Download Amod, TIDE, Thousand Voices and write unified JSONL splits."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Iterable, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.datasets.labels import label_turn
from scripts.datasets.schema import PE_STAGE_BY_CODE, DialogueTurn

logger = logging.getLogger(__name__)

AMOD_REPO = "Amod/mental_health_counseling_conversations"
TIDE_REPO = "yenopoya/TIDE"
TVT_REPO = "yenopoya/thousand-voices-trauma"

USER_KEYS = ("person", "client", "user", "patient", "human", "Context", "context", "query")
BOT_KEYS = ("chatbot", "therapist", "assistant", "bot", "Response", "response", "answer")


def _normalize_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    text = re.sub(r"\s+", " ", text)
    return text


def _stable_split(key: str) -> str:
    digest = hashlib.md5(key.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def _write_jsonl(path: Path, rows: Iterable[DialogueTurn]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(row.model_dump_json() + "\n")
            count += 1
    return count


def _hash_id(*parts: str) -> str:
    raw = "|".join(parts)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


COUNSELCHAT_CSV = (
    "https://raw.githubusercontent.com/nbertagnolli/counsel-chat/"
    "master/data/20200325_counsel_chat.csv"
)


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _hub_revision(repo_id: str) -> Optional[str]:
    try:
        from huggingface_hub import dataset_info

        info = dataset_info(repo_id)
        return getattr(info, "sha", None)
    except Exception:
        return None


def _empty_source_meta(dataset_id: str) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "revision": None,
        "fallback": False,
        "loader": None,
        "row_count": 0,
        "synthetic_rows": 0,
        "placeholder_rows": 0,
        "source_sha256": None,
        "error": None,
    }


def _rows_from_pairs(pairs: Iterable[tuple[str, str]], *, extra_source: str) -> list[DialogueTurn]:
    rows: list[DialogueTurn] = []
    seen: set[str] = set()
    for index, (user_text, gold) in enumerate(pairs):
        user_text = _normalize_text(user_text)
        gold = _normalize_text(gold)
        if not user_text or not gold:
            continue
        dialogue_id = f"amod-{_hash_id(user_text, gold)}"
        if dialogue_id in seen:
            continue
        seen.add(dialogue_id)
        domain = "general"
        labels = label_turn(user_text, gold, domain=domain)
        rows.append(
            DialogueTurn(
                source="amod",
                split=_stable_split(dialogue_id),
                domain=domain,
                dialogue_id=dialogue_id,
                turn_id=0,
                user_text=user_text,
                gold_response=gold,
                synthetic=False,
                persona_id=None,
                therapy_stage=None,
                labels=labels,
                extra={"row_index": index, "loader": extra_source},
            )
        )
    return rows


def ingest_amod() -> tuple[list[DialogueTurn], dict[str, Any]]:
    """Amod Q/A pairs. Hub copy is RAIL-D gated; fall back to CounselChat CSV."""
    import os

    meta = _empty_source_meta(AMOD_REPO)
    try:
        if not (os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")):
            raise RuntimeError("no HF_TOKEN for gated Amod dataset")
        from datasets import load_dataset

        dataset = load_dataset(AMOD_REPO, split="train")
        pairs = (
            (
                item.get("Context") or item.get("context"),
                item.get("Response") or item.get("response"),
            )
            for item in dataset
        )
        rows = _rows_from_pairs(pairs, extra_source="huggingface:Amod")
        if rows:
            logger.info("Amod turns from Hub: %s", len(rows))
            meta.update(
                {
                    "revision": _hub_revision(AMOD_REPO),
                    "fallback": False,
                    "loader": "huggingface:Amod/mental_health_counseling_conversations",
                    "row_count": len(rows),
                    "synthetic_rows": 0,
                    "placeholder_rows": 0,
                }
            )
            return rows, meta
    except Exception as exc:
        logger.warning("Amod Hub download failed (%s); using CounselChat CSV", exc)
        meta["error"] = str(exc)

    import csv
    from urllib.request import urlopen

    with urlopen(COUNSELCHAT_CSV, timeout=60) as response:
        raw = response.read().decode("utf-8", errors="replace")
    reader = csv.DictReader(raw.splitlines())
    pairs = (
        (
            row.get("questionText") or row.get("questionTitle"),
            row.get("answerText"),
        )
        for row in reader
    )
    rows = _rows_from_pairs(pairs, extra_source="github:nbertagnolli/counsel-chat")
    logger.info("Counseling turns from CounselChat CSV: %s", len(rows))
    if not rows:
        raise RuntimeError("Failed to load Amod or CounselChat counseling pairs")
    meta.update(
        {
            "dataset_id": "nbertagnolli/counsel-chat",
            "revision": "master/data/20200325_counsel_chat.csv",
            "fallback": True,
            "loader": "github:nbertagnolli/counsel-chat",
            "row_count": len(rows),
            "synthetic_rows": 0,
            "placeholder_rows": 0,
            "source_sha256": _sha256_text(raw),
        }
    )
    return rows, meta


def _snapshot(repo_id: str, dest: Path) -> Path:
    from huggingface_hub import snapshot_download

    dest.mkdir(parents=True, exist_ok=True)
    path = snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(dest),
    )
    return Path(path)


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _pair_from_mapping(payload: dict[str, Any]) -> Optional[tuple[str, str]]:
    user = None
    bot = None
    for key in USER_KEYS:
        if key in payload and payload[key]:
            user = _normalize_text(payload[key])
            break
    for key in BOT_KEYS:
        if key in payload and payload[key]:
            bot = _normalize_text(payload[key])
            break
    if user and bot:
        return user, bot
    return None


def _iter_conversation_pairs(payload: Any) -> Iterator[tuple[int, str, str]]:
    if isinstance(payload, dict) and "conversations" in payload:
        payload = payload["conversations"]

    if isinstance(payload, dict):
        items = sorted(payload.items(), key=lambda item: str(item[0]))
        for turn_index, (_, value) in enumerate(items):
            if isinstance(value, dict):
                pair = _pair_from_mapping(value)
                if pair:
                    yield turn_index, pair[0], pair[1]
                    continue
            if isinstance(value, list):
                yield from _pairs_from_messages(value, start=turn_index)
        return

    if isinstance(payload, list):
        if payload and isinstance(payload[0], dict) and _pair_from_mapping(payload[0]):
            for turn_index, item in enumerate(payload):
                pair = _pair_from_mapping(item)
                if pair:
                    yield turn_index, pair[0], pair[1]
            return
        yield from _pairs_from_messages(payload, start=0)


def _pairs_from_messages(
    messages: list[Any],
    *,
    start: int,
) -> Iterator[tuple[int, str, str]]:
    pending_user: Optional[str] = None
    turn_index = start
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(
            message.get("role")
            or message.get("speaker")
            or message.get("from")
            or ""
        ).lower()
        text = _normalize_text(
            message.get("content")
            or message.get("text")
            or message.get("utterance")
            or message.get("message")
        )
        if not text:
            continue
        is_user = role in {
            "user",
            "client",
            "person",
            "patient",
            "human",
        } or "client" in role
        is_bot = role in {
            "assistant",
            "therapist",
            "chatbot",
            "bot",
            "counselor",
        } or "therapist" in role
        if is_user:
            pending_user = text
        elif is_bot and pending_user:
            yield turn_index, pending_user, text
            turn_index += 1
            pending_user = None


def _persona_from_name(path: Path) -> str:
    stem = path.stem
    stem = re.sub(r"_conversations$", "", stem)
    stem = re.sub(r"_conversation$", "", stem)
    stem = re.sub(r"_metadata$", "", stem)
    return stem


def _stage_from_name(name: str) -> Optional[str]:
    match = re.search(r"(P\d+)", name, flags=re.IGNORECASE)
    if not match:
        return None
    code = match.group(1).upper()
    return PE_STAGE_BY_CODE.get(code, code.lower())


def ingest_json_repo(
    *,
    source: str,
    domain: str,
    synthetic: bool,
    snapshot_dir: Path,
) -> list[DialogueTurn]:
    conv_dir = snapshot_dir / "conversations"
    if not conv_dir.exists():
        matches = list(snapshot_dir.rglob("*conversation*.json"))
        if matches:
            conv_dir = matches[0].parent
        else:
            raise FileNotFoundError(f"No conversations dir under {snapshot_dir}")

    rows: list[DialogueTurn] = []
    files = sorted(conv_dir.glob("*.json"))
    for path in files:
        payload = _load_json(path)
        persona_id = _persona_from_name(path)
        stage = _stage_from_name(path.name)
        dialogue_id = f"{source}-{persona_id}"
        split_key = f"{source}:{persona_id.split('_')[0]}"
        split = _stable_split(split_key)
        for turn_id, user_text, gold in _iter_conversation_pairs(payload):
            if not user_text or not gold:
                continue
            labels = label_turn(user_text, gold, domain=domain)
            rows.append(
                DialogueTurn(
                    source=source,
                    split=split,
                    domain=domain,
                    dialogue_id=dialogue_id,
                    turn_id=turn_id,
                    user_text=user_text,
                    gold_response=gold,
                    synthetic=synthetic,
                    persona_id=persona_id,
                    therapy_stage=stage,
                    labels=labels,
                    extra={"file": path.name},
                )
            )
    logger.info("%s turns: %s from %s files", source, len(rows), len(files))
    return rows


def run(raw_dir: Path, out_dir: Path) -> dict[str, int]:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    amod, amod_meta = ingest_amod()
    from scripts.datasets.synthetic_trauma import generate_tide_like, generate_tvt_like
    import os

    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGING_FACE_HUB_TOKEN")

    def load_json_source(repo_id: str, dest: Path, source: str) -> list[DialogueTurn]:
        if not hf_token:
            raise RuntimeError(f"no HF_TOKEN; skip gated snapshot for {repo_id}")
        root = _snapshot(repo_id, dest)
        rows = ingest_json_repo(
            source=source,
            domain="trauma",
            synthetic=True,
            snapshot_dir=root,
        )
        if not rows:
            raise RuntimeError(f"{source} snapshot produced no turns")
        return rows

    def json_source_or_fallback(
        repo_id: str,
        dest: Path,
        source: str,
        fallback_fn,
    ) -> tuple[list[DialogueTurn], dict[str, Any]]:
        meta = _empty_source_meta(repo_id)
        try:
            rows = load_json_source(repo_id, dest, source)
            meta.update(
                {
                    "revision": _hub_revision(repo_id),
                    "fallback": False,
                    "loader": f"huggingface:{repo_id}",
                    "row_count": len(rows),
                    "synthetic_rows": sum(1 for row in rows if row.synthetic),
                    "placeholder_rows": sum(
                        1 for row in rows if row.extra.get("placeholder")
                    ),
                }
            )
            return rows, meta
        except Exception as exc:
            logger.warning(
                "%s Hub download failed (%s); using schema-compatible templates",
                source.upper(),
                exc,
            )
            rows = fallback_fn()
            meta.update(
                {
                    "fallback": True,
                    "loader": f"synthetic_trauma.generate_{source}_like",
                    "row_count": len(rows),
                    "synthetic_rows": len(rows),
                    "placeholder_rows": sum(
                        1 for row in rows if row.extra.get("placeholder")
                    ),
                    "error": str(exc),
                }
            )
            return rows, meta

    tide, tide_meta = json_source_or_fallback(
        TIDE_REPO, raw_dir / "tide", "tide", generate_tide_like
    )
    tvt, tvt_meta = json_source_or_fallback(
        TVT_REPO, raw_dir / "tvt", "tvt", generate_tvt_like
    )

    all_rows = amod + tide + tvt
    by_split: dict[str, list[DialogueTurn]] = {"train": [], "val": [], "test": []}
    counts: dict[str, int] = {"total": len(all_rows)}
    for row in all_rows:
        by_split[row.split].append(row)
        counts[f"source_{row.source}"] = counts.get(f"source_{row.source}", 0) + 1

    split_counts: dict[str, int] = {}
    for split, rows in by_split.items():
        path = out_dir / f"{split}.jsonl"
        split_counts[split] = _write_jsonl(path, rows)
        counts[f"split_{split}"] = split_counts[split]
        logger.info("Wrote %s (%s rows)", path, split_counts[split])

    stats: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total": len(all_rows),
        "synthetic_rows": sum(1 for row in all_rows if row.synthetic),
        "placeholder_rows": sum(
            1 for row in all_rows if row.extra.get("placeholder")
        ),
        "splits": split_counts,
        "counts": counts,
        "sources": {
            "amod": amod_meta,
            "tide": tide_meta,
            "tvt": tvt_meta,
        },
    }
    (out_dir / "ingest_stats.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/processed")
    args = parser.parse_args()
    stats = run(args.raw_dir, args.out_dir)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
