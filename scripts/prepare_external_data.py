#!/usr/bin/env python3
"""Build merged training/eval files from CLINC and data/external.

Outputs (default data/generated/):
  mlm_corpus.txt          normalized, deduplicated text for MLM pretraining
  intent_train_merged.txt CLINC train+val plus mapped external assistant rows
  intent_ext_eval.txt     held-out mapped external assistant rows

External datasets with overlapping assistant intents (MASSIVE, HWU64, SNIPS)
are mapped to the 150 CLINC routes. Rows whose intent has no clear CLINC
match are skipped for route training. All other datasets are used only in the
MLM corpus because their label spaces do not overlap with CLINC.
"""

import collections
import json
import random
import re
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXT = DATA / "external"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else DATA / "generated"

EXT_CAP_PER_ROUTE = 100
MLM_CAP_PER_DATASET = 6000


def norm(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def load_clinc(path: Path):
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split("||")]
        meta = {}
        for p in parts[1:]:
            if ":" in p:
                k, v = p.split(":", 1)
                meta[k.strip()] = v.strip()
        text = norm(parts[0])
        if not text or "route" not in meta:
            continue
        rows.append((text, float(meta.get("needs_human", "0.0")),
                     meta.get("priority", "low"), meta["route"]))
    return rows


def load_jsonl(path: Path):
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = norm(str(o.get("text", "")))
            intent = str(o.get("intent", "")).strip()
            if text and intent:
                rows.append((text, intent))
    return rows


def map_intent(intent: str, text: str):
    k = intent.lower().replace(":", "_")
    if k == "alarm_set":
        return "alarm"
    if k.startswith("audio_volume_"):
        return "change_volume"
    if k == "calendar_query":
        return "calendar"
    if k == "calendar_remove":
        return "calendar_update"
    if k == "calendar_set":
        return "reminder_update" if "remind" in text else "calendar_update"
    if k.startswith("iot_"):
        return "smart_home"
    if k in ("general_greet",):
        return "greeting"
    if k in ("general_joke",):
        return "tell_joke"
    if k in ("general_affirm",):
        return "yes"
    if k in ("general_negate",):
        return "no"
    if k in ("general_praise",):
        return "thank_you"
    if k in ("general_repeat",):
        return "repeat"
    if k in ("general_commandstop",):
        return "cancel"
    if k in ("weather_query", "getweather"):
        return "weather"
    if k in ("play_music", "playmusic"):
        return "play_music"
    if k in ("bookrestaurant",):
        return "restaurant_reservation"
    if k in ("addtoplaylist",):
        return "update_playlist"
    if k == "qa_definition":
        return "definition"
    if k == "qa_maths":
        return "calculator"
    if k == "qa_currency":
        return "exchange_rate"
    if k == "transport_query":
        return "directions"
    if k == "transport_taxi":
        return "uber"
    if k == "transport_traffic":
        return "traffic"
    if k == "music_query":
        return "what_song"
    if k == "cooking_recipe":
        if "how long" in text:
            return "cook_time"
        if any(w in text for w in ("substitut", "instead of", "replace", "swap")):
            return "ingredient_substitution"
        if any(w in text for w in ("ingredient", "what do i need", "what goes")):
            return "ingredients_list"
        return "recipe"
    if k == "datetime_query":
        if any(w in text for w in ("date", "what day", "day is", "which day")):
            return "date"
        return "time"
    if k == "recommendation_locations":
        if any(w in text for w in ("restaurant", " eat", " food", "dinner", "lunch",
                                   "cafe", "pizza", "burger", "breakfast", "takeaway")):
            return "restaurant_suggestion"
        return None
    if k == "transport_ticket":
        if any(w in text for w in ("flight", "fly", "plane", "air")):
            return "book_flight"
        return None
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    clinc_train = load_clinc(DATA / "intent_train.txt")
    clinc_val = load_clinc(DATA / "intent_val.txt")
    clinc_test = load_clinc(DATA / "intent_test.txt")
    all_clinc = clinc_train + clinc_val
    test_texts = {r[0] for r in clinc_test}

    routes = sorted({r[3] for r in all_clinc})
    route_set = set(routes)

    # Majority needs_human / priority per CLINC route.
    noul_counts = collections.defaultdict(collections.Counter)
    prio_counts = collections.defaultdict(collections.Counter)
    for _, noul, prio, route in all_clinc:
        noul_counts[route][noul] += 1
        prio_counts[route][prio] += 1
    route_stats = {}
    for route in routes:
        noul = noul_counts[route].most_common(1)[0][0]
        prio = prio_counts[route].most_common(1)[0][0]
        route_stats[route] = (noul, prio)

    # External route candidates with deterministic split handling.
    ext_sources = [
        ("massive_en", [EXT / "massive_en" / "train.jsonl"], "train"),
        ("massive_en", [EXT / "massive_en" / "validation.jsonl",
                        EXT / "massive_en" / "test.jsonl"], "eval"),
        ("snips", [EXT / "snips" / "train.jsonl"], "train"),
        ("snips", [EXT / "snips" / "validation.jsonl", EXT / "snips" / "test.jsonl"], "eval"),
        ("hwu64", [EXT / "hwu64" / "all.jsonl"], "hash"),
    ]
    ext_train = collections.defaultdict(list)
    ext_eval = []
    for ds, files, split in ext_sources:
        for f in files:
            for text, intent in load_jsonl(f):
                route = map_intent(intent, text)
                if route is None:
                    continue
                assert route in route_set, f"bad mapped route {route} from {intent}"
                if split == "hash":
                    target = "eval" if zlib.crc32(text.encode()) % 10 == 0 else "train"
                else:
                    target = split
                if target == "eval":
                    ext_eval.append((text, route))
                else:
                    ext_train[route].append((text, route))

    rng = random.Random(42)
    seen = set()
    train_rows = []
    for text, noul, prio, route in clinc_train + clinc_val:
        if text in seen or text in test_texts:
            continue
        seen.add(text)
        train_rows.append((text, noul, prio, route))
    clinc_train_rows = len(train_rows)

    ext_added = 0
    ext_per_route = collections.Counter()
    for route in routes:
        cand = ext_train.get(route, [])
        rng.shuffle(cand)
        added = 0
        for text, _ in cand:
            if added >= EXT_CAP_PER_ROUTE:
                break
            if text in seen or text in test_texts:
                continue
            seen.add(text)
            noul, prio = route_stats[route]
            train_rows.append((text, noul, prio, route))
            added += 1
            ext_added += 1
        ext_per_route[route] = added

    eval_rows = []
    eval_seen = set()
    for text, route in ext_eval:
        if text in seen or text in test_texts or text in eval_seen:
            continue
        eval_seen.add(text)
        noul, prio = route_stats[route]
        eval_rows.append((text, noul, prio, route))

    def fmt(rows):
        return "\n".join(
            f"{t} || needs_human:{n:.1f} || priority:{p} || route:{r}"
            for t, n, p, r in rows
        ) + "\n"

    (OUT / "intent_train_merged.txt").write_text(fmt(train_rows))
    (OUT / "intent_ext_eval.txt").write_text(fmt(eval_rows))

    # MLM corpus: CLINC train+val plus a capped sample from every external dataset.
    mlm_lines = []
    mlm_seen = set()
    for text, *_ in clinc_train + clinc_val:
        if text not in mlm_seen:
            mlm_seen.add(text)
            mlm_lines.append(text)
    ext_dirs = sorted(p for p in EXT.iterdir() if p.is_dir())
    sample_rng = random.Random(7)
    for d in ext_dirs:
        texts = []
        for f in sorted(d.glob("*.jsonl")):
            for text, _ in load_jsonl(f):
                texts.append(text)
        sample_rng.shuffle(texts)
        taken = 0
        for text in texts:
            if taken >= MLM_CAP_PER_DATASET:
                break
            if text in mlm_seen:
                continue
            mlm_seen.add(text)
            mlm_lines.append(text)
            taken += 1
    (OUT / "mlm_corpus.txt").write_text("\n".join(mlm_lines) + "\n")

    print(f"clinc train+val rows kept: {clinc_train_rows}")
    print(f"mapped external train rows added: {ext_added} "
          f"(cap {EXT_CAP_PER_ROUTE}/route, {sum(1 for v in ext_per_route.values() if v)} routes)")
    print(f"merged route train rows: {len(train_rows)}")
    print(f"mapped external eval rows: {len(eval_rows)}")
    print(f"mlm corpus lines: {len(mlm_lines)}")


if __name__ == "__main__":
    main()
