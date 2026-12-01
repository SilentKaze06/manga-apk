"""Text translation and OCR dialogue text post-processing engine."""

import logging
import os
import re
import threading
from typing import Optional, List, Dict, Any

try:
    import wordninja
except ImportError:
    wordninja = None

logger = logging.getLogger("manga-server")


def normalize_ocr_language(value: Optional[str]) -> str:
    """Normalize UI/API language aliases to the codes supported by this server."""
    code = (value or "").strip().lower()
    if not code:
        return "auto"
    aliases = {
        "jp": "ja", "jpn": "ja", "japanese": "ja",
        "kor": "ko", "korean": "ko",
        "chs": "zh", "cht": "zh", "chinese": "zh", "ch": "zh", "ch_sim": "zh",
        "zh-cn": "zh", "zh-tw": "zh", "zh-hant": "zh", "zh-hans": "zh",
        "eng": "en", "english": "en",
        "rus": "ru", "russian": "ru", "cyrillic": "ru",
        "fra": "fr", "french": "fr",
        "deu": "de", "german": "de",
        "spa": "es", "spanish": "es",
        "por": "pt", "portuguese": "pt",
        "ita": "it", "italian": "it",
        "tur": "tr", "turkish": "tr",
        "nld": "nl", "dutch": "nl",
        "pol": "pl", "polish": "pl",
        "uzb": "uz", "uzbek": "uz",
        "ara": "ar", "arabic": "ar",
    }
    return aliases.get(code, code)


def translation_language_code(value: Optional[str], default: str = "auto") -> str:
    """Map common language aliases to the codes accepted by translation providers."""
    raw = (value or default or "").strip().lower()
    if raw in {"zh-tw", "cht", "zh-hant"}:
        return "zh-TW"
    code = normalize_ocr_language(value or default)
    return {"zh": "zh-CN", "auto": "auto"}.get(code, code)


KEEP_WORDS = {
    "cannot", "into", "onto", "within", "without", "today", "tonight", "tomorrow",
    "maybe", "someone", "anyone", "everyone", "nothing", "something", "anything",
    "everything", "understand", "because", "before", "behind", "already", "myself",
    "yourself", "himself", "herself", "itself", "ourselves", "themselves", "another",
    "together", "forever", "sometimes", "somewhere", "anywhere", "everywhere", "nowhere",
    "always", "almost", "also", "although", "anyway", "become", "became", "becomes",
    "between", "beyond", "inside", "outside", "upon", "towards", "toward", "classroom",
    "blackboard", "blackout", "president", "lightning", "statement", "neighbor",
    "ordinary", "feeling", "expected", "restored", "school", "family", "happy",
    "senpai", "sensei", "tsumiki", "bankai", "kawaii", "sugoi", "nakama", "isekai",
    "ramen", "katana", "shinobi", "wassup", "ketchup", "backup", "pickup", "wakeup",
    "setup", "cleanup", "breakup", "checkup", "holdup", "lineup", "lookup", "makeup",
    "mixup", "startup", "asa", "uno",
}

_COMMON_P_WORDS = {
    "stop", "help", "jump", "sleep", "keep", "deep", "step", "trip", "ship", "shop",
    "drop", "whip", "cup", "top", "cap", "map", "up", "yup", "yep", "wassup", "asap",
    "mvp", "vip", "hp", "mp", "xp", "rip", "op", "group", "troop", "loop", "soup",
    "soap", "slap", "snap", "trap", "clap", "flap", "wrap", "swap", "gasp", "grasp",
    "clasp", "crisp", "dump", "bump", "hump", "lump", "pump", "thump", "stump", "trump",
    "wimp", "simp", "derp", "chump", "burp", "beep", "boop", "creep", "peep", "steep",
    "sweep", "weep", "sheep", "cheap", "heap", "leap", "reap", "chop", "crop", "flop",
    "plop", "prop", "scoop", "stoop", "swoop", "whoop", "sharp", "tarp", "warp", "chirp",
    "slurp", "pulp", "gulp", "scalp", "ketchup", "backup", "pickup", "wakeup", "setup",
    "cleanup", "breakup", "checkup", "holdup", "lineup", "lookup", "makeup", "mixup",
    "startup",
}

_NON_QUESTION_P_LABELS = {
    "class", "group", "grade", "type", "rank", "tier", "level", "vitamin", "option",
    "part", "page", "step", "point", "phase", "plan", "room", "wing", "ward", "block",
    "sector", "deck", "floor", "track", "gate", "mr", "ms", "dr",
}

SPECIFIC_COMIC_REPLACEMENTS = [
    (r'\bMSST\b', 'MUST'),
    (r'\bMVST\b', 'MUST'),
    (r'\bWANTUS\b', 'WANT US'),
    (r'\bFORUSTO\b', 'FOR US TO'),
    (r'\bINORDER\b', 'IN ORDER'),
    (r'\bANDIT\'?S\b', "AND IT'S"),
    (r'\bTOBE\b', 'TO BE'),
    (r'\bFORME\b', 'FOR ME'),
    (r'\bWITHME\b', 'WITH ME'),
    (r'\bTOME\b', 'TO ME'),
    (r'\bINMY\b', 'IN MY'),
    (r'\bONMY\b', 'ON MY'),
    (r'\bOFMY\b', 'OF MY'),
    (r'\bTOMY\b', 'TO MY'),
    (r'\bATMY\b', 'AT MY'),
    (r'\bANDTHE\b', 'AND THE'),
    (r'\bINTHE\b', 'IN THE'),
    (r'\bONTHE\b', 'ON THE'),
    (r'\bFORTHE\b', 'FOR THE'),
    (r'\bWITHTHE\b', 'WITH THE'),
    (r'\bFROMTHE\b', 'FROM THE'),
    (r'\bOFTHE\b', 'OF THE'),
    (r'\bATTHE\b', 'AT THE'),
    (r'\bTOTHE\b', 'TO THE'),
    (r'\bHAVETO\b', 'HAVE TO'),
    (r'\bHADTO\b', 'HAD TO'),
    (r'\bWANTTO\b', 'WANT TO'),
    (r'\bNEEDTO\b', 'NEED TO'),
    (r'\bGOINGTO\b', 'GOING TO'),
    (r'\bABOUTTO\b', 'ABOUT TO'),
    (r'\bRIGHTNOW\b', 'RIGHT NOW'),
    (r'\bLOOKAT\b', 'LOOK AT'),
    (r'\bCOMEON\b', 'COME ON'),
    (r'\bHEWAS\b', 'HE WAS'),
    (r'\bSHEWAS\b', 'SHE WAS'),
    (r'\bITWAS\b', 'IT WAS'),
    (r'\bTHEYARE\b', 'THEY ARE'),
    (r'\bWEARE\b', 'WE ARE'),
    (r'\bYOUARE\b', 'YOU ARE'),
    (r'\bYOULIKE\b', 'YOU LIKE'),
    (r'\bWHYP\b', 'WHY?'),
    (r'\bWHATP\b', 'WHAT?'),
    (r'\bHOWP\b', 'HOW?'),
    (r'\bWHOP\b', 'WHO?'),
]


def clean_comic_dialogue_text(text: str) -> str:
    """Clean common comic OCR punctuation/spacing typos without corrupting real words or names."""
    if not text:
        return ""

    def _fix_trailing_q(match):
        lead = match.group(1)
        mid = match.group(2)
        tail = match.group(3)
        has_space_before_tail = bool(mid) and mid[-1].isspace()
        if not mid:
            if tail == "/":
                return f"{lead}?"
            return match.group(0)
        if has_space_before_tail:
            tokens = mid.strip().split()
            if tail in ("P", "p") and tokens:
                prev = re.sub(r'[^A-Za-z]', '', tokens[-1]).lower()
                if prev in _NON_QUESTION_P_LABELS:
                    return match.group(0)
            return f"{lead}{mid.rstrip()}?"
        if tail == "/":
            if mid[-1].isalpha():
                return f"{lead}{mid}?"
            return match.group(0)
        tokens = mid.strip().split()
        if not tokens:
            return match.group(0)
        stem = re.sub(r'^[^A-Za-z]+', '', tokens[-1])
        if not stem or not stem.isalpha():
            return match.group(0)
        cand = (stem + tail).lower()
        if cand in _COMMON_P_WORDS:
            return match.group(0)
        if wordninja is not None:
            try:
                wc = wordninja.DEFAULT_LANGUAGE_MODEL._wordcost
                if cand in wc:
                    return match.group(0)
                if stem.lower() in wc and wc[stem.lower()] <= 11.5:
                    return f"{lead}{mid}?"
            except Exception:
                pass
        return match.group(0)

    text = re.sub(
        r'\b(WHY|WHAT|WHO|WHERE|WHEN|HOW|COULDN\'?T|CAN|CAN\'?T|DID|IS|ARE|DO|DOES|WILL|WOULD|SHOULD)\b([^?!.\n]*?)([Pp/])(?=[)\]"\'”’]?\s*(?:[\n\r]|$))',
        _fix_trailing_q,
        text,
        flags=re.IGNORECASE,
    )
    for pattern, repl in SPECIFIC_COMIC_REPLACEMENTS:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    return text.strip()


def repair_english_word_spacing(text: str) -> str:
    """Split confidently recognized English words that OCR joined together."""
    if not text:
        return ""
    text = clean_comic_dialogue_text(text)
    if wordninja is None:
        return text

    try:
        word_costs = wordninja.DEFAULT_LANGUAGE_MODEL._wordcost

        def split_token(match):
            token = match.group(0)
            lower = token.lower()
            if lower in KEEP_WORDS or lower in _COMMON_P_WORDS:
                return token
            if lower in word_costs and word_costs[lower] <= 12.5:
                return token
            parts = wordninja.split(lower)
            if len(parts) < 2:
                return token
            if any(len(p) == 1 and p not in {'a', 'i'} for p in parts):
                return token
            if any(len(parts[idx]) == 1 and len(parts[idx + 1]) == 1 for idx in range(len(parts) - 1)):
                return token
            if any(p not in word_costs or word_costs[p] > 11.2 for p in parts if len(p) > 1):
                return token
            token_cost = word_costs.get(lower, 999.0)
            parts_cost = sum(word_costs[p] for p in parts)
            if token_cost > 10.0 or parts_cost < token_cost - 1.0:
                if token.isupper():
                    return " ".join(p.upper() for p in parts)
                elif token[0].isupper() and token[1:].islower():
                    return parts[0].capitalize() + " " + " ".join(parts[1:])
                return " ".join(parts)
            return token

        text = re.sub(r"[A-Za-z]{4,}", split_token, text)
    except Exception as exc:
        logger.debug("wordninja validation exception: %s", exc)
    return text


def _join_dialogue_lines(lines: list[str], lang: str = "en") -> str:
    """Join dialogue lines, properly merging hyphenated words across line breaks."""
    result = ""
    for line in lines:
        line = line.strip()
        if not line:
            continue
        if not result:
            result = line
        elif result.endswith("-") and len(result) >= 2 and result[-2].isalpha() and line[0].isalpha():
            result = result[:-1] + line
        else:
            result = result + " " + line
    if lang in {"en", "english", "eng"}:
        return repair_english_word_spacing(result)
    return result

def merge_horizontal_ocr_lines(items, lang: str = "en"):
    """Join word boxes into readable lines, then nearby lines into distinct dialogue blocks.
    Separates adjacent speech bubbles and preserves strict column boundaries."""
    if not items:
        return []

    median_h = sorted(max(1, it["bottom"] - it["top"]) for it in items)[len(items)//2]
    # In manga speech bubbles, words on the exact same line have small spacing (typically 3-7px).
    max_word_gap = max(6, int(median_h * 0.55))

    sorted_items = sorted(items, key=lambda it: (it["top"], it["left"]))
    rows = []
    for it in sorted_items:
        h = max(1, it["bottom"] - it["top"])
        cy = (it["top"] + it["bottom"]) / 2.0

        matched_row = None
        min_gap = 9999
        for row in rows:
            rcy = (row["top"] + row["bottom"]) / 2.0
            rh = row["bottom"] - row["top"]
            # Strict vertical alignment for words on the same line
            if abs(cy - rcy) <= max(3.0, min(h, rh) * 0.35):
                gap_x = it["left"] - row["right"]
                if 0 <= gap_x <= max_word_gap and gap_x < min_gap:
                    min_gap = gap_x
                    matched_row = row

        if matched_row is not None:
            matched_row["items"].append(it)
            matched_row["right"] = max(matched_row["right"], it["right"])
            matched_row["top"] = min(matched_row["top"], it["top"])
            matched_row["bottom"] = max(matched_row["bottom"], it["bottom"])
            matched_row["text"] = matched_row["text"] + " " + it["text"]
            matched_row["confidence"] = sum(item["confidence"] for item in matched_row["items"]) / len(matched_row["items"])
        else:
            rows.append({
                "left": it["left"], "top": it["top"],
                "right": it["right"], "bottom": it["bottom"],
                "text": it["text"],
                "confidence": it["confidence"],
                "items": [it]
            })

    adj = {i: [] for i in range(len(rows))}
    for i in range(len(rows)):
        rA = rows[i]
        wA = max(1, rA["right"] - rA["left"])
        hA = max(1, rA["bottom"] - rA["top"])
        midA = (rA["left"] + rA["right"]) / 2.0
        for j in range(i + 1, len(rows)):
            rB = rows[j]
            wB = max(1, rB["right"] - rB["left"])
            hB = max(1, rB["bottom"] - rB["top"])
            midB = (rB["left"] + rB["right"]) / 2.0

            gap_y = max(0, rB["top"] - rA["bottom"]) if rB["top"] >= rA["bottom"] else max(0, rA["top"] - rB["bottom"])
            max_line_gap = max(10, int(max(hA, hB) * 1.35))
            if gap_y > max_line_gap:
                continue

            x_overlap = min(rA["right"], rB["right"]) - max(rA["left"], rB["left"])
            min_w = min(wA, wB)

            is_short = min_w <= max(20, int(median_h * 1.8))
            centers_aligned = abs(midA - midB) <= max(18.0, min_w * 0.60)

            # Must overlap significantly OR be a centered short word
            if (min_w > 0 and (x_overlap / min_w) >= 0.35 and centers_aligned) or (is_short and centers_aligned and x_overlap >= -4):
                adj[i].append(j)
                adj[j].append(i)

    visited = set()
    blocks = []
    for i in range(len(rows)):
        if i in visited:
            continue
        comp = []
        q = [i]
        visited.add(i)
        while q:
            curr = q.pop(0)
            comp.append(curr)
            for neighbor in adj[curr]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    q.append(neighbor)
        comp.sort(key=lambda idx: rows[idx]["top"])
        b_left = min(rows[idx]["left"] for idx in comp)
        b_top = min(rows[idx]["top"] for idx in comp)
        b_right = max(rows[idx]["right"] for idx in comp)
        b_bottom = max(rows[idx]["bottom"] for idx in comp)
        b_text = _join_dialogue_lines([rows[idx]["text"] for idx in comp], lang=lang)
        b_conf = sum(rows[idx]["confidence"] for idx in comp) / len(comp)
        blocks.append({
            "left": b_left, "top": b_top, "right": b_right, "bottom": b_bottom,
            "text": b_text, "confidence": b_conf
        })
    return sorted(blocks, key=lambda block: (block["top"], block["left"]))

def translate_text(
    text: str,
    target_lang: str,
    source_lang: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    document_mode: str = "comic",
) -> Optional[str]:
    """Translate with the local Qwen model; never sends text to a translation API."""
    clean_text = text.strip()
    if not clean_text:
        return ""
    if document_mode != "book" and source_lang in {"en", "english", "eng"}:
        clean_text = repair_english_word_spacing(clean_text)

    src_param = translation_language_code(source_lang)
    target_param = translation_language_code(target_lang, default="uz")
    try:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Tarjima töxtatildi.")
        try:
            from ml.qwen_vl_engine import get_shared_qwen_engine
        except ImportError:
            from qwen_vl_engine import get_shared_qwen_engine
        qwen = get_shared_qwen_engine()
        if not qwen.is_available:
            return None
        translated = qwen.translate_text(clean_text, target_param, src_param)
        return translated or None
    except InterruptedError:
        raise
    except Exception as exc:
        logger.warning("Local Qwen translation failed: %s", exc)
        return None

def translate_batch(
    texts: list[str],
    target_lang: str,
    source_lang: Optional[str] = None,
    cancel_event: Optional[threading.Event] = None,
    document_mode: str = "comic",
    translate_fn: Optional[Any] = None,
) -> list[Optional[str]]:
    """Translate each item with Qwen locally; never call external translation APIs."""
    results: list[Optional[str]] = []
    tx_fn = translate_fn or translate_text
    for text in texts:
        if cancel_event is not None and cancel_event.is_set():
            raise InterruptedError("Tarjima töxtatildi.")
        if not text or not text.strip():
            results.append("")
            continue
        try:
            value = tx_fn(text, target_lang, source_lang, cancel_event=cancel_event, document_mode=document_mode)
        except TypeError:
            value = tx_fn(text, target_lang, source_lang)
        results.append(value.strip() if isinstance(value, str) and value.strip() else None)
    return results