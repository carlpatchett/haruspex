"""Common parsing, normalization, and numeric conversion utilities."""

from __future__ import annotations

import math
import re
from datetime import datetime
from typing import Any, Optional, Union


def parse_date(date_str: Union[str, None]) -> Optional[datetime]:
    """Parse YYYY-MM-DD or ISO-8601 date string into a datetime."""
    if not date_str:
        return None
    if isinstance(date_str, datetime):
        return date_str
    s = str(date_str).strip()
    try:
        return datetime.strptime(s[:10], "%Y-%m-%d")
    except Exception:
        try:
            return datetime.fromisoformat(s)
        except Exception:
            return None


def normalize(name: Union[str, None]) -> Optional[str]:
    """Normalize an entity string for consistent matching."""
    if not name:
        return None
    cleaned = str(name).strip().lower()
    return cleaned if cleaned else None


def sp_to_decimal(sp_str: Union[str, float, int, None]) -> Optional[float]:
    """Convert Starting Price / odds string to decimal odds.

    Supports fractional odds ("5/2"), favourite/joint-favourite/co-favourite
    qualifiers ("11/4F", "6/4jf", "2/1cf"), evens ("evens", "evs", "evsf"),
    and decimal strings ("3.25").
    """
    if sp_str is None:
        return None
    if isinstance(sp_str, (int, float)):
        f = safe_float(sp_str)
        return round(f, 4) if f is not None and f >= 1.0 else None

    s = str(sp_str).strip().lower()
    if not s:
        return None

    # Strip trailing favourite qualifiers (jf, cf, f) before keyword checks
    s = re.sub(r"(jf|cf|f)$", "", s).strip()
    if not s:
        return None

    if s in {"evens", "evs", "even", "sp"}:
        return 2.0

    if "/" in s:
        parts = s.split("/")
        if len(parts) != 2:
            return None
        try:
            num = float(parts[0].strip())
            denom = float(parts[1].strip())
            if denom <= 0 or num < 0:
                return None
            return round(num / denom + 1.0, 4)
        except Exception:
            return None

    try:
        val = float(s)
        return round(val, 4) if val >= 1.0 and not math.isnan(val) and not math.isinf(val) else None
    except Exception:
        return None


def parse_distance_beaten(dist_str: Union[str, float, int, None]) -> Optional[float]:
    """Parse distance beaten string to lengths."""
    if dist_str is None:
        return None
    if isinstance(dist_str, (int, float)):
        return safe_float(dist_str)

    dist = str(dist_str).strip().lower()
    if not dist:
        return None

    dist = dist.rstrip("l").strip()
    dist = dist.replace("\u00bd", " 1/2").replace("\u00bc", " 1/4").replace("\u00be", " 3/4")
    unicode_fractions = {
        "⅓": " 1/3",
        "⅔": " 2/3",
        "⅛": " 1/8",
        "⅜": " 3/8",
        "⅝": " 5/8",
        "⅞": " 7/8",
    }
    for uf, rep in unicode_fractions.items():
        if uf in dist:
            dist = dist.replace(uf, rep)
    dist = re.sub(r"\s+", " ", dist).strip()

    abbr = {
        "nk": 0.1,
        "nck": 0.1,
        "neck": 0.1,
        "hd": 0.05,
        "head": 0.05,
        "shd": 0.02,
        "short head": 0.02,
        "nse": 0.01,
        "nose": 0.01,
        "dist": 30.0,
    }
    if dist in abbr:
        return abbr[dist]

    match = re.match(r"^(\d+)\s+(\d+)/(\d+)$", dist)
    if match:
        whole, num, denom = match.groups()
        if float(denom) != 0:
            return float(whole) + float(num) / float(denom)

    match = re.match(r"^(\d+)/(\d+)$", dist)
    if match:
        num, denom = match.groups()
        if float(denom) != 0:
            return float(num) / float(denom)

    try:
        return float(dist)
    except Exception:
        pass

    for k, v in abbr.items():
        if dist.endswith(k):
            prefix = dist[: -len(k)].strip()
            try:
                return float(prefix) + v
            except Exception:
                return v

    return None


def parse_weight(w: Union[str, int, float, None]) -> Optional[int]:
    """Parse stone-lbs weight string ('9-2' -> 128 lbs) or integer lbs."""
    if w is None:
        return None
    if isinstance(w, (int, float)):
        return safe_int(w)
    s = str(w).strip()
    if not s:
        return None
    if "-" in s:
        try:
            stones, lbs = s.split("-", 1)
            return int(stones) * 14 + int(lbs)
        except Exception:
            return None
    return safe_int(s)


def extract_classgrade_num(s: Union[str, None]) -> int:
    """Extract numeric race class (1-7). Group/Grade/Listed map to their grade or 1."""
    if not s:
        return -1
    text = str(s).strip()
    m = re.search(r"(?:Class|Group|Grade)\s*(\d+)", text, re.IGNORECASE)
    if m:
        return int(m.group(1))
    if re.search(r"\bListed\b", text, re.IGNORECASE):
        return 1
    return -1


def extract_prize_money(s: Union[str, int, float, None]) -> int:
    """Extract integer prize money from '£25,000', '34753', or numeric values."""
    if s is None:
        return -1
    if isinstance(s, (int, float)):
        val = safe_int(s)
        return val if val is not None else -1
    text = str(s).strip()
    if not text:
        return -1
    m = re.search(r"£\s*([\d,]+)", text)
    if m:
        return int(m.group(1).replace(",", ""))
    m_plain = re.search(r"\b([\d,]+)\b", text)
    if m_plain:
        return int(m_plain.group(1).replace(",", ""))
    return -1


def parse_race_distance(distance_str: Union[str, None]) -> float:
    """Convert distance string like '1m 2f' to total furlongs."""
    if not distance_str:
        return 0.0
    text = str(distance_str)
    miles = re.search(r"(\d+)\s*m", text, re.IGNORECASE)
    furlongs = re.search(r"(\d+(?:\.\d+)?)\s*f", text, re.IGNORECASE)
    total_f = 0.0
    if miles:
        total_f += int(miles.group(1)) * 8.0
    if furlongs:
        total_f += float(furlongs.group(1))
    return total_f


def parse_section_label(label: str, total_f: float) -> tuple[float, float]:
    """Parse sectional timing label ('Start-5f', '5f-3f', '3f-Finish') to (start, end) furlongs from finish."""
    if label.startswith("Start-"):
        end = float(label.split("-")[1].replace("f", ""))
        start = float(total_f)
    elif label.endswith("-Finish"):
        start = float(label.split("-")[0].replace("f", ""))
        end = 0.0
    else:
        parts = label.split("-")
        start = float(parts[0].replace("f", ""))
        end = float(parts[1].replace("f", ""))
    return start, end


def safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None


def safe_int(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return int(f)
    except Exception:
        return None


def safe_bool(val: Any) -> Optional[bool]:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return val != 0
    s = str(val).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None
