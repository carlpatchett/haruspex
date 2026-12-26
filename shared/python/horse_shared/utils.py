"""
Common Utilities

Shared utility functions for data parsing, normalization, and transformation
in the Haruspex horse racing platform.
"""

import re
import math
from datetime import datetime
from typing import Optional, Union


def parse_date(date_str: Union[str, None]) -> Optional[datetime]:
    """
    Parse a date string into a datetime object.
    
    Supports formats:
    - YYYY-MM-DD
    - ISO format (YYYY-MM-DDTHH:MM:SS)
    
    Args:
        date_str: Date string to parse
        
    Returns:
        datetime object or None if parsing fails
    """
    if not date_str:
        return None
        
    try:
        return datetime.strptime(date_str, '%Y-%m-%d')
    except Exception:
        try:
            return datetime.fromisoformat(date_str)
        except Exception:
            return None


def normalize(name: Union[str, None]) -> Optional[str]:
    """
    Normalize a name string for consistent comparison.
    
    - Strips whitespace
    - Converts to lowercase
    
    Args:
        name: Name string to normalize
        
    Returns:
        Normalized string or None
    """
    return name.strip().lower() if name else None


def sp_to_decimal(sp_str: Union[str, None]) -> Optional[float]:
    """
    Convert starting price (SP) string to decimal odds.
    
    Examples:
    - "5/2" -> 3.5
    - "11/4" -> 3.75
    - "evens" -> 2.0
    - "6/4F" (favourite) -> 2.5
    
    Args:
        sp_str: Starting price string
        
    Returns:
        Decimal odds or None if parsing fails
    """
    if not sp_str or not isinstance(sp_str, str):
        return None
        
    sp_str = sp_str.strip().lower()
    
    # Handle special cases
    if sp_str in ['sp', 'evens']:
        return 2.0
        
    # Remove favourite marker
    sp_str = sp_str.replace('f', '')
    
    # Handle fractional odds (e.g., "5/2")
    if '/' in sp_str:
        try:
            num, denom = sp_str.split('/')
            num = float(num)
            denom = float(denom)
            if denom == 0:
                return None
            return round(num / denom + 1, 3)
        except Exception:
            return None
            
    # Try to parse as decimal
    try:
        return float(sp_str)
    except Exception:
        return None


def parse_distance_beaten(dist_str: Union[str, None]) -> Optional[float]:
    """
    Parse distance beaten string to numeric value in lengths.
    
    Handles:
    - Fractions: "1/2", "3/4"
    - Mixed: "2 1/2"
    - Abbreviations: "nk" (neck), "hd" (head), "dist" (distance)
    - Unicode fractions: ½, ¼, ¾
    
    Args:
        dist_str: Distance beaten string
        
    Returns:
        Distance in lengths or None if parsing fails
    """
    if not dist_str or not isinstance(dist_str, str):
        return None
        
    dist = dist_str.strip().lower()
    
    # Replace unicode fractions
    dist = dist.replace('\u00bd', '1/2').replace('\u00bc', '1/4').replace('\u00be', '3/4')
    
    unicode_fractions = {
        '½': 0.5, '¼': 0.25, '¾': 0.75,
        '⅓': 1/3, '⅔': 2/3,
        '⅛': 0.125, '⅜': 0.375, '⅝': 0.625, '⅞': 0.875
    }
    
    for uf, val in unicode_fractions.items():
        if uf in dist:
            dist = dist.replace(uf, f' {val}')
            
    # Common abbreviations
    abbr = {
        'nk': 0.1, 'nck': 0.1, 'neck': 0.1,
        'hd': 0.05, 'head': 0.05,
        'shd': 0.02, 'short head': 0.02,
        'nse': 0.01, 'nose': 0.01,
        'dist': 30.0
    }
    
    for k, v in abbr.items():
        if dist == k:
            return v
            
    # Replace common text fractions
    dist = dist.replace(' 1/2', '.5').replace(' 1/4', '.25').replace(' 3/4', '.75')
    
    # Mixed fractions (e.g., '1 1/2', '2 1/4')
    match = re.match(r'^(\d+)\s+(\d)/(\d)$', dist)
    if match:
        whole, num, denom = match.groups()
        try:
            return float(whole) + float(num)/float(denom)
        except Exception:
            return None
            
    # Pure fraction (e.g., '1/2')
    match = re.match(r'^(\d+)/(\d+)$', dist)
    if match:
        num, denom = match.groups()
        try:
            return float(num)/float(denom)
        except Exception:
            return None
            
    # Decimal or integer
    try:
        return float(dist)
    except Exception:
        pass
        
    # Abbreviation as part (e.g., '2nk')
    for k, v in abbr.items():
        if dist.endswith(k):
            try:
                num = float(dist[:-len(k)].strip())
                return num + v
            except Exception:
                return v
                
    return None


def parse_weight(w: Union[str, None]) -> Optional[int]:
    """
    Parse weight string to total pounds.
    
    Format: "9-2" = 9 stone 2 pounds = 128 pounds
    (1 stone = 14 pounds)
    
    Args:
        w: Weight string
        
    Returns:
        Weight in pounds or None
    """
    if not w or not isinstance(w, str):
        return None
        
    if '-' in w:
        try:
            stones, lbs = w.split('-')
            return int(stones) * 14 + int(lbs)
        except:
            return None
            
    try:
        return int(w)
    except:
        return None


def extract_classgrade_num(s: Union[str, None]) -> int:
    """
    Extract numeric class from class grade string.
    
    Examples:
    - "Class 2" -> 2
    - "Class 4 Handicap" -> 4
    
    Args:
        s: Class grade string
        
    Returns:
        Class number (1-7) or -1 if not found
    """
    if not s:
        return -1
        
    m = re.search(r'Class\s*(\d+)', str(s), re.IGNORECASE)
    return int(m.group(1)) if m else -1


def extract_prize_money(s: Union[str, None]) -> int:
    """
    Extract numeric prize money from string.
    
    Examples:
    - "£25,000" -> 25000
    - "£100,000 total" -> 100000
    
    Args:
        s: Prize money string
        
    Returns:
        Prize money as integer or -1 if not found
    """
    if not s:
        return -1
        
    m = re.search(r'£([\d,]+)', str(s))
    return int(m.group(1).replace(',', '')) if m else -1


def parse_race_distance(distance_str: Union[str, None]) -> int:
    """
    Convert race distance string to total furlongs.
    
    Examples:
    - "1m 2f" -> 10 furlongs (1 mile = 8 furlongs + 2 furlongs)
    - "6f" -> 6 furlongs
    - "2m 4f" -> 20 furlongs
    
    Args:
        distance_str: Distance string
        
    Returns:
        Total furlongs or 0 if parsing fails
    """
    if not distance_str:
        return 0
        
    miles = re.search(r'(\d+)m', distance_str, re.IGNORECASE)
    furlongs = re.search(r'(\d+)f', distance_str, re.IGNORECASE)
    
    total_f = 0
    if miles:
        total_f += int(miles.group(1)) * 8
    if furlongs:
        total_f += int(furlongs.group(1))
        
    return total_f


def safe_float(val: any) -> Optional[float]:
    """
    Safely convert a value to float, handling NaN and Inf.
    
    Args:
        val: Value to convert
        
    Returns:
        Float value or None if invalid
    """
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return f
    except Exception:
        return None


def safe_int(val: any) -> Optional[int]:
    """
    Safely convert a value to int, handling NaN and Inf.
    
    Args:
        val: Value to convert
        
    Returns:
        Integer value or None if invalid
    """
    try:
        i = int(float(val))
        if math.isnan(i) or math.isinf(i):
            return None
        return i
    except Exception:
        return None


def parse_section_label(label: str, total_f: int) -> tuple[float, float]:
    """
    Parse sectional timing label to start and end points.
    
    Examples:
    - "Start-9f" with total_f=10 -> (10.0, 9.0)
    - "9f-8f" -> (9.0, 8.0)
    - "1f-Finish" -> (1.0, 0.0)
    
    Args:
        label: Sectional label
        total_f: Total race distance in furlongs
        
    Returns:
        Tuple of (start_furlongs_from_finish, end_furlongs_from_finish)
    """
    if label.startswith('Start-'):
        end = float(label.split('-')[1].replace('f', ''))
        start = total_f
    elif label.endswith('-Finish'):
        start = float(label.split('-')[0].replace('f', ''))
        end = 0.0
    else:
        start = float(label.split('-')[0].replace('f', ''))
        end = float(label.split('-')[1].replace('f', ''))
        
    return start, end


def get_race_key(race: dict) -> tuple:
    """
    Generate a unique key for a race.
    
    Args:
        race: Race dictionary
        
    Returns:
        Tuple of (track, date, racetime) for identification
    """
    return (race.get('Track', ''), race.get('Date', ''), race.get('RaceTime', ''))

