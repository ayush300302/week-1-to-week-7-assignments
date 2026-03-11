# Day 10 - Part C: Interview Ready

# -------------------------------------------------------
# Q2: group_anagrams — using sorted() key + defaultdict
# -------------------------------------------------------

from collections import defaultdict


def group_anagrams(words: list) -> dict:
    """Groups words by their anagram signature (sorted characters).
    
    Args:
        words: list of lowercase strings
    
    Returns:
        dict mapping sorted-key to list of matching words
    
    Example:
        >>> group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat'])
        {'aet': ['eat', 'tea', 'ate'], 'ant': ['tan', 'nat'], 'abt': ['bat']}
    """
    anagram_map = defaultdict(list)

    for word in words:
        key = ''.join(sorted(word))    # e.g. 'eat' -> 'aet'
        anagram_map[key].append(word)

    return dict(anagram_map)


# -------------------------------------------------------
# Q3: Debugging char_freq — two bugs fixed
# -------------------------------------------------------

def char_freq_buggy(text):
    freq = {}
    for char in text:
        freq[char] += 1      # Bug 1: KeyError when key doesn't exist yet
    sorted_freq = sorted(freq, key=freq.get, reverse=True)
    return sorted_freq         # Bug 2: returns only keys, not (key, count) pairs


def char_freq_fixed(text: str) -> list:
    """Returns characters sorted by frequency, descending.
    
    Bug 1 fix: use .get(char, 0) to safely handle first occurrence
    Bug 2 fix: return list of (char, count) tuples instead of just keys
    """
    freq = {}
    for char in text:
        freq[char] = freq.get(char, 0) + 1    # Fix 1: safe default 0
    
    sorted_freq = sorted(freq.items(), key=lambda x: x[1], reverse=True)
    return sorted_freq                          # Fix 2: .items() gives (key, value) pairs


# -------------------------------------------------------
# Demo
# -------------------------------------------------------

if __name__ == "__main__":
    print("=" * 50)
    print("Q2: group_anagrams")
    print("=" * 50)
    words = ['eat', 'tea', 'tan', 'ate', 'nat', 'bat']
    result = group_anagrams(words)
    for key, group in result.items():
        print(f"  '{key}': {group}")

    print("\n  Edge cases:")
    print("  Empty list      :", group_anagrams([]))
    print("  Single word     :", group_anagrams(['hello']))
    print("  No anagram pairs:", group_anagrams(['abc', 'def', 'xyz']))

    print("\n" + "=" * 50)
    print("Q3: char_freq — bug fixes")
    print("=" * 50)
    test_text = "programming"
    print(f"\n  Input: '{test_text}'")
    print("  Fixed output:", char_freq_fixed(test_text))
