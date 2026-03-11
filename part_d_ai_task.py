# Day 10 - Part D: AI-Augmented Task
# Prompt used:
# "Write a Python function that takes two dictionaries representing student grades
#  from two different semesters and produces a merged report showing: combined GPA,
#  grade trend (improving/declining/stable), and subjects common to both semesters.
#  Use defaultdict and dict comprehension."

# ---- AI Output (from Claude) — pasted as-is ----
# The AI gave a reasonable solution but had a few issues:
# 1. Trend used a hardcoded threshold — not flexible
# 2. No type hints or docstrings
# 3. Didn't handle empty dict inputs (would crash on ZeroDivisionError)
# 4. Used plain dict instead of defaultdict where it made sense
# 5. 'common_subjects' was correct but didn't show grades side by side

# ---- My Improved Version ----

from collections import defaultdict


def merge_grade_report(
    sem1: dict[str, float],
    sem2: dict[str, float],
    trend_threshold: float = 0.1
) -> dict:
    """Merges grade dicts from two semesters into a summary report.

    Args:
        sem1: dict of {subject: grade} for semester 1
        sem2: dict of {subject: grade} for semester 2
        trend_threshold: min GPA change to count as improving/declining

    Returns:
        dict with combined_gpa, gpa_sem1, gpa_sem2, trend,
        common_subjects, and all_subjects summary

    Example:
        >>> sem1 = {'Math': 8.5, 'Physics': 7.0, 'English': 9.0}
        >>> sem2 = {'Math': 9.0, 'Physics': 7.5, 'Chemistry': 8.0}
        >>> report = merge_grade_report(sem1, sem2)
    """
    # Edge case: both empty
    if not sem1 and not sem2:
        return {'error': 'Both semesters are empty'}

    def _gpa(grades: dict) -> float:
        """Calculates average GPA safely."""
        if not grades:
            return 0.0
        return round(sum(grades.values()) / len(grades), 2)

    gpa1 = _gpa(sem1)
    gpa2 = _gpa(sem2)

    # Combined GPA across both semesters (only non-empty ones count)
    all_grades = list(sem1.values()) + list(sem2.values())
    combined_gpa = round(sum(all_grades) / len(all_grades), 2) if all_grades else 0.0

    # Grade trend
    diff = gpa2 - gpa1
    if abs(diff) < trend_threshold:
        trend = 'stable'
    elif diff > 0:
        trend = 'improving'
    else:
        trend = 'declining'

    # Common subjects with grades from both semesters
    common_subjects = {
        subj: {'sem1': sem1[subj], 'sem2': sem2.get(subj)}
        for subj in sem1
        if subj in sem2
    }

    # All subjects summary using defaultdict
    all_subjects = defaultdict(dict)
    for subj, grade in sem1.items():
        all_subjects[subj]['sem1'] = grade
    for subj, grade in sem2.items():
        all_subjects[subj]['sem2'] = grade

    return {
        'gpa_sem1':       gpa1,
        'gpa_sem2':       gpa2,
        'combined_gpa':   combined_gpa,
        'trend':          trend,
        'common_subjects': common_subjects,
        'all_subjects':   dict(all_subjects)
    }


if __name__ == "__main__":
    print("=" * 55)
    print("GRADE REPORT — Normal Case")
    print("=" * 55)
    sem1 = {'Math': 8.5, 'Physics': 7.0, 'English': 9.0, 'Chemistry': 6.5}
    sem2 = {'Math': 9.2, 'Physics': 7.8, 'English': 9.1, 'Biology': 8.0}
    report = merge_grade_report(sem1, sem2)
    for key, value in report.items():
        print(f"  {key}: {value}")

    print("\n" + "=" * 55)
    print("GRADE REPORT — Declining Trend")
    print("=" * 55)
    sem1b = {'Math': 9.5, 'English': 9.0}
    sem2b = {'Math': 7.0, 'English': 7.5}
    report2 = merge_grade_report(sem1b, sem2b)
    print(f"  GPA sem1: {report2['gpa_sem1']}, GPA sem2: {report2['gpa_sem2']}")
    print(f"  Trend: {report2['trend']}")

    print("\n" + "=" * 55)
    print("GRADE REPORT — Edge Case: One empty semester")
    print("=" * 55)
    report3 = merge_grade_report({}, {'Math': 8.0, 'Science': 7.5})
    print(f"  Combined GPA: {report3['combined_gpa']}, Trend: {report3['trend']}")

    print("\n" + "=" * 55)
    print("GRADE REPORT — Edge Case: Both empty")
    print("=" * 55)
    print(f"  {merge_grade_report({}, {})}")
