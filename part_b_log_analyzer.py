# Day 10 - Part B: Server Log Analyzer
# Uses Counter and defaultdict to analyze simulated server logs

from collections import Counter, defaultdict
import re

# ---- Simulated server log (mimics Python logging module format) ----
# Format: TIMESTAMP - LEVEL - MODULE - MESSAGE
raw_logs = [
    "2026-03-06 08:01:12 - INFO    - auth      - User 'admin' logged in successfully",
    "2026-03-06 08:02:05 - INFO    - auth      - User 'alice' logged in successfully",
    "2026-03-06 08:03:44 - WARNING - db        - Slow query detected (took 3.2s)",
    "2026-03-06 08:04:11 - ERROR   - db        - Connection timeout after 30s",
    "2026-03-06 08:05:00 - INFO    - api       - GET /products returned 200",
    "2026-03-06 08:05:33 - ERROR   - api       - POST /orders failed: invalid payload",
    "2026-03-06 08:06:15 - INFO    - auth      - User 'bob' logged in successfully",
    "2026-03-06 08:07:02 - ERROR   - db        - Connection timeout after 30s",
    "2026-03-06 08:07:45 - CRITICAL- db        - Database unreachable: max retries exceeded",
    "2026-03-06 08:08:10 - INFO    - api       - GET /users returned 200",
    "2026-03-06 08:09:00 - WARNING - api       - Rate limit reached for IP 192.168.1.5",
    "2026-03-06 08:09:30 - ERROR   - auth      - Invalid token for user 'charlie'",
    "2026-03-06 08:10:01 - ERROR   - api       - POST /orders failed: invalid payload",
    "2026-03-06 08:10:45 - INFO    - cache     - Cache hit ratio: 87%",
    "2026-03-06 08:11:22 - ERROR   - db        - Connection timeout after 30s",
    "2026-03-06 08:12:00 - WARNING - cache     - Cache memory usage above 80%",
    "2026-03-06 08:12:40 - INFO    - api       - GET /products returned 200",
    "2026-03-06 08:13:15 - ERROR   - auth      - Invalid token for user 'dave'",
    "2026-03-06 08:14:00 - CRITICAL- api       - Unhandled exception in /checkout endpoint",
    "2026-03-06 08:15:10 - INFO    - db        - Connection pool refreshed successfully",
]


def parse_log_line(line: str) -> dict:
    """Parses a single log line into a structured dict.
    Returns empty dict if line doesn't match expected format."""
    pattern = r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) - (\w+)\s*- (\w+)\s*- (.+)$'
    match = re.match(pattern, line.strip())
    if not match:
        return {}
    return {
        'timestamp': match.group(1),
        'level':     match.group(2).strip(),
        'module':    match.group(3).strip(),
        'message':   match.group(4).strip()
    }


def analyze_logs(logs: list) -> dict:
    """Main analyzer. Returns a summary with error stats, top modules, etc."""
    
    parsed = [parse_log_line(line) for line in logs]
    parsed = [entry for entry in parsed if entry]  # drop failed parses

    # -- Counter: level distribution and message frequency --
    level_counter   = Counter(entry['level']   for entry in parsed)
    module_counter  = Counter(entry['module']  for entry in parsed)
    message_counter = Counter(
        entry['message'] for entry in parsed
        if entry.get('level') in ('ERROR', 'CRITICAL')
    )

    # -- defaultdict: group errors by module --
    errors_by_module = defaultdict(list)
    for entry in parsed:
        if entry.get('level') in ('ERROR', 'CRITICAL'):
            errors_by_module[entry['module']].append(entry['message'])

    total = len(parsed)
    error_count = sum(
        count for level, count in level_counter.items()
        if level in ('ERROR', 'CRITICAL')
    )

    summary = {
        'total_entries':     total,
        'error_rate':        f"{round((error_count / total) * 100, 1)}%",
        'level_distribution':dict(level_counter),
        'top_errors':        message_counter.most_common(3),
        'busiest_module':    module_counter.most_common(1)[0][0] if module_counter else None,
        'module_activity':   dict(module_counter),
        'errors_by_module':  dict(errors_by_module)
    }
    return summary


if __name__ == "__main__":
    print("=" * 55)
    print("PARSING SAMPLE LOG LINES")
    print("=" * 55)
    for line in raw_logs[:3]:
        print(parse_log_line(line))

    print("\n" + "=" * 55)
    print("LOG ANALYSIS SUMMARY")
    print("=" * 55)
    report = analyze_logs(raw_logs)

    print(f"\n  Total log entries : {report['total_entries']}")
    print(f"  Error rate        : {report['error_rate']}")
    print(f"  Busiest module    : {report['busiest_module']}")

    print("\n  Level Distribution:")
    for level, count in report['level_distribution'].items():
        print(f"    {level:<10}: {count}")

    print("\n  Top 3 Error Messages:")
    for msg, count in report['top_errors']:
        print(f"    [{count}x] {msg}")

    print("\n  Errors Grouped by Module:")
    for module, errors in report['errors_by_module'].items():
        print(f"    {module}:")
        for e in errors:
            print(f"      - {e}")
