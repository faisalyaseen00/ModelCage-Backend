"""strace parsing and feature rows (adapted from the DynaHug research code,
src/strace_analyzer.py, MIT licence: see THIRD_PARTY_LICENSE).

Two strace runs are made per model, exactly as the reference pipeline does:
  * ``strace -c -f``  -> summary table  -> syscall counts (presence/frequency)
  * ``strace -f``     -> full log       -> syscall and process n-grams

Feature keys match the pretrained release's tables, so rows from ModelCage and
from its published parquet files can be mixed: ``<syscall>``, ``seq_<a>_<b>`` and
``proc_seq_P1:<a>_P2:<b>``.
"""
from collections import Counter
from pathlib import Path
import re

VOCABULARY_FILE = Path(__file__).with_name('syscalls.txt')
# 360 syscall names from the pretrained release's classifier/syscalls.txt (MIT licence).
SYSCALLS = tuple(line.strip() for line in VOCABULARY_FILE.read_text().splitlines() if line.strip())
_NAME = re.compile(r'[a-z_][a-z0-9_]*')
# "1234 openat(AT_FDCWD, ...) = 3", also "[pid 1234] ..." when strace writes it.
_LINE = re.compile(r'^(?:\[pid\s+)?(\d+)\]?\s+([a-z_][a-z0-9_]*)\((.*)$')
_RESULT = re.compile(r'\)\s+=\s+(.+?)\s*$')


def parse_counts(text):
    """``strace -c`` table -> {syscall: calls}. Same rules as parse_strace_count."""
    counts = {}
    for line in text.splitlines():
        parts = line.split()
        if line.startswith(('% time', '------', '100.00')) or line.endswith('...>') or len(parts) < 5:
            continue
        if parts[3].isdigit() and _NAME.fullmatch(parts[-1]):
            counts[parts[-1]] = int(parts[3])
    return counts