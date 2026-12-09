"""strace parsing and feature rows (adapted from the pretrained research code,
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


def parse_log(text):
    """Full ``strace -f`` log -> list of (pid, syscall, arguments, return value)."""
    calls = []
    for line in text.splitlines():
        match = _LINE.match(line.strip())
        if not match:
            continue  # signals, exits and "<... resumed>" lines carry no new call
        result = _RESULT.search(match[3])
        calls.append((int(match[1]), match[2], match[3][:512], result[1][:128] if result else None))
    return calls


def ngrams(sequence, n):
    return Counter(tuple(sequence[i:i + n]) for i in range(len(sequence) - n + 1))


def sequences(calls, n=2):
    """Reference parse_strace_seq: syscall n-grams and P1/P2-renamed process n-grams."""
    names, processes, pids = [], [], {}
    for pid, name, _, _ in calls:
        names.append(name)
        processes.append((pids.setdefault(pid, f'P{len(pids) + 1}'), name))
    if len(names) < n:
        return Counter(), Counter()
    return ngrams(names, n), ngrams(processes, n)


def feature_row(counts, calls, n=2):
    """One training-table row: raw counts plus seq_* and proc_seq_* columns."""
    row = dict(counts)
    syscall_grams, process_grams = sequences(calls, n)
    row.update({'seq_' + '_'.join(gram): count for gram, count in syscall_grams.items()})
    row.update({'proc_seq_' + '_'.join(f'{p}:{s}' for p, s in gram): count
                for gram, count in process_grams.items()})
    return row


_FLAGS = {'O_WRONLY': 1, 'O_RDWR': 2, 'O_CREAT': 0x40, 'O_TRUNC': 0x200, 'O_APPEND': 0x400}
_PROT = {'PROT_READ': 1, 'PROT_WRITE': 2, 'PROT_EXEC': 4}
_QUOTED = re.compile(r'"((?:\\.|[^"\\])*)"')
_IP = re.compile(r'inet_(?:addr|pton)\((?:AF_INET6?, )?"([^"]+)"\)')


def _bits(text, table):
    return sum(value for name, value in table.items() if re.search(rf'\b{name}\b', text))


def events(calls, analysis_id):
    """Enter/exit records shaped like the observation policy's input (observations.py)."""
    records = []
    for pid, name, arguments, result in calls:
        args = {}
        quoted = _QUOTED.search(arguments)
        if quoted and name not in {'read', 'write', 'sendto', 'recvfrom', 'sendmsg', 'recvmsg'}:
            args['pathname'] = quoted[1]
        if name in {'open', 'openat', 'creat'}:
            args['flags'] = _bits(arguments, _FLAGS)
        elif name in {'clone', 'clone3'}:
            args['flags'] = 0x10000 if 'CLONE_THREAD' in arguments else 0
        elif name in {'mmap', 'mprotect'}:
            args['prot'] = _bits(arguments, _PROT)
            args['addr'] = arguments.split(',', 1)[0]
        ip = _IP.search(arguments)
        if ip:
            args['address'] = {'ip': ip[1]}
        enter = len(records) + 1
        records.append(dict(analysis_id=analysis_id, sequence=enter, phase='enter', syscall_name=name,
                            process_id=pid, arguments=args))
        if result is not None:
            records.append(dict(analysis_id=analysis_id, sequence=enter + 1, phase='exit', syscall_name=name,
                                process_id=pid, entry_sequence=enter, return_value=result,
                                error_status=result.startswith('-1') or None))
    return records


def summary(counts, calls):
    """Small, model-agnostic facts for reports (never used for classification)."""
    pids = {pid for pid, _, _, _ in calls}
    return {
        'total_calls': sum(counts.values()),
        'distinct_syscalls': len(counts),
        'processes': len(pids),
        'unknown_syscalls': sorted(set(counts) - set(SYSCALLS)),
    }
