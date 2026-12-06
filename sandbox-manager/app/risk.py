"""Risk score (0-100) and the reasons behind a verdict.

The One-Class SVM says *whether* a load looked abnormal. These rules say *what*
the model actually did, read from the full strace log, so a report can show
evidence ("started /bin/sh") next to the classifier's number.

The rules were checked against every trace on this machine (2026-12-05):
17 benign Hugging Face models and 23 earlier scans. None fired on a benign
model. Two harmless start-up calls made by every model are deliberately
ignored: ``bind(AF_INET6, port 0)`` and reading ``/proc/self/environ``.

Score = classifier part + rule points, capped at 100:

| Part | Points |
|---|---|
| Classifier verdict malicious | 50, plus up to 10 more as the score falls below 0 |
| Classifier verdict inconclusive | 20 |
| Started another program while loading | 40 |
| Outbound network connection attempt | 35 |
| Read a sensitive file (passwords, keys, other processes) | 20 |
| Wrote a file outside /tmp | 15 |
| Pickle imports functions that can run code (static read) | 10 |
| Model failed to load | 5 |

Level: 70+ critical, 40+ high, 20+ medium, otherwise low.
"""
import re

EXEC = re.compile(r'execve\("([^"]*)"[^\n]*')
NETWORK = re.compile(r'\b(?:connect|sendto|sendmsg)\(\d+, \{sa_family=AF_INET6?,[^\n]*'
                     r'|\b(?:listen|accept4?)\(\d+[^\n]*')
OPEN = re.compile(r'\b(?:openat|open|creat|newfstatat|stat|access|faccessat2?)\('
                  r'(?:AT_FDCWD, |\d+, )?"([^"]+)"([^\n]*)')
SENSITIVE = re.compile(r'^(?:/etc/(?:passwd|shadow|gshadow|sudoers|ssh/)|/root/|/home/|.*/\.ssh/|.*/\.aws/'
                       r'|.*/\.bash_history|/proc/(?!self/)[^/]+/environ|/var/run/docker\.sock|/run/docker\.sock)')
WRITE_FLAGS = re.compile(r'O_WRONLY|O_RDWR|O_CREAT')
WRITE_OK = ('/tmp', '/dev/', '/proc/self/')

RULES = {
    'EXEC': ('Started other programs while loading', 'critical', 40, 'System calls'),
    'NET': ('Tried to connect to the network while loading', 'critical', 35, 'System calls'),
    'SECRETS': ('Read sensitive files while loading', 'suspicious', 20, 'System calls'),
    'WRITE': ('Wrote files outside the temporary folder', 'suspicious', 15, 'System calls'),
    'PICKLE': ('Pickle imports functions that can run code', 'suspicious', 10, 'Pickle contents'),
    'LOAD': ('The model failed to load', 'warning', 5, 'Loading'),
}


def evidence(trace):
    """Rule hits in a full strace log: {rule id: [evidence lines]}."""
    hits = {}
    # The first execve starts the runner itself; anything after it came from the load.
    execs = [m[0] for m in EXEC.finditer(trace)][1:]
    if execs:
        hits['EXEC'] = execs
    nets = [m[0] for m in NETWORK.finditer(trace)]
    if nets:
        hits['NET'] = nets
    opened = [(m[1], m[2]) for m in OPEN.finditer(trace)]
    secrets = sorted({path for path, _ in opened if SENSITIVE.match(path)})
    if secrets:
        hits['SECRETS'] = secrets
    writes = sorted({path for path, rest in opened if WRITE_FLAGS.search(rest) and not path.startswith(WRITE_OK)})
    if writes:
        hits['WRITE'] = writes
    return hits


def assess(verdict, score, exit_code, trace, risky_imports=()):
    """Risk score, level and reasons for one scan."""
    reasons, total = [], 0
    if verdict == 'malicious':
        points = 50 + (min(10, round(abs(score) * 10)) if score is not None else 0)
        reasons.append(dict(id='CLASSIFIER', title='System-call profile is anomalous', severity='critical',
                            points=points, category='Classifier',
                            detail='The One-Class SVM scored this load as unlike any benign model it learned.',
                            evidence=f'decision score {score:.4f} (below 0 is anomalous)' if score is not None else ''))
        total += points
    elif verdict == 'inconclusive':
        reasons.append(dict(id='CLASSIFIER', title='No reliable verdict', severity='warning', points=20,
                            category='Classifier', detail='The classifier could not give a trustworthy answer.',
                            evidence=f'decision score {score:.4f}' if score is not None else 'no score produced'))
        total += 20
    hits = evidence(trace or '')
    if risky_imports:
        hits['PICKLE'] = list(risky_imports)
    if exit_code:
        hits['LOAD'] = [f'exit code {exit_code}']
    for rule, found in hits.items():
        title, severity, points, category = RULES[rule]
        reasons.append(dict(id=rule, title=title, severity=severity, points=points, category=category,
                            detail=f'{len(found)} occurrence(s) recorded.', evidence=found[0][:300]))
        total += points
    total = min(100, total)
    level = 'critical' if total >= 70 else 'high' if total >= 40 else 'medium' if total >= 20 else 'low'
    return dict(score=total, level=level, reasons=reasons)
