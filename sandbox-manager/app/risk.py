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