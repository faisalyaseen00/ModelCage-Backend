"""Risk score and behaviour rules (app/risk.py) on small strace excerpts."""
from app.risk import assess, evidence

RUNNER = '1     execve("/usr/src/app/.venv/bin/python", ["python", "inference.py"], 0x7ffd /* 3 vars */) = 0\n'
# Made by every model at Python start-up; must never count.
STARTUP = ('24    bind(3, {sa_family=AF_INET6, sin6_port=htons(0), sin6_flowinfo=htonl(0), '
           'inet_pton(AF_INET6, "::1", &sin6_addr), sin6_scope_id=0}, 28) = 0\n'
           '1     openat(AT_FDCWD, "/proc/self/environ", O_RDONLY|O_CLOEXEC) = 3\n'
           '1     openat(AT_FDCWD, "/tmp/torch_cache/x", O_WRONLY|O_CREAT|O_TRUNC, 0666) = 4\n'
           '1     connect(5, {sa_family=AF_UNIX, sun_path="/var/run/nscd/socket"}, 110) = -1 ENOENT\n')
SHELL = '30    execve("/bin/sh", ["sh", "-c", "id"], 0x55 /* 3 vars */) = 0\n'
CONNECT = '24    connect(4, {sa_family=AF_INET, sin_port=htons(4444), sin_addr=inet_addr("192.0.2.1")}, 16) = -1 ENETUNREACH\n'
PASSWD = '31    openat(AT_FDCWD, "/etc/passwd", O_RDONLY|O_CLOEXEC) = 3\n'
WRITE = '31    openat(AT_FDCWD, "/usr/src/app/payload.py", O_WRONLY|O_CREAT|O_TRUNC, 0666) = -1 EROFS\n'


def test_benign_startup_calls_do_not_fire_rules():
    assert evidence(RUNNER + STARTUP) == {}
    result = assess('benign', 0.12, 0, RUNNER + STARTUP)
    assert result == dict(score=0, level='low', reasons=[])


def test_each_rule_fires_on_its_behaviour():
    hits = evidence(RUNNER + STARTUP + SHELL + CONNECT + PASSWD + WRITE)
    assert hits['EXEC'][0].startswith('execve("/bin/sh"')
    assert '192.0.2.1' in hits['NET'][0]
    assert hits['SECRETS'] == ['/etc/passwd']
    assert hits['WRITE'] == ['/usr/src/app/payload.py']


def test_injected_shell_payload_is_critical():
    result = assess('malicious', -1.35, 0, RUNNER + STARTUP + SHELL + PASSWD)
    assert result['level'] == 'critical' and result['score'] == 100
    assert [r['id'] for r in result['reasons']] == ['CLASSIFIER', 'EXEC', 'SECRETS']


def test_classifier_flag_alone_is_high_not_critical():
    result = assess('malicious', -0.61, 0, RUNNER + STARTUP)
    assert result['score'] == 56 and result['level'] == 'high'


def test_inconclusive_and_static_imports_and_load_failure():
    result = assess('inconclusive', -1.016, 1, RUNNER, risky_imports=['posix system'])
    assert result['score'] == 20 + 10 + 5 and result['level'] == 'medium'
    assert {r['id'] for r in result['reasons']} == {'CLASSIFIER', 'PICKLE', 'LOAD'}
