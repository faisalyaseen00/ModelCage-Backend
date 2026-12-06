"""Synthetic strace output for unit tests; never integration evidence."""

LOG = '''42 execve("/usr/src/app/.venv/bin/python", ["python", "inference.py"], 0x7ffd /* 3 vars */) = 0
42 openat(AT_FDCWD, "/tmp/modelcage/x/model.pkl", O_RDONLY|O_CLOEXEC) = 3
42 read(3, "\\x80\\x04"..., 4096) = 20
42 close(3) = 0
42 exit_group(0) = ?
42 +++ exited with 0 +++
'''
COUNT = '''% time     seconds  usecs/call     calls    errors syscall
------ ----------- ----------- --------- --------- ----------------
 40.00    0.000008           8         1           execve
 30.00    0.000006           6         1           openat
 20.00    0.000004           4         1           read
 10.00    0.000002           2         1           close
------ ----------- ----------- --------- --------- ----------------
100.00    0.000020           5         4           total
'''


class FakeTracer:
    """Stands in for DynamicAnalyzer.trace_pair; records each payload it was given."""

    def __init__(self, *, exit_code=0, output='', log=LOG, count_log=COUNT, error=None):
        self.exit_code, self.output, self.log, self.count_log, self.error = exit_code, output, log, count_log, error
        self.calls = []

    def trace_pair(self, payload, suffix='.bin', progress=None):
        self.calls.append((payload, suffix))
        if progress:
            progress('tracing_log', 'Run 1/2: strace -f full log in a new container')
        if self.error:
            raise self.error
        if progress:
            progress('tracing_counts', 'Run 2/2: strace -c -f syscall counts in a new container')
        return dict(exit_code=self.exit_code, log_exit_code=self.exit_code, log=self.log,
                    count_log=self.count_log, output=self.output)
