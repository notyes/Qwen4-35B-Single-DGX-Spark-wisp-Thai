import re
import sys

ANSI_COLOR = re.compile(rb"\x1b\[[0-9;]*m")
RUST_ACCESS_LOG = re.compile(
    rb"\(RustFrontend pid=\d+\)\s+INFO\s+.*"
    rb"\[access_log\.rs:\d+\]\s+HTTP response\s"
)
HEALTH_GET = re.compile(rb'\smethod=GET\s+uri="/health"\s')
OK_STATUS = re.compile(rb"\sstatus=200(?:\s|$)")


def main():
    output = sys.stdout.buffer
    for line in sys.stdin.buffer:
        plain = ANSI_COLOR.sub(b"", line)
        if RUST_ACCESS_LOG.search(plain) and HEALTH_GET.search(plain) and OK_STATUS.search(plain):
            continue
        output.write(line)
        output.flush()


if __name__ == "__main__":
    main()
