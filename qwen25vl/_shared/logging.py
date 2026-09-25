"""Warning output for adapter stability checks."""
from datetime import datetime

def _timestamp():
    """生成当前时间字符串，作为日志前缀。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_log(log_file, message):
    """向日志文件追加一行文本。"""
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def append_warning_log(warning_log_file, source, message, also_print=True):
    """追加一条告警事件日志，并可选打印到终端。"""
    if not warning_log_file:
        return
    line = f"[{_timestamp()}] [{source}] {message}"
    if also_print:
        print(line)
    append_log(warning_log_file, line)

