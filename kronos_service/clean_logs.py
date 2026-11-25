# -*- coding: utf-8 -*-
"""
清理 kronos_service/logs 目录下超过指定天数的日志文件。

默认清理 30 天前的 .log 文件（按文件修改时间判断）。
适合放入 cron / 任务计划程序定时执行。

用法：
    python clean_logs.py                  # 清理 30 天前的日志
    python clean_logs.py --days 7         # 清理 7 天前的日志
    python clean_logs.py --dry-run        # 仅预览，不实际删除
    python clean_logs.py --logs-dir D:\\path\\to\\logs   # 指定日志目录


    0 1 * * * /usr/bin/python3 /path/to/kronos_service/clean_logs.py >> /dev/null 2>&1
"""
import argparse
import os
import sys
import time
from datetime import datetime


def clean_logs(log_dir: str, days: int, dry_run: bool = False) -> dict:
    """
    删除 log_dir 下修改时间早于 (now - days*86400) 的 .log 文件。

    :return: 统计信息 dict
    """
    result = {"deleted": 0, "failed": 0, "freed_bytes": 0, "skipped": 0}

    if not os.path.isdir(log_dir):
        print(f"[WARN] 日志目录不存在: {log_dir}")
        return result

    cutoff = time.time() - days * 86400
    cutoff_str = datetime.fromtimestamp(cutoff).strftime("%Y-%m-%d %H:%M:%S")
    print(f"日志目录: {log_dir}")
    print(f"清理阈值: {days} 天前（修改时间 < {cutoff_str}）")
    print("-" * 68)

    for name in sorted(os.listdir(log_dir)):
        path = os.path.join(log_dir, name)
        if not os.path.isfile(path):
            continue
        if not name.endswith(".log"):
            result["skipped"] += 1
            continue

        try:
            mtime = os.path.getmtime(path)
        except OSError as e:
            print(f"[ERROR] 无法获取 mtime: {name} ({e})")
            result["failed"] += 1
            continue

        if mtime >= cutoff:
            continue

        size = os.path.getsize(path)
        mtime_str = datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")

        if dry_run:
            print(f"[DRY-RUN] 将删除: {name}  (mtime={mtime_str}, {size / 1024:.1f} KB)")
            result["deleted"] += 1
            result["freed_bytes"] += size
        else:
            try:
                os.remove(path)
                print(f"[DELETED] {name}  (mtime={mtime_str}, {size / 1024:.1f} KB)")
                result["deleted"] += 1
                result["freed_bytes"] += size
            except OSError as e:
                print(f"[ERROR] 删除失败: {name} ({e})")
                result["failed"] += 1

    print("-" * 68)
    freed_mb = result["freed_bytes"] / 1024 / 1024
    action = "将删除" if dry_run else "已删除"
    print(f"{action} {result['deleted']} 个日志文件，释放 {freed_mb:.2f} MB")
    if result["failed"]:
        print(f"失败 {result['failed']} 个，跳过（非 .log）{result['skipped']} 个")
    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="清理旧日志文件")
    ap.add_argument("--days", type=int, default=30,
                    help="保留天数，默认 30（修改时间在此之前的 .log 会被删除）")
    ap.add_argument("--dry-run", action="store_true",
                    help="仅预览将删除的文件，不实际删除")
    ap.add_argument("--logs-dir", default=None,
                    help="日志目录路径，默认为脚本所在目录下的 logs/")
    args = ap.parse_args()

    if args.logs_dir:
        log_dir = os.path.abspath(args.logs_dir)
    else:
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

    clean_logs(log_dir, args.days, args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
