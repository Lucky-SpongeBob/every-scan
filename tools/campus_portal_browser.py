#!/usr/bin/env python3
"""Open the Go2 campus portal in an isolated SOCKS5 browser profile."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Open the campus login page through a workstation-local "
            "SOCKS5 tunnel to Go2."
        )
    )
    parser.add_argument("--proxy-host", default="127.0.0.1")
    parser.add_argument("--proxy-port", type=int, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--browser",
        default=os.environ.get("SCAN_CAMPUS_BROWSER", ""),
        help="Optional browser executable override",
    )
    parser.add_argument(
        "--profile-root",
        default=os.environ.get(
            "SCAN_CAMPUS_BROWSER_PROFILE_DIR",
            str(Path.home() / ".cache" / "scan-planner-campus-auth"),
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the generated browser invocation without launching it",
    )
    return parser.parse_args()


def find_browser(override):
    candidates = (
        ("firefox", "firefox"),
        ("google-chrome", "chrome"),
        ("google-chrome-stable", "chrome"),
        ("chromium", "chrome"),
        ("chromium-browser", "chrome"),
    )
    if override:
        path = shutil.which(override)
        if not path:
            raise RuntimeError("找不到指定的浏览器: %s" % override)
        lower = Path(path).name.lower()
        if "firefox" in lower:
            return "firefox", path
        if "chrom" in lower:
            return "chrome", path
        raise RuntimeError(
            "浏览器必须支持独立 SOCKS5 配置，当前文件不可用: %s"
            % path
        )

    for executable, family in candidates:
        path = shutil.which(executable)
        if path:
            return family, path
    raise RuntimeError(
        "未找到支持独立 SOCKS5 配置的 Firefox 或 Chrome/Chromium"
    )


def write_firefox_profile(profile, proxy_host, proxy_port):
    profile.mkdir(parents=True, exist_ok=True)
    profile.chmod(0o700)
    preferences = """
user_pref("network.proxy.type", 1);
user_pref("network.proxy.socks", "{host}");
user_pref("network.proxy.socks_port", {port});
user_pref("network.proxy.socks_version", 5);
user_pref("network.proxy.socks_remote_dns", true);
user_pref("network.proxy.failover_direct", false);
user_pref("network.proxy.no_proxies_on", "");
user_pref("browser.shell.checkDefaultBrowser", false);
user_pref("browser.startup.homepage_override.mstone", "ignore");
user_pref("datareporting.policy.dataSubmissionEnabled", false);
user_pref("toolkit.telemetry.reportingpolicy.firstRun", false);
""".format(
        host=proxy_host.replace("\\", "\\\\").replace('"', '\\"'),
        port=int(proxy_port),
    )
    user_js = profile / "user.js"
    user_js.write_text(preferences, encoding="utf-8")
    user_js.chmod(0o600)


def cleanup_old_profiles(root):
    cutoff = time.time() - 7 * 24 * 60 * 60
    try:
        entries = list(root.iterdir())
    except FileNotFoundError:
        return
    for entry in entries:
        if not entry.is_dir() or not entry.name.startswith("profile-"):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def build_invocation(
    family,
    executable,
    profile,
    proxy_host,
    proxy_port,
    url,
):
    if family == "firefox":
        command = [
            executable,
            "--profile",
            str(profile),
            "--no-remote",
            "--new-window",
            url,
        ]
    else:
        command = [
            executable,
            "--user-data-dir=%s" % profile,
            "--proxy-server=socks5://%s:%d" % (proxy_host, proxy_port),
            "--no-first-run",
            "--no-default-browser-check",
            "--new-window",
            url,
        ]
    return command


def main():
    args = parse_args()
    if not 1 <= args.proxy_port <= 65535:
        print("代理端口无效: %s" % args.proxy_port, file=sys.stderr)
        return 2
    if not args.url.startswith(("http://", "https://")):
        print("登录页面地址必须是 HTTP(S): %s" % args.url, file=sys.stderr)
        return 2

    try:
        family, executable = find_browser(args.browser)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    profile_root = Path(args.profile_root).expanduser()
    profile = profile_root / (
        "profile-%d-%d" % (os.getpid(), time.time_ns())
    )
    command = build_invocation(
        family,
        executable,
        profile,
        args.proxy_host,
        args.proxy_port,
        args.url,
    )
    result = {
        "browser": family,
        "executable": executable,
        "profile": str(profile),
        "proxy": "socks5://%s:%d" % (
            args.proxy_host,
            args.proxy_port,
        ),
        "url": args.url,
        "command": command,
    }
    if args.dry_run:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    profile_root.mkdir(parents=True, exist_ok=True)
    profile_root.chmod(0o700)
    cleanup_old_profiles(profile_root)
    if family == "firefox":
        write_firefox_profile(
            profile,
            args.proxy_host,
            args.proxy_port,
        )
    else:
        profile.mkdir(parents=True, exist_ok=True)
        profile.chmod(0o700)

    log_path = profile / "browser.log"
    with log_path.open("ab") as browser_log:
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=browser_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    time.sleep(0.8)
    return_code = process.poll()
    if return_code not in (None, 0):
        detail = ""
        try:
            detail = log_path.read_text(
                encoding="utf-8",
                errors="replace",
            )[-1200:]
        except OSError:
            pass
        print(
            "校园网登录浏览器启动失败（退出码 %s）" % return_code,
            file=sys.stderr,
        )
        if detail:
            print(detail, file=sys.stderr)
        return 1

    print(
        "已通过 Go2 SOCKS5 隧道打开校园网登录页: %s"
        % args.url
    )
    print("如浏览器未自动出现，请保留此页面并手动打开上面的地址。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
