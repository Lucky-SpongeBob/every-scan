import importlib.util
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
BROWSER_SCRIPT = REPO_ROOT / "tools" / "campus_portal_browser.py"


def _load_browser_module():
    spec = importlib.util.spec_from_file_location(
        "campus_portal_browser",
        BROWSER_SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_firefox_profile_forces_remote_socks5_without_direct_fallback(
    tmp_path,
):
    module = _load_browser_module()
    profile = tmp_path / "profile-test"

    module.write_firefox_profile(profile, "127.0.0.1", 18080)

    preferences = (profile / "user.js").read_text(encoding="utf-8")
    assert 'user_pref("network.proxy.type", 1);' in preferences
    assert 'user_pref("network.proxy.socks", "127.0.0.1");' in preferences
    assert 'user_pref("network.proxy.socks_port", 18080);' in preferences
    assert (
        'user_pref("network.proxy.socks_remote_dns", true);'
        in preferences
    )
    assert (
        'user_pref("network.proxy.failover_direct", false);'
        in preferences
    )
    assert (profile / "user.js").stat().st_mode & 0o077 == 0


def test_firefox_invocation_uses_only_the_isolated_proxy_profile(
    tmp_path,
):
    module = _load_browser_module()
    profile = tmp_path / "profile-test"
    login_url = (
        "http://login.bjtu.edu.cn/a79.htm?"
        "userip=10.60.178.34"
    )

    command = module.build_invocation(
        "firefox",
        "/usr/bin/firefox",
        profile,
        "127.0.0.1",
        18080,
        login_url,
    )

    assert command == [
        "/usr/bin/firefox",
        "--profile",
        str(profile),
        "--no-remote",
        "--new-window",
        login_url,
    ]
