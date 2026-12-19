import os
from pathlib import Path
import sys


if not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt  # noqa: E402
from PyQt5.QtTest import QTest  # noqa: E402
from PyQt5.QtWidgets import QApplication  # noqa: E402


WORKSPACE = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(WORKSPACE / "tools"))

from bev_viewer import BevView  # noqa: E402


def _application():
    return QApplication.instance() or QApplication([])


def test_m_toggles_between_fused_local_and_hsgm_global():
    app = _application()
    view = BevView()
    view.show()
    app.processEvents()

    assert view.view_mode == "fused_local"

    QTest.keyClick(view, Qt.Key_M)
    assert view.view_mode == "hsgm"

    QTest.keyClick(view, Qt.Key_M)
    assert view.view_mode == "fused_local"

    view.close()


def test_number_keys_keep_legacy_bev_modes_available():
    app = _application()
    view = BevView()
    view.show()
    app.processEvents()

    QTest.keyClick(view, Qt.Key_3)
    assert view.view_mode == "global_geometry"

    QTest.keyClick(view, Qt.Key_1)
    assert view.view_mode == "fused_local"

    view.close()
