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


def test_number_keys_switch_fused_geometry_and_semantic_topology():
    app = _application()
    view = BevView()
    view.show()
    app.processEvents()

    assert view.view_mode == "fused_local"

    QTest.keyClick(view, Qt.Key_2)
    assert view.view_mode == "global_geometry"

    QTest.keyClick(view, Qt.Key_3)
    assert view.view_mode == "semantic_topology"

    QTest.keyClick(view, Qt.Key_1)
    assert view.view_mode == "fused_local"

    view.close()


def test_only_fused_geometry_and_topology_modes_remain():
    app = _application()
    view = BevView()
    view.show()
    app.processEvents()

    assert view.modes == (
        "fused_local",
        "global_geometry",
        "semantic_topology",
    )
    assert "global" not in view.modes
    assert "local" not in view.modes

    QTest.keyClick(view, Qt.Key_2)
    assert view.view_mode == "global_geometry"

    QTest.keyClick(view, Qt.Key_3)
    assert view.view_mode == "semantic_topology"

    QTest.keyClick(view, Qt.Key_4)
    assert view.view_mode == "semantic_topology"

    QTest.keyClick(view, Qt.Key_1)
    assert view.view_mode == "fused_local"

    view.close()


def test_bev_viewer_subscribes_to_semantic_topology_image():
    source = (WORKSPACE / "tools" / "bev_viewer.py").read_text(
        encoding="utf-8"
    )
    assert '"/semantic_topology/overlay"' in source
    assert "topology_image_ready" in source
