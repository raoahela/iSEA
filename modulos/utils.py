import os
import sys

from PyQt6.QtWidgets import QProgressBar, QProgressDialog
from PyQt6.QtCore import Qt


def resource_path(relative_path):
    #Get absolute path to resource
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.abspath(".")
    return os.path.join(base_path, relative_path).replace("/", os.sep)


def style_progress_bar(bar: QProgressBar):
    """Garante que o texto da % não seja cortado verticalmente."""
    if bar is None:
        return
    bar.setMinimumHeight(28)
    bar.setTextVisible(True)
    bar.setFormat("%p%")
    bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
    bar.setStyleSheet("""
        QProgressBar { min-height: 26px; padding: 0px; }
    """)


def style_progress_dialog(dlg: QProgressDialog):
    """Aplica o ajuste na QProgressBar interna de um QProgressDialog."""
    if dlg is None:
        return
    style_progress_bar(dlg.findChild(QProgressBar))


def make_progress_dialog(label, cancel, minimum, maximum, parent):
    """Cria um QProgressDialog já com a barra estilizada."""
    dlg = QProgressDialog(label, cancel, minimum, maximum, parent)
    style_progress_dialog(dlg)
    return dlg