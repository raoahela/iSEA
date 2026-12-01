from PyQt6.QtCore import pyqtSignal, Qt
from PyQt6.QtWidgets import (QPushButton, QVBoxLayout, QScrollArea,
                            QHBoxLayout, QWidget, QMessageBox,
                            QInputDialog, QGridLayout, QToolButton)
from .translations import TEXTS


class TaxonGrid(QWidget):
    taxon_changed = pyqtSignal(str)
    title_changed = pyqtSignal(str)

    # ---------- Paleta única (azul suave, sem cinza) ----------
    LIGHT = {
        "bg":        "#EAF3FF",   # azul muito claro
        "bg_hover":  "#DCEBFF",   # azul claro no hover
        "bg_check":  "#2F6FED",   # azul forte (selecionado)
        "fg":        "#1F3A5F",   # texto azul-escuro
        "fg_check":  "#FFFFFF",
        "border":    "#B6D4FE",   # borda azul clara
        "border_check": "#2F6FED",
    }
    DARK = {
        "bg":        "#1E2A3A",   # azul-escuro (não preto)
        "bg_hover":  "#253449",
        "bg_check":  "#2A82DA",
        "fg":        "#DCEBFF",
        "fg_check":  "#FFFFFF",
        "border":    "#2F4A6B",
        "border_check": "#2A82DA",
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self.main_layout = QVBoxLayout(self)
        self.grid_widget = QWidget()
        self.grid = QGridLayout(self.grid_widget)
        self.scroll = QScrollArea()
        self.scroll.setWidget(self.grid_widget)
        self.scroll.setWidgetResizable(True)
        self.main_layout.addWidget(self.scroll)
        self.language = "en"
        self.texts = TEXTS[self.language]
        self.dark_mode = False
        self.removal_mode = False

        self.add_btn = QPushButton(self.texts["add_taxon"])
        self.add_btn.clicked.connect(self._add_new_taxon)
        self.main_layout.addWidget(self.add_btn)

        self._buttons = {}

        top_bar = QHBoxLayout()
        top_bar.addStretch()
        self.trash_btn = QToolButton()
        self.trash_btn.setText("🗑️")
        self.trash_btn.setToolTip(self.texts["remove_selected_taxons"])
        self.trash_btn.setFixedSize(28, 28)
        self.trash_btn.clicked.connect(self.remove_selected)
        top_bar.addWidget(self.trash_btn)

        self.main_layout.insertLayout(0, top_bar)

        # aplica estilos iniciais
        self._apply_add_button_style()
        self._apply_trash_style()

    # -------------------------------------------------------------------------
    # ESTILOS
    # -------------------------------------------------------------------------

    def _palette(self):
        return self.DARK if self.dark_mode else self.LIGHT

    def _apply_button_style(self, btn: QPushButton):
        p = self._palette()
        btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {p['bg']};
                color: {p['fg']};
                border: 1px solid {p['border']};
                border-radius: 6px;
                padding: 4px 8px;
                font-weight: 600;
                text-align: left;
            }}
            QPushButton:hover {{
                background-color: {p['bg_hover']};
            }}
            QPushButton:checked {{
                background-color: {p['bg_check']};
                color: {p['fg_check']};
                border: 1px solid {p['border_check']};
            }}
        """)

    def _apply_add_button_style(self):
        p = self._palette()
        self.add_btn.setStyleSheet(f"""
            QPushButton {{
                background-color: {p['bg']};
                color: {p['fg']};
                border: 1px solid {p['border']};
                border-radius: 6px;
                padding: 6px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                background-color: {p['bg_hover']};
            }}
        """)

    def _apply_trash_style(self):
        p = self._palette()
        if self.removal_mode:
            self.trash_btn.setStyleSheet(f"""
                QToolButton {{
                    background-color: #C23B3B;
                    color: white;
                    border: 1px solid #C23B3B;
                    border-radius: 4px;
                    padding: 4px;
                }}
            """)
        else:
            self.trash_btn.setStyleSheet(f"""
                QToolButton {{
                    background-color: {p['bg']};
                    color: {p['fg']};
                    border: 1px solid {p['border']};
                    border-radius: 4px;
                    padding: 4px;
                }}
                QToolButton:hover {{
                    background-color: {p['bg_hover']};
                }}
            """)

    # -------------------------------------------------------------------------
    # API PÚBLICA
    # -------------------------------------------------------------------------

    def update_language(self, lang):
        self.language = lang
        self.texts = TEXTS[lang]
        self.add_btn.setText(self.texts["add_taxon"])
        self.title_changed.emit(self.texts["taxons"])

    def clear(self):
        for btn in list(self._buttons.values()):
            self.grid.removeWidget(btn)
            btn.deleteLater()
        self._buttons.clear()

    def populate(self, classes):
        for name in sorted(classes, key=str.lower):
            self.insert_button(name)

    def add_taxon(self, name):
        if name and name not in self._buttons:
            self.insert_button(name)

    def insert_button(self, name):
        btn = QPushButton(name)
        btn.setCheckable(True)
        btn.setChecked(False)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._apply_button_style(btn)

        btn.clicked.connect(lambda _, n=name: self.select(n))
        row = len(self._buttons) // 3
        col = len(self._buttons) % 3
        self.grid.addWidget(btn, row, col)
        self._buttons[name] = btn

    def set_dark_mode(self, enable=True):
        self.dark_mode = enable
        for btn in self._buttons.values():
            self._apply_button_style(btn)
        self._apply_add_button_style()
        self._apply_trash_style()

    def select(self, name):
        if self.removal_mode:
            return
        for n, btn in self._buttons.items():
            btn.setChecked(n == name)
        self.taxon_changed.emit(name)

    def _add_new_taxon(self):
        name, ok = QInputDialog.getText(self, self.texts["new_taxon"], self.texts["taxon_name"])
        if ok and name:
            self.add_taxon(name)
            self.select(name)

    def remove_selected(self):
        if not self.removal_mode:
            self.enter_removal_mode()
            return

        selected = [name for name, btn in self._buttons.items() if btn.isChecked()]
        if not selected:
            return

        reply = QMessageBox.question(
            self,
            self.texts["confirm_remove_title"],
            self.texts["confirm_remove_multiple"].format(len(selected)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        if reply == QMessageBox.StandardButton.Yes:
            for name in selected:
                self.remove_taxon(name)
        self.exit_removal_mode()

    def remove_taxon(self, name):
        btn = self._buttons.pop(name, None)
        if btn:
            self.grid.removeWidget(btn)
            btn.deleteLater()
        self.rebuild_grid()

    def rebuild_grid(self) -> None:
        names = list(self._buttons.keys())
        for index, name in enumerate(names):
            row = index // 3
            col = index % 3
            self.grid.addWidget(self._buttons[name], row, col)

    def enter_removal_mode(self):
        self.removal_mode = True
        self._apply_trash_style()
        for btn in self._buttons.values():
            btn.setChecked(False)
            btn.setCheckable(True)

    def exit_removal_mode(self):
        self.removal_mode = False
        self._apply_trash_style()