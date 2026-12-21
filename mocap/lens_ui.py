"""Per-clip lens calibration for the next reconstruction."""

from PySide6.QtCore import Qt, QRectF, QLocale
from PySide6.QtGui import QDoubleValidator, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFormLayout, QHBoxLayout, QLabel, QLineEdit, QToolButton, QVBoxLayout)

from .manual_lens import matrix
from .theme import set_appearance_style


def toolbar_icon(widget, symbol):
    image = QPixmap(48, 48)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    painter.setPen(QPen(widget.palette().buttonText().color(), 3.5))
    if symbol == 'lens':
        painter.drawEllipse(QRectF(5, 5, 38, 38))
        painter.drawEllipse(QRectF(13, 13, 22, 22))
        painter.drawArc(QRectF(19, 19, 10, 10), 90*16, 85*16)
    else:
        painter.drawRoundedRect(QRectF(4, 8, 40, 32), 4, 4)
        if symbol == 'split':
            painter.drawLine(24, 9, 24, 39)
    painter.end()
    return QIcon(image)


class LensDialog(QDialog):
    def __init__(self, parent, size, previous):
        super().__init__(parent)
        self.setWindowTitle('Camera Lens')
        self.width_px, self.height_px = w, h = size
        layout = QVBoxLayout(self)
        self.manual = QCheckBox('Use manual lens parameters')
        layout.addWidget(self.manual)
        hint = QLabel(f'Video size  {w} × {h} px\n'
                      'Leave this off unless you know the calibration for this video. '
                      'Use pixels for the displayed frame, measured from the top left. '
                      'The lens must stay fixed throughout the clip.')
        hint.setWordWrap(True)
        hint.setMinimumWidth(350)
        layout.addWidget(hint)
        form = QFormLayout()
        layout.addLayout(form)
        self.focal = QLineEdit()
        set_appearance_style(self.focal, (
            'QLineEdit { background:#454545; border:1px solid #242424; border-radius:3px; '
            'padding:3px 5px; min-height:20px; } QLineEdit:focus { border-color:#477bb7; }'
        ))
        self.focal.setPlaceholderText('Enter focal length')
        validator = QDoubleValidator(.001, 1e7, 3, self.focal)
        validator.setNotation(QDoubleValidator.StandardNotation)
        locale = self.focal.locale()
        locale.setNumberOptions(locale.numberOptions() | QLocale.RejectGroupSeparator | QLocale.OmitGroupSeparator)
        validator.setLocale(locale)
        self.focal.setValidator(validator)
        self.cx, self.cy = QDoubleSpinBox(), QDoubleSpinBox()
        for field, limit in ((self.cx, w), (self.cy, h)):
            field.setDecimals(3)
            field.setRange(0, limit)
        for label, field in [('Focal length (f)', self.focal), ('Principal point X (cx)', self.cx),
                             ('Principal point Y (cy)', self.cy)]:
            row = QHBoxLayout()
            row.addWidget(field, 1)
            row.addWidget(QLabel('px'))
            form.addRow(label, row)
            field.setAccessibleName(label)
            field.setEnabled(False)
            self.manual.toggled.connect(field.setEnabled)
        self.reset()
        if previous:
            try:
                k = matrix(previous, w, h)
            except ValueError:
                hint.setText('Saved calibration does not match this video. Enter new values or use Auto.')
            else:
                self.focal.setText(locale.toString(float(k[0, 0]), 'f', 3))
                self.cx.setValue(float(k[0, 2]))
                self.cy.setValue(float(k[1, 2]))
                self.manual.setChecked(True)
        note = QLabel('Run Reconstruct 3D to apply changes. Existing motion stays unchanged until then.')
        note.setWordWrap(True)
        layout.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.addButton('Reset to Auto', QDialogButtonBox.ResetRole).clicked.connect(self.reset)
        def validate():
            buttons.button(QDialogButtonBox.Ok).setEnabled(
                not self.manual.isChecked() or self.focal.hasAcceptableInput())

        self.manual.toggled.connect(validate)
        self.manual.clicked.connect(self.focus_focal)
        self.focal.textChanged.connect(validate)
        validate()
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def focus_focal(self, enabled):
        if enabled:
            self.focal.setFocus()
            self.focal.selectAll()

    def reset(self):
        self.manual.setChecked(False)
        self.focal.clear()
        self.cx.setValue(self.width_px / 2)
        self.cy.setValue(self.height_px / 2)

    def value(self):
        if self.manual.isChecked():
            f, valid = self.focal.validator().locale().toDouble(self.focal.text())
            if not valid or not self.focal.hasAcceptableInput():
                raise ValueError('Enter a positive focal length in pixels.')
            return dict(width=self.width_px, height=self.height_px, f=f,
                        cx=self.cx.value(), cy=self.cy.value())


def add_lens(tools, layout, adjust):
    row = QHBoxLayout()
    row.addWidget(adjust, 1)
    button = QToolButton()
    button.setIcon(toolbar_icon(adjust, 'lens'))
    button.setAccessibleName('Camera Lens')
    button.setCheckable(True)
    button.setStyleSheet('QToolButton:checked { background-color: #477bb7; }')
    button.setToolTip('Camera Lens · Set known focal length and principal point before reconstruction.')
    row.addWidget(button)
    layout.addLayout(row)
    tools.lens_buttons.append(button)
    w = tools.w

    def edit():
        button.setChecked(w.manual_lens is not None)
        dialog = LensDialog(w, w.lens_size, w.manual_lens)
        if dialog.exec() == QDialog.Accepted:
            w.manual_lens = dialog.value()
            for item in tools.lens_buttons:
                item.setChecked(w.manual_lens is not None)
            w.update_readiness()
            w.status.setText('Lens settings changed. Run Reconstruct 3D to apply.')
        dialog.deleteLater()
    button.clicked.connect(edit)
