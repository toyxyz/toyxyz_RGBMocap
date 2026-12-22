from __future__ import annotations
from .tooltips import tooltip_text
from .ui_refresh import batch_readiness
from .validation_snapshot import read_only_checks

import json
import codecs
import math
import os
from collections import deque
from pathlib import Path
import time
import traceback

from PySide6.QtCore import QElapsedTimer, QEvent, QProcess, QProcessEnvironment, QTimer, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QKeySequence, QShortcut, QTextOption
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QCheckBox, QComboBox, QDialog, QFileDialog,
    QFrame, QHBoxLayout, QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton,
    QAbstractItemView, QLineEdit, QPlainTextEdit, QSplitter, QTabBar, QTableWidget, QTableWidgetItem,
    QTextBrowser, QTextEdit, QVBoxLayout, QWidget)

from .models import MODELS_LIST, import_body_model, missing, ready
from .paths import ROOT, PROJECTS, worker_command
from .video import select_preview
from .viewer import VideoView, MotionView
from .playback import playback_frame, PlaybackTimerResolution
from .timeline import TimelineSlider
from .preview_data import PreviewDataLoader, project_signature
from .motion_tools import MOTION_TOOLS, selected_export, RESULTS, result_kind, result_options, result_is_current, base_result, body_result, has_handflow

STAGES = {"prepare": "Prepare Video", "track": "Track Actor", "pva": "Analyze 2D", "gvhmr": "Initial 3D Reconstruction", "refine": "Refine Motion", "export": "Export", "download": "Model Manager", "diagnose": "Check System"}
# Status words while a timeline edit saves: [only rows of the Options group changed] -> saving, saved, failed.
CONTACT_SAVE_WORDS = {
    False: ('Saving contact-lock timing...', 'Contact-lock timing saved. Apply Correction to update the motion and FBX.',
            'Cannot save contact-lock timing: '),
    True: ('Saving the frame range...', 'Frame range saved. Apply Correction to update the motion and FBX.',
           'Cannot save the frame range: ')}

from .theme import STYLE
STAGES["mesh"] = "Prepare SMPL-X Mesh"
STAGES['rig']='Prepare Bone Preview'
STAGES['save_fbx']='Save FBX'
STAGES['object_fbx']='Export Object FBX'
STAGES['stream_reference']='Export Live Link Reference Rig'
STAGES['copy_bvh']='Save BVH'
STAGES['save_blend']='Save Blender Project'
STAGES['save_blend_scene']='Save MAMMA Blender Scene'
STAGES["footmr"] = "Refine Ankles / FootMR"
STAGES["handflow"] = "Infer Fingers / HandFlow"
STAGES['correct'] = 'Motion Correction'
from .workspace_ui import build_workspace
from .theme import set_appearance_style, theme_color, themed_colors, ui_px
from .people_ui import PeopleWorkspace
from .face_ui import FaceWorkspace
from .stream_ui import StreamWorkspace
from .project_save_ui import ProjectSaving
from .project_workspace_ui import ModelWorkspace
STAGES.update(mamma_prepare='Prepare Multi-view Videos',mamma_masks='MAMMA Person Masks',mamma_landmarks='MAMMA Surface Landmarks',mamma_camera='MAMMA Cameras',mamma_fit='MAMMA 3D Fit',mamma_publish='MAMMA Motion Correction and Preview')
STAGES.update(prompthmr_prepare='Prepare PromptHMR Video',prompthmr_track='PromptHMR People and Masks',prompthmr_pose='PromptHMR Camera, Keypoints and Motion',prompthmr_world='PromptHMR Shared World and Post-optimization',prompthmr_publish='PromptHMR Motion Correction and Preview')
from .gemx_ui import GemXWorkspace
from .flow_soma.ui import FlowBodyWorkspace
STAGES['flow_soma']='FlowHMR SOMA-X'
from .first_person.workspace import FirstPersonWorkspace
STAGES.update(flow_vidihand_camera='Estimate First-Person Camera',vidihand_track='Track Both Hands / ViDiHand2',
              vidihand_refit='Apply First-Person Camera Tilt',
              vidihand_publish='Prepare First-Person Hand and Head Bones',
              vidihand_arms='Estimate First-Person Arms')
STAGES['gemx_reconstruct']='Reconstruct Native SOMA / GEM-X'
STAGES['gemx_correct']='Motion Correction / GEM-X'
STAGES['save_project']='Save Project As'
STAGES.update(people='Find People',sam31_people='Find People with SAM 3.1',person='Prepare Person Motion',face_track='Track Face')
STAGES.update(flow_camera='Estimate Scene Camera / VGGT-Omega', flow_features='Extract Body and Hand Features / SAM', flowhmr='Reconstruct Motion / FlowHMR', flow_export='Prepare FlowHMR Preview and FBX', import_model='Import Model')
STAGES.update(exmr_preprocess='ExMR Body, Hand and Foot Keypoints',exmr_features='ExMR Body and Hand Features',exmr='Reconstruct Motion / ExMR')

STAGES.update(flow_batch='Process FlowHMR Motion',exmr_batch='Process ExMR Motion',gvhmr_batch='GVHMR Multi-person',features='GVHMR Image Observations')

class ModelDownloadDialog(QDialog):
    """Readable, selectable provider instructions with bounded scrolling."""
    def __init__(self, parent, key, manager=None):
        super().__init__(parent)
        self.manager = manager
        self.model_key = key
        from .models import BY_KEY, manual_download_page, manual_instructions_html
        self.setWindowTitle(BY_KEY[key].name + " - Manual Download")
        self.setMinimumSize(360, 260)
        area = self.screen().availableGeometry()
        self.resize(min(680, max(360, area.width() - 80)),
                    min(560, max(260, area.height() - 100)))
        layout = QVBoxLayout(self)
        self.browser = QTextBrowser()
        set_appearance_style(self.browser,
            'QTextBrowser { font-family:"' + QApplication.font().family() + '"; font-size:12px; padding:6px; }')
        self.browser.setOpenLinks(False)
        self.browser.setOpenExternalLinks(False)
        self.browser.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.browser.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.browser.setTextInteractionFlags(Qt.TextBrowserInteraction)
        self.browser.setHtml(manual_instructions_html(key))
        self.browser.anchorClicked.connect(QDesktopServices.openUrl)
        layout.addWidget(self.browser)
        self.import_status = QLabel()
        self.import_status.setWordWrap(True)
        self.import_status.setMaximumHeight(64)
        self.import_status.hide()
        layout.addWidget(self.import_status)
        actions = QHBoxLayout(); actions.addStretch()
        self.website = QPushButton("Open Download Page")
        self.website.setToolTip('Open the model provider website in your browser.')
        self.website.clicked.connect(lambda: QDesktopServices.openUrl(QUrl(manual_download_page(key))))
        actions.addWidget(self.website)
        self.import_file = QPushButton("Import...")
        self.import_file.setToolTip('Select the downloaded model file to check and import it. These instructions stay open.')
        self.import_file.clicked.connect(self.import_download)
        actions.addWidget(self.import_file)
        close = QPushButton("Close"); close.clicked.connect(self.accept)
        close.setToolTip('Close these download instructions.')
        actions.addWidget(close); layout.addLayout(actions)
        self.status_timer = QTimer(self)
        self.status_timer.setInterval(100)
        self.status_timer.timeout.connect(self.sync_import_status)
        self.sync_import_status()

    def showEvent(self, event):
        super().showEvent(event)
        self.sync_import_status()
        self.status_timer.start()

    def hideEvent(self, event):
        self.status_timer.stop()
        super().hideEvent(event)

    def import_download(self):
        if self.manager is not None:
            self.manager.import_local_model(self.model_key, picker_parent=self)
            self.sync_import_status()

    def sync_import_status(self):
        manager = self.manager
        self.import_file.setEnabled(manager is not None and not manager.window.busy)
        if manager is None:
            return
        manager.sync_task_status()
        message = manager.task_status.toPlainText() if manager._observing_setup or manager.window.busy else ''
        if self.import_status.toolTip() != message:
            self.import_status.setTextFormat(Qt.PlainText)
            self.import_status.setText(message[:500])
            self.import_status.setToolTip(message)
            self.import_status.setVisible(bool(message))


class ModelSizeItem(QTableWidgetItem):
    def __lt__(self, other):
        return self.data(Qt.UserRole) < other.data(Qt.UserRole)


class ModelsDialog(QDialog):
    def __init__(self, window, tool_key=None):
        super().__init__(window)
        from .model_manager import model_consumers, workflow_catalog, workflow_name
        self.window = window
        self.catalog = workflow_catalog()
        self.consumers = model_consumers(self.catalog)
        self.setWindowTitle("Model Manager")
        self.resize(1130, min(645, max(420, self.screen().availableGeometry().height() - 80)))
        layout = QVBoxLayout(self)
        self.tab_bar = QTabBar()
        self.tab_bar.setObjectName('modelManagerTabs')
        self.tab_bar.setExpanding(False)
        for key in ('installed', *sorted(self.catalog, key=workflow_name)):
            index = self.tab_bar.addTab('Installed Models' if key == 'installed' else workflow_name(key))
            self.tab_bar.setTabData(index, key)
            if key == (tool_key or window.model_choice.currentData()):
                self.tab_bar.setCurrentIndex(index)
        layout.addWidget(self.tab_bar)
        self.workflow_panel = QVBoxLayout()
        layout.addLayout(self.workflow_panel)
        self.installed_filters = QWidget()
        filter_layout = QHBoxLayout(self.installed_filters)
        filter_layout.setContentsMargins(0, 0, 0, 0)
        self.workflow_filter = QComboBox()
        self.workflow_filter.addItem('All workflows', '')
        for key in sorted(self.catalog, key=workflow_name):
            self.workflow_filter.addItem(workflow_name(key), key)
        filter_layout.addWidget(QLabel('Workflow'))
        filter_layout.addWidget(self.workflow_filter)
        self.dedicated_only = QCheckBox('Dedicated only')
        self.dedicated_only.setToolTip('Show models used by exactly one workflow.')
        filter_layout.addWidget(self.dedicated_only)
        filter_layout.addStretch()
        self.storage_total = QLabel()
        filter_layout.addWidget(self.storage_total)
        layout.addWidget(self.installed_filters)
        self.table = QTableWidget()
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(self.table)
        self.task_status = QTextBrowser()
        self.task_status.setFixedHeight(64)
        self.task_status.setOpenLinks(False)
        self.task_status.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.task_status.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        set_appearance_style(self.task_status,
            'QTextBrowser { font-family:"' + QApplication.font().family() + '"; font-size:12px; padding:4px; }')
        self.task_status.setPlainText("Ready to download or import models.")
        layout.addWidget(self.task_status)
        self.task_progress = QProgressBar()
        self.task_progress.setTextVisible(False)
        self.task_progress.setRange(0, 100); self.task_progress.setValue(0)
        layout.addWidget(self.task_progress)
        actions = QHBoxLayout()
        self.cancel_task = QPushButton("Cancel")
        self.cancel_task.setToolTip('Stop the current download or import queue. Completed files are kept.')
        self.cancel_task.setEnabled(False)
        self.cancel_task.clicked.connect(self.cancel_model_job)
        actions.addWidget(self.cancel_task)
        actions.addStretch()
        self.download_all = QPushButton("Download All")
        self.download_all.setToolTip(tooltip_text(
            "Download missing public model files. Files requiring registration must be downloaded manually and imported. Completed downloads are kept if you cancel or retry."))
        self.download_all.clicked.connect(self.start_download_all)
        actions.addWidget(self.download_all)
        self.remove_button = QPushButton('Delete Selected...')
        self.remove_button.setToolTip('Select installed model rows to review and confirm their removal.')
        self.remove_button.clicked.connect(self.confirm_removal)
        actions.addWidget(self.remove_button)
        close = QPushButton("Close")
        close.setToolTip(tooltip_text("Close Model Manager. Any running download or import continues in the main workspace."))
        close.clicked.connect(self.accept); actions.addWidget(close)
        layout.addLayout(actions)
        self._batch_total = 0
        self._observing_setup = False
        self._row_state = None
        self._status_state = None
        self.status_timer = QTimer(self)
        self.status_timer.setInterval(100)
        self.status_timer.timeout.connect(self.sync_task_status)
        self.tab_bar.currentChanged.connect(self.switch_tab)
        self.workflow_filter.currentIndexChanged.connect(self.refresh)
        self.dedicated_only.toggled.connect(self.refresh)
        self.table.itemSelectionChanged.connect(self.sync_delete_button)
        self.switch_tab()

    @property
    def inventory_tab(self):
        return self.tab_bar.tabData(self.tab_bar.currentIndex()) == 'installed'

    def switch_tab(self):
        key = self.tab_bar.tabData(self.tab_bar.currentIndex())
        while self.workflow_panel.count():
            note = self.workflow_panel.takeAt(0).widget()
            note.hide()
            note.deleteLater()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        if self.inventory_tab:
            self.models = []
            headers = ['Model', 'File', 'Used by', 'Status', 'Size']
            widths = (280, 190, 310, 140)
        else:
            self.tool = MOTION_TOOLS[key]
            keys = self.catalog[key]
            if key == 'flowhmr' and self.window.soma_active():
                keys = set(self.window.soma_required_models())
            self.models = sorted((model for model in MODELS_LIST if model.key in keys),
                                 key=lambda model: not bool(model.drive_id or model.download_url))
            self.add_workflow_panel(key)
            headers = ['Model', 'Used by', 'Status', 'Action']
            widths = (285, 255, 85)
        self.table.setColumnCount(len(headers))
        self.table.setHorizontalHeaderLabels(headers)
        for column, width in enumerate(widths):
            self.table.setColumnWidth(column, width)
        self.installed_filters.setVisible(self.inventory_tab)
        self.download_all.setVisible(not self.inventory_tab)
        self.sync_progress_visibility()
        self.refresh()

    def add_workflow_panel(self, key):
        if key == 'flowhmr' and self.window.soma_active():
            panel = QWidget()
            row = QHBoxLayout(panel)
            row.setContentsMargins(0, 0, 0, 0)
            self.soma_note = QLabel()
            self.soma_note.setWordWrap(True)
            row.addWidget(self.soma_note, 1)
            self.soma_import = QPushButton('Import SOMA-X Calibration...')
            self.soma_import.clicked.connect(self.window.import_soma_calibration)
            self.soma_import.clicked.connect(self.refresh)
            row.addWidget(self.soma_import)
            self.workflow_panel.addWidget(panel)
            return
        if key in ('mamma', 'prompthmr'):
            if key == 'mamma':
                from .mamma_manager import runtime_panel
            else:
                from .prompthmr_manager import runtime_panel
            self.workflow_panel.addWidget(runtime_panel(self))
        elif key == 'gemx':
            from .gemx_runtime import configuration
            try:
                configuration()
            except (OSError, RuntimeError, ValueError) as error:
                text = str(error)
            else:
                text = 'GEM-X runtime is ready.'
            note = QLabel(themed_colors(text + ' Review the upstream terms before downloading. '
                '<a style="color:#8ed2ff" href="https://huggingface.co/nvidia/GEM-X">GEM-X</a> · '
                '<a style="color:#8ed2ff" href="https://huggingface.co/nvidia/SOMA-X">SOMA-X</a> · '
                '<a style="color:#8ed2ff" href="https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose">Detector</a>'))
            note.setWordWrap(True)
            note.setOpenExternalLinks(True)
            self.workflow_panel.addWidget(note)
        elif key == 'vidihand2':
            note = QLabel(
                'Download both ViDiHand2 checkpoints or import them. Import MANO Right from the official MANO archive. '
                'VGGT-Omega is needed for Automatic / Moving camera mode. '
                'The separate ViDiHand2 runtime can also use existing checkpoints in its own folder.')
            note.setWordWrap(True)
            self.workflow_panel.addWidget(note)
        from .sam31_runtime import SUPPORTED
        if key in SUPPORTED:
            note = QLabel('SAM 3.1 is optional. Run Setup_SAM31.cmd with RGB MoCap closed before using it.')
            note.setWordWrap(True)
            self.workflow_panel.addWidget(note)
        if key == 'flowhmr':
            note = QLabel('MoSE3 is optional for Track Object. Close RGB MoCap and run Setup_MoSE3.cmd '
                          'to install the source for ExMR Python. Auto Download handles both model files. '
                          'Review the CC BY-NC 4.0 weight terms before downloading.')
            note.setWordWrap(True)
            self.workflow_panel.addWidget(note)

    def usage_text(self, key):
        from .model_manager import workflow_name
        names = ', '.join(map(workflow_name, self.consumers[key]))
        if len(self.consumers[key]) > 1:
            return f'Shared: {names}'
        return f'Dedicated: {names}' if names else 'Other registered model'

    @staticmethod
    def inspect_model_files(model):
        from .model_manager import installed_files

        try:
            return installed_files(model)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return ()

    def refresh_inventory(self):
        from .model_manager import file_size, installed_models, physical_bytes
        key = self.workflow_filter.currentData()
        selected = self.selected_models()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.removable = set()
        all_files = []
        rows = []
        for model in installed_models():
            files = self.inspect_model_files(model)
            all_files.extend(files)
            consumers = self.consumers[model.key]
            if (key and key not in consumers) or (self.dedicated_only.isChecked() and len(consumers) != 1):
                continue
            status = 'Protected'
            if files and all(item is not None for item in files):
                self.removable.add(model.key)
                status = 'Ready' if ready(model) else 'Needs verification'
            rows.append((model, status, physical_bytes(files) if files else None))
        self.table.setRowCount(len(rows))
        for index, (model, status, size) in enumerate(rows):
            for column, text in enumerate((model.name, model.path.name, self.usage_text(model.key), status)):
                item = QTableWidgetItem(text)
                item.setToolTip(str(model.path) if column < 2 else text)
                item.setData(Qt.UserRole, model.key)
                self.table.setItem(index, column, item)
            item = ModelSizeItem(file_size(size) if size is not None else 'Unknown')
            item.setData(Qt.UserRole, -1 if size is None else size)
            self.table.setItem(index, 4, item)
            if model.key in selected:
                for column in range(self.table.columnCount()):
                    self.table.item(index, column).setSelected(True)
        self.table.setSortingEnabled(True)
        self.storage_total.setText(f'Total known model files: {file_size(physical_bytes(all_files))}')
        self.sync_delete_button()

    def selected_models(self):
        return {item.data(Qt.UserRole) for item in self.table.selectedItems()
                if item.column() == 0 and item.data(Qt.UserRole)}

    def removal_idle(self):
        return not (self.window.busy or getattr(self.window, 'contact_saving', False))

    def sync_delete_button(self):
        selected = self.selected_models()
        self.remove_button.setEnabled(bool(selected) and selected <= getattr(self, 'removable', set())
                                      and self.removal_idle())

    def confirm_removal(self):
        from .model_manager import file_size, physical_bytes, removal_plan, remove_models, workflow_name
        from .models import BY_KEY
        keys = self.selected_models()
        if not keys or not keys <= self.removable or not self.removal_idle():
            return
        try:
            plan = removal_plan(keys)
            shared = [key for key in keys if len(self.consumers[key]) > 1]
            names = sorted({workflow_name(workflow) for key in keys for workflow in self.consumers[key]})
            models = [BY_KEY[key] for key in sorted(keys)]
            summary = ', '.join(model.name for model in models[:3])
            if len(models) > 3:
                summary += f', and {len(models) - 3} more'
            dialog = QMessageBox(QMessageBox.Warning, 'Delete installed models?', '', QMessageBox.Cancel, self)
            dialog.setTextFormat(Qt.PlainText)
            warning = 'Shared models will be removed for all listed workflows.\n' if shared else ''
            dialog.setText(f'Delete {summary}?\n\n' + warning
                           + 'Affected workflows: ' + (', '.join(names) or 'Other registered model') + '\n'
                           + 'Estimated disk space reclaimed: ' + file_size(physical_bytes(plan, reclaim=True)))
            dialog.setInformativeText('Re-download or import these models from their workflow tabs when needed. '
                                      'Reconstruction and some exports may require them again.')
            details = [f'{model.name} — {self.usage_text(model.key)}' for model in models]
            dialog.setDetailedText('\n'.join((*details, '', *(str(item.path) for item in plan))))
            remove = dialog.addButton('Delete Models', QMessageBox.DestructiveRole)
            dialog.setDefaultButton(QMessageBox.Cancel)
            dialog.setEscapeButton(QMessageBox.Cancel)
            dialog.exec()
            if dialog.clickedButton() != remove or not self.removal_idle():
                return
            remove_models(keys, plan)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
            QMessageBox.warning(self, 'Model removal', str(error))
        self.window.update_readiness()
        self.refresh()

    def refresh(self):
        if self.inventory_tab:
            self.refresh_inventory()
            self._row_state = (self.window.busy, id(self.window.process), self.removal_idle())
            return
        if self.tool.key == 'flowhmr' and self.window.soma_active():
            from .flow_soma.assets import calibration_issue, INSTALLED
            issue = calibration_issue()
            self.soma_note.setText('FlowHMR / SOMA-X · Files for the selected camera and clip. '
                                   + (issue or 'Calibration verified.'))
            self.soma_import.setVisible(bool(issue) and not INSTALLED.exists())
            self.soma_import.setEnabled(not self.window.busy)
        self.table.setRowCount(len(self.models))
        self.removable = set()
        from .models import BY_KEY
        for i, model in enumerate(self.models):
            name = model.name + (" (Optional: HTD / 2D)" if self.tool.key == "gvhmr" and model.key == "pva" else "")
            if self.tool.key == 'flowhmr' and self.window.soma_active():
                name = name.removesuffix(' (Optional)')
            if self.tool.key == "vidihand2" and model.key == "flow_vggt":
                name += " (Automatic / Moving)"
            available = ready(model)
            if model.key == 'mose3':
                available = available and ready(BY_KEY['mose3_config'])
            files = self.inspect_model_files(model)
            if files and all(item is not None for item in files):
                self.removable.add(model.key)
            for column, text in ((0, name), (1, self.usage_text(model.key)), (2, "Ready" if available else "Missing")):
                item = self.table.item(i, column)
                if item is None:
                    item = QTableWidgetItem(); self.table.setItem(i, column, item)
                item.setText(text)
                if column == 0:
                    item.setData(Qt.UserRole, model.key)
                item.setToolTip(str(model.path) if column == 0 else text)
                item.setForeground(QColor(theme_color("#d5d5d5" if available else "#ffb45c")))
                font = item.font(); font.setBold(not available); item.setFont(font)
            cell = self.table.cellWidget(i, 3)
            if cell is None or cell.property("model_key") != model.key:
                cell = QWidget(); cell.setProperty("model_key", model.key)
                row = QHBoxLayout(cell); row.setContentsMargins(0, 0, 0, 0)
                cell.automatic = None
                if model.drive_id or model.download_url:
                    cell.automatic = QPushButton("Auto Download")
                    cell.automatic.setToolTip(tooltip_text("Download this file automatically. If it fails, use Manual Download or Import an existing copy."))
                    cell.automatic.clicked.connect(lambda checked=False, key=model.key: self.start_download(key))
                    row.addWidget(cell.automatic)
                cell.manual = QPushButton("Manual Download...")
                cell.manual.setToolTip(tooltip_text("Show download links and instructions. Download in your browser, then use Import in the instructions or this row."))
                cell.manual.clicked.connect(lambda checked=False, key=model.key: self.manual_setup(key))
                row.addWidget(cell.manual)
                cell.local = QPushButton("Import...")
                cell.local.setToolTip(tooltip_text("Choose a model file you already downloaded. The app checks it before replacing any existing file."))
                cell.local.clicked.connect(lambda checked=False, key=model.key: self.import_local_model(key))
                row.addWidget(cell.local)
                self.table.setCellWidget(i, 3, cell)
            if cell.automatic is not None:
                cell.automatic.setEnabled(not self.window.busy and not available)
            cell.manual.setEnabled(True)
            cell.local.setEnabled(not self.window.busy)
        self.download_all.setEnabled(not self.window.busy and bool(self.pending_downloads()))
        self.sync_delete_button()
        self._row_state = (self.window.busy, id(self.window.process), self.removal_idle())

    def showEvent(self, event):
        super().showEvent(event)
        from .model_manager import recover_removal
        if self.removal_idle():
            try:
                if recover_removal():
                    self.window.update_readiness()
            except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
                QMessageBox.warning(self, 'Model removal recovery', str(error))
        self.refresh()
        self.sync_task_status()
        self.status_timer.start()

    def hideEvent(self, event):
        self.status_timer.stop()
        super().hideEvent(event)

    def sync_progress_visibility(self):
        show_tasks = not self.inventory_tab or self.window.busy
        self.task_status.setVisible(show_tasks)
        self.task_progress.setVisible(show_tasks)
        self.cancel_task.setVisible(show_tasks)

    def sync_task_status(self):
        # Poll only cheap GUI state; filesystem readiness is refreshed once per
        # worker transition, never on each progress update or every timer tick.
        w = self.window
        row_state = (w.busy, id(w.process), self.removal_idle())
        if row_state != self._row_state:
            self.sync_progress_visibility()
            self.refresh()
        setup = w.current_stage in {"download", "import_model"}
        if w.busy and setup:
            self._observing_setup = True
        state = (w.busy, setup, w.cancelled, w.failed, w.status.text(),w.task_info.text(),
                 w.progress.minimum(), w.progress.maximum(), w.progress.value(), len(w.jobs))
        if state == self._status_state:
            return
        self._status_state = state
        active = w.busy and setup
        self.cancel_task.setEnabled(active and not w.cancelled)
        if setup and self._observing_setup:
            message = w.status.text()
            if active:message+='\n'+w.task_info.text()
            if active and self._batch_total > 1 and not w.cancelled and not w.failed:
                index = min(self._batch_total, max(1, self._batch_total - len(w.jobs)))
                message = f"Model {index}/{self._batch_total}: " + message
            self.task_status.setPlainText(message if len(message) <= 4096 else message[:4096] + "\nSee Console for the complete message.")
            set_appearance_style(self.task_status,
                'QTextBrowser { font-family:"' + QApplication.font().family() +
                '"; font-size:12px; padding:4px;' +
                ('color:#ffb45c;' if w.failed else '') + ' }')
            if active:
                self.task_progress.setRange(w.progress.minimum(), w.progress.maximum())
                self.task_progress.setValue(w.progress.value())
            else:
                self.task_progress.setRange(0, 100)
                self.task_progress.setValue(0 if w.failed or w.cancelled else 100)
        elif w.busy:
            self.task_status.setPlainText("Another task is running. You can still open manual download instructions.")
            self.task_progress.setRange(0, 0)
        else:
            self.task_status.setPlainText("Ready to download or import models.")
            self.task_progress.setRange(0, 100); self.task_progress.setValue(0)

    def start_model_jobs(self, jobs):
        if self.window.busy:
            return
        self._batch_total = len(jobs)
        self._observing_setup = True
        self._status_state = None
        self.window.start_jobs(jobs)
        self.sync_task_status()

    def cancel_model_job(self):
        if self.window.busy and self.window.current_stage in {"download", "import_model"}:
            self.window.cancel_job()
            self.sync_task_status()

    def pending_downloads(self):
        from .flow_hamer import MODEL_KEYS
        from .models import GNM_KEYS, MOSE3_KEYS
        if self.inventory_tab:
            return []
        excluded = {'sam31_people', 'rife49', *GNM_KEYS, *MOSE3_KEYS}
        if self.tool.key == 'gemx' and self.window.people_tracker.currentData() == 'sam31':
            excluded.add('gemx_detector')
        if self.tool.key == 'flowhmr' and not self.window.soma_active():
            excluded.update(('gemx_soma_neutral','gemx_soma_rig'))
        if self.tool.key == 'flowhmr' and not self.window.flow_hamer.isChecked():
            excluded.update(MODEL_KEYS)
        return [model for model in self.models if model.key not in excluded
                and (model.drive_id or model.download_url) and not ready(model)]

    def start_download_all(self):
        if self.window.busy:
            return
        jobs = [("download", ["--model", model.key]) for model in self.pending_downloads()]
        if not jobs:
            self.refresh()
            return
        self.start_model_jobs(jobs)

    def start_download(self, key):
        if key not in {model.key for model in self.models}:
            raise ValueError("This model is not part of the selected motion tool.")
        self.start_model_jobs([("download", ["--model", key])])

    def manual_setup(self, key):
        if key not in {model.key for model in self.models}:
            raise ValueError("This model is not part of the selected motion tool.")
        dialog = ModelDownloadDialog(self, key, manager=self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def import_local_model(self, key, picker_parent=None):
        from .models import BY_KEY
        if self.window.busy:
            return
        if key not in {model.key for model in self.models}:
            raise ValueError("This model is not part of the selected motion tool.")
        model = BY_KEY[key]
        name, _ = QFileDialog.getOpenFileName(picker_parent or self, 'Import ' + model.name, '',
            f'Model file ({model.path.name});;All files (*)')
        if name:
            self.start_model_jobs([('import_model', ['--model', key, '--video', name])])



from .character_ui import CharacterWorkspace
from .mamma_ui import MammaWorkspace
from .prompthmr_ui import PromptHMRWorkspace
from .preview_export_ui import PreviewExportWorkspace

from .object_tracking_ui import ObjectWorkspace


class MainWindow(FlowBodyWorkspace,FirstPersonWorkspace,PreviewExportWorkspace,GemXWorkspace,PromptHMRWorkspace,MammaWorkspace,CharacterWorkspace,ModelWorkspace,ProjectSaving,PeopleWorkspace,ObjectWorkspace,StreamWorkspace,FaceWorkspace,QMainWindow):
    def __init__(self, video: Path | None = None):
        super().__init__()
        self.setWindowTitle("RGB MoCap | Motion Workspace")
        self.setMinimumSize(1100, 700)
        available = self.screen().availableGeometry()
        self.resize(min(ui_px(1440), max(self.minimumWidth(), available.width() - 16)),
                    min(ui_px(880), max(self.minimumHeight(), available.height() - 40)))
        self.video_path = None
        self.init_mamma()
        self.project = None
        self.workspace_root=None
        self._workspace_loading=False
        self._workspace_video_reference=False
        self._workspace_camera=None
        self.init_people()
        self.init_objects()
        self.active_result = "corrected_footmr_refined"
        self.info = None
        self.source_offset = 0.0
        self.source_end = 0.0
        self.video_readable = False
        self.busy = False
        self.jobs = []
        self.process = None
        self.cancel_process = None
        self.buffer = ""
        self.failed = False
        self.cancelled = False
        self.hardware_summary = None
        self.current_stage = None
        self._batch_started_at = None
        self._batch_has_motion = False
        from .task_progress import TaskProgress
        self.task_state=TaskProgress()
        self._task_manifests={};self._queued_task_estimates=[]
        self.play_clock = QElapsedTimer()
        self.timer_resolution = PlaybackTimerResolution()
        self.play_anchor = 0
        self.play_cycle = 0
        self.preview_audio = None
        self.playback_tick = False
        self.presented_times = deque()
        self.preview_data = None
        self.preview_signature = None
        from .contact_writer import ContactWriter
        self.contact_tracks={};self.contact_saving=False;self.contact_save_token=0
        self.contact_writer=ContactWriter(self)
        self.contact_writer.saved.connect(self.foot_contacts_saved)
        self.contact_writer.failed.connect(self.foot_contacts_failed)
        self.contact_writer.settled.connect(self.foot_contacts_settled)
        self.data_loader = PreviewDataLoader(self)
        self.data_loader.ready.connect(self.preview_ready)
        self.data_loader.failed.connect(self.preview_failed)
        self.data_loader.tracked_actor_ready.connect(self.tracked_actor_ready)
        build_workspace(self)
        self.init_characters()
        self.video_view.frame_presented.connect(self.refresh_preview_export_action)
        self.scene_loader.ready.connect(self.refresh_preview_export_action)
        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.next_frame)
        self.shortcuts = []
        for key, action in [("Space", self.toggle_play), ("Left", lambda: self.step_frames(-1)),
                            ("Right", lambda: self.step_frames(1)),
                            ("Shift+Left", lambda: self.step_frames(-round(self.info['fps']) if self.info else -30)),
                            ("Shift+Right", lambda: self.step_frames(round(self.info['fps']) if self.info else 30)),
                            ("Home", lambda: self.step_frames(-self.slider.maximum())),
                            ("End", lambda: self.step_frames(self.slider.maximum())),
                            ("[", lambda: self.trim_at_playhead('in')),
                            ("]", lambda: self.trim_at_playhead('out')),
                            ("Alt+[", lambda: self.trim_at_playhead('in', reset=True)),
                            ("Alt+]", lambda: self.trim_at_playhead('out', reset=True))]:
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
            self.shortcuts.append(shortcut)
        self.setAcceptDrops(True)
        self.data_loader.start()
        self.contact_writer.start()
        self.processing_guard = None
        self.guard_timer = QTimer(self)
        self.guard_timer.setInterval(500)
        self.guard_timer.timeout.connect(self.check_processing_resources)
        self.task_timer=QTimer(self)
        self.task_timer.setInterval(500)
        self.task_timer.timeout.connect(self.update_task_progress)
        # Initialize the same model-specific visibility used on selector changes.
        self.select_model()
        self._reset_starting_settings = False
        self.apply_default_settings()
        if video:
            self.load_video(video)

    @read_only_checks
    def update_readiness(self):
        self.export_preview_action.setEnabled(self.preview_export_available())
        face_controls_enabled = not self.busy and not self.contact_saving
        self.track_face.setEnabled(face_controls_enabled)
        self.face_options_panel.setEnabled(face_controls_enabled)
        cache = getattr(self, '_face_playback', None)
        self.update_neutral_face_controls(cache.archive if cache else None)
        if getattr(self,'_readiness_depth',0):
            self._readiness_pending=True
            return
        if hasattr(self,'character_loader'):self.sync_characters()
        self.update_people_readiness()
        motion_fps = self.info['fps'] if self.project is not None and self.info else None
        self.viewport_fps_label.setText(f"Motion {motion_fps:g} fps" if motion_fps else "")
        self.viewport_fps_label.setVisible(bool(motion_fps))
        tool = MOTION_TOOLS[self.model_choice.currentData()]
        from .correction_settings import supports_finger_smoothing
        smoothing_supported = supports_finger_smoothing(tool.key, self.selected_result(True))
        self.finger_smoothing.setVisible(smoothing_supported)
        self.finger_smoothing.setEnabled(smoothing_supported and self.motion_correction.isChecked() and not self.busy)
        self.compute_mode.setEnabled(not self.busy)
        self.resource_safety.setEnabled(not self.busy)
        stages = tool.stages(self.htd_refine.isChecked(), self.footmr_refine.isChecked(), handflow=self.handflow_refine.isChecked())
        from .models import STAGE_REQUIREMENTS, BY_KEY
        required = {key for stage in stages for key in STAGE_REQUIREMENTS.get(stage, ())}
        if tool.key == 'gemx' and self.people_tracker.currentData() == 'sam31':
            required.discard('gemx_detector')
            if self.people_root is None and not self.gemx_saved_track():
                required.add('sam31_people')
        if self.flow_hamer.isChecked():
            for checkbox in (self.fast_sam,self.flow_hand_stride4):
                blocked=checkbox.blockSignals(True);checkbox.setChecked(True);checkbox.blockSignals(blocked)
            if tool.key=='flowhmr':
                from .flow_hamer import MODEL_KEYS
                required.update(MODEL_KEYS)
        if tool.key=='flowhmr' and self.flow_sampling.currentData()==-1:required.discard('flow_vggt')
        if tool.key=='mamma' and self.mamma_camera_mode.currentData()=='manual':required.difference_update(('flow_vggt','pear_geocalib'))
        if tool.key=='prompthmr':
            from .prompthmr_models import required_keys
            required = set(required_keys(self.prompthmr_options()))
        if tool.key=='vidihand2' and self.first_person_camera.currentData()=='automatic':
            required.update(STAGE_REQUIREMENTS['flow_camera'])
        if self.soma_active():
            required = set(self.soma_required_models())
        elif tool.key == 'flowhmr' and self.flow_sampling.currentData() != -1:
            required.discard('flow_vggt')
            required.add('flow_vggt_commercial' if self.flow_camera_model.currentData() == 'vggt_commercial' else 'flow_vggt')
        unavailable = [BY_KEY[key] for key in sorted(required) if not ready(BY_KEY[key])]
        count = len(required) - len(unavailable)
        scope = "managed files" if tool.key == "vidihand2" else "required files"
        text = f"{tool.label} {scope} ready: {count}/{len(required)}"
        if unavailable:
            if tool.key == "vidihand2":
                if any(model.key == 'flow_vggt' for model in unavailable):
                    text += "\nAutomatic / Moving requires VGGT-Omega."
                if any(model.key != 'flow_vggt' for model in unavailable):
                    text += "\nExisting ViDiHand2 runtime checkpoints can also be used."
                text += "\nOpen Model Manager to download or import."
            else:
                noun = "model" if len(unavailable) == 1 else "models"
                text += f"\nWarning: {len(unavailable)} required {noun} missing.\nOpen Model Manager to download or import."
        set_appearance_style(self.readiness, "color:#ffb45c; font-weight:600;" if unavailable else "")
        self.readiness.setToolTip(tooltip_text("Missing required models:\n" + "\n".join(model.name for model in unavailable) if unavailable else ""))
        self.readiness.setText(text)
        for button in (self.models_button, self.analyze_button, self.run_button):
            button.setEnabled(not self.busy)
        self.cancel_button.setEnabled(self.busy)
        self.check_system_action.setEnabled(not self.busy)
        self.model_choice.setEnabled(not self.busy and not self.contact_saving)
        self.htd_refine.setEnabled(not self.busy)
        self.footmr_refine.setEnabled(not self.busy)
        self.handflow_refine.setEnabled(not self.busy)
        self.motion_correction.setEnabled(not self.busy)
        self.correction_controls.setEnabled(not self.busy and self.motion_correction.isChecked())
        flat=self.correction_mode.currentData()=='flat'
        self.auto_floor.setEnabled(not self.busy and flat)
        self.floor_height.setEnabled(not self.busy and flat and not self.auto_floor.isChecked())
        self.correction_button.setEnabled(not self.busy and not self.contact_saving and self.project is not None and
            (result_is_current(self.project, 'initial') if tool.key=='gemx' else
             (self.project/RESULTS[base_result(self.active_result)][0]).exists()))
        self.slider.trim_enabled = not self.busy and self.info is not None
        object_contacts=self.slider.object_contact_bounds is not None
        self.slider.contact_edit_enabled=not self.busy and not self.contact_saving and (object_contacts or self.motion_correction.isChecked()) and self.slider.contacts_available
        self.slider.set_correction_tracks(
            (self.foot_lock.isChecked(),)*2+(self.hand_lock.isChecked(),)*2+
            (self.body_contact.isChecked() and flat,)*len(self.slider.body_tracks)+self.option_rows_enabled(),
            visible=self.motion_correction.isChecked())
        self.slider.update()
        self.reset_footlocks_button.setEnabled(self.slider.contact_edit_enabled)
        self.reset_footlocks_button.setText('Reset Contacts' if object_contacts else 'Reset Locks')
        self.reset_footlocks_button.setToolTip('Restore the automatic hand contacts for this object and person.' if object_contacts else
                                           'Restore automatic contact timings for this person. Click Apply Correction to update the motion.')
        self.reset_trim_button.setEnabled(self.slider.trim_enabled)
        character=self.selected_character()
        self.export_action.setText('Export Character...' if character else 'Export...')
        self.export_action.setEnabled(not self.busy and (bool(character.get('takes')) and not character.get('needs_retarget') if character else self.source_export_available()))
        export_tip = "Export the current take or all takes of checked people as FBX, BVH or a portable Blender project."
        if character:
            export_tip = "Choose a character export format and whether to include its mesh. PMX characters also support VMD motion."
        elif tool.key == 'vidihand2':
            export_tip = "Export the saved first-person skeleton as FBX."
        self.export_action.setToolTip(tooltip_text(export_tip))
        self.play_button.setEnabled(self.info is not None and self.video_readable)
        for action in self.open_actions:
            action.setEnabled(not self.busy)
        self.save_project_action.setEnabled(not self.busy and not self.contact_saving and self.video_path is not None and self.info is not None)
        self.mesh_button.setEnabled(self.preview_preparation_available())
        self.import_character_action.setEnabled(not self.busy and not self.contact_saving)
        self.flow_sampling.setEnabled(not self.busy)
        self.flow_vggt_opt.setEnabled(not self.busy and self.flow_sampling.currentData()!=-1)
        self.fast_sam.setEnabled(not self.busy and not self.flow_hamer.isChecked())
        self.flow_hand_stride4.setEnabled(not self.busy and not self.flow_hamer.isChecked())
        self.flow_hamer.setEnabled(not self.busy)
        self.flow_acceleration.setVisible(self.fast_sam.isChecked())
        self.flow_acceleration.setEnabled(not self.busy)
        self.exmr_camera.setEnabled(not self.busy)
        self.exmr_smoothing.setEnabled(not self.busy)
        self.flowhmr_background.setEnabled(not self.busy)
        self.exmr_background.setEnabled(not self.busy)
        self.analyze_button.setVisible(tool.key=='gvhmr')
        self.sync_correction_floor_preview()
        self.sync_mamma_controls()
        self.sync_prompthmr_controls()
        self.sync_gemx_controls()
        self.sync_first_person_controls()
        if hasattr(self,'camera_tools'):self.camera_tools.sync()
        self.sync_flow_models()

    def sync_correction_floor_preview(self):
        self.motion_view.correction_floor_applicable=self.correction_mode.currentData()=='flat'
        enabled=self.motion_correction.isChecked() and self.motion_view.correction_floor_applicable
        if self.soma_active():
            pending = self.soma_pending()
        else:
            pending = bool(self.project is not None and enabled and
                           not result_is_current(self.project,'corrected_'+base_result(self.active_result)))
        self.motion_view.set_correction_floor(self.floor_height.value() if self.project is not None else None,
            automatic=self.auto_floor.isChecked(),pending=pending,enabled=enabled)

    def show_model_guide(self):
        from .model_guide import ModelGuideDialog
        dialog = ModelGuideDialog(self, self.model_choice.currentData())
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def select_model(self, *_):
        tool = MOTION_TOOLS[self.model_choice.currentData()]
        if self.workspace_root is not None and not self._workspace_loading and tool.key!=getattr(self,'_selected_tool',None):
            if self.busy or self.contact_saving:
                self.model_choice.blockSignals(True)
                self.model_choice.setCurrentIndex(self.model_choice.findData(self._selected_tool))
                self.model_choice.blockSignals(False)
                return
            self.switch_workspace_model(tool.key)
            return
        previous=getattr(self,'_selected_tool','gvhmr')
        choices=getattr(self,'_tool_refinement',{'gvhmr':(True,True,True,True)})
        if previous!=tool.key:
            if previous=='gvhmr':choices['gvhmr']=(self.htd_refine.isChecked(),self.footmr_refine.isChecked(),self.motion_correction.isChecked(),self.handflow_refine.isChecked())
            else:choices[previous]=(False,False,self.motion_correction.isChecked(),False)
            values=choices.get(tool.key,(tool.key=='gvhmr',tool.key=='gvhmr',True,tool.key=='gvhmr'))
            for control,value in zip((self.htd_refine,self.footmr_refine,self.motion_correction,self.handflow_refine),values):
                control.blockSignals(True);control.setChecked(value);control.blockSignals(False)
        self._selected_tool=tool.key;self._tool_refinement=choices
        from .motion_fps import original_unavailable
        if original_unavailable(tool.key,getattr(self,'_rife_source_fps',0)):
            self.set_motion_fps('default')
        self.active_result=self.selected_result()
        if self.project is not None:
            state=json.loads((self.project/'project.json').read_text(encoding='utf-8'))
            if state.get('pipeline',{}).get('model','gvhmr')!=tool.key:
                # Keep source timing/camera but never show another engine's result.
                self.stop_playback();self.clear_preview();self.reset_people()
                self.project=None
                self.active_result=self.selected_result()
                self.status.setText(f'{tool.label} selected. Reconstruct this clip or open a {tool.label} project.')
        for index in range(self.model_pages.count()):
            if self.model_pages.widget(index).property("motion_tool") == tool.key:
                self.model_pages.setCurrentIndex(index)
                break
        self.htd_refine.setVisible(bool(tool.refinement))
        self.refine_description.setVisible(bool(tool.refinement))
        self.footmr_refine.setVisible(tool.key == "gvhmr")
        self.handflow_refine.setVisible(tool.key == "gvhmr")
        self.footmr_description.setVisible(tool.key == "gvhmr")
        if not tool.refinement:
            self.refine_preview_note.hide()
        self.models_group.setTitle(tool.label+' Models')
        self.correction_group.show()
        self.slider.contacts_supported=True
        self.slider._cache_key=None
        self.slider.update()
        self.correction_description.setText('Only checked contact types are corrected. Uses the selected '+tool.label+' result.')
        self.analyze_button.setToolTip(tooltip_text('Find body points in the video for GVHMR refinement. Reconstruct 3D normally includes this step when needed.'))
        self.mamma_mode_changed(previous,tool.key)
        self.update_readiness()

    def selected_result(self, correction=None, *, model=None):
        model = model or self.model_choice.currentData()
        if model=="vidihand2":return "initial"
        gvhmr=model=='gvhmr'
        return result_kind(gvhmr and self.htd_refine.isChecked(),gvhmr and self.footmr_refine.isChecked(),
            self.motion_correction.isChecked() if correction is None else correction,
            handflow=gvhmr and self.handflow_refine.isChecked())

    def refinement_changed(self, enabled):
        self.set_active_result(self.selected_result())

    def source_export_available(self):
        if self.project is None:
            return False
        if self.people_state and any(person.get('takes') for person in self.people_state['people']):
            return True
        return self.current_export() is not None

    def current_export(self):
        if self.soma_active():
            try:
                return self.soma_export_reference()[2]
            except (ValueError, KeyError, TypeError):
                return None
        info=self.contact_tracks.get(base_result(self.active_result))
        if self.active_result.startswith('corrected_') and (self.contact_saving or (info and info.get('unsaved'))):return None
        # selected_export checks source, correction and target receipts itself.
        if self.project is not None:
            return selected_export(self.project, self.active_result)
        return None

    def render_changed(self):
        self.motion_view.show_bones=self.bone_overlay.isChecked()
        self.motion_view.show_faces=self.face_overlay.isChecked()
        self.motion_view.update()
        if hasattr(self,'camera_tools'):self.camera_tools.canvas.update()

    def preview_preparation_available(self):
        if self.soma_active():return False
        if self.model_choice.currentData() in ('gemx','vidihand2'):return False
        if self.project is None or self.busy or self.contact_saving:return False
        if not (self.project/RESULTS[base_result(self.active_result)][0]).is_file():return False
        info=self.contact_tracks.get(base_result(self.active_result),{})
        if self.active_result.startswith('corrected_') and info.get('unsaved'):return False
        if self.model_choice.currentData()=='flowhmr':
            from .flow_placement import needs_update
            if needs_update(self.project):return True
        return ((self.project/RESULTS[self.active_result][0]).is_file()
                and result_is_current(self.project,self.active_result))

    def prepare_target_preview(self, *, projects=None):
        if self.soma_active():return False
        if self.model_choice.currentData()=='gemx':return False
        if self.project is None or self.busy or self.contact_saving:return False
        from .mixamo_data import current
        if projects is None:
            projects=[self.project]
            if self.people_state:
                from .people_store import safe_child
                projects += [safe_child(self.people_root,take['project']) for person in self.people_state['people']
                    if person.get('checked') for take in person.get('takes',[])]
        jobs=[]
        for project in dict.fromkeys(projects):
            from .flow_placement import needs_update
            placement_old=self.model_choice.currentData()=='flowhmr' and needs_update(project)
            if (project/RESULTS[base_result(self.active_result)][0]).is_file() and (placement_old or result_is_current(project,self.active_result) and not current(project,self.active_result)):
                jobs.append(('rig',['--project',str(project),'--result',self.active_result]))
        if jobs:
            self.start_jobs(jobs)
        return bool(jobs)

    def open_model_manager(self):
        dialog = ModelsDialog(self)
        try:
            dialog.exec()
        finally:
            dialog.deleteLater()

    def set_active_result(self, kind):
        """Select the cached preview and sync the HTD option without inference."""
        htd, foot = result_options(kind)
        self.active_result = kind
        if self.soma_active():
            self.remember_flow_models()
            self.refresh_soma()
            self.update_readiness()
            return
        self.handflow_refine.blockSignals(True)
        self.handflow_refine.setChecked(has_handflow(kind))
        self.handflow_refine.blockSignals(False)
        self.htd_refine.blockSignals(True)
        self.htd_refine.setChecked(htd)
        self.htd_refine.blockSignals(False)
        self.footmr_refine.blockSignals(True)
        self.footmr_refine.setChecked(foot)
        self.footmr_refine.blockSignals(False)
        self.motion_correction.blockSignals(True)
        self.motion_correction.setChecked(kind.startswith('corrected_'))
        self.motion_correction.blockSignals(False)
        self.refresh_results()
        self.request_people_scene()
        if self.people_state:
            self.populate_person_takes()
        self.update_readiness()

    def choose_video(self):
        if self.model_choice.currentData()=='mamma':
            names,_=QFileDialog.getOpenFileNames(self,'Open MAMMA Camera Videos','', 'Videos (*.mp4 *.mov *.avi *.mkv *.webm)')
            if names:self.load_mamma_videos(names)
            return
        name, _ = QFileDialog.getOpenFileName(self, "Open Video", "", "Videos (*.mp4 *.mov *.avi *.mkv *.webm)")
        if name:
            self.load_video(Path(name))

    def load_video(self, path):
        if self.model_choice.currentData()=='mamma':
            return self.load_mamma_videos([path])
        try:
            if self.workspace_root is not None:self.remember_workspace_model()
            self.clear_mamma_inputs()
            self.workspace_root=None;self._workspace_video_reference=False;self._workspace_camera=None
            self.stop_playback()
            self.clear_preview()
            self.reset_people()
            self.motion_view.auto_fit = True
            self.clear_first_person_calibration()
            self.video_path, self.project, self.info = path, None, None
            self.manual_lens = self.lens_size = None
            self._restore_arm_lengths_for=None
            self.restore_arm_lengths()
            self._rife_source_fps = 0
            self.set_motion_fps('default')
            self.rife_interpolation.setChecked(False)
            self.setWindowTitle('RGB MoCap | Motion Workspace')
            self.restore_workflow_options({})
            self.camera_tools.restore_background({})
            self.handflow_refine.blockSignals(True)
            self.handflow_refine.setChecked(self.model_choice.currentData()=='gvhmr')
            self.handflow_refine.blockSignals(False)
            self._tool_refinement={'gvhmr':(True,True,True,True)}
            for option in (self.htd_refine, self.footmr_refine, self.motion_correction):
                option.blockSignals(True)
                option.setChecked(True)
                option.blockSignals(False)
            self.active_result = self.selected_result()
            self.restore_correction_options({})
            self.apply_default_settings()
            self.source_offset = self.source_end = 0.0
            self.video_readable = False
            self.slider.setRange(0, 0)
            self.filename.setText(f"{path.name} · Opening video...")
            self.video_view.open(path)
            self.update_readiness()
        except Exception as error:
            QMessageBox.warning(self, "Video Error", str(error))

    def video_ready(self, info):
        if self.mamma_video_ready(info):return
        self.video_readable = True
        self.slider.set_media(self.info["fps"] if self.info else info["fps"])
        if self.project is None and not self._workspace_video_reference:
            self.info = info
            self.lens_size = (info['width'], info['height'])
            self._rife_source_fps = info['fps']
            self.slider.setRange(0, max(0, info["frames"] - 1))
            self.source_offset, self.source_end = 0.0, info["duration"]
            self.slider.reset_trim()
            self.clip_changed(self.slider.clip_in, self.slider.clip_out)
            self.filename.setText(f"{self.video_path.name} · {info['width']}×{info['height']} · {info['fps']:.2f}fps · {info['duration']:.2f} s")
            self.fps_label.setText(f"Source {info['fps']:.2f} fps")
            self.seek(0)
            if self.workspace_root is not None:
                from .project_workspace import read
                self.source_offset=float(read(self.workspace_root).get('time_offset',0.))
                self.source_end=self.source_offset+info['duration']
                self.restore_workspace_view(getattr(self,'_workspace_pending_view',{}))
        self.update_readiness()

    def video_failed(self, message):
        self.video_readable = False
        self.stop_playback()
        self.status.setText("Video preview: " + message)
        self.update_readiness()

    def choose_project(self):
        name, _ = QFileDialog.getOpenFileName(self, "Open Project", str(PROJECTS), "Project (project.json)")
        if name:
            self.open_project_file(name)

    def open_project_file(self, name):
        if self.busy:
            return
        from .project_workspace import read, root_for
        try:
            project=Path(name).parent.resolve()
            root=root_for(project)
            if root is None:
                raise ValueError('This project uses the previous folder format. Open its video to create a new model-folder project.')
            if self.load_project(project) and project!=root:
                self.restore_track_face(self.saved_track_face(read(root).get('view',{})))
        except (OSError,ValueError,KeyError) as error:self.status.setText('Cannot open project: '+str(error))

    @batch_readiness
    def load_project(self, project, *, keep_current_options=False):
        from .project_workspace import is_workspace
        if is_workspace(project):return self.open_workspace(project)
        from .project_storage import project_to_open, source_video
        try:
            project, workspace = project_to_open(project)
        except (OSError, ValueError) as error:
            self.status.setText('Cannot open project: '+str(error));return False
        from .motion_tools import require_supported_project, UnsupportedMotionTool
        try:
            require_supported_project(project)
        except UnsupportedMotionTool as error:
            self.status.setText(str(error))
            return False
        manifest = json.loads((project / "project.json").read_text(encoding="utf-8"))
        # Changing the preview row in one GEM-X discovery is not a new input.
        # Keep the user's pending reconstruction settings across that switch.
        from .people_store import root_for as people_root_for
        preview_trim = None
        if (keep_current_options and manifest.get('gemx_discovery') and manifest.get('person_preview')
                and manifest.get('pipeline', {}).get('model') == 'gemx'
                and people_root_for(project, manifest) == self.people_root):
            preview_trim = (self.slider.clip_in, self.slider.clip_out)
        self._rife_source_fps = float(manifest.get('source', {}).get('fps') or 0)
        if preview_trim is None:
            self.set_motion_fps(manifest.get('fps_mode', 'default'))
            self.rife_interpolation.setChecked(bool(manifest.get('interpolation')))
        if manifest.get('pipeline',{}).get('model')=='prompthmr':
            group=(project/manifest.get('people_root','.')).resolve()
            if (group/'prompthmr_pending.json').exists():
                self.status.setText('PromptHMR publication is incomplete. Reconstruct again; previous projects were preserved.');return False
            self.restore_prompthmr_options(manifest.get('prompthmr_options',{}))
        if manifest.get('pipeline',{}).get('model')=='gemx':
            if 'gemx_options' in manifest:
                self.restore_gemx_options(manifest['gemx_options'])
            if preview_trim is None:
                self.restore_gemx_tracker(project, manifest)
        if manifest.get('pipeline',{}).get('model')=='mamma':
            group=(project/manifest.get('people_root','.')).resolve()
            if (group/'mamma_pending.json').exists():
                self.status.setText('MAMMA publication is incomplete. Reconstruct again to finish; previous projects were preserved.')
                return False
        self.stop_playback()
        self.clear_preview()
        self.motion_view.auto_fit = True
        if not keep_current_options and project != self.project:
            self.clear_first_person_calibration()
        self.project = project
        from .motion_fps import ORIGINAL, saved_mode, saved_rate
        self._original_rate = saved_rate(manifest) if saved_mode(manifest)==ORIGINAL else None
        camera_background = self.camera_tools.background_options() if keep_current_options else {}
        self.camera_tools.restore_background(camera_background)
        self.workspace_project_loaded(project,manifest)
        from .project_storage import storage_root
        saved_root=storage_root(project,manifest)
        self.setWindowTitle('RGB MoCap | '+(saved_root.name if saved_root else 'Motion Workspace'))
        pipeline = manifest.get("pipeline", {})
        self._restore_arm_lengths_for=None
        if pipeline.get("model")=="vidihand2" and not keep_current_options:
            camera_mode=manifest.get("vidihand_camera_mode","automatic")
            self.first_person_camera.setCurrentIndex(max(0,self.first_person_camera.findData(camera_mode)))
            self._restore_arm_lengths_for=project
            self.restore_arm_lengths()
        pending_result = (self.selected_result() if keep_current_options and
                          pipeline.get('model', 'gvhmr') == self._selected_tool else None)
        from .flow_camera import saved_camera_options
        from .flow_sam import saved_options
        from .vggt_camera_opt import enabled as vggt_opt_enabled
        flow=saved_options(project,manifest)
        camera_options=saved_camera_options(project,manifest)
        self.flow_hamer.setChecked(False)
        self.fast_sam.setChecked(flow['fast_sam'])
        self.flow_batch4.setChecked(flow['sam_batch4'])
        self.flow_gpu_crop.setChecked(flow['sam_gpu_crop'])
        self.flow_hand_stride4.setChecked(flow['sam_hand_stride4'])
        self.flow_hamer.setChecked(flow['hamer'])
        from .exmr_options import saved as saved_exmr
        exmr=saved_exmr(project,manifest)
        self.exmr_camera.setCurrentIndex(self.exmr_camera.findData(exmr['static_camera']))
        self.exmr_smoothing.setChecked(exmr['smoothing']=='global')
        self.flow_sampling.setCurrentIndex(max(0,self.flow_sampling.findData(camera_options.get('camera_interval',0))))
        self.flow_vggt_opt.setChecked(vggt_opt_enabled(camera_options))
        self.model_choice.blockSignals(True)
        self.model_choice.setCurrentIndex(self.model_choice.findData(pipeline.get('model','gvhmr')))
        self.model_choice.blockSignals(False)
        opening=self._workspace_loading;self._workspace_loading=True
        try:self.select_model()
        finally:self._workspace_loading=opening
        has_refined = any((project / name).exists() for name in ("opt_results.pt", "refined_joints.npz", "refined_mesh.json"))
        has_motion = has_refined or any((project / name).exists() for name in ("hmr4d_results.pt", "initial_joints.npz"))
        result = pipeline.get("result", "refined" if has_refined else "initial")
        saved_selection=bool(pipeline.get('result'))
        if not saved_selection and not has_motion and pending_result is not None:
            # Preparing or finding people can reload a clip before it has any saved result.
            result = pending_result
            saved_selection = True
        self.handflow_refine.blockSignals(True)
        self.handflow_refine.setChecked(has_handflow(result) if has_motion or saved_selection else pipeline.get('model','gvhmr')=='gvhmr')
        self.handflow_refine.blockSignals(False)
        self.htd_refine.blockSignals(True)
        self.htd_refine.setChecked(result_options(result)[0] if has_motion or saved_selection else True)
        self.htd_refine.blockSignals(False)
        self.footmr_refine.blockSignals(True)
        # Existing projects keep their saved selection; new reconstructions default all on.
        self.footmr_refine.setChecked(result_options(result)[1] if has_motion or saved_selection else True)
        self.footmr_refine.blockSignals(False)
        self.motion_correction.blockSignals(True)
        self.motion_correction.setChecked(result.startswith('corrected_') if has_motion or saved_selection else True)
        self.motion_correction.blockSignals(False)
        self.restore_correction_options(manifest.get('correction',{}))
        if pipeline.get('model') == 'flowhmr':
            if self._soma_job:
                _, request, _ = self._soma_job
                self.restore_workflow_options(request)
                self.restore_correction_options(request['options'])
                blocked = self.motion_correction.blockSignals(True)
                self.motion_correction.setChecked(request['enabled'])
                self.motion_correction.blockSignals(blocked)
            else:
                self.restore_flow_session(project, camera_options)
        # Options opens with the project when one of its rows takes edits; closed otherwise, the timeline stays short.
        self.slider.options_toggle.setChecked(any(self.option_rows_enabled()))
        self.active_result = self.selected_result()
        self.video_path = source_video(project, manifest)
        self.lens_size = (manifest['width'], manifest['height'])
        self.manual_lens = manifest.get('manual_lens')
        self.video_readable = False
        fps = manifest.get("fps", 30)
        self.info = {"fps": fps, "frames": manifest["frames"], "duration": manifest["frames"] / fps}
        self.source_offset, self.source_end = manifest["start"], manifest["end"]
        self.slider.set_media(fps)
        # MAMMA restores its selected camera below. Opening the actor's default
        # clip first discards that decoder and its cache on every row selection.
        if not (pipeline.get('model')=='mamma' and self.mamma_inputs and self.mamma_thumbnail_buttons):
            self.video_view.open(select_preview(project), (manifest["width"], manifest["height"]))
        self.slider.setRange(0, manifest["frames"] - 1)
        self.filename.setText(f"{self.video_path.name}  ·  Project loaded  ·  {manifest['frames']} frames")
        if preview_trim is None:
            self.slider.reset_trim()
        else:
            self.slider.set_clip(*preview_trim)
        self.clip_changed(self.slider.clip_in, self.slider.clip_out)
        self.refresh_results()
        self.seek(0)
        self.fps_label.setText(f"Source {fps:.2f} fps")
        if (project / "motion.bvh").exists():
            self.status.setText("Motion loaded. Play the animation or adjust the video clip range.")
        if (project / "keypoints.npz").exists() and not (project / "hmr4d_results.pt").exists():
            self.status.setText("2D observations loaded. Prepare the body model to reconstruct full-body motion.")
        self.sync_people(project,manifest)
        if workspace:
            trim=workspace.get('trim')
            if trim and 0<=trim[0]<trim[1]<=manifest['frames']:
                self.slider.clip_in,self.slider.clip_out=trim
                self.clip_changed(*trim)
            self.slider.setValue(max(0,min(int(workspace.get('frame',0)),manifest['frames']-1)))
            self.seek(self.slider.value())
        self.update_readiness()
        self.mamma_project_loaded(project,manifest)
        if workspace is not None and not keep_current_options:
            self.restore_track_face(workspace.get('track_face',False))
        else:
            if not keep_current_options:
                self.restore_face_options(self.saved_face_options())
            self.update_face_overlay()
        if not self._workspace_loading:
            from .recent_projects import record
            record(self.workspace_root)
        return True

    def seek(self, index):
        if index and self.motion_view.first_person_camera_edit is not None:
            self.cancel_first_person_camera_edit()
        self.frame_number.blockSignals(True)
        self.frame_number.setValue(index + 1)
        self.frame_number.blockSignals(False)
        if self.timer.isActive() and not self.playback_tick:
            self.reset_play_clock()
        self.video_view.seek(index)
        fps = self.info["fps"] if self.info else 30
        total = self.info["duration"] if self.info else 0
        self.time_label.setText(f"{index/fps:05.2f} / {total:05.2f} s")

    def processing_range(self):
        """Map preview-local trim edges to the unchanged original source."""
        from .video import frame_time
        first = self.source_offset + frame_time(self.info, self.slider.clip_in)
        end = min(self.source_end, self.source_offset + frame_time(self.info, self.slider.clip_out))
        return first, end

    def clip_changed(self, first, end):
        if hasattr(self, "timer"):
            self.stop_playback()
        if self.info:
            start_seconds, end_seconds = self.processing_range()
            text = f"Clip: {first + 1}–{end}  |  {end_seconds-start_seconds:.2f} s"
            self.clip_label.setText(text)
            self.clip_label.setToolTip(tooltip_text(f"Video range: {start_seconds:.3f}–{end_seconds:.3f} s\nDrag the video track edges to trim playback and reconstruction. Existing motion files stay unchanged until you reconstruct again."))
        else:
            self.clip_label.setText("Clip: no video")

    def present_frame(self, index):
        # 3D and overlays advance only when the corresponding decoded image is ready.
        self.motion_view.index = index
        self.motion_view.scene_time=self.source_offset+index/(self.info['fps'] if self.info else 30)
        if (self.timer.isActive() and self.info and self.project is not None
                and getattr(self, '_original_rate', None) is not None):
            self.motion_view.request_playback_update(self.info['fps'] * self.play_speed.currentData())
        else:
            self.motion_view.update()
        self.publish_presented_stream_frame()
        if self.timer.isActive():
            now = time.perf_counter()
            self.presented_times.append(now)
            while self.presented_times and now - self.presented_times[0] > 2:
                self.presented_times.popleft()
            if len(self.presented_times) > 2 and now - self.presented_times[0] >= 0.5:
                actual = (len(self.presented_times) - 1) / (now - self.presented_times[0])
                self.fps_label.setText(f"Source {self.info['fps']:.2f} | Decoded {actual:.1f} fps")

    def reset_play_clock(self, *_):
        self.play_anchor = self.slider.value()
        self.play_clock.start()
        self.presented_times.clear()
        first, end = self.slider.clip_in, self.slider.clip_out
        if not self.loop_playback.isChecked() and not first <= self.play_anchor < end:
            self.play_anchor = first
        length = max(1, end - first)
        self.play_cycle, local_frame = divmod(self.play_anchor - first, length)
        if self.timer.isActive() and self.info:
            fps, speed = self.info['fps'], self.play_speed.currentData()
            self.timer.start(max(1, math.ceil(1000 / (fps * speed))))
            if self.preview_audio is not None:
                self.preview_audio.reanchor((first + local_frame) / fps, speed)

    def stop_playback(self):
        self.timer.stop()
        if self.preview_audio is not None:
            self.preview_audio.pause()
        self.timer_resolution.release()
        self.set_playback_indicator(False)

    def set_playback_indicator(self, playing):
        label = "Pause" if playing else "Play"
        self.play_button.setIcon(self.pause_icon if playing else self.play_icon)
        self.play_button.setToolTip(tooltip_text(label + " (Space)"))
        self.play_button.setAccessibleName(label)

    def trim_at_playhead(self, edge, *, reset=False):
        focus = QApplication.focusWidget()
        if (not self.info or not self.slider.trim_enabled
                or isinstance(focus, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox))):
            return
        self.stop_playback()
        frame = self.slider.value()
        if reset:
            frame = self.slider.minimum() if edge == 'in' else self.slider.maximum()
        self.slider.set_trim_edge(edge, frame)

    def step_frames(self, amount):
        self.stop_playback()
        self.slider.setValue(max(0, min(self.slider.maximum(), self.slider.value() + amount)))

    def toggle_play(self):
        if self.timer.isActive():
            self.stop_playback()
        elif self.video_path and self.info and self.video_readable:
            first, end = self.slider.clip_in, self.slider.clip_out
            current = self.slider.value()
            if not first <= current < end or (not self.loop_playback.isChecked() and current == end - 1):
                self.slider.setValue(first)
            self.timer_resolution.acquire()
            self.reset_play_clock()
            self.timer.start(max(1, math.ceil(1000 / (self.info['fps'] * self.play_speed.currentData()))))
            self.set_playback_indicator(True)
            self.start_preview_audio()

    def preview_audio_changed(self, enabled):
        from .resource_safety import update
        if not enabled:
            self.release_preview_audio()
        elif self.timer.isActive() and self.info:
            self.start_preview_audio()
        try:
            update({'preview_audio': enabled})
        except (OSError, ValueError) as error:
            self.log.append('Could not save preview audio preference: ' + str(error))

    def release_preview_audio(self):
        if self.preview_audio is not None:
            self.preview_audio.close()
            self.preview_audio.deleteLater()
            self.preview_audio = None

    def start_preview_audio(self):
        if not self.preview_audio_enabled.isChecked():
            return
        from .preview_audio import PreviewAudio, source_for_preview
        try:
            path, start = source_for_preview(self)
            if path is None:
                self.release_preview_audio()
                return
            if self.preview_audio is None:
                self.preview_audio = PreviewAudio(self)
                self.preview_audio.unavailable.connect(self.log.append)
            self.preview_audio.start(path, start, self.slider.value() / self.info['fps'], self.play_speed.currentData())
        except (ImportError, OSError, RuntimeError, ValueError, KeyError) as error:
            self.release_preview_audio()
            self.log.append('Preview audio unavailable: ' + str(error))

    def next_frame(self):
        if not self.timer.isActive() or self.info is None or not self.video_readable:
            return
        elapsed = self.play_clock.nsecsElapsed() / 1e9
        fps, speed = self.info["fps"], self.play_speed.currentData()
        rate = fps * speed
        first, end = self.slider.clip_in, self.slider.clip_out
        elapsed_frames = math.floor(elapsed * rate + 1e-8)
        frame = self.play_anchor + elapsed_frames
        loop = self.loop_playback.isChecked()
        if loop:
            target = first + playback_frame(self.play_anchor - first, elapsed, fps, end - first, speed)
        else:
            target = min(frame, end - 1)
        self.playback_tick = True
        try:
            self.slider.setValue(target)
        finally:
            self.playback_tick = False
        if not loop and frame >= end:
            self.stop_playback()
            return
        if self.preview_audio is not None:
            cycle = (frame - first) // (end - first)
            self.preview_audio.sync(target / fps, looping=loop and cycle != self.play_cycle)
            self.play_cycle = cycle
        next_deadline = (elapsed_frames + 1) / rate
        remaining = next_deadline - self.play_clock.nsecsElapsed() / 1e9
        self.timer.start(max(1, math.ceil(remaining * 1000)))

    def shutdown_preview(self):
        self.close_face_playback()
        self._stream_timer.stop()
        self.close_stream()
        if hasattr(self, 'viewports'):
            self.viewports.release()
        if hasattr(self,'camera_tools'):self.camera_tools.close()
        self.shutdown_mamma()
        self.stop_playback()
        self.release_preview_audio()
        if hasattr(self,'character_loader'):
            self.character_loader.close();self.character_assets.clear()
        self.scene_loader.stop()
        self.scene_loader.wait()
        self.clear_people_scene()
        self.clear_preview()
        self.data_loader.stop()
        self.data_loader.wait()
        self.contact_writer.stop()
        self.contact_writer.wait()
        self.video_view.shutdown()
        self.motion_view.cleanup_gl()

    def changeEvent(self, event):
        if event.type() == QEvent.WindowStateChange and self.isMinimized() and hasattr(self, "timer"):
            self.stop_playback()
        super().changeEvent(event)

    def hideEvent(self, event):
        if hasattr(self, "timer"):
            self.stop_playback()
        super().hideEvent(event)

    def input_jobs(self, stages, result=None, *, people_options=None):
        if MOTION_TOOLS[self.model_choice.currentData()].input_setup_only:
            self.status.setText('MAMMA camera input setup is available; reconstruction is not integrated yet.')
            return
        if self.video_path is None:
            self.choose_video()
            return
        if self.info is None or not self.video_readable:
            self.status.setText("Wait for the video preview to finish opening.")
            return
        discovery = any(stage in ('people', 'sam31_people') for stage in stages)
        if not discovery and self._single_actor and not self._single_actor['checked']:
            self.status.setText('Check Person 1 in the People list to reconstruct it.')
            return
        interpolation = self.selected_interpolation()
        if not discovery and self.people_state is not None:
            manifest = json.loads((self.people_root / 'project.json').read_bytes())
            if (manifest.get('interpolation', '') != interpolation
                    or manifest.get('fps_mode', 'default') != self.motion_fps.currentData()):
                self.status.setText('Video timing changed. Run Find person again, then reconstruct the selected people.')
                return
            if self.input_person_jobs(stages, result):
                return
        if not self.ready_for_interpolation(interpolation):
            return
        unavailable = self.missing_for_stages(stages)
        if 'sam31_people' not in stages and self.model_choice.currentData()=='flowhmr' and self.flow_hamer.isChecked():
            from .flow_hamer import MODEL_KEYS
            from .models import BY_KEY
            unavailable += [BY_KEY[k] for k in MODEL_KEYS if not ready(BY_KEY[k])]
        if unavailable:
            names = ", ".join(dict.fromkeys(model.name for model in unavailable))
            self.status.setText(f"Prepare these models first: {names}")
            self.open_model_manager()
            return
        first, end = self.processing_range()
        workspace = self.workspace_root
        if workspace is None and self.project is not None:
            from .project_storage import storage_root
            if storage_root(self.project) is not None:
                workspace = self.project
        from .workflow_jobs import video_jobs
        correction = self.selected_correction_options() if result and result.startswith('corrected_') else None
        self.start_jobs(video_jobs(self.video_path, first, end, self.model_choice.currentData(), stages,
                                   result=result, correction=correction, workspace=workspace,
                                   interpolation=interpolation, people_options=people_options,
                                   fps_mode=self.motion_fps.currentData()))

    def run_analysis(self):
        self.input_jobs(["track", "pva"])

    def run_full(self):
        if self.flow_limit():
            self.status.setText(self.flow_limit())
            return
        if self.soma_active():return self.run_soma()
        tool = MOTION_TOOLS[self.model_choice.currentData()]
        if tool.key=='mamma':return self.run_mamma()
        if tool.key=='prompthmr':return self.run_prompthmr()
        if tool.key=='gemx':return self.run_gemx()
        if tool.key=='vidihand2':return self.run_first_person()
        if tool.key=='exmr' and self.people_root is not None:
            from .storage import atomic_json
            path=self.people_root/'project.json';state=json.loads(path.read_text(encoding='utf-8'))
            state['exmr_options']={'static_camera':self.exmr_camera.currentData(),'smoothing':'global' if self.exmr_smoothing.isChecked() else 'none'}
            atomic_json(path,state)
        if tool.key=='flowhmr' and self.people_root is not None:
            from .storage import atomic_json
            path=self.people_root/'project.json';state=json.loads(path.read_text(encoding='utf-8'))
            state['flow_options']={**state.get('flow_options',{}),**self.selected_flow_options()}
            atomic_json(path,state)
        refine = bool(tool.refinement) and self.htd_refine.isChecked()
        foot = tool.key=='gvhmr' and self.footmr_refine.isChecked()
        correction=self.motion_correction.isChecked()
        if correction:self.save_correction_options()
        hand=tool.key=='gvhmr' and self.handflow_refine.isChecked()
        self.input_jobs(tool.stages(refine, foot,correction,handflow=hand), result=result_kind(refine, foot,correction,handflow=hand))

    def save_correction_options(self):
        if self.soma_active():return self.remember_flow_models()
        if self.project is not None:
            if self.people_root is not None:
                from .scene_floor import save_config
                save_config(self.people_root,self.selected_correction_options())
            from .storage import atomic_json
            path=self.project/'project.json';state=json.loads(path.read_text(encoding='utf-8'))
            state['correction']=self.selected_correction_options()
            atomic_json(path,state)

    def selected_correction_options(self):
        from .correction_settings import correction_options
        # A workspace switch can save the previous model after the combo box changes.
        model = getattr(self, '_selected_tool', None) or self.model_choice.currentData()
        return correction_options({'auto_floor':self.auto_floor.isChecked(),'floor':self.floor_height.value(),
                                   'mode':self.correction_mode.currentData(),'foot_lock':self.foot_lock.isChecked(),'hand_lock':self.hand_lock.isChecked(),'body_contact':self.body_contact.isChecked(),
                                   'hand_floor_guard':self.hand_floor_guard.isChecked(),'knee_pin':self.knee_pin.isChecked(),
                                   'stay_in_place':self.stay_in_place.isChecked(),'finger_smoothing':self.finger_smoothing.isChecked(),
                                   'preset':self.correction_preset.currentData(),'pelvis_offset':self.pelvis_offset.value()},
                                  model=model, result=self.selected_result(True, model=model))

    def option_rows_enabled(self):
        """One flag per row of the timeline's Options group: its option is on with everything it needs."""
        from .option_tracks import OPTION_TRACKS, row_enabled
        options=self.selected_correction_options()
        return tuple(row_enabled(track,options) for track in OPTION_TRACKS)

    def update_correction_description(self):
        descriptions = {
            'weak': 'Gentler correction, with some sliding allowed to preserve more of the original movement.',
            'normal': 'Balanced contact correction. Holds stable contacts while keeping transitions smooth.',
            'strong': 'Firmer holds, including less certain contacts. May resist intentional slides; review the result.',
        }
        self.preset_description.setText(descriptions[self.correction_preset.currentData()])
        if self.correction_mode.currentData()=='multi_level':
            self.floor_description.setText('Multi Level uses the inferred height of each foot contact. This floor value is unused; switch to Flat Ground to edit it.')
        else:
            self.floor_description.setText('Higher values raise the correction floor. Use the Correction Floor checkbox to preview it; Apply Correction updates the motion.')

    def restore_correction_options(self, options):
        from .correction_settings import correction_options
        options=correction_options(options)
        controls=(self.correction_mode,self.correction_preset,self.auto_floor,self.floor_height,self.pelvis_offset,self.foot_lock,self.hand_lock,self.body_contact,self.hand_floor_guard,self.knee_pin,self.stay_in_place,self.finger_smoothing)
        for control in controls:control.blockSignals(True)
        try:
            self.correction_preset.setCurrentIndex(self.correction_preset.findData(options['preset']))
            self.correction_mode.setCurrentIndex(self.correction_mode.findData(options['mode']))
            self.foot_lock.setChecked(options['foot_lock']);self.hand_lock.setChecked(options['hand_lock']);self.body_contact.setChecked(options['body_contact'])
            self.hand_floor_guard.setChecked(options['hand_floor_guard']);self.knee_pin.setChecked(options['knee_pin'])
            for control in (self.hand_floor_guard,self.knee_pin):control.setEnabled(options['body_contact'])
            self.stay_in_place.setChecked(options['stay_in_place']);self.stay_in_place.setEnabled(options['foot_lock'])
            self.finger_smoothing.setChecked(options['finger_smoothing'])
            self.auto_floor.setChecked(options['auto_floor']);self.floor_height.setValue(options['floor'])
            self.pelvis_offset.setValue(options['pelvis_offset'])
        finally:
            for control in controls:control.blockSignals(False)
        self.update_correction_description()

    def correction_settings_changed(self, *_):
        if self.sender() is self.floor_height and self.auto_floor.isChecked():return
        self.update_correction_description()
        self.save_correction_options()
        if self.soma_active():
            if self._soma:self.show_soma()
            self.update_readiness()
            return
        if self.sender() is self.correction_preset:
            self.request_people_scene(force=True)
            if self.preview_data is not None:self.apply_preview()
            self.update_readiness()
            return
        # Keep the last committed pose visible while editing the reference
        # plane. Only Apply Correction changes motion; stale export stays blocked.
        if self.preview_data is not None:
            self.correction_note.setText('Correction settings changed. Preview shows the last applied motion.\nApply Correction to update the pelvis, contacts and FBX.')
            self.correction_note.show()
        self.update_readiness()

    def apply_correction(self):
        if self.soma_active():return self.run_soma(correct=True)
        if self.project is None or self.busy or self.contact_saving:return
        info=self.contact_tracks.get(base_result(self.active_result))
        if info and info.get('unsaved'):
            self.status.setText('Contact-lock timing was not saved. Edit or reset the tracks to retry saving.');return
        self.save_correction_options()
        kind=self.selected_result(True)
        if self.model_choice.currentData()=='gemx':
            self.start_jobs([('gemx_correct',['--project',str(self.project),'--result',kind])], refresh_characters=True)
            return
        self.set_active_result(kind)
        if self.people_root is not None:
            self.apply_scene_correction(kind);return
        self.start_jobs([('correct',['--result',kind]),('export',['--result',kind])], refresh_characters=True)

    def update_foot_contacts(self):
        base=base_result(self.active_result)
        info=self.contact_tracks.get(base)
        if info and self.info and (info['context']['frames']!=self.info['frames'] or info['context']['fps']!=self.info['fps']):info=None
        if not self.sync_object_timeline():
            self.slider.set_contacts(info['ranges'] if info else None,info['automatic'] if info else None,
                editable=not self.busy and not self.contact_saving and self.motion_correction.isChecked(),
                identity=(str(self.project),base),token=id(info),overrides=info['overrides'] if info else None)
        from .foot_contacts import contact_levels
        self.motion_view.foot_lock_levels=lambda frame:contact_levels(info,frame)

    def foot_contacts_changed(self,overrides,ranges):
        if self.slider.object_contact_bounds is not None:
            self.save_object_contacts(ranges)
        else:
            self.save_foot_contacts(overrides,ranges)

    def reset_foot_contacts(self):
        if self.slider.object_contact_bounds is not None:
            for hand in (2,3):self.slider.reset_contact_foot(hand)
        else:
            self.save_foot_contacts(None)

    def save_foot_contacts(self,overrides,ranges=None):
        if getattr(self, '_soma', None) is not None:return self.edit_soma(overrides)
        if self.project is None or self.busy or self.contact_saving:return
        base=base_result(self.active_result);info=self.contact_tracks.get(base)
        if info is None:return
        from .foot_contacts import TRACK_KEYS
        from .footlock_editor import OPTION_ROW
        # An edit of only rows of the Options group saves a frame range, not contact-lock timing.
        changed=[] if overrides is None else [row for row,(new,old) in
                 enumerate(zip(overrides,info.get('overrides') or [None]*len(overrides))) if new!=old]
        self.contact_save_words=CONTACT_SAVE_WORDS[bool(changed) and min(changed or [0])>=OPTION_ROW]
        if overrides is None:  # Reset Locks: contact timing back to automatic; the Options rows keep their frames
            kept=info.get('overrides') or [None]*len(info['ranges'])
            overrides=[None]*OPTION_ROW+list(kept[OPTION_ROW:])
            ranges=[*info['automatic'][:OPTION_ROW],*info['ranges'][OPTION_ROW:]]
        body={key:track for key,track in zip(TRACK_KEYS,overrides[4:]) if track is not None}
        self.stop_playback();self.contact_saving=True
        try:self.contact_save_token=self.contact_writer.request(self.project,base,overrides[:4],info['context'],body=body)
        except Exception as error:
            self.contact_saving=False
            self.slider.set_contacts(info['ranges'],info['automatic'],self.motion_correction.isChecked(),
                                     (str(self.project),base),object(),info['overrides'])
            self.status.setText(self.contact_save_words[2]+str(error));return
        self.contact_previous=(self.project,base,info)
        # Keep immutable metadata while the writer commits off the GUI thread.
        self.contact_tracks[base]={**info,'ranges':ranges,'overrides':overrides,
                                   'manual':any(track is not None for track in overrides),'unsaved':True}
        self.status.setText(self.contact_save_words[0])
        self.update_readiness()

    def foot_contacts_saved(self,sequence,record):
        if self.project is None or str(self.project.resolve())!=record['project']:return
        info=self.contact_tracks.get(record['base'])
        if info is None:return
        self.contact_tracks[record['base']]={**info,'revision':record['state']['revision'],'unsaved':False}
        for key,scene in self.scene_cache.items():
            if base_result(key[1])==record['base']:
                take=scene.by_project.get(self.project)
                if take:
                    take.set_contacts(info['ranges'][:4])
                    take.contact_revision=record['state']['revision']
        if sequence==self.contact_save_token:
            if self.preview_data is not None:self.apply_preview()
            else:self.update_foot_contacts()
            self.status.setText(getattr(self,'contact_save_words',CONTACT_SAVE_WORDS[False])[1])

    def foot_contacts_failed(self,sequence,message):
        if sequence==self.contact_save_token:
            project,base,previous=self.contact_previous
            if project==self.project:
                self.contact_tracks[base]=previous
                self.update_foot_contacts()
            self.status.setText(getattr(self,'contact_save_words',CONTACT_SAVE_WORDS[False])[2]+message)

    def foot_contacts_settled(self,sequence):
        if sequence==self.contact_save_token:
            self.contact_previous=None
            self.contact_saving=False;self.update_readiness()

    def prepare_mesh(self):
        if self.project is not None and not self.busy:
            if self.soma_active():
                self.prepare_soma_preview()
                return
            self.prepare_target_preview()

    def resource_safety_changed(self,value):
        from .resource_safety import ENV,save,message
        try:save(value)
        except (OSError,ValueError) as error:
            self.resource_safety.blockSignals(True);self.resource_safety.setChecked(not value);self.resource_safety.blockSignals(False)
            self.log.append('Cannot save Resource Safety: '+str(error));return
        os.environ[ENV]='1' if value else '0'
        self.log.append(message(value))

    def remember_model_pick(self,index):
        # Code changes the selector with signals blocked, so this is a user pick; skip it if select_model refused it.
        model=self.model_choice.itemData(index)
        if model!=self.model_choice.currentData():return
        from .local_choices import remember_model
        try:remember_model(model)
        except (OSError,ValueError) as error:self.log.append('Cannot save the AI Motion Model choice: '+str(error))

    def start_jobs(self, jobs, refresh_characters=False, camera_changed=False):
        if self.busy:
            return
        jobs=list(jobs)
        from .manual_lens import MODELS
        self.job_lens = self.manual_lens if self.model_choice.currentData() in MODELS else None
        from .resource_safety import message
        self._job_resource_safety=self.resource_safety.isChecked()
        self.log.append(message(self._job_resource_safety))
        self.character_refresh_queue=[]
        if refresh_characters:
            try:
                self.prepare_character_refresh(jobs, camera_changed=camera_changed)
            except (OSError, ValueError, KeyError) as exc:
                self.character_refresh_queue=[]
                if not camera_changed:
                    self.status.setText(f'Cannot update linked characters: {exc}')
                    self.update_readiness()
                    return
                self.log.append(f'Camera adjustment will continue. Retarget linked characters again: {exc}')
        self._batch_started_at = time.monotonic()
        self._batch_has_motion = False
        self.task_state.reset(self._batch_started_at)
        self._task_manifests={}
        self.jobs, self.busy, self.cancelled, self.failed = list(jobs), True, False, False
        self._task_preparing=any(stage=='prepare' for stage,_ in self.jobs)
        self.update_readiness()
        self.next_job()

    def task_descriptor(self,stage,arguments):
        """Small metadata once per transition; no filesystem access on ticks."""
        arguments=arguments or []
        project=(Path(arguments[arguments.index('--project')+1]) if '--project' in arguments else
                 None if getattr(self,'_task_preparing',False) else self.project)
        tool=self.model_choice.currentData();state={};estimate=None
        if project is not None:
            project=Path(project)
            if project not in self._task_manifests:
                try:
                    file=project/'project.json'
                    state=json.loads(file.read_text(encoding='utf-8')) if file.stat().st_size<=1024**2 else {}
                except (OSError,ValueError):state={}
                if len(self._task_manifests)>=32:self._task_manifests.pop(next(iter(self._task_manifests)))
                self._task_manifests[project]=state
            state=self._task_manifests[project];tool=state.get('pipeline',{}).get('model',tool)
            estimate=state.get('stages',{}).get(stage,{}).get('elapsed')
            if stage.startswith('exmr'):
                try:
                    file=project/(stage+'_receipt.json')
                    if file.stat().st_size<=65536:estimate=json.loads(file.read_text(encoding='utf-8')).get('elapsed')
                except (OSError,ValueError):pass
        frames=state.get('frames',self.info.get('frames',0) if self.info else 0)
        if '--first-frame' in arguments and '--end-frame' in arguments:
            frames=int(arguments[arguments.index('--end-frame')+1])-int(arguments[arguments.index('--first-frame')+1])
        model=arguments[arguments.index('--model')+1] if '--model' in arguments else ''
        result=arguments[arguments.index('--result')+1] if '--result' in arguments else self.active_result
        key=(stage,tool,frames,model,result,self.compute_mode.currentData(),self.fast_sam.isChecked(),self.flow_batch4.isChecked(),self.flow_gpu_crop.isChecked(),self.flow_hand_stride4.isChecked(),self.flow_hamer.isChecked(),self.flow_sampling.currentData(),self.exmr_camera.currentData())
        if not isinstance(estimate,(int,float)) or not math.isfinite(estimate) or not 1<=estimate<=7*86400:estimate=None
        if stage in ('flow_batch','exmr_batch','gvhmr_batch'):
            from .queue_groups import argument
            items=json.loads(argument(arguments,'--batch-items'))
            key=(*key,argument(arguments,'--batch-phase'),tuple((item['project'],item['result']) for item in items),len(items))
            estimate=None
        estimate=self.task_state.history.get(key,estimate)
        return key,estimate

    def update_task_progress(self):
        if not self.busy or self.failed or self.cancelled or not self.task_state.active:return
        text,percent=self.task_state.status(time.monotonic(),self._queued_task_estimates)
        self.task_info.setText(text)
        # A real 0/N observation is loading, not a stationary empty bar.
        if percent is None:self.progress.setRange(0,0)
        else:
            total=self.task_state.total;current=self.task_state.current
            if total<=2147483647 and total.is_integer():
                self.progress.setRange(0,int(total));self.progress.setValue(int(current))
            else:
                self.progress.setRange(0,1000);self.progress.setValue(round(1000*current/total))

    def cleanup_batch_request(self):
        from .queue_groups import remove_request
        path=getattr(self,'_batch_request',None);self._batch_request=None
        try:remove_request(path)
        except OSError as error:self.log.append('Could not remove worker request: '+str(error))

    def next_job(self):
        self.cleanup_batch_request()
        self.guard_timer.stop()
        self.processing_guard = None
        if not self.jobs and not self.failed and not self.cancelled:
            if self.current_stage in ('export', 'flow_export') and self.project is not None and not self._people_batch:
                try:
                    metadata = json.loads((self.project / 'export.json').read_text(encoding='utf-8'))
                    self.set_active_result(metadata.get('result_kind', 'refined'))
                except (OSError, ValueError, KeyError) as error:
                    self.worker_completion_error(error)
            if self.current_stage != 'flow_soma':self.queue_face_after_reconstruction()
        if not self.jobs or self.failed or self.cancelled:
            self.task_timer.stop()
            elapsed = (max(0., time.monotonic() - self._batch_started_at)
                       if self._batch_started_at is not None else None)
            self._batch_started_at = None
            self.busy = False
            self.finish_single_tracking()
            self.task_state.active=False
            from .task_progress import duration
            self.task_info.setText(('Stopped' if self.failed or self.cancelled else 'Done')+
                                   (f' · Elapsed {duration(elapsed)}' if elapsed is not None else ''))
            self.progress.setRange(0, 100)
            self.progress.setValue(0 if self.failed or self.cancelled else 100)
            if self.current_stage in ('save_fbx','copy_bvh','save_blend','save_blend_scene','stream_reference','object_fbx'):
                # Saving a derived file does not replace scene/preview data.
                # Reloading the people scene here moves a following camera.
                if not self.failed and not self.cancelled:
                    paths=getattr(self,'_motion_export_targets',[])
                    message = {'stream_reference': 'Reference rig export complete.',
                               'object_fbx': 'Object FBX export complete.'}.get(self.current_stage, 'Motion export complete.')
                    self.status.setText(message+(' '+paths[0] if len(paths)==1 else f' {len(paths)} files.' if paths else ''))
                    for path in paths:self.log.append('Exported: '+path)
                self.update_readiness()
                return
            if self.current_stage=='flow_soma':return self.finish_soma()
            self._soma_job = None
            if self.current_stage=='save_project':
                self.finish_project_save()
                return
            completion_message=self.status.text()
            self.finish_people_jobs()
            if self.failed or self.cancelled:self.status.setText(completion_message)
            if self.current_stage == 'face_track' and (self.failed or self.cancelled):
                self.restore_face_options(self.saved_face_options())
                self.update_face_overlay(refresh=True)
            if not self.failed and not self.cancelled:
                if self.current_stage == "diagnose" and self.hardware_summary:
                    self.status.setText(self.hardware_summary)
                elif self.current_stage == "pva":
                    self.status.setText("2D analysis complete. View the estimated joints over the video.")
                elif self.current_stage == "download":
                    self.status.setText("Downloads complete. Check Model Manager for any required imports.")
                elif self.current_stage == "import_model":
                    self.status.setText("Model setup complete.")
                elif self.current_stage not in ('people','sam31_people','person'):
                    self.status.setText("Complete. Play the result or open the project folder.")
                if self._batch_has_motion and elapsed is not None:
                    seconds = round(elapsed)
                    minutes, seconds = divmod(seconds, 60)
                    hours, minutes = divmod(minutes, 60)
                    duration = (f'{hours}h {minutes:02d}m {seconds:02d}s' if hours else
                                f'{minutes}m {seconds:02d}s' if minutes else f'{elapsed:.1f} s')
                    self.status.setText(f'Complete. Total time: {duration}. Play the result or open the project folder.')
                    self.log.append(f'Total motion processing time: {elapsed:.2f} s')
            self.refresh_results()
            self.update_readiness()
            if self.failed or self.cancelled:
                self.character_refresh_queue=[]
            else:
                self.next_character_refresh()
            return
        from .workflow_jobs import next_job
        stage, arguments, self.jobs = next_job(self.jobs, self.project)
        if stage in {'gvhmr', 'refine', 'footmr', 'handflow', 'correct',
                     'flow_camera', 'flow_features', 'flowhmr',
                     'exmr_preprocess', 'exmr_features', 'exmr'}:
            self._batch_has_motion = True
        if stage.startswith(('mamma_','prompthmr_')) or stage in ('flow_batch','exmr_batch','gvhmr_batch','gemx_reconstruct'):self._batch_has_motion=True
        self.current_stage = stage
        self._batch_inner_stage=stage
        self.job_project = Path(arguments[arguments.index('--project')+1]) if '--project' in arguments else None
        if stage=='track':self.begin_single_tracking(self.job_project)
        if stage in {"download", "import_model"} and "--model" in arguments:
            from .models import BY_KEY
            model_key = arguments[arguments.index("--model") + 1]
            self.status.setText(("Downloading " if stage == "download" else "Importing ") + BY_KEY[model_key].name + "...")
        else:
            self.status.setText(STAGES[stage] + "...")
        key,estimate=self.task_descriptor(stage,arguments)
        self.task_state.begin(time.monotonic(),key,self.status.text(),estimate)
        actor=next((part for part in self.job_project.parts if part.startswith('person_')),'') if self.job_project else ''
        self._task_actor=actor.replace('_',' ').title().replace('000','')
        self._queued_task_estimates=[self.task_descriptor(s,a) for s,a in self.jobs]
        self.task_timer.start();self.update_task_progress()
        self.progress.setRange(0, 0)
        self.buffer = ""
        self._worker_event_failed = False
        self._stdout_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._stderr_decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._stderr_buffer = ""
        if stage in ('flow_batch','exmr_batch','gvhmr_batch'):
            from .queue_groups import write_request
            try:
                self._batch_request=write_request(stage,arguments)
            except (OSError,ValueError) as error:
                self.failed=True;self.log.append(str(error));self.status.setText('Cannot prepare people processing: '+str(error))
                self.next_job();return
            arguments=['--request',str(self._batch_request),'--project',str(self.job_project)]
        if stage=='gemx_reconstruct':
            self._batch_request=Path(arguments[arguments.index('--request')+1])
        try:
            if stage == 'flow_soma':
                command = self.soma_command()
            elif stage in ("vidihand_track","vidihand_refit"):
                command = self.first_person_command(self.job_project,refit=stage=="vidihand_refit")
            else:
                command = worker_command(stage, *arguments)
        except (OSError, ValueError, RuntimeError) as error:
            self.failed=True
            self.log.append(str(error))
            self.status.setText(str(error))
            self.next_job()
            return
        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(ROOT))
        environment = QProcessEnvironment.systemEnvironment()
        environment.insert("PYTHONIOENCODING", "utf-8")
        from .manual_lens import ENV
        environment.insert(ENV, json.dumps(self.job_lens))
        environment.insert("PYTHONUNBUFFERED", "1")
        environment.insert("RGB_MOCAP_COMPUTE_MODE", self.compute_mode.currentData())
        environment.insert('RGB_MOCAP_RESOURCE_SAFETY','1' if self._job_resource_safety else '0')
        environment.insert('RGB_MOCAP_FLOW_INTERVAL',str(self.flow_sampling.currentData()))
        environment.insert('RGB_MOCAP_FLOW_CAMERA_MODEL', self.flow_camera_model.currentData() or '')
        environment.insert('RGB_MOCAP_FLOW_VGGT_OPT','1' if self.flow_vggt_opt.isChecked() else '0')
        environment.insert('RGB_MOCAP_FLOW_FAST_SAM','1' if self.fast_sam.isChecked() else '0')
        environment.insert('RGB_MOCAP_FLOW_BATCH4','1' if self.flow_batch4.isChecked() else '0')
        environment.insert('RGB_MOCAP_FLOW_GPU_CROP','1' if self.flow_gpu_crop.isChecked() else '0')
        environment.insert('RGB_MOCAP_FLOW_HAND_STRIDE4','1' if self.flow_hand_stride4.isChecked() else '0')
        environment.insert('RGB_MOCAP_FLOW_HAMER','1' if self.flow_hamer.isChecked() else '0')
        environment.insert('RGB_MOCAP_EXMR_OPTIONS',json.dumps({'static_camera':self.exmr_camera.currentData(),'smoothing':'global' if self.exmr_smoothing.isChecked() else 'none'}))
        self.process.setProcessEnvironment(environment)
        self.process.readyReadStandardOutput.connect(self.read_stdout)
        self.process.readyReadStandardError.connect(self.read_stderr)
        self.process.finished.connect(self.process_finished)
        self.process.errorOccurred.connect(self.process_error)
        self.process.started.connect(self.start_processing_guard)
        self.process.start(command[0], command[1:])

    def start_processing_guard(self):
        from .processing_guard import ProcessingGuard
        try:
            self.processing_guard = ProcessingGuard(self.process.processId(),resource_safety=self._job_resource_safety)
            self.guard_timer.start()
        except Exception as error:
            self.log.append('Resource monitor unavailable: ' + str(error))

    def check_processing_resources(self):
        if not self.processing_guard or not self.process:return
        message = self.processing_guard.check()
        if message:
            self.failed = True
            self.cancel_job()
            self.status.setText(message)
            self.log.append(message)
            self.guard_timer.stop()
            if getattr(self,'job_project',None) is not None:
                from .storage import atomic_json
                path=self.job_project/'project.json'
                try:
                    state=json.loads(path.read_text(encoding='utf-8'))
                    state.setdefault('stages',{})[self._batch_inner_stage]={'status':'failed','error':message}
                    atomic_json(path,state)
                except (OSError,ValueError) as error:self.log.append('Could not save stopped stage: '+str(error))

    def worker_completion_error(self, error):
        self._worker_event_failed = True
        self.failed = True
        from .storage import path_error_message
        self.status.setText('Processing failed while applying worker output. '+path_error_message(error))
        self.log.append(traceback.format_exc().rstrip())

    def read_stdout(self, final=False):
        if self.process is None:return
        if self.processing_guard:self.processing_guard.output()
        self.buffer += self._stdout_decoder.decode(bytes(self.process.readAllStandardOutput()), final=final)
        if final and self.buffer and not self.buffer.endswith("\n"):self.buffer += "\n"
        if len(self.buffer) > 65536 and "\n" not in self.buffer:
            self.buffer = self.buffer[-65536:]
        while "\n" in self.buffer:
            line, self.buffer = self.buffer.split("\n", 1)
            if not line.startswith("@@MOCAP@@"):
                if line.strip():self.log.append(line.rstrip())
                continue
            try:
                event = json.loads(line[len("@@MOCAP@@"):])
            except ValueError as error:
                self.log.append('Invalid worker message: ' + str(error))
                continue
            if not isinstance(event, dict) or not isinstance(event.get('type'), str):
                self.log.append('Invalid worker event.')
                continue
            if self._worker_event_failed:
                continue
            try:
                self.handle_event(event)
            except Exception as error:
                self.worker_completion_error(error)

    def read_stderr(self, final=False):
        if self.process is None:return
        if self.processing_guard:self.processing_guard.output()
        text = self._stderr_decoder.decode(bytes(self.process.readAllStandardError()), final=final)
        self._stderr_buffer = (self._stderr_buffer + text.replace("\r", "\n"))[-65536:]
        lines = self._stderr_buffer.split("\n");self._stderr_buffer = lines.pop()
        if final and self._stderr_buffer:lines.append(self._stderr_buffer);self._stderr_buffer = ""
        for line in lines:
            if line.strip():self.log.append(line[-8192:])

    def handle_event(self, event):
        kind = event["type"]
        self.single_tracking_event(event)
        if self.people_event(event):
            self._queued_task_estimates=[self.task_descriptor(s,a) for s,a in self.jobs]
            self.update_task_progress();return
        if kind=='batch_item_start':
            self.job_project=Path(event['project']);self._batch_inner_stage=event['stage']
            self._task_actor=f"Actor/take {event['index']}/{event['count']}"
            self.task_state.update(dict(current=0,total=0,phase=f"batch:{event['phase']}:{event['index']}",message='Loading actor data'),time.monotonic())
            self.status.setText(self._task_actor+' · '+STAGES.get(event['stage'],event['stage']))
            self.update_task_progress()
        elif kind == 'face_ready':
            self.update_face_overlay(refresh=True)
        elif kind == 'gemx_corrected':
            if self.project == Path(event['project']):
                self.set_active_result('corrected_initial')
        elif kind in ('mamma_ready','prompthmr_ready','gemx_ready'):
            self.workspace_root=Path(event['root'])
            self.load_project(Path(event['project']), keep_current_options=True)
            self.set_active_result(event['result'])
        elif kind == "prepared":
            self._task_preparing=False
            self._task_manifests={}
            self.project = Path(event["project"])
            from .project_storage import storage_root
            saved_root=storage_root(self.project)
            from .project_workspace import is_workspace
            if saved_root is not None and not is_workspace(saved_root):
                from .storage import atomic_json
                atomic_json(saved_root/'workspace_state.json',dict(version=1,name=saved_root.name,
                    active=self.project.resolve().relative_to(saved_root).as_posix(),frame=0,trim=None))
            self.load_project(self.project, keep_current_options=True)
        elif kind == 'project_saved':
            self._project_saved_root=Path(event['root'])
        elif kind == 'save_cancelled':
            self.cancelled=True
            self.status.setText(event['message'])
        elif kind in ('resource_mode', 'info'):
            self.log.append(event['message'])
        elif kind == "progress":
            message=event.get('message','Processing...')
            self.log.status_terminal(message)
            self.status.setText((self._task_actor+' · ' if getattr(self,'_task_actor','') else '')+message)
            self.task_state.update(event,time.monotonic())
            self.update_task_progress()
        elif kind == "diagnostics":
            data = event["result"]
            self.log.append(json.dumps(data, ensure_ascii=False, indent=2))
            self.hardware_summary = f"{data.get('gpu', 'GPU unavailable')} · RAM {data.get('ram_gib', '?')}GB · CUDA check {'Passed' if data.get('cuda_matmul_verified') else 'Unavailable'}"
            self.status.setText(self.hardware_summary)
        elif kind in {"failed", "blocked"}:
            self.failed = True
            self.task_timer.stop();self.task_info.setText('Failed')
            label = 'Face tracking failed. ' if self.current_stage == 'face_track' else 'Processing failed. '
            self.status.setText(label + event.get('message', 'See the console for details.'))
            self.log.append(self.status.text())
        elif kind == "complete":
            if not event.get('batch_inner'):self.task_state.cached|=bool(event.get('cached',False))
            self.log.append(f"{STAGES.get(event['stage'])}: {event.get('elapsed', 0):.2f} s · {event.get('output')}")
        self.log.ensureCursorVisible()

    def process_finished(self, code, _):
        if self.process is None:return
        try:
            try:
                self.read_stdout(final=True)
            finally:
                self.read_stderr(final=True)
            if (code == 0 and self.current_stage == 'flow_soma' and self._people_batch
                    and not self.cancelled and not self.failed):
                from .flow_soma import session
                from .people_store import root_for
                if root_for(self.job_project) != self.people_root.resolve():
                    raise ValueError('SOMA-X actor group changed during processing')
                session.publish(self.job_project, self._soma_job[0])
            if code != 0 and not self.cancelled:
                self.failed = True
                if "failed" not in self.status.text():
                    self.status.setText("Processing stopped. See the console for details.")
        except Exception as error:
            self.worker_completion_error(error)
        finally:
            process, self.process = self.process, None
            try:
                if process is not None:process.deleteLater()
                self.cleanup_fbx_export()
            except Exception as error:
                self.worker_completion_error(error)
            finally:
                try:
                    self.task_state.finish(time.monotonic(),not self.failed and not self.cancelled and code==0)
                except Exception as error:
                    self.worker_completion_error(error)
                finally:
                    self.next_job()

    def process_error(self, error):
        if error == QProcess.FailedToStart:
            self.character_refresh_queue=[]
            self.task_timer.stop();self.task_state.active=False;self.task_info.setText('Failed to start')
            self.guard_timer.stop()
            self.processing_guard = None
            if self.process is not None:
                self.process.deleteLater()
                self.process = None
            self.jobs.clear()
            self.cleanup_fbx_export()
            self.cleanup_batch_request()
            self.cleanup_project_save()
            self.failed = True
            self.busy = False
            self.finish_single_tracking()
            self.finish_people_jobs()
            self.status.setText("Cannot start the processing engine. Check the app installation.")
            self.update_readiness()

    def cancel_job(self):
        self._stream_timer.stop()
        self.close_stream()
        if self.character_process is not None:
            self.cancel_character();return
        if self.current_stage=='save_project' and getattr(self,'_project_save_request',None):
            self._project_save_request.with_suffix('.cancel').touch()
            self.task_info.setText('Stopping...')
            self.status.setText('Cancelling project save...')
            self.cancel_button.setEnabled(False)
            return
        if self.current_stage in ('vidihand_track','vidihand_refit') and self.process is not None:
            self.cancel_first_person()
            return
        from shiboken6 import isValid
        pending=getattr(self,'cancel_process',None)
        if pending is not None and isValid(pending) and pending.state()!=QProcess.NotRunning:
            return
        self.task_timer.stop();self.task_state.active=False;self.task_info.setText('Stopping...')
        self.guard_timer.stop()
        self.cancelled = True
        self.jobs.clear()
        worker = self.process
        if worker and isValid(worker) and worker.processId():
            if os.name == "nt":
                # Stop FFmpeg/other descendants before losing their parent PID.
                helper = QProcess(self)
                self.cancel_process = helper
                def fallback(error):
                    if error == QProcess.FailedToStart and self.process is worker and isValid(worker):
                        worker.kill()
                    if error == QProcess.FailedToStart:
                        if self.cancel_process is helper:self.cancel_process=None
                        if isValid(helper):helper.deleteLater()
                helper.errorOccurred.connect(fallback)
                def cancelled(code, _):
                    if code and self.process is worker and isValid(worker):
                        worker.kill()
                    if self.cancel_process is helper:self.cancel_process=None
                    if isValid(helper):helper.deleteLater()
                helper.finished.connect(cancelled)
                helper.start("taskkill.exe", ["/PID", str(worker.processId()), "/T", "/F"])
            else:
                worker.kill()
        self.status.setText("Cancelled. Completed stages will be reused next time.")

    def refresh_results(self):
        if self.soma_active():return self.refresh_soma()
        self.update_face_overlay()
        if self.project:
            signature = project_signature(self.project)
            if signature != self.preview_signature:
                self.preview_signature = signature
                self.data_loader.request(self.project)
            elif self.preview_data is not None:
                self.apply_preview()

    def clear_preview(self):
        self.close_soma()
        self.end_object_edit(False)
        if self.motion_view.first_person_camera_edit is not None:
            self.cancel_first_person_camera_edit()
        if hasattr(self,'camera_tools') and self.camera_tools.edit_project is not None:
            self.camera_tools.clear_edit()
        self._face_overlay_key=None
        self.motion_view.face_archive=None
        self.motion_view.face_surfaces.clear()
        self.motion_view.face_manifests.clear()
        self.preview_help.setText('')
        self.pelvis_auto_note.setText('Automatic lowering varies by frame.')
        self.data_loader.cancel()
        self.preview_signature = None
        self.slider.has_motion = False
        self.slider.update()
        self.video_view.set_observations({})
        self.motion_view.set_motion(None)
        self.refine_preview_note.hide()
        self.correction_note.hide()
        self.contact_tracks.clear()
        self.slider.set_contacts(None,identity=None,token=None)
        if self.preview_data is not None:
            self.preview_data.close()
            self.preview_data = None

    @batch_readiness
    def preview_ready(self, generation, result):
        if self.soma_active() or generation != self.data_loader.generation:
            result.close()
            return
        if result.signature != project_signature(result.project):
            # The worker committed another generation during loading. Never
            # pair these arrays with the new on-disk receipts.
            result.close()
            self.preview_signature=None
            self.refresh_results()
            return
        self.video_view.set_observations({})
        previous=self.preview_data
        preserve_view=previous is not None and previous.project==result.project
        auto_fit=self.motion_view.auto_fit
        if preserve_view:self.motion_view.auto_fit=False
        self.preview_data = result
        self.contact_tracks=dict(getattr(result,'contact_tracks',{}))
        try:self.apply_preview()
        finally:
            self.motion_view.auto_fit=auto_fit
            self.restore_workspace_camera(consume=True)
            if previous is not None:previous.close()

    @batch_readiness
    @read_only_checks
    def apply_preview(self):
        data = self.preview_data
        signature=project_signature(data.project)
        if data.signature != signature:
            # Hide stale payloads without forgetting this project's camera
            # anchor while the next committed correction is loading.
            self.motion_view.set_motion(None,path=data.project/(self.active_result+'_joints.npz'))
            self.slider.has_motion=False;self.slider.update()
            if not self.busy and signature!=self.preview_signature:self.refresh_results()
            return
        self.video_view.set_observations(data.arrays)
        if self.model_choice.currentData()=="vidihand2":
            self.apply_first_person_preview(data)
            return
        display_kind=self.active_result
        corrected=display_kind.startswith('corrected_')
        native_soma=self.model_choice.currentData()=='gemx'
        if native_soma and corrected and (display_kind+'_joints' not in data.arrays or not result_is_current(self.project, display_kind, ignore_contacts=True)):
            display_kind='initial'
        name = display_kind + "_joints"
        from .result_artifacts import artifacts_current
        coherent=artifacts_current(self.project,display_kind)
        current=coherent and result_is_current(self.project,display_kind)
        pending=coherent and corrected and not current and result_is_current(self.project,display_kind,ignore_contacts=True)
        available = name in data.arrays and (current or pending)
        self.correction_note.hide()
        self.refine_preview_note.hide()
        if native_soma and display_kind != self.active_result:
            self.correction_note.setText('Showing original SOMA motion. Use Apply Correction to update it.')
            self.correction_note.show()
        if not available:
            result = {"initial":MOTION_TOOLS[self.model_choice.currentData()].label, "refined":"HTD", "footmr_initial":"FootMR", "footmr_refined":"HTD + FootMR"}[body_result(self.active_result)]
            if has_handflow(self.active_result):result += " + HandFlow"
            note=self.correction_note if corrected else self.refine_preview_note
            missing_hand=has_handflow(self.active_result) and not result_is_current(self.project,base_result(self.active_result))
            note.setText('No current HandFlow preview. Run Reconstruct 3D to infer finger motion.' if missing_hand else
                'Correction settings changed or result unavailable.\nUse Apply Correction to update the preview.' if corrected else f"No {result} preview yet. Run Reconstruct 3D to create it.")
            note.show()
        warning=' '.join(filter(None,(data.summaries.get(name,{}).get('correction_warning',''),data.summaries.get(name,{}).get('handflow_warning',''))))
        pelvis_summary=data.summaries.get(name,{})
        auto_drop=pelvis_summary.get('pelvis_auto_drop') if corrected else None
        self.pelvis_auto_note.setText('Automatic lowering varies by frame.' if auto_drop is None else
            f'Last applied: automatic lowering up to {auto_drop*100:.1f} cm; '
            f'automatic crouch lift up to {pelvis_summary.get("pelvis_auto_raise",0.)*100:.1f} cm; '
            f'user lift up to {pelvis_summary.get("pelvis_applied_lift",0.)*100:.1f} cm.')
        if self.people_root is not None:
            self.sync_shared_floor_controls()
        elif available and self.auto_floor.isChecked():
            self.floor_height.blockSignals(True)
            self.floor_height.setValue(float(data.summaries[name]['floor']))
            self.floor_height.blockSignals(False)
        if available and warning:
            self.correction_note.setText(warning);self.correction_note.show()
        if available and pending:
            message = ('Correction settings or contact timing changed. Preview shows the last applied correction.\nApply Correction to update the SOMA bones and surface.'
                       if native_soma else 'Contact-lock timing changed. Preview shows the last applied correction.\nApply Correction to update the motion and FBX.')
            self.correction_note.setText(message);self.correction_note.show()
        self.slider.has_motion = available
        self.slider.update()
        overlay_name=display_kind+'_joints'
        overlay_current=artifacts_current(self.project,display_kind) and result_is_current(self.project,display_kind,ignore_contacts=True)
        overlay_available=overlay_current and overlay_name in data.arrays
        from .bone_overlay import preview_current
        target_current=overlay_available and (display_kind in data.target_assets if native_soma else
            preview_current(self.project,self.active_result,data.target_info.get(self.active_result)))
        camera_name=name if available else overlay_name
        rig_points=data.arrays.get(camera_name)
        # Source pose is the comparison reference. Never deform this surface
        # to make an imperfect export skeleton appear to fit it exactly.
        selected_mesh=None
        contact_track=data.contact_tracks.get(base_result(display_kind),{})
        body_contacts=contact_track.get('body_contacts') if overlay_available and display_kind.startswith('corrected_') else None
        # Preserve a selected legacy baked preview if the export skin has not
        # been prepared yet. Never pair it with a different result's bones.
        self.motion_view.set_motion((rig_points if rig_points is not None else data.arrays.get(camera_name)) if available or overlay_available else None,
                                   data.summaries.get(camera_name),data.project/(camera_name+'.npz'),
                                   rotations=data.arrays.get(camera_name.replace('_joints','_rotations')) if available or overlay_available else None,
                                   mesh_frames=(selected_mesh if selected_mesh is not None else data.arrays.get(name.replace('_joints','_mesh'))) if available else None,
                                   mesh_asset=data.mesh_asset,body_contacts=body_contacts)
        self.motion_view.target_frames=data.arrays.get(display_kind+'_rig') if target_current else None
        self.motion_view.target_asset=data.target_assets.get(display_kind) if target_current else None
        self.motion_view.mesh_binding=self.motion_view.target_asset.get('binding') if selected_mesh is not None and self.motion_view.target_asset else None
        self.motion_view.raw_asset=None
        self.motion_view.native_vertices=None
        self.motion_view.native_required=False
        if native_soma or self.model_choice.currentData()=='flowhmr':
            self.motion_view.raw_asset=self.motion_view.target_asset
            self.motion_view.native_vertices=data.arrays.get(display_kind+'_native') if target_current else None
            self.motion_view.native_required=True
        info=data.target_info.get(self.active_result,{})
        warning=info.get('correction',{}).get('warning','')
        source_warning=data.summaries.get(name,{}).get('correction_warning','') if corrected else ''
        if source_warning and source_warning not in warning:warning=' '.join(filter(None,(warning,source_warning)))
        help_text='The skeleton is fitted to the selected motion mesh. Small differences may remain.'
        if info.get('fit_version',0)>=15:
            help_text='The skeleton follows the selected motion mesh, with steadier arm and leg directions. Errors in the AI motion may remain.'
        if corrected:
            short=int(pelvis_summary.get('short_contact_segments',0))
            if short:help_text+=f'\n{short} short foot-lock intervals never reach full strength because of boundary blending.'
        notices=[]
        if not available and corrected:notices.append('Selected motion unavailable. Use Apply Correction to update the preview.')
        if warning:notices.append(warning)
        selected_fit=info.get('selected_source_fit',{})
        if selected_fit:
            help_text+=f'\nSkeleton fit: mean {selected_fit["mean_m"]*100:.1f} cm; max {selected_fit["max_m"]*100:.1f} cm.'
            facing=selected_fit.get('anatomical_facing_deg',{})
            for label,joints in (('Knee',('LeftLeg','RightLeg')),('Elbow',('LeftForeArm','RightForeArm'))):
                values=[facing[j] for j in joints if j in facing]
                if values:help_text+=f'\n{label} anatomical axis vs AI source: mean {sum(v["mean"] for v in values)/len(values):.1f}°; max {max(v["max"] for v in values):.1f}°.'
        fitted=info.get('selected_source_fit',info.get('source_fit',{})).get('joints',{})
        elbow_offset=max((fitted.get(side+'ForeArm',fitted.get('mixamorig:'+side+'ForeArm',{})).get('max_m',0.) for side in ('Left','Right')),default=0.)
        if elbow_offset>.08:
            notices.append(f'Elbow pose differs from AI source (up to {elbow_offset*100:.1f} cm) after anatomical alignment.')
        if self.model_choice.currentData()=='flowhmr':
            from .flow_placement import needs_update
            if needs_update(self.project):notices.append('FlowHMR scene placement needs updating. Use Prepare Preview; no AI inference is required.')
            knee_offset=max((fitted.get(side+'Leg',{}).get('max_m',0.) for side in ('Left','Right')),default=0.)
            if knee_offset>.08:notices.append(f'Knee pose differs from AI source (up to {knee_offset*100:.1f} cm) after anatomical alignment.')
        if native_soma:
            help_text='Native SOMA surface and 77-bone overlay.'
        self.bone_overlay.setToolTip(tooltip_text(help_text if native_soma else 'Show the skeleton used for FBX export. Display only.\n'
            'In Blender, use Scale 1 and leave Automatic Bone Orientation off to keep its axes.\n'+help_text))
        if available and pending:notices.append('Contact-lock timing changed. Preview shows the last applied correction. Apply Correction to update the motion and FBX.')
        if corrected and available and not pending and not result_is_current(self.project,self.active_result):notices.append('The last applied correction is outdated or unavailable. Apply Correction before export.')
        self.preview_help.setText(help_text)
        self.correction_note.setText('\n'.join(dict.fromkeys(notices)));self.correction_note.setVisible(bool(notices))
        if available and self.motion_view.target_asset is None and not self.busy and os.environ.get('QT_QPA_PLATFORM')!='offscreen' and (self.project/RESULTS[base_result(self.active_result)][0]).is_file():
            token=(str(self.project),self.active_result,self.preview_signature)
            attempts=getattr(self,'_rig_attempts',deque(maxlen=16))
            if token not in attempts:
                attempts.append(token);self._rig_attempts=attempts
                QTimer.singleShot(0,self.prepare_target_preview)
        self.update_foot_contacts()
        self.update_readiness()

    def preview_failed(self, generation, message):
        if generation == self.data_loader.generation:
            changed=self.project is not None and self.preview_signature!=project_signature(self.project)
            self.preview_signature = None
            if changed:
                self.refresh_results()
                return
            self.status.setText("Cannot load the motion preview. " + message)

    def save_fbx(self):
        if self.selected_character() is not None:
            self.export_character(self.selected_character());return
        if self.busy or not self.source_export_available():
            self.status.setText('Selected motion is unavailable or has pending correction edits. Apply Correction / Prepare Preview before exporting.');return
        if self.model_choice.currentData()=="vidihand2":
            from .person_names import export_stem
            self._source_export_options={"format":"fbx"}
            self.export_source_take(self.project,self.current_export(),export_stem("ViDiHand2 Arms"))
            return
        from .source_export_dialog import SourceExportDialog
        people=self.checked_people() if self.people_state is not None else []
        take_count=sum(len(person.get('takes',[])) for person in self.people_state['people']) if self.people_state else 0
        show_take_scope=len(people)>1 or take_count>1 or (take_count==1 and not people)
        dialog=SourceExportDialog(self,show_take_scope=show_take_scope,default_all_takes=len(people)>1,
                                  validate=self.validate_source_export,
                                  take_choices=lambda: self.take_choices(validate_scene=True))
        if dialog.exec()!=QDialog.Accepted:return
        self._source_export_options=dialog.options()
        if self.soma_active():
            self._source_export_options['flow_soma'] = True
        if self._source_export_options['format']=='blend_scene':
            from .blend_export_ui import export_scene
            export_scene(self,dialog.checked_exports);return
        if dialog.checked_exports is not None:
            self.export_checked_people(dialog.checked_exports)
            return
        source = self.current_export()
        if source is None:
            self.status.setText('Motion changed while choosing export options. Apply Correction or run Prepare Preview first.')
            return
        from .person_names import export_stem
        current=self.take_choices(paths={self.project})
        stem=current[0].stem if current else export_stem(self.export_person_name(self.project))
        self.export_source_take(self.project,source,stem)

    def export_source_take(self, project, source, stem):
        fmt=self._source_export_options['format']
        default=stem+'.'+fmt
        name, _ = QFileDialog.getSaveFileName(self, "Export", default, fmt.upper()+" (*."+fmt+")",options=QFileDialog.DontConfirmOverwrite if fmt=='blend' else QFileDialog.Option(0))
        if name:
            if not Path(name).suffix:name+='.'+fmt
            kind = self.selected_result() if self._source_export_options.get('flow_soma') else self.active_result
            self.submit_fbx_exports([(project,kind,source,Path(name))])

    def validate_source_export(self, options):
        scope=options['take_scope']
        if scope=='all':
            return self.checked_take_exports()
        if scope=='selected':
            return self.checked_take_exports(options['selected_takes'])
        if options['format']=='blend_scene' or self.take_choices(paths={self.project}):
            return self.checked_take_exports([self.project])
        if self.current_export() is None:
            from .take_selection import diagnose_take
            edits=self.contact_tracks.get(base_result(self.active_result),{})
            pending=self.active_result.startswith('corrected_') and (self.contact_saving or edits.get('unsaved'))
            issue=diagnose_take(self.project,self.active_result,pending)
            raise ValueError(issue.report('Current take'))
        return None

    def submit_fbx_exports(self,files):
        if self.busy or not files:return
        native = getattr(self, '_source_export_options', {}).get('flow_soma')
        refs = {}
        if native:
            from .flow_soma.jobs import export_source
            try:
                if not self.soma_active() or self.contact_saving:
                    raise ValueError('Export selection changed.')
                for p, k, src, _ in files:
                    expected, ref = export_source(p, k)
                    if (expected != src or self.selected_result() != k or
                            (p == self.project and self.current_export() != src)):
                        raise ValueError('Export selection changed. Reopen Export.')
                    refs[p] = ref
            except (ValueError, OSError, KeyError, TypeError) as error:
                self.status.setText(str(error))
                return
        elif any(project==self.project for project,_,_,_ in files) and self.current_export() is None:
            self.status.setText('Motion changed while choosing the destination. Apply Correction or run Prepare Preview first.')
            return
        import uuid
        from .storage import atomic_json
        request=self.project/('.fbx-export-'+uuid.uuid4().hex+'.json')
        rows=[]
        options=getattr(self,'_source_export_options',{})
        fmt = options.get('format', 'fbx')
        combined = fmt == 'blend' and options.get('blend_layout') == 'combined'
        if fmt == 'blend':
            from .blend_export_ui import targets
            if combined:
                target = targets(files[:1])[0][3]
                files = [(project, kind, source, target) for project, kind, source, _ in files]
            else:
                files = targets(files)
        from .workflow_jobs import export_row
        try:
            for project, kind, source, target in files:
                person_id = None
                if self.people_state:
                    from .people_store import safe_child
                    for person in self.people_state['people']:
                        if any(safe_child(self.people_root, take['project']) == Path(project).resolve()
                               for take in person.get('takes', [])):
                            person_id = person['id']
                            break
                rows.append(export_row(project, kind, source, target, self.export_person_name(project),
                                       options, people_root=None if native else self.people_root, person_id=person_id))
                if native:
                    rows[-1]['flow_soma'] = refs[project]
        except (OSError,ValueError,KeyError) as error:
            self.status.setText('Cannot export shared scene: '+str(error));return
        destinations = list(dict.fromkeys(target for _, _, _, target in files))
        atomic_json(request, dict(target=str(destinations[0]), takes=rows) if combined else rows)
        self._motion_export_targets = [str(target) for target in destinations]
        stage = 'copy_bvh' if fmt == 'bvh' else 'save_fbx'
        if fmt == 'blend':
            from .blend_support import partial
            stage = 'save_blend'
            staging = [partial(target.parent, request) for target in destinations]
        else:
            staging = [target.with_name('.'+target.name+'.rgbmocap-'+request.stem+'.partial') for target in destinations]
        self._fbx_export_cleanup = (request, staging)
        self.start_jobs([(stage,['--project',str(self.project),'--output',str(request)])])

    def cleanup_fbx_export(self):
        pending=getattr(self,'_fbx_export_cleanup',None)
        if pending:
            request,paths=pending
            for path in [request,*paths]:
                try:
                    if path.is_dir():
                        from .blend_support import cleanup
                        cleanup(path,request)
                    else:path.unlink(missing_ok=True)
                except (OSError,ValueError):pass
            self._fbx_export_cleanup=None

    def open_folder(self):
        from .project_storage import storage_root
        target = self.workspace_root or ((storage_root(self.project) or self.project) if self.project else PROJECTS)
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.busy:
            event.acceptProposedAction()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if urls and not self.busy:
            if self.model_choice.currentData()=='mamma':self.load_mamma_videos([Path(url.toLocalFile()) for url in urls])
            else:self.load_video(Path(urls[0].toLocalFile()))

    def closeEvent(self, event):
        if getattr(self, '_preview_export', None) is not None:
            self._preview_export.cancel(close_window=True)
            event.ignore()
            return
        if self.busy and self.process:
            answer = QMessageBox.question(self, "Processing", "Cancel the current job and close the application?")
            if answer != QMessageBox.Yes:
                event.ignore()
                return
            self.cancel_job()
            worker = self.process
            if worker:
                worker.waitForFinished(3000)
        if self.character_process is not None:
            self.cancel_character();self.character_process.waitForFinished(5000)
        self.character_loader.close()
        self.task_timer.stop()
        if self.workspace_root is not None:
            try:self.remember_workspace_model()
            except (OSError,ValueError) as error:self.log.append('Could not save project view: '+str(error))
        self.shutdown_preview()
        event.accept()
