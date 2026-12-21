"""Sparse contact tracks: bounded drawing, frame edits and command-based undo."""
from bisect import bisect_left,bisect_right
from PySide6.QtCore import Qt,QRectF,QPointF
from PySide6.QtGui import QColor,QPen
from PySide6.QtWidgets import QMenu, QScrollBar, QToolButton
from .theme import is_light_theme, theme_color, ui_px
from .foot_contacts import BODY_COLORS, BODY_TRACKS, FOOT_COLORS, normalize_track
from .option_tracks import OPTION_TRACKS
CONTACT_COLORS=(*FOOT_COLORS,"#79a9db","#bf8dcf")
FIXED_CONTACT_ROWS=len(CONTACT_COLORS)
BODY_SUMMARY_LABEL='Body'
# The Options group, above Body: one row per entry of option_tracks.OPTION_TRACKS, each limiting a correction option
# to its intervals. Stored after the body rows; not part of the Body summary.
OPTIONS_SUMMARY_LABEL='Options'
OPTIONS_TIP='Frame ranges of correction options. Only enabled correction options appear here.'
OPTION_ROW=FIXED_CONTACT_ROWS+len(BODY_TRACKS)
CONTACT_LABELS=("L foot","R foot","L hand","R hand",*(label for _,_,label in BODY_TRACKS),*(track.label for track in OPTION_TRACKS))


class FootLockEditor:
    body_tracks=BODY_TRACKS

    def init_contacts(self):
        self.contacts=[[] for _ in CONTACT_LABELS]
        self.automatic_contacts=[[] for _ in CONTACT_LABELS]
        self.overrides=[None]*len(CONTACT_LABELS)
        self.contacts_available=False;self.contact_edit_enabled=False
        self.contact_revision=0;self._contact_identity=None;self._contact_token=object()
        self._selected_contact=None;self._foot_drag=None;self._foot_draft=None
        self._contact_menu_row = None
        self._undo_contacts=[];self._redo_contacts=[]
        self._contact_starts=[[] for _ in CONTACT_LABELS]
        self._contact_ends=[[] for _ in CONTACT_LABELS]
        self._overview_key=None
        self.contact_draw_queries=0
        self.contact_track_enabled=(True,)*4+(False,)*(len(CONTACT_LABELS)-4)
        self.correction_tracks_visible=True
        self._contacts_supported=True
        self.object_contact_bounds=None
        self.options_toggle=QToolButton(self)
        self.options_toggle.setAccessibleName('Option tracks')
        self.options_toggle.setCheckable(True)
        self.options_toggle.setAutoRaise(True)
        self.options_toggle.toggled.connect(self._toggle_options)
        self.contacts_toggle=QToolButton(self)
        self.contacts_toggle.setAccessibleName('Body contact tracks')
        self.contacts_toggle.setCheckable(True)
        self.contacts_toggle.setAutoRaise(True)
        self.contacts_toggle.toggled.connect(self._toggle_contacts)
        self.contact_scroll=QScrollBar(Qt.Vertical,self)
        self.contact_scroll.setAccessibleName('Scroll body contact tracks')
        self.contact_scroll.valueChanged.connect(self.update)

    @property
    def contacts_supported(self):
        return self._contacts_supported

    @contacts_supported.setter
    def contacts_supported(self, supported):
        if supported != self._contacts_supported:
            self._contacts_supported = supported
            self._contact_visibility_changed()

    def set_correction_tracks(self, enabled, visible=True):
        enabled = tuple(enabled)
        if (enabled, visible) == (self.contact_track_enabled, self.correction_tracks_visible):
            return
        self.contact_track_enabled = enabled
        self.correction_tracks_visible = visible
        self._contact_visibility_changed()

    def _contact_visibility_changed(self):
        self._foot_drag = self._foot_draft = None
        if self._selected_contact and not self._row_shown(self._selected_contact[0]):
            self._selected_contact = None
        self._layout_contacts()
        self.contacts_preview_changed.emit()
        self.update()

    def _toggle_contacts(self, expanded):
        self._foot_drag=None;self._foot_draft=None
        if not expanded and self._selected_contact and FIXED_CONTACT_ROWS<=self._selected_contact[0]<OPTION_ROW:
            self._selected_contact=None
        self._layout_contacts()
        self.contacts_preview_changed.emit()
        self.update()

    def _toggle_options(self, expanded):
        self._foot_drag=None;self._foot_draft=None
        if not expanded and self._selected_contact and self._selected_contact[0]>=OPTION_ROW:
            self._selected_contact=None
        self._layout_contacts()
        self.update()

    def _layout_contacts(self):
        self._layout_options()
        body_rows = self._body_rows()
        expanded = self.contacts_toggle.isChecked()
        self.contacts_toggle.setVisible(bool(body_rows))
        self.contacts_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.contacts_toggle.setToolTip('Collapse body contact tracks' if expanded else 'Expand body contact tracks')
        toggle_x = ui_px(12) + self.fontMetrics().horizontalAdvance(BODY_SUMMARY_LABEL)
        self.contacts_toggle.setGeometry(toggle_x, self.contact_summary_y(), ui_px(22), self.TRACK_HEIGHT)
        y = self.contact_detail_y()
        previous = self.minimumHeight()
        bottom = y + (min(2, len(body_rows)) * self.TRACK_HEIGHT if expanded else 0)
        self.setMinimumHeight(bottom)
        height = max(0, self.height() - y)
        self.contact_scroll.setGeometry(self.width() - self.RIGHT, y, self.RIGHT, height)
        self.contact_scroll.setSingleStep(self.TRACK_HEIGHT)
        self.contact_scroll.setPageStep(height)
        maximum = max(0, len(body_rows) * self.TRACK_HEIGHT - height)
        self.contact_scroll.setRange(0, maximum)
        self.contact_scroll.setVisible(bool(body_rows) and expanded and height > 0 and maximum > 0)
        if bottom != previous:
            self.contact_height_changed.emit(previous, bottom)

    def _layout_options(self):
        expanded = self.options_toggle.isChecked()
        self.options_toggle.setVisible(bool(self._option_rows()))
        self.options_toggle.setArrowType(Qt.DownArrow if expanded else Qt.RightArrow)
        self.options_toggle.setToolTip('Collapse option tracks' if expanded else 'Expand option tracks')
        toggle_x = ui_px(12) + self.fontMetrics().horizontalAdvance(OPTIONS_SUMMARY_LABEL)
        self.options_toggle.setGeometry(toggle_x, self.options_summary_y(), ui_px(22), self.TRACK_HEIGHT)

    def set_object_contact_bounds(self, bounds):
        if self.object_contact_bounds != bounds:
            self.object_contact_bounds = bounds
            self._contact_visibility_changed()

    def _fixed_contact_y(self):
        return self.TRACK_TOP + (2 + int(self.camera_track is not None)) * self.TRACK_HEIGHT

    def _correction_rows(self, start, end):
        if not self.contacts_supported or not self.correction_tracks_visible or self.object_contact_bounds is not None:
            return ()
        return tuple(row for row in range(start, end) if self._row_enabled(row))

    def _fixed_rows(self):
        if self.contacts_supported and self.object_contact_bounds is not None:
            return (2, 3)
        return self._correction_rows(0, FIXED_CONTACT_ROWS)

    def _option_rows(self):
        return self._correction_rows(OPTION_ROW, len(CONTACT_LABELS))

    def _body_rows(self):
        return self._correction_rows(FIXED_CONTACT_ROWS, OPTION_ROW)

    def options_summary_y(self):
        return self._fixed_contact_y() + len(self._fixed_rows()) * self.TRACK_HEIGHT

    def options_detail_y(self):
        return self.options_summary_y() + self.TRACK_HEIGHT

    def _options_clip(self):
        rows = len(self._option_rows()) if self.options_toggle.isChecked() else 0
        return QRectF(0, self.options_detail_y(), max(1, self.width() - self.RIGHT), rows * self.TRACK_HEIGHT)

    def contact_summary_y(self):
        options = self._option_rows()
        if not options:
            return self.options_summary_y()
        rows = len(options) if self.options_toggle.isChecked() else 0
        return self.options_detail_y() + rows * self.TRACK_HEIGHT

    def contact_detail_y(self):
        return self.contact_summary_y() + (self.TRACK_HEIGHT if self._body_rows() else 0)

    def _contact_clip(self, *, body):
        width = max(1, self.width() - self.RIGHT)
        if body:
            y = self.contact_detail_y()
            return QRectF(0, y, width, max(0, self.height() - y))
        return QRectF(0, self._fixed_contact_y(), width, len(self._fixed_rows()) * self.TRACK_HEIGHT)

    def _row_y(self, row):
        if row < FIXED_CONTACT_ROWS:
            rows, top = self._fixed_rows(), self._fixed_contact_y()
        elif row >= OPTION_ROW:
            rows, top = self._option_rows(), self.options_detail_y()
        else:
            rows, top = self._body_rows(), self.contact_detail_y() - self.contact_scroll.value()
        return top + bisect_left(rows, row) * self.TRACK_HEIGHT

    def _row_shown(self, row):
        if row < FIXED_CONTACT_ROWS:
            return row in self._fixed_rows()
        if row >= OPTION_ROW:
            return self.options_toggle.isChecked() and row in self._option_rows()
        return self.contacts_toggle.isChecked() and row in self._body_rows()

    def set_contacts(self,ranges=None,automatic=None,editable=False,identity=None,token=None,overrides=None):
        self.contact_edit_enabled=editable and ranges is not None
        if (identity,token)==(self._contact_identity,self._contact_token):self.update();return
        incoming=[list(map(tuple,track)) for track in (ranges or [])]
        incoming.extend([] for _ in range(len(CONTACT_LABELS)-len(incoming)))
        manual=[None if track is None else list(map(tuple,track)) for track in (overrides or [])]
        manual.extend([None]*(len(CONTACT_LABELS)-len(manual)))
        if identity!=self._contact_identity or incoming!=self.contacts or manual!=self.overrides:
            self._undo_contacts.clear();self._redo_contacts.clear();self._selected_contact=None
        self._contact_identity=identity;self._contact_token=token
        self.contacts_available=ranges is not None
        self.contacts=incoming
        self.overrides=manual
        self.automatic_contacts=[list(map(tuple,track)) for track in (automatic if automatic is not None else incoming)]
        self.automatic_contacts.extend([] for _ in range(len(CONTACT_LABELS)-len(self.automatic_contacts)))
        self._foot_drag=None;self._foot_draft=None
        self._index_contacts()

    def _index_contacts(self):
        self._contact_starts=[[s for s,e in track] for track in self.contacts]
        self._contact_ends=[[e for s,e in track] for track in self.contacts]
        self.contact_revision+=1;self.update()
        self.contacts_preview_changed.emit()

    def _summary_intervals(self):
        key=(self.contact_revision,self.contact_track_enabled)
        if key!=self._overview_key:
            intervals=(span for row in range(FIXED_CONTACT_ROWS,OPTION_ROW)
                       if self.contact_track_enabled[row] for span in self.contacts[row])
            self._overview=normalize_track(intervals,join_adjacent=True)
            self._overview_starts=[start for start,_ in self._overview]
            self._overview_ends=[end for _,end in self._overview]
            self._overview_key=key
        return self._overview,self._overview_starts,self._overview_ends

    def active_contacts(self,frame):
        return self._active_tracks(frame,0) if self.object_contact_bounds is None else (False,False)

    def active_hand_contacts(self,frame):
        return self._active_tracks(frame,2) if self.object_contact_bounds is None else (False,False)

    def active_object_contacts(self,frame):
        return self._active_tracks(frame,2) if self.object_contact_bounds is not None else (False,False)

    def _row_enabled(self,row):
        if self.object_contact_bounds is not None:return row in (2,3)
        return 0<=row<len(self.contact_track_enabled) and self.contact_track_enabled[row]

    def _active_tracks(self,frame,first):
        """Two logarithmic lookups, including the in-progress edit, without copies."""
        active=[False,False]
        if not self.contacts_available:return tuple(active)
        for side,foot in enumerate(range(first,min(first+2,len(self.contacts)))):
            if not self._row_enabled(foot):continue
            index=bisect_right(self._contact_starts[foot],frame)-1
            draft=self._foot_drag if self._foot_drag and self._foot_drag['foot']==foot else None
            replaced=draft is not None and draft['original'] is not None and draft['index']==index
            if index>=0 and not replaced:
                start,end=self.contacts[foot][index]
                active[side]=start<=frame<end
            if draft is not None and self._foot_draft is not None:
                start,end=self._foot_draft
                active[side]=active[side] or start<=frame<end
        return tuple(active)

    def _row_at(self, position, rows, top):
        index = int((position.y() - top) // self.TRACK_HEIGHT)
        return rows[index] if 0 <= index < len(rows) else None

    def _contact_row(self, event):
        position = event.position() if hasattr(event, 'position') else event.pos()
        if self._contact_clip(body=False).contains(position):
            row = self._row_at(position, self._fixed_rows(), self._fixed_contact_y())
            if row is not None:
                return row
        if self.options_toggle.isChecked() and self._options_clip().contains(position):
            return self._row_at(position, self._option_rows(), self.options_detail_y())
        if self.contacts_toggle.isChecked() and self._contact_clip(body=True).contains(position):
            return self._row_at(position, self._body_rows(), self.contact_detail_y() - self.contact_scroll.value())
        return None

    def contact_tooltip(self, position):
        if not self._option_rows() or position.x() >= self.LEFT:
            return ''
        if self.options_summary_y() <= position.y() < self.options_detail_y():
            return OPTIONS_TIP
        if self.options_toggle.isChecked() and self._options_clip().contains(position):
            row = self._row_at(position, self._option_rows(), self.options_detail_y())
            if row is not None:
                return OPTION_TRACKS[row - OPTION_ROW].tip
        return ''

    def _edge_position(self,event):
        position=event.position() if hasattr(event,'position') else event.pos()
        value=self.view_start+(position.x()-self.LEFT)*self.span()/max(1,self.width()-self.LEFT-self.RIGHT)
        return max(0,min(self.maximum()+1,round(value)))

    def _contact_hit(self,foot,event):
        position=event.position() if hasattr(event,'position') else event.pos()
        frame=self._edge_position(event);x=position.x()
        index=bisect_right(self._contact_starts[foot],frame)-1
        candidates=[]
        for i in (index-1,index,index+1):
            if not 0<=i<len(self.contacts[foot]):continue
            s,e=self.contacts[foot][i]
            for edge,mode in ((s,'left'),(e-1,'right')):
                distance=abs(x-self.frame_x(edge))
                if distance<=6:candidates.append((distance,0 if self._selected_contact==(foot,i) else 1,i,mode))
        if candidates:
            _,_,index,mode=min(candidates);return index,mode
        if index>=0 and self.contacts[foot][index][0]<=frame<self.contacts[foot][index][1]:return index,'move'
        return None,'new'

    def _foot_press(self,event):
        foot=self._contact_row(event)
        if event.button()!=Qt.LeftButton or foot is None or event.position().x()<self.LEFT or not self.contact_edit_enabled:return False
        self.contacts_edit_started.emit();self.setFocus(Qt.MouseFocusReason)
        index,mode=self._contact_hit(foot,event)
        frame=min(self.maximum(),self._edge_position(event))
        first,last=self.object_contact_bounds or (0,self.maximum()+1)
        if not first<=frame<last and index is None:return True
        insertion=bisect_right(self._contact_starts[foot],frame) if index is None else index
        track=self.contacts[foot]
        low=track[insertion-1][1] if insertion else first
        high=track[insertion+(0 if index is None else 1)][0] if insertion+(0 if index is None else 1)<len(track) else last
        original=track[index] if index is not None else None
        self._foot_drag={'foot':foot,'index':insertion,'mode':mode,'original':original,
                         'frame':frame,'pixel':event.position().x(),'low':low,'high':high}
        self._foot_draft=original
        self._selected_contact=(foot,index) if index is not None else None
        self.update();self.contacts_preview_changed.emit();event.accept();return True

    def _foot_move(self,event):
        d=self._foot_drag
        if d is None:return False
        frame=self._edge_position(event);low,high=d['low'],d['high']
        if d['mode']=='new':
            s=max(low,min(d['frame'],frame));e=min(high,max(d['frame'],frame)+1)
        else:
            s,e=d['original']
            if d['mode']=='left':s=max(low,min(e-1,frame))
            elif d['mode']=='right':e=min(high,max(s+1,frame+1))
            else:
                delta=max(low-s,min(high-e,frame-d['frame']));s+=delta;e+=delta
        self._foot_draft=(s,e) if e>s else None
        self.setCursor(Qt.SizeHorCursor if d['mode'] in ('left','right') else Qt.ClosedHandCursor)
        self.update();self.contacts_preview_changed.emit();event.accept();return True

    def _foot_release(self,event):
        if event.button()!=Qt.LeftButton or self._foot_drag is None:return False
        self._foot_move(event)
        d=self._foot_drag;after=self._foot_draft
        self._foot_drag=None;self._foot_draft=None
        if d['mode']=='new' and abs(event.position().x()-d['pixel'])<3:
            after=None
        if after is not None and after!=d['original']:
            self._contact_command(d['foot'],d['index'],d['original'],after)
        self.setCursor(Qt.ArrowCursor);self.update();self.contacts_preview_changed.emit();event.accept();return True

    def _contact_command(self,foot,index,before,after):
        track=list(self.contacts[foot])
        if before is None:track.insert(index,after)
        elif after is None:track.pop(index)
        else:track[index]=after
        self._record_change(foot,track,track,index if after is not None else None)

    def _record_change(self,foot,track,override,index=None):
        before=(self.contacts[foot],self.overrides[foot],self._selected_contact)
        after=(track,override,(foot,index) if index is not None else None)
        self._undo_contacts.append((foot,before,after));del self._undo_contacts[:-100]
        self._redo_contacts.clear()
        self._restore_change(foot,after)

    def _restore_change(self,foot,state):
        self.contacts[foot],self.overrides[foot],self._selected_contact=state
        self._index_contacts()
        self.contacts_changed.emit(
            [None if track is None else list(track) for track in self.overrides],
            [list(track) for track in self.contacts])

    def undo_contact(self):
        if not self.contact_edit_enabled or not self._undo_contacts:return
        foot,before,after=self._undo_contacts.pop()
        self._redo_contacts.append((foot,before,after))
        self._restore_change(foot,before)

    def redo_contact(self):
        if not self.contact_edit_enabled or not self._redo_contacts:return
        foot,before,after=self._redo_contacts.pop()
        self._undo_contacts.append((foot,before,after))
        self._restore_change(foot,after)

    def delete_contact(self):
        if not self.contact_edit_enabled or self._selected_contact is None:return
        foot,index=self._selected_contact
        if not self._row_shown(foot) or not self._row_enabled(foot):return
        self._contact_command(foot,index,self.contacts[foot][index],None)

    def add_contact(self,foot,frame):
        if not self.contact_edit_enabled:return
        first,last=self.object_contact_bounds or (0,self.maximum()+1)
        if not first<=frame<last:return
        index=bisect_right(self._contact_starts[foot],frame)
        if index and self.contacts[foot][index-1][1]>frame:return
        high=self.contacts[foot][index][0] if index<len(self.contacts[foot]) else last
        end=min(high,frame+max(1,round(self.fps*.3)))
        if end>frame:self._contact_command(foot,index,None,(frame,end))

    def reset_contact_foot(self,foot):
        if not self.contact_edit_enabled or self.overrides[foot] is None:return
        self._record_change(foot,list(self.automatic_contacts[foot]),None)

    def _set_full_contact_track(self, row, apply):
        first, end = self.object_contact_bounds or (0, self.maximum() + 1)
        if not self.contact_edit_enabled or not self._row_enabled(row) or first >= end:
            return
        track = [(first, end)] if apply else []
        if self.overrides[row] == track:
            return
        self.contacts_edit_started.emit()
        self.setFocus(Qt.MouseFocusReason)
        self._record_change(row, track, track, 0 if apply else None)

    def _add_full_contact_actions(self, menu, row):
        noun = 'Range' if row >= OPTION_ROW else 'Contact'
        menu.addAction(f'Apply {noun} to Entire Track', lambda: self._set_full_contact_track(row, True))
        menu.addAction('Clear Entire Track', lambda: self._set_full_contact_track(row, False))

    def mouseDoubleClickEvent(self,event):
        foot=self._contact_row(event)
        if event.button()==Qt.LeftButton and foot is not None and self.contact_edit_enabled and event.position().x()>=self.LEFT:
            self._foot_drag=None;self._foot_draft=None
            self.contacts_edit_started.emit();self.add_contact(foot,min(self.maximum(),self._edge_position(event)))
            event.accept();return
        # QSlider's default double-click handler can seek outside our frame handle.
        self.mousePressEvent(event)

    def keyPressEvent(self,event):
        if self.contact_edit_enabled:
            if event.key() in (Qt.Key_Delete,Qt.Key_Backspace) and self._selected_contact is not None:
                self.delete_contact();event.accept();return
            if event.modifiers() & Qt.ControlModifier:
                if event.key()==Qt.Key_Z:
                    self.redo_contact() if event.modifiers() & Qt.ShiftModifier else self.undo_contact()
                    event.accept();return
                if event.key()==Qt.Key_Y:self.redo_contact();event.accept();return
        if event.key()==Qt.Key_Escape:
            self._foot_drag=None;self._foot_draft=None;self.update();self.contacts_preview_changed.emit();event.accept();return
        super().keyPressEvent(event)

    def contextMenuEvent(self,event):
        if not self.contact_edit_enabled or not getattr(self,'contacts_supported',True):return
        foot=self._contact_row(event)
        pos = event.pos()
        on_label = 0 <= pos.x() < self.LEFT
        body_label = on_label and self.contact_summary_y() <= pos.y() < self.contact_detail_y()
        options_label = (on_label and self._option_rows() and
                         self.options_summary_y() <= pos.y() < self.options_detail_y())
        group_rows = self._body_rows() if body_label else self._option_rows() if options_label else ()
        if foot is None and not group_rows:return
        event.accept()
        menu=QMenu(self)
        noun='Contact' if self.object_contact_bounds is not None else 'Lock'
        if group_rows:
            for row in group_rows:
                submenu = QMenu(CONTACT_LABELS[row], menu)
                self._add_full_contact_actions(submenu, row)
                menu.addMenu(submenu)
        elif on_label:
            self._add_full_contact_actions(menu, foot)
        else:
            index,_=self._contact_hit(foot,event)
            self._selected_contact=(foot,index) if index is not None else None
            self.update()
            option = foot >= OPTION_ROW
            menu.addAction('Add Range Here' if option else 'Add Contact Here',
                           lambda:self.add_contact(foot,min(self.maximum(),self._edge_position(event))))
            remove=menu.addAction('Delete Selected Range' if option else f'Delete Selected {noun}',self.delete_contact)
            remove.setEnabled(self._selected_contact is not None)
        menu.addSeparator()
        undo=menu.addAction('Undo',self.undo_contact);undo.setEnabled(bool(self._undo_contacts))
        redo=menu.addAction('Redo',self.redo_contact);redo.setEnabled(bool(self._redo_contacts))
        menu.addSeparator()
        if foot is not None and foot < OPTION_ROW:
            menu.addAction('Reset This Track to Automatic',lambda:self.reset_contact_foot(foot))
        elif foot is not None and not on_label:  # on its name, Apply Range to Entire Track does this already
            menu.addAction('Reset This Track to Whole Clip',lambda:self.reset_contact_foot(foot))
        if not options_label and (foot is None or foot < OPTION_ROW):  # Reset Locks leaves the option rows as they are
            menu.addAction(f'Reset All {noun}s to Automatic',self.contacts_reset.emit)
        self._contact_menu_row = (OPTIONS_SUMMARY_LABEL if options_label else BODY_SUMMARY_LABEL) if group_rows else foot
        self.update()
        try:
            menu.exec(event.globalPos())
        finally:
            self._contact_menu_row = None
            self.update()
            menu.deleteLater()

    def _interval_rect(self,y,interval):
        start,end=interval
        left=max(self.LEFT,self.frame_x(start))
        right=min(self.width()-self.RIGHT,self.frame_x(end-1))
        return QRectF(left,y+2,max(2,right-left),self.TRACK_HEIGHT-5)

    def _paint_intervals(self,p,y,color,track,starts,ends,foot=None):
        p.save()
        width=max(1,self.width()-self.LEFT-self.RIGHT)
        p.setClipRect(QRectF(self.LEFT,y,width,self.TRACK_HEIGHT),Qt.IntersectClip)
        tint=QColor(color);tint.setAlpha(90 if self.contact_edit_enabled else 55)
        lo=bisect_right(ends,self.view_start)
        hi=bisect_right(starts,self.view_start+self.span())
        if hi-lo>max(1,width//3):
            for x in range(self.LEFT,self.width()-self.RIGHT,3):
                self.contact_draw_queries+=1
                a=self.view_start+(x-self.LEFT)*self.span()/width
                b=a+3*self.span()/width
                index=bisect_right(ends,a)
                if index<len(track) and track[index][0]<b:p.fillRect(QRectF(x,y+2,3,self.TRACK_HEIGHT-5),tint)
        else:
            for index in range(lo,hi):
                self.contact_draw_queries+=1
                if self._foot_drag and (foot,index)==(self._foot_drag['foot'],self._foot_drag['index']) and self._foot_drag['original'] is not None:continue
                rect=self._interval_rect(y,track[index]);p.fillRect(rect,tint)
                p.setPen(QPen(QColor(color),1));p.drawRect(rect)
                if foot is not None and rect.width()>42:
                    start,end=track[index]
                    if is_light_theme():p.setPen(QColor('#333e48'))
                    p.drawText(rect,Qt.AlignCenter,f'{start+1}–{end}' if self._selected_contact==(foot,index) else
                               ('Contact' if self.object_contact_bounds is not None else 'On' if foot>=OPTION_ROW else 'Lock'))
        p.restore()

    def paint_contact_tracks(self, p):
        self.contact_draw_queries = 0
        self._paint_contact_rows(p, self._fixed_rows(), self._contact_clip(body=False))
        if self._option_rows():
            self._paint_contact_label(p, self.options_summary_y(), OPTIONS_SUMMARY_LABEL, OPTIONS_SUMMARY_LABEL)
            if self.options_toggle.isChecked():
                self._paint_contact_rows(p, self._option_rows(), self._options_clip())
        body_rows = self._body_rows()
        if body_rows:
            y = self.contact_summary_y()
            self._paint_contact_label(p, y, BODY_SUMMARY_LABEL, BODY_SUMMARY_LABEL)
            self._paint_intervals(p, y, theme_color(*BODY_COLORS), *self._summary_intervals())
            if self.contacts_toggle.isChecked():
                clip = self._contact_clip(body=True)
                self._paint_contact_rows(p, body_rows, clip)
                p.fillRect(QRectF(0, clip.top()-1, clip.width(), 1), QColor(theme_color('#454545', '#c5cbd1')))

    def _paint_contact_label(self, p, y, row, label):
        if row == self._contact_menu_row:
            p.fillRect(QRectF(0, y, self.LEFT, self.TRACK_HEIGHT), QColor(theme_color('#477bb7')))
            p.setPen(QColor('#ffffff'))
        else:
            p.setPen(QColor(theme_color('#aaaaaa')))
        p.drawText(QRectF(ui_px(8), y, self.LEFT - ui_px(12), self.TRACK_HEIGHT), Qt.AlignVCenter, label)

    def _paint_contact_rows(self,p,rows,clip):
        p.save();p.setClipRect(clip)
        for foot in rows:
            label=CONTACT_LABELS[foot]
            y=self._row_y(foot)
            if y+self.TRACK_HEIGHT<=clip.top() or y>=clip.bottom():continue
            self._paint_contact_label(p, y, foot, label)
            if not self.contacts_available:
                p.setPen(QColor(theme_color('#777777')))
                message = ('No reconstructed person or matching clip interval' if self.object_contact_bounds is not None
                           else 'Apply Correction to generate locks')
                p.drawText(QRectF(self.LEFT+8,y,max(0,self.width()-self.LEFT-25),self.TRACK_HEIGHT),Qt.AlignVCenter,message)
                continue
            if foot < FIXED_CONTACT_ROWS:
                color = CONTACT_COLORS[foot]
            elif foot >= OPTION_ROW:
                color = OPTION_TRACKS[foot - OPTION_ROW].color
            else:
                color = theme_color(*BODY_COLORS)
            self._paint_intervals(p,y,color,self.contacts[foot],self._contact_starts[foot],self._contact_ends[foot],foot)
            if foot>=OPTION_ROW and not self.contacts[foot] and not (self._foot_drag and self._foot_drag['foot']==foot):
                # A ticked option with no range acts on no frame: say Off rather than leave the row blank.
                p.setPen(QColor(theme_color('#777777')))
                p.drawText(QRectF(self.LEFT+8,y,max(0,self.width()-self.LEFT-25),self.TRACK_HEIGHT),Qt.AlignVCenter,'Off')
        p.restore()

    def paint_contact_selection(self,p):
        target=None
        if self._foot_drag and self._foot_draft is not None:target=(self._foot_drag['foot'],self._foot_draft)
        elif self._selected_contact is not None:
            foot,index=self._selected_contact
            if index<len(self.contacts[foot]):target=(foot,self.contacts[foot][index])
        if target:
            foot,interval=target
            if not self._row_shown(foot):return
            body=foot>=FIXED_CONTACT_ROWS
            clip=self._options_clip() if foot>=OPTION_ROW else self._contact_clip(body=body)
            p.save();p.setClipRect(clip.adjusted(self.LEFT,0,0,0))
            rect=self._interval_rect(self._row_y(foot),interval)
            if self._foot_drag:p.fillRect(rect,QColor(126,165,208,80))
            p.setPen(QPen(QColor(theme_color('#d9e8fa')),1.5));p.setBrush(Qt.NoBrush);p.drawRect(rect)
            for x in (rect.left(),rect.right()):p.drawLine(QPointF(x,rect.top()+3),QPointF(x,rect.bottom()-3))
            if self._foot_drag and rect.width()>42:
                s,e=interval;p.drawText(rect,Qt.AlignCenter,f'{s+1}–{e}')
            p.restore()
