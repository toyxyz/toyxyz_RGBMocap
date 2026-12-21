"""Display-only saved cameras; one bounded loader and the existing video frame."""
from threading import Condition
import time
import numpy as np
from PySide6.QtCore import QThread,Signal,Qt,QPointF
from PySide6.QtGui import QPainter,QPen,QColor
from PySide6.QtWidgets import QDoubleSpinBox,QHBoxLayout,QPushButton,QWidget
from .viewer import VideoView
from .camera_tracks import at,load,centers,intrinsics_at
from .camera_alignment import MODELS

BACKGROUND_HELP='Refine saved camera rotation using background features. Only validated corrections up to 2 degrees are applied. Unreliable samples retain the original camera. CPU processing; no motion re-inference or camera-position correction. Off keeps the original tracking.'

class CameraLoader(QThread):
    ready=Signal(int,object)
    failed=Signal(int,str)
    activity=Signal(int,str)
    def __init__(self,parent):
        super().__init__(parent);self.condition=Condition();self.generation=0;self.pending=None;self.stopping=False;self.references={};self.backgrounds={}
    def request(self,project,group,background=False,prepared=None,track=False):
        with self.condition:
            self.generation+=1;self.pending=(self.generation,project,group,background,prepared,track);self.condition.notify();return self.generation
    def cancel(self):
        with self.condition:self.generation+=1;self.pending=None
    def close(self):
        with self.condition:self.stopping=True;self.condition.notify()
        self.wait();self.references.clear();self.backgrounds.clear()
    def run(self):
        while True:
            with self.condition:
                while self.pending is None and not self.stopping:self.condition.wait()
                if self.stopping:return
                token,project,group,background,prepared,track=self.pending;self.pending=None
            cancelled=lambda:self.stopping or token!=self.generation
            try:
                result=prepared if prepared is not None else load(project,group,cancelled,self.references)
                original = result['cameras'][0] if track and result else None
                if background and result is not None and result['model'] in ('exmr','flowhmr') and not cancelled():
                    from .camera_background_worker import refined
                    self.ready.emit(token,dict(result,background_pending=True));started=time.monotonic()
                    def activity(current,total):
                        elapsed=time.monotonic()-started
                        done=f' {current}/{total}' if total else ''
                        remaining=f' | about {elapsed*(total-current)/current:.0f}s remaining' if current and total>current else ''
                        if not cancelled():self.activity.emit(token,f'Refining camera background rotation{done} | {elapsed:.0f}s{remaining}')
                    try:result=refined(result,project,cancelled,activity,self.backgrounds)
                    except InterruptedError:
                        if not cancelled():raise
                    except (OSError,ValueError,RuntimeError,KeyError) as error:
                        result=dict(result,warning=(result.get('warning','')+' Background camera refinement failed: '+str(error)+'. Original camera retained.').strip(),background_report=dict(failed=str(error)))
                if background and result is not None and not cancelled():
                    from .camera_background_worker import current
                    if not current(list(result.get('camera_sources',{}).items())):raise ValueError('Saved camera changed during background refinement. Reload the camera preview.')
                if track and result is not None and not cancelled():
                    from .shot_camera import prepare
                    try:
                        result=dict(result,shot=prepare(result,project,group,cancelled,original))
                    except (OSError,ValueError,RuntimeError,KeyError) as error:
                        # Keep a valid source overlay even when follow is unavailable.
                        result=dict(result,shot_error=str(error))
                if not cancelled():self.ready.emit(token,result)
            except FileNotFoundError:
                if not cancelled():self.failed.emit(token,'Saved camera data is incomplete. Prepare the motion preview before displaying cameras.')
            except Exception as error:
                if not cancelled():self.failed.emit(token,str(error))

def actors(view):
    def skeleton(frames,asset):
        frames=np.asarray(frames);points=np.array(frames[:,:3,3],float);parents=np.array(asset['parents'],int)
        # Terminal tips use the same outgoing local tails as the 3D overlay.
        bones=asset.get('bones',{})
        for bone,child,_,_ in bones.get('endpoint_vertices',[]):
            if child==-1:
                tip=frames[bone,:3,:3]@bones['segments'][bone][2]+points[bone]
                points=np.vstack((points,tip));parents=np.r_[parents,bone]
        return points,parents
    if view.people_mode:
        for take,index in view.scene_actors():
            if 'rig' in take.arrays and take.target_asset is not None and 'parents' in take.target_asset:
                p,parents=skeleton(take.arrays['rig'][index],take.target_asset)
                yield p@take.transform[:3,:3].T+take.transform[:3,3],parents,view.scene_colors.get(take.ident,'#ffcf4a')
    elif view.single_actor_visible and getattr(view,'first_person_hands',None) is not None:
        from .first_person.motion import HAND_PARENTS
        if 0<=view.index<len(view.first_person_hands):
            for side,(points,color) in enumerate(zip(view.first_person_hands[view.index],('#44c5ec','#f0a04e'))):
                if not np.isfinite(points).all():
                    continue
                arms=getattr(view,'first_person_arms',None)
                arm=arms[view.index,side,:,:3,3] if arms is not None else None
                if arm is not None and np.isfinite(arm).all():
                    yield np.vstack((arm,points)),(-1,0,1,*(parent+2 for parent in HAND_PARENTS[1:])),color
                else:
                    yield points,HAND_PARENTS,color
    elif view.single_actor_visible and view.target_frames is not None and view.target_asset is not None and 'parents' in view.target_asset:
        if 0<=view.index<len(view.target_frames):
            p,parents=skeleton(view.target_frames[view.index],view.target_asset)
            yield p,parents,'#ffcf4a'

class CameraCanvas(VideoView):
    def __init__(self,tools):
        super().__init__();self.tools=tools;self.show_observations=False;self.pair=None
    def mirror(self,*args):
        tool=self.tools;w=tool.w;source=w.video_view;view=w.motion_view
        if not tool.data or source.frame is None:
            self.frame=None;self.pair=None;self.update();return
        # The source view emits only after its matching decoded image is committed.
        # Freeze this complete pair; later source/rig selections cannot mix it.
        ready=(w.project is None or (view.path is not None and view.path.parent==w.project))
        ci=getattr(w,'mamma_active_camera',0) if tool.data['model']=='mamma' else 0
        cameras=tool.data['cameras'];camera=cameras[min(max(0,ci),len(cameras)-1)]
        # Approximate displacement is a camera-gizmo aid, not a replacement for
        # the saved projection used to inspect the source/correction overlay.
        matrix=at(camera,view.scene_time,0)
        self.pair=(camera,matrix,intrinsics_at(camera,view.scene_time),list(actors(view)) if ready else [])
        self.frame=source.frame;self.source_size=source.source_size;self.index=source.index;self.update();source.update()
    def paintEvent(self,event):
        super().paintEvent(event)
        if self.hide_video:
            return
        painter=QPainter(self);painter.setRenderHint(QPainter.Antialiasing)
        self.tools.paint_overlay(painter,self.image_rect(),self.tools.w.motion_view.show_bones,labels=True)

class CameraTools:
    def __init__(self,w,stack,header):
        self.w=w;self.stack=stack;self.data=None;self.message='';self.key=None;self.token=0;self.scale_values={};self.background_log_key=None
        self.edit_project=None
        self.edit_alignment=None
        self.edit_controls={}
        self.canvas=CameraCanvas(self);stack.addWidget(w.motion_view);stack.addWidget(self.canvas)
        self.scale=QDoubleSpinBox();self.scale.setRange(0,100);self.scale.setDecimals(3);self.scale.setValue(1)
        self.scale.setPrefix('Motion x ');self.scale.setSpecialValueText('Rotation only');self.scale.setMaximumWidth(150)
        self.scale.setToolTip('Estimated camera movement: 1 uses the stored estimate, 0 fixes the camera center. Adjust the approximate distance scale. Camera gizmos only; video overlays and motion are unchanged.')
        header.addWidget(self.scale);self.scale.hide();self.scale.valueChanged.connect(self.scale_changed)
        self.loader=CameraLoader(w);self.loader.ready.connect(self.loaded);self.loader.failed.connect(self.failed);self.loader.activity.connect(self.activity);self.loader.start()
        w.video_view.frame_presented.connect(self.canvas.mirror)
        w.video_view.projected_overlay=self.paint_video_overlay
    def add_adjustment(self, model, layout):
        button=QPushButton('Adjust Camera')
        button.setToolTip('Align the saved camera and body with the world floor. Applies to every person in a shared scene.')
        button.clicked.connect(self.start_edit)
        layout.addWidget(button)
        controls=QWidget()
        row=QHBoxLayout(controls)
        row.setContentsMargins(0,0,0,0)
        for label, slot, help_text in (
            ('Apply',self.apply_edit,'Save this camera placement and update the motion.'),
            ('Cancel',self.cancel_edit,'Discard the current edit.'),
            ('Reset',self.reset_edit,'Return the draft to the original estimated camera. Apply to save it.'),
        ):
            action=QPushButton(label)
            action.setToolTip(help_text)
            action.clicked.connect(slot)
            row.addWidget(action)
        layout.addWidget(controls)
        button.setEnabled(False)
        controls.hide()
        self.edit_controls[model]=(button,controls)

    def edit_target(self):
        return self.w.people_root or self.w.project

    def can_edit(self):
        w=self.w
        if w.model_choice.currentData() not in MODELS or w.busy or w.contact_saving:
            return False
        if w.soma_active():
            return bool(w._soma and w._soma['project']==w.project and not w.flow_limit())
        if w.people_root is not None:
            return bool(w.scene_data and w.scene_data.root==w.people_root and w.scene_data.by_project)
        return (w.project is not None and w.motion_view.joints is not None
                and w.motion_view.path is not None and w.motion_view.path.parent==w.project)

    def start_edit(self):
        self.w.end_object_edit(False)
        if not self.can_edit() or self.edit_project is not None:
            return
        w=self.w
        w.stop_playback()
        self.edit_project=self.edit_target()
        if self.data is None:
            self.key=None
        if self.preview() or self.tracking():
            w.view_choice.setCurrentText('Perspective')
        self.sync()

    def place_editor(self):
        from .camera_alignment import read as read_alignment, read_scene, SOURCE
        from .first_person.camera_gizmo import CameraGizmo
        from .result_artifacts import file_stat

        w=self.w
        view=w.motion_view
        camera=self.data['cameras'][0]
        center=centers(camera)[0]
        if w.soma_active():
            stamp=self.data['generation']
            self.edit_alignment=w._soma['pair'].get('placement')
            if stamp!=w._soma['info']['generation']:
                raise ValueError('Reload the current SOMA-X take before adjusting the camera.')
        elif w.people_root is not None:
            stamp=self.data.get('scene_alignment_source')
            if stamp is None:
                raise ValueError('Shared camera is unavailable. Use Prepare Preview.')
            self.edit_alignment=read_scene(self.edit_project)
            if w.scene_data.alignment!=self.edit_alignment:
                raise ValueError('The shared motion changed. Reload the scene and reopen Adjust Camera.')
        else:
            stamp=file_stat(self.edit_project/SOURCE)
            self.edit_alignment=read_alignment(self.edit_project)
        if self.edit_alignment!=self.data.get('camera_alignment'):
            raise ValueError('The saved camera changed. Reopen Adjust Camera.')
        saved=np.eye(4) if self.edit_alignment is None else np.asarray(self.edit_alignment)
        view.camera_edit=CameraGizmo(self.edit_project,stamp,center,saved)
        # Keep the actor and first camera within the editor's view.
        target=view.target()-view.pan
        view.pan=(center-target)*.5
        aspect=max(.4,min(1.,view.width()/max(1,view.height())))
        view.distance=max(view.distance,np.linalg.norm(center-target)*1.8/aspect)
        view.auto_fit=False
        w.status.setText(self.data.get('warning') or 'Drag camera arrows to move or rings to rotate. Apply, Cancel or Reset.')
        view.update()

    def clear_edit(self):
        self.edit_project=None
        self.edit_alignment=None
        self.w.motion_view.camera_edit=None
        self.w.motion_view.update()

    def cancel_edit(self):
        self.clear_edit()
        self.sync()
        self.w.status.setText('Camera adjustment cancelled.')

    def reset_edit(self):
        edit=self.w.motion_view.camera_edit
        if edit is not None:
            edit.reset()
            self.w.motion_view.update()

    def apply_edit(self):
        w=self.w
        edit=w.motion_view.camera_edit
        if not self.can_edit() or edit is None or edit.path!=self.edit_target() or self.data is None:
            return
        if w.soma_active():
            from .flow_soma import session
            try:
                info=w._soma['info']
                if info['generation']!=edit.stamp or session.saved(w.project)!=info:
                    raise ValueError('SOMA-X motion changed. Reload it before applying placement.')
            except (OSError, ValueError, KeyError) as error:
                w.status.setText(str(error))
                return
            transform=edit.transform @ edit.saved_alignment
            self.clear_edit()
            self.sync()
            w.run_soma(correct=True,placement=transform)
            return
        if w.people_root is not None:
            self.apply_scene_edit(edit)
            return
        from .camera_alignment import save
        from .motion_tools import base_result,result_is_current
        from .result_artifacts import file_stat

        kind=w.selected_result()
        base=base_result(kind)
        if not result_is_current(w.project,base):
            w.status.setText('Prepare the selected motion before applying the camera adjustment.')
            return
        jobs=[('export',['--result',kind])]
        if kind.startswith('corrected_'):
            info=w.contact_tracks.get(base)
            if info and info.get('unsaved'):
                w.status.setText('Save the contact-lock timing before applying the camera adjustment.')
                return
            jobs.insert(0,('correct',['--result',kind]))
        try:
            if any(file_stat(path)!=stamp for path,stamp in self.data['camera_sources'].items()):
                raise ValueError('The saved camera changed. Reopen Adjust Camera.')
            transform=edit.transform@edit.saved_alignment
            changed=save(w.project,transform,edit.stamp,self.edit_alignment)
        except (OSError,ValueError,KeyError) as error:
            w.status.setText(str(error))
            return
        self.clear_edit()
        if changed:
            self.key=None
            w.start_jobs(jobs,refresh_characters=True,camera_changed=True)
            self.sync()
        else:
            self.sync()
            w.status.setText('Camera placement is unchanged.')
    def apply_scene_edit(self, edit):
        from .camera_alignment import save_scene
        from .result_artifacts import file_stat

        w=self.w
        kind=w.selected_result()
        if kind.startswith('corrected_') and any(track.get('unsaved') for track in w.contact_tracks.values() if track):
            w.status.setText('Save the contact-lock timing before applying the camera adjustment.')
            return
        try:
            if any(file_stat(path)!=stamp for path,stamp in self.data['camera_sources'].items()):
                raise ValueError('The shared camera changed. Reopen Adjust Camera.')
            changed=save_scene(w.people_root,edit.transform@edit.saved_alignment,edit.stamp,self.edit_alignment)
        except (OSError,ValueError,KeyError) as error:
            w.status.setText(str(error))
            return
        self.clear_edit()
        if not changed:
            self.sync()
            w.status.setText('Camera placement is unchanged.')
            return
        self.key=None
        if kind.startswith('corrected_'):
            w.apply_scene_correction(kind, camera_changed=True)
        else:
            w.status.setText('Camera placement applied to the shared scene.')
        if not w.busy:
            w.request_people_scene(force=True)
        self.sync()

    def background_options(self):
        return {model:bool(getattr(self.w,model+'_background',None) and getattr(self.w,model+'_background').isChecked()) for model in ('flowhmr','exmr')}
    def restore_background(self,values):
        values=values if isinstance(values,dict) else {}
        for model in ('flowhmr','exmr'):
            control=getattr(self.w,model+'_background',None)
            if control is not None:
                control.blockSignals(True);control.setChecked(values.get(model) is True);control.blockSignals(False);control.setToolTip(BACKGROUND_HELP)
        self.key=None
    def background_changed(self,*args):
        self.key=None;self.sync()
    def activity(self,token,message):
        if token!=self.token:return
        self.message=message;self.w.motion_view.camera_message=message
        self.canvas.update();self.w.video_view.update();self.w.motion_view.update()
    def tracking(self):return self.w.view_choice.currentText()=='Track Camera'
    def preview(self):return self.w.view_choice.currentText()=='Camera Preview'
    def set_view(self,name):
        self.stack.setCurrentIndex(int(name=='Camera Preview'))
        w=self.w
        was_tracking=w.motion_view.tracking
        tracking=self.tracking()
        w.motion_view.tracking=tracking
        w.track_camera.setChecked(tracking)
        w.follow_actor.setEnabled(not tracking)
        w.viewport_checks['show_cameras'].setEnabled(not tracking)
        w.name_labels.setEnabled(not tracking)
        w.frame_view.setEnabled(not tracking)
        if tracking:
            w.motion_view.unsetCursor()
            w.motion_view.drag_point=None
            w.end_object_edit(False)
        elif name!='Camera Preview':
            if not was_tracking or w.motion_view.view_name!=name:
                w.motion_view.set_view(name)
            else:
                w.motion_view.update()
        else:self.canvas.mirror()
        self.sync()
    def bind_shot(self,shot):
        w=self.w
        w.motion_view.shot=shot
        w.shot_controls.bind(shot)
        w.refresh_preview_export_action()
        if shot and shot.guide_error:
            w.log.append(shot.guide_error)
            w.status.setText(shot.guide_error)

    def sync(self):
        w=self.w;view=w.motion_view
        soma=w._soma if w.soma_active() else None
        if soma and soma['project']!=w.project:
            soma=None
        generation=soma['info']['generation'] if soma else None
        if self.edit_project is not None and self.data and self.data.get('generation')!=generation:
            self.clear_edit()
        can_edit=self.can_edit()
        if self.edit_project is not None and (not can_edit or self.edit_project!=self.edit_target() or self.preview() or self.tracking()):
            self.clear_edit()
        for button,controls in self.edit_controls.values():
            button.setEnabled(can_edit and self.edit_project is None)
            controls.setVisible(self.edit_project is not None and view.camera_edit is not None)
        supported = w.model_choice.currentData() in MODELS and not w.soma_active()
        w.track_camera.setVisible(supported)
        w.camera_preview.setVisible(supported)
        allow_inset = supported and not (self.tracking() or self.preview() or self.edit_project is not None)
        w.camera_preview.setEnabled(allow_inset)
        view.show_inset = allow_inset and w.camera_preview.isChecked()
        view.inset_hit = None
        need_shot = self.tracking() or view.show_inset
        w.shot_controls.setVisible(need_shot)
        w.shot_controls.refresh()
        view.update()
        w.view_choice.model().item(w.view_choice.findText('Track Camera')).setEnabled(supported)
        if self.tracking() and not supported:
            w.view_choice.setCurrentText(view.view_name)
            return
        native_soma=w.model_choice.currentData()=='gemx' or (w.soma_active() and not soma)
        w.mano_overlay.setVisible(w.model_choice.currentData()=='vidihand2' and not self.preview())
        self.scale.setVisible(bool(self.data and view.show_cameras and not self.tracking() and not self.preview() and any(c['displacement'] is not None for c in self.data['cameras'])))
        item=w.view_choice.model().item(w.view_choice.findText('Camera Preview'))
        if item is not None:item.setEnabled(not native_soma)
        w.viewport_checks['show_cameras'].setVisible(not native_soma or w.soma_active())
        if native_soma and self.preview():
            w.view_choice.setCurrentText(view.view_name)
        left=w.video_view.show_observations and w.project is not None and w.preview_data is not None
        wanted=(need_shot or view.show_cameras or self.preview() or left or self.edit_project is not None) and not native_soma
        if soma:
            wanted=wanted or w.video_view.show_observations
        background=self.edit_project is None and self.background_options().get(w.model_choice.currentData(),False)
        project=w.project
        if (w.people_root is not None and w.scene_data and w.scene_data.by_project
                and (self.edit_project is not None or project not in w.scene_data.by_project)):
            from .people_store import safe_child
            project=safe_child(w.people_root,w.scene_data.reference['anchor'])
        key=(str(project),str(w.people_root),id(w.preview_data),id(w.scene_data),bool(w.busy),wanted,background,w.soma_active(),generation,need_shot)
        if key==self.key:
            if self.edit_project is not None and view.camera_edit is None and self.data is not None:
                self.begin_loaded_edit()
            self.canvas.mirror();return
        self.key=key;self.loader.cancel();self.token=self.loader.generation;self.data=None;self.scale.hide()
        view.camera_records=[];view.camera_message='';self.canvas.frame=None;self.canvas.pair=None
        self.bind_shot(None)
        self.message=''
        if wanted and soma and not w.busy:
            from .flow_soma.placement import camera_data
            try:
                data=camera_data(soma['source'],soma['pair'],soma['info'],w.source_offset,group=w.people_root)
            except (OSError,ValueError,KeyError,TypeError,IndexError) as error:
                self.failed(self.token,str(error))
                return
            if background:
                self.token=self.loader.request(project,w.people_root,True,data)
            else:
                self.loaded(self.token,data)
            return
        if wanted:
            self.message='Camera data is paused during processing.' if w.busy else 'Loading saved cameras...'
            if project is None:self.message='Open a reconstructed project to show saved cameras.'
            elif not w.busy:
                if need_shot:self.message='Tracking the video camera...'
                self.token=self.loader.request(project,w.people_root,background,track=need_shot)
            view.camera_message=self.message
        self.canvas.update();w.video_view.update();view.update()
    def loaded(self,token,data):
        if token!=self.token:return
        self.data=data;self.message='Refining camera background rotation...' if data.get('background_pending') else data.get('warning','');self.w.motion_view.camera_message=self.message
        if 'shot' in data or 'shot_error' in data:
            self.w.motion_view.camera_message=data.get('shot_error','')
            self.bind_shot(data.get('shot'))
        report=data.get('background_report')
        if report is not None:
            summary=report.get('skipped') or report.get('failed') or f"{report.get('accepted',0)}/{len(report.get('samples',[]))} samples accepted; "+('cached; no new processing' if report.get('cache_hit') else f"{report.get('elapsed_seconds',0):.2f}s; CPU")
            if 'accepted' in report and not report['accepted']:summary+='; original camera retained'
            control=getattr(self.w,data['model']+'_background',None)
            if control is not None:control.setToolTip(BACKGROUND_HELP+' Last result: '+summary)
            log_key=(str(self.w.project),data['model'],summary)
            if log_key!=self.background_log_key:
                self.background_log_key=log_key;self.w.log.append('Camera background refinement ('+data['model']+'): '+summary)
        self.scale.blockSignals(True);self.scale.setValue(self.scale_values.get(data['model'],1));self.scale.blockSignals(False)
        self.scale.setVisible(self.w.motion_view.show_cameras and not self.tracking() and not self.preview() and any(c['displacement'] is not None for c in data['cameras']))
        self.w.viewport_checks['show_cameras'].setToolTip('Show saved cameras. Display only. '+data['note'])
        self.canvas.setToolTip(data['note']);self.scale_changed()
        if self.edit_project is not None and self.w.motion_view.camera_edit is None:
            self.begin_loaded_edit()
    def begin_loaded_edit(self):
        try:
            self.place_editor()
        except (OSError,ValueError,KeyError) as error:
            self.clear_edit()
            self.w.status.setText(str(error))
        self.sync()
    def failed(self,token,message):
        if token!=self.token:return
        self.data=None;self.message=message;self.w.motion_view.camera_message=message
        if self.tracking() or self.w.motion_view.show_inset:
            self.bind_shot(None)
        if self.edit_project is not None:
            self.clear_edit()
            for button,controls in self.edit_controls.values():
                button.setEnabled(self.can_edit())
                controls.hide()
            self.w.status.setText(message)
        self.w.motion_view.update();self.canvas.update();self.w.video_view.update()
    def scale_changed(self,*args):
        view=self.w.motion_view
        if self.data:self.scale_values[self.data['model']]=self.scale.value()
        view.camera_records=[] if not self.data else [(c,centers(c,self.scale.value())) for c in self.data['cameras']]
        view.camera_translation_scale=self.scale.value();view.update();self.canvas.mirror();self.w.video_view.update()
    def paint_video_overlay(self,painter,rect):
        source=self.w.video_view
        if source.external_mode:return
        if self.w.model_choice.currentData()=='vidihand2':return
        if source.frame is not None and self.data is None:
            self.paint_overlay(painter,rect,False);return
        if (source.frame is None or self.canvas.frame is None or self.canvas.index!=source.index
                or source.frame.cacheKey()!=self.canvas.frame.cacheKey()):return
        self.paint_overlay(painter,rect,True)
    def paint_overlay(self,painter,rect,bones,labels=False):
        message=self.message
        pair=self.canvas.pair
        painter.save()
        try:
            if self.canvas.frame is not None and pair:
                camera,matrix,k,paired_actors=pair
                if matrix is None:message='Outside saved camera timing.'
                else:
                    if labels:message=camera['name']+' | saved camera / displayed source frame'
                    if bones:
                        painter.setClipRect(rect);width,height=camera['size']
                        for points,parents,color in paired_actors:
                            cam=points@matrix[:3,:3].T+matrix[:3,3]
                            painter.setPen(QPen(QColor(color),2,Qt.SolidLine,Qt.RoundCap))
                            for j,parent in enumerate(parents):
                                if parent<0:continue
                                a,b=cam[parent].copy(),cam[j].copy()
                                if not np.isfinite([a,b]).all() or max(a[2],b[2])<=.03:continue
                                if a[2]<.03:a+=(b-a)*((.03-a[2])/(b[2]-a[2]))
                                if b[2]<.03:b+=(a-b)*((.03-b[2])/(a[2]-b[2]))
                                q=np.array([a,b])@k.T;q=q[:,:2]/q[:,2:]
                                q[:,0]=rect.left()+q[:,0]*rect.width()/width;q[:,1]=rect.top()+q[:,1]*rect.height()/height
                                painter.drawLine(QPointF(*q[0]),QPointF(*q[1]))
                        painter.setClipping(False)
                    if labels and not paired_actors:message+=' | no source bones at this time'
                    if labels and self.message:message+='\n'+self.message
            if message:
                painter.setPen(QColor('#e8c38d' if self.message else '#dddddd'))
                painter.drawText(rect.adjusted(12,10,-12,-12),Qt.AlignTop|Qt.TextWordWrap,message)
        finally:painter.restore()
    def close(self):
        self.loader.close();self.w.video_view.projected_overlay=None;self.data=None;self.w.motion_view.camera_records=[];self.canvas.shutdown();self.canvas.frame=None
