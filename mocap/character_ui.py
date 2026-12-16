"""Imported targets are distinct from source people and extraction selections."""
import json,os,sys,time,uuid,shutil,codecs
from pathlib import Path
import numpy as np
from PySide6.QtCore import Qt,QProcess,QTimer,QProcessEnvironment
from PySide6.QtWidgets import QFileDialog,QListWidgetItem,QMenu,QMessageBox
from .paths import ROOT,HOME
from .storage import atomic_json
from .character_data import CharacterLoader

class CharacterWorkspace:
    def init_characters(self):
        self.character_root=None;self.characters=[];self.character_assets={};self.character_process=None
        self._character_index_unreadable=False
        self.character_refresh_queue=[];self.character_refresh_total=0
        self.character_session=HOME/'character_scenes'/uuid.uuid4().hex
        self.character_loader=CharacterLoader(self)
        self.character_loader.ready.connect(self.character_ready)
        self.character_loader.evicted.connect(lambda key:self.character_assets.pop(key,None))
        self.character_loader.changed.connect(self.motion_view.update)
        self.character_loader.failed.connect(lambda key,msg:self.status.setText('Character preview: '+msg))
        self.character_loader.preparing.connect(lambda msg:self.status.setText(msg) if self.character_process is None else None)
        self.character_loader.start()
        self.character_timer=QTimer(self);self.character_timer.setInterval(500)
        self.character_timer.timeout.connect(self.character_progress)
        self.people_list.characterMenuRequested.connect(self.character_menu)
        self.motion_view.character_workspace=self

    def sync_characters(self):
        root=Path(self.workspace_root or self.project or self.character_session)
        if root!=self.character_root:
            pending=list(self.characters) if self.character_root==self.character_session else []
            blocked=self.people_list.blockSignals(True)
            for i in range(self.people_list.count()-1,-1,-1):
                if isinstance(self.people_list.item(i).data(Qt.UserRole),str):self.people_list.takeItem(i)
            self.people_list.blockSignals(blocked)
            self.character_loader.reset();self.character_assets.clear();self.motion_view.clear_characters()
            self.character_root=root;self.characters=[]
            self._character_index_unreadable=False
            p=root/'characters/index.json'
            try:
                data=json.loads(p.read_text(encoding='utf8'))
                if not isinstance(data,list):raise ValueError('Invalid character list.')
                if len(data)>8:raise ValueError('Too many imported characters (maximum 8).')
                for c in data:
                    if not isinstance(c,dict) or not all(isinstance(c.get(k),str) for k in ('id','name','kind','asset')):
                        raise ValueError('Invalid character list entry.')
                    self.character_path(c['asset'])
                    if c.get('animation'):
                        self.character_path(c['animation'])
                        for take in c.get('takes',[]):self.character_path(c['animation']+'/'+take['folder'])
                self.characters=data
            except FileNotFoundError:
                pass
            except (ValueError,OSError,KeyError,TypeError) as exc:
                self._character_index_unreadable=True
                self.status.setText('Cannot load characters: '+str(exc))
            for c in self.characters:self.request_character(c)
            if pending and len(pending)+len(self.characters)>8:
                self.status.setText('Imported session characters were kept separately: the project would exceed 8 characters.')
                pending=[]
            if pending:
                folder='import-'+uuid.uuid4().hex
                QTimer.singleShot(0,lambda:self.start_character_job(dict(mode='adopt',
                    output=str(self.character_path(folder)),prefix=folder,characters=pending,
                    source=str(self.character_session/'characters'))))
        self.append_character_rows()

    def character_path(self,relative):
        base=(self.character_root/'characters').resolve();p=(base/relative).resolve()
        if not p.is_relative_to(base):raise ValueError('Invalid character project path')
        return p

    def save_characters(self, characters):
        path=self.character_root/'characters/index.json'
        try:
            if self._character_index_unreadable:
                backup=path.with_name(f'index.unreadable-{uuid.uuid4().hex}.json')
                created=False
                try:
                    with path.open('rb') as source, backup.open('xb') as output:
                        created=True
                        shutil.copyfileobj(source,output)
                        output.flush()
                        os.fsync(output.fileno())
                except OSError:
                    if created:backup.unlink(missing_ok=True)
                    raise
                self.log.append('Unreadable character index backed up to '+str(backup))
            atomic_json(path,characters)
        except OSError as exc:
            message='Cannot save characters: '+str(exc)
            self.status.setText(message);self.log.append(message)
            return False
        self._character_index_unreadable=False
        self.characters=characters
        return True

    def selected_character(self):
        item=self.people_list.currentItem()
        key=item.data(Qt.UserRole) if item else None
        return next((c for c in getattr(self,'characters',[]) if key=='character:'+c['id']),None)

    def export_character(self,c):
        if not c.get('takes') or self.busy:return
        if c.get('needs_retarget'):
            self.status.setText('Character motion is out of date. Apply Correction or retarget it again.');return
        from .person_names import export_stem
        from .character_export_dialog import CharacterExportDialog
        dialog=CharacterExportDialog(c['kind'],self,flow_soma=any('flow_soma' in t for t in c['takes']))
        accepted=dialog.exec();options=dialog.options();dialog.deleteLater()
        if not accepted:return
        extension=options['format'];label=extension.upper()
        stem=export_stem(c['name']);takes=c['takes']
        if len(takes)==1:
            name,_=QFileDialog.getSaveFileName(self,'Export Character',stem+'.'+extension,f'{label} (*.{extension})')
            if not name:return
            if Path(name).suffix.lower()!='.'+extension:
                name+='.'+extension
                if Path(name).exists() and QMessageBox.question(self,'Export Character','Replace the existing file?')!=QMessageBox.Yes:return
            files=[name]
        else:
            name=QFileDialog.getExistingDirectory(self,'Export Character Takes')
            if not name:return
            files=[str(Path(name)/(stem+f'_take_{i+1}.{extension}')) for i in range(len(takes))]
            if any(Path(p).exists() for p in files) and QMessageBox.question(self,'Export Character','Replace existing files with these names?')!=QMessageBox.Yes:return
        self.start_character_job(dict(mode='export',output=str(self.character_path('export-'+uuid.uuid4().hex)),
            animation=str(self.character_path(c['animation'])),takes=takes,files=files,source_name=c['name'],**options))

    def append_character_rows(self):
        if not hasattr(self,'characters'):return
        blocked=self.people_list.blockSignals(True)
        try:
            existing={self.people_list.item(i).data(Qt.UserRole):self.people_list.item(i) for i in range(self.people_list.count())}
            for c in self.characters:
                key='character:'+c['id'];item=existing.get(key)
                if item is None:
                    item=QListWidgetItem();item.setData(Qt.UserRole,key);item.setData(Qt.UserRole+1,'#69c9b8')
                    item.setFlags(item.flags()|Qt.ItemIsUserCheckable);self.people_list.addItem(item)
                item.setText(c['name']+(' · Needs retarget' if c.get('needs_retarget') else ''));item.setCheckState(Qt.Checked if c.get('visible',True) else Qt.Unchecked)
                item.setToolTip('Character · '+c['kind'].upper()+'\nRight-click > Retarget to choose a source person. Check to show; uncheck to hide.\n'+
                    (('Baked from '+c.get('source_name','source')+' ('+c.get('result','')+'). Apply Correction also updates linked characters. Retarget again after replacing source motion.') if c.get('takes') else 'Rest pose. No motion assigned.'))
        finally:self.people_list.blockSignals(blocked)
        self.append_object_rows()

    def character_checked(self,item):
        key=item.data(Qt.UserRole)
        if not isinstance(key,str) or not key.startswith('character:'):return False
        ident=key.split(':',1)[1]
        characters=[dict(c,visible=item.checkState()==Qt.Checked) if c['id']==ident else c
                    for c in self.characters]
        if not self.save_characters(characters):self.append_character_rows()
        self.motion_view.update();return True

    def choose_character(self):
        if self.busy:return
        self.sync_characters()
        if len(self.characters)>=8:
            QMessageBox.information(self,'Import Character','Up to 8 characters are supported per project.');return
        name,_=QFileDialog.getOpenFileName(self,'Import Character','','Humanoid characters (*.fbx *.vrm *.pmx)')
        if not name:return
        ident=uuid.uuid4().hex
        self.start_character_job(dict(mode='import',file=name,output=str(self.character_path(ident+'/asset')),id=ident))

    def character_sources(self):
        if self.soma_active():
            from .flow_soma.character import reference
            result = 'corrected_initial' if self.motion_correction.isChecked() else 'initial'
            if self.people_state is not None:
                if self.scene_data is None or self.soma_pending():
                    return []
                sources = []
                for person in self.people_state['people']:
                    takes = []
                    for scene_take in self.scene_data.takes.get(person['id'], []):
                        ref = getattr(scene_take, 'flow_soma', None)
                        if not ref or ref['variant'] != ('initial' if result == 'initial' else 'corrected'):
                            continue
                        if result != 'initial' and scene_take.contact_revision != scene_take.contact_track['applied_revision']:
                            continue
                        takes.append(dict(project=str(scene_take.project), start=scene_take.start,
                                          transform=None, flow_soma=ref))
                    if takes:
                        sources.append(dict(name=person['name'] + ' · SOMA-X', result=result,
                                            takes=sorted(takes, key=lambda t: t['start'])))
                return sources
            item = self._soma
            if not item or self.project != item['project'] or self.soma_pending():
                return []
            ref = reference(item['info'], item['pair'], result)
            name = (self._single_actor or {}).get('name', 'Person 1')
            take = dict(project=str(self.project), start=self.source_offset, transform=None, flow_soma=ref)
            return [dict(name=f"{name} · SOMA-X · {ref['variant']}", takes=[take], result=result)]
        from .motion_tools import result_is_current
        from .gemx_result import RECEIPT, is_project
        from .people_store import safe_child
        if self.people_state:
            if self.scene_data is None:return []
            people=self.people_state['people']
        elif self.project:people=[dict(id=1,name=(self._single_actor or {}).get('name','Person 1'),takes=[dict(project=str(self.project),start=self.source_offset)])]
        else:people=[]
        result=[]
        for p in people:
            takes=[]
            for t in p.get('takes',[]):
                path=safe_child(self.people_root,t['project']) if self.people_state else Path(t['project'])
                metadata=path/(RECEIPT if is_project(path) else self.active_result+'_mixamo.json')
                if not metadata.is_file() or not result_is_current(path,self.active_result):continue
                manifest=json.loads((path/'project.json').read_text(encoding='utf8'))
                start=float(manifest.get('start',0.))
                # Preview scene's stored camera transform is the authoritative shared world.
                transform=None
                if self.scene_data:
                    st=self.scene_data.by_project.get(path.resolve())
                    if st is not None:transform=st.base_transform.tolist()
                takes.append(dict(project=str(path),start=start,transform=transform))
            if takes:result.append(dict(name=p['name'],takes=sorted(takes,key=lambda t:t['start'])))
        return result

    def character_menu(self,ident,position):
        if self.busy:return
        c=next((c for c in self.characters if 'character:'+c['id']==ident),None)
        if c is None:return
        menu=QMenu(self);retarget=menu.addMenu('Retarget')
        sources=self.character_sources()
        if not sources:retarget.addAction('No prepared source motion').setEnabled(False)
        for source in sources:
            action=retarget.addAction(source['name'])
            action.triggered.connect(lambda checked=False,s=source:self.retarget_character(c,s))
        export=menu.addAction('Export Character...');export.setEnabled(bool(c.get('takes')) and not c.get('needs_retarget'))
        export.triggered.connect(lambda:self.export_character(c))
        menu.addSeparator()
        remove=menu.addAction('Remove Character')
        try:
            if menu.exec(position)==remove:self.remove_character(c['id'])
        finally:menu.deleteLater()

    def remove_character(self,ident):
        if self.busy:return
        remaining=[c for c in self.characters if c['id']!=ident]
        if len(remaining)==len(self.characters):return
        # Commit before changing the UI; a failed save must leave the row usable.
        if not self.save_characters(remaining):return
        blocked=self.people_list.blockSignals(True)
        try:
            key='character:'+ident
            current=self.people_list.currentItem()
            selected=current is not None and current.data(Qt.UserRole)==key
            # takeItem changes the current row synchronously. Without blocking,
            # person_selected can reload/clear this same list inside Qt's removal,
            # deleting the item while Qt still uses it (native access violation).
            for row in range(self.people_list.count()-1,-1,-1):
                if self.people_list.item(row).data(Qt.UserRole)==key:
                    self.people_list.takeItem(row)
            if selected:
                active=getattr(self,'active_person_id',None)
                items=[self.people_list.item(i) for i in range(self.people_list.count())]
                fallback=next((item for item in items if item.data(Qt.UserRole)==active),None)
                if fallback is None:
                    fallback=next((item for item in items if isinstance(item.data(Qt.UserRole),str)),None)
                self.people_list.setCurrentItem(fallback)
        finally:self.people_list.blockSignals(blocked)
        # Selection restoration is display-only: keep the source, frame and camera.
        self.update_readiness()
        self.motion_view.update()

    def retarget_character(self,c,source):
        if self.busy or self.contact_saving:return
        if self.soma_active() or 'flow_soma' in source['takes'][0]:
            if source not in self.character_sources():
                self.status.setText('Select the current SOMA-X result after applying changes.');return
        elif self.active_result.startswith('corrected_') and self.current_export() is None:
            self.status.setText('Apply contact changes before retargeting.');return
        folder=c['id']+'/animation-'+uuid.uuid4().hex
        job=dict(mode='retarget',output=str(self.character_path(folder)),asset=str(self.character_path(c['asset'])),id=c['id'],
                 animation=folder,result=source.get('result',self.active_result),source_name=source['name'],takes=source['takes'])
        self.start_character_job(job)

    def prepare_character_refresh(self,jobs, camera_changed=False):
        from .retarget.refresh import correction_refreshes
        self.queue_character_refresh(correction_refreshes(self.characters,jobs,self.project,camera_changed=camera_changed))

    def queue_character_refresh(self, plans, stale=()):
        self.character_refresh_queue=plans
        self.character_refresh_total=len(self.character_refresh_queue)
        ids={p['id'] for p in self.character_refresh_queue}.union(stale)
        if ids:
            characters=[dict(c,needs_retarget=True) if c['id'] in ids else c for c in self.characters]
            if not self.save_characters(characters):raise OSError(self.status.text())
            self.append_character_rows()

    def next_character_refresh(self):
        if not self.character_refresh_queue:return
        plan=self.character_refresh_queue.pop(0)
        c=next(c for c in self.characters if c['id']==plan['id'])
        folder=c['id']+'/animation-'+uuid.uuid4().hex
        job=dict(plan,mode='retarget',output=str(self.character_path(folder)),
                 asset=str(self.character_path(c['asset'])),animation=folder,
                 refresh_label=f"Updating {c['name']} · {self.character_refresh_total-len(self.character_refresh_queue)}/{self.character_refresh_total}")
        self.start_character_job(job)

    def start_character_job(self,job):
        from .retarget.runtime import blender
        from .runtime_registry import command
        try:
            if job['mode']!='adopt':blender()
            if job['mode']=='retarget':
                job=dict(job, preview_face=True)
            path=self.character_root/'characters'/('job-'+uuid.uuid4().hex+'.json');atomic_json(path,job)
            args=['--request',str(path)]
            if job['mode']=='retarget':
                from .gemx_result import is_project
                if 'flow_soma' not in job['takes'][0] and not is_project(job['takes'][0]['project']):
                    args+=['--project',job['takes'][0]['project']]
            cmd=command(ROOT,'character',args,frozen=getattr(sys,'frozen',False))
        except Exception as exc:
            self.character_refresh_queue=[]
            self.status.setText(str(exc));return
        self.stop_playback();self.character_job=job;self.character_started=time.monotonic();self.character_line='Starting character processing...';self.character_buffer='';self.character_cancelled=False
        self._character_decoder=codecs.getincrementaldecoder("utf-8")("replace");self._character_pending=""
        p=QProcess(self);self.character_process=p
        env=QProcessEnvironment.systemEnvironment();env.insert('PYTHONUTF8','1');env.insert('PYTHONIOENCODING','utf-8');p.setProcessEnvironment(env)
        p.setWorkingDirectory(str(ROOT));p.setProcessChannelMode(QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(self.character_output)
        p.finished.connect(self.character_finished)
        p.errorOccurred.connect(lambda error:self.character_finished(-1) if error==QProcess.FailedToStart else None)
        self.busy=True;self.progress.setRange(0,0);self.character_timer.start();self.character_progress();self.update_readiness()
        p.start(cmd[0],cmd[1:])

    def character_output(self, final=False):
        if not self.character_process:return
        text=self._character_decoder.decode(bytes(self.character_process.readAllStandardOutput()),final=final)
        self.character_buffer=(self.character_buffer+text)[-16000:]
        self._character_pending=(self._character_pending+text)[-16000:]
        lines=self._character_pending.split("\n");self._character_pending=lines.pop()
        if final and self._character_pending:lines.append(self._character_pending);self._character_pending=""
        for line in lines:
            if line.startswith('CHARACTER:'):
                self.character_line=line.partition(':')[2].strip()
                self.log.status_terminal(line.strip())
        self.character_progress()

    def character_progress(self):
        label=self.character_job.get('refresh_label')
        self.status.setText((label+' · ' if label else '')+self.character_line)
        self.task_info.setText(f'Character · {time.monotonic()-self.character_started:.0f}s elapsed')

    def character_finished(self,code,*args):
        if self.character_process is None:return
        self.character_output(final=True);p=self.character_process;self.character_process=None;p.deleteLater();self.character_timer.stop();self.busy=False
        job=self.character_job;complete=Path(job['output'])/'complete.json'
        if code==0 and complete.is_file() and not self.character_cancelled:
            result=json.loads(complete.read_text(encoding='utf8'))
            mode=job['mode']
            saved=True
            if mode in {'adopt','import','retarget'}:
                if mode=='adopt':
                    changed=result['characters']
                    characters=[*self.characters,*changed]
                elif mode=='import':
                    c=dict(id=job['id'],name=Path(job['file']).stem,kind=result['kind'],asset=job['id']+'/asset',visible=True)
                    changed=[c]
                    characters=[*self.characters,c]
                else:
                    old=next(c for c in self.characters if c['id']==job['id'])
                    c=dict(old,animation=job['animation'],takes=result['takes'],source_name=result['source_name'],result=result['result'])
                    c.pop('_starts',None)
                    c.pop('needs_retarget',None)
                    changed=[c]
                    characters=[c if row is old else row for row in self.characters]
                saved=self.save_characters(characters)
                if saved:
                    for c in changed:self.request_character(c)
                    self.append_character_rows()
            self.progress.setRange(0,100);self.progress.setValue(100 if saved else 0)
            if saved:self.status.setText(f'Character ready · {result["seconds"]:.1f}s')
            else:self.character_refresh_queue=[]
        else:
            self.character_refresh_queue=[]
            self.status.setText('Character job cancelled.' if self.character_cancelled else 'Character processing failed. See Console.')
            self.log.append(self.character_buffer);self.progress.setRange(0,100);self.progress.setValue(0)
        self.task_info.setText('');self.update_readiness();self.motion_view.update()
        if job.get('refresh_label'):
            self.next_character_refresh()

    def cancel_character(self):
        p=self.character_process
        if not p:return
        self.character_cancelled=True;self.character_line='Cancelling character job...'
        helper=QProcess(self);self._character_killer=helper
        helper.start('taskkill',['/PID',str(p.processId()),'/T','/F'])
        helper.finished.connect(helper.deleteLater)

    def request_character(self,c):
        path=self.character_path(c['asset']);self.character_loader.request(path)

    def character_ready(self,key,data):
        if self.character_loader.stop:return
        self.character_assets[key]=data
        if self.status.text()=='Loading original character textures...':self.status.setText('Character preview ready.')
        if self.motion_view.joints is None and not self.motion_view._camera_initialized:
            v=data['asset']['vertices'];lo=v.min(0);hi=v.max(0)
            self.motion_view.scene_center=(lo+hi)*.5
            self.motion_view.distance=max(2.,float(np.linalg.norm(hi-lo))*1.5)
            self.motion_view._camera_initialized=True
        self.motion_view.update()

    def character_draws(self):
        from bisect import bisect_right
        time_=self.motion_view.scene_time
        for c in self.characters:
            if not c.get('visible',True):continue
            path=self.character_path(c['asset']);frame=0;transform=None
            if c.get('takes'):
                starts=c.setdefault('_starts',[t['start'] for t in c['takes']])
                i=bisect_right(starts,time_)-1
                take=c['takes'][i] if i>=0 else None
                if take is not None and time_>=take['start']+take['frames']/take['fps']:take=None
                if take is None:continue
                path=self.character_path(c['animation']+'/'+take['folder']);frame=int((time_-take['start'])*take['fps']+1e-6);transform=take.get('transform')
                scene=self.motion_view.people_scene
                if scene is not None and take.get('source'):
                    source=Path(take['source']).resolve()
                    if source in scene.by_project:
                        if scene.alignment is not None:
                            transform=scene.by_project[source].transform
                        edit=self.motion_view.camera_edit
                        if edit is not None:
                            transform=edit.transform if transform is None else edit.transform @ transform
            data=self.character_assets.get(str(path))
            if not data:
                self.character_loader.request(path,frame,self.character_path(c['asset']));continue
            matrix=self.character_loader.frame(path,frame)
            if matrix is not None:yield c,data,matrix,frame,transform
