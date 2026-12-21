"""Opaque athletic kit attached to the original mesh in its neutral pose."""
from zipfile import BadZipFile
import numpy as np


def load_smplh():
    """Read only the neutral surface on the camera loader thread."""
    from .models import BY_KEY
    try:
        with np.load(BY_KEY['smplh'].path,allow_pickle=False) as data:
            return data['v_template'],data['f']
    except (OSError,ValueError,TypeError,KeyError,EOFError,BadZipFile):
        return None


def garment_coordinates(asset,template=None):
    """Use stable vertex order, never the bent limbs or projected pixels."""
    count = int(asset['vertex_count'])
    if asset.get('mode')=='raw':
        if count!=6890:
            raise ValueError('Sport needs the original SMPL-H or SMPL-X preview.')
        if template is None:
            raise ValueError('Sport needs the registered SMPL-H body. Check Model Manager.')
        rest,faces = template
        if not np.array_equal(faces.reshape(-1),asset['faces'].reshape(-1)):
            raise ValueError('Sport cannot match the SMPL-H preview topology.')
    else:
        # mesh_data.prepare_mesh_preview packs the neutral positions first.
        if count!=10475 or 'packed' not in asset:
            raise ValueError('Sport needs the original SMPL-X mesh. Use Prepare Preview.')
        rest = asset['packed'][:3*count].reshape(-1,3)
    if rest.shape!=(count,3) or rest.dtype.kind!='f' or not np.isfinite(rest).all():
        raise ValueError('Invalid neutral mesh for Sport.')
    lo,hi = rest.min(axis=0),rest.max(axis=0)
    height = hi[1]-lo[1]
    if height<=0 or not .72<(hi[0]-lo[0])/height<1.3:
        raise ValueError('Sport needs a neutral body in T-pose.')
    origin = np.array([.5*(lo[0]+hi[0]),lo[1],.5*(lo[2]+hi[2])])
    return np.ascontiguousarray((rest-origin)/height,dtype=np.float32)


VERTEX = """#version 430 core
layout(location=0) in vec3 position;
layout(location=1) in vec3 normal;
layout(location=2) in vec3 neutral;
uniform mat4 mvp;
uniform mat4 sceneTransform;
out vec3 surfaceNormal;
out vec3 rest;
void main() {
    gl_Position=mvp*sceneTransform*vec4(position,1);
    surfaceNormal=mat3(sceneTransform)*normal;
    rest=neutral;
}
"""

FRAGMENT = """#version 430 core
in vec3 surfaceNormal;
in vec3 rest;
uniform vec3 bodyColor;
out vec4 color;
float inside(float edge) {
    float aa=max(.0001,.55*fwidth(edge));
    return smoothstep(-aa,aa,edge);
}
void main() {
    vec3 n=normalize(surfaceNormal);
    float x=abs(rest.x),y=rest.y,z=rest.z;
    // A round neckline, capped sleeves, continuous waist and thigh hems.
    float neck=.854-.045*max(0.,1.-pow(x/.054,2.))*smoothstep(-.032,.034,z);
    float sleeve=.159-x+.12*(max(y,.69)-.79);
    float top=min(neck-y,sleeve);
    float waist=.592+.36*x*x-y;
    float hem=y-.397+.062*x;
    float cloth=inside(min(top,hem));
    vec3 blue=vec3(.118,.337,.76);
    vec3 navy=vec3(.105,.156,.246);
    vec3 trim=vec3(.30,.84,.86);
    float panel=inside(x-.072+.07*(y-.6))*inside(.756-y);
    vec3 shirt=mix(blue,vec3(.075,.238,.57),panel);
    shirt=mix(shirt,navy,inside(.009-top));
    shirt=mix(shirt,trim,inside(.003-abs(top-.008)));
    vec3 shorts=mix(navy,vec3(.155,.235,.358),inside(x-.079));
    shorts=mix(shorts,trim,inside(.002-abs(hem-.009)));
    shorts=mix(shorts,vec3(.058,.096,.16),inside(.017-waist));
    vec3 kit=mix(shirt,shorts,inside(waist));
    float key=max(0.,dot(n,normalize(vec3(-.4,.8,-.6))));
    float fill=max(0.,dot(n,normalize(vec3(.6,.3,.7))));
    vec3 original=bodyColor*(.59+.42*key+.32*fill+.08*max(0.,n.y));
    vec3 fabric=kit*(.74+.30*key+.25*fill);
    color=vec4(mix(original,fabric,cloth),1.);
}
"""


def attach(renderer,rest):
    """This program and attribute belong exclusively to the camera VAO."""
    from PySide6.QtOpenGL import QOpenGLShader
    program = renderer.program(((QOpenGLShader.Vertex,VERTEX),(QOpenGLShader.Fragment,FRAGMENT)))
    renderer.vao.bind()
    program.bind()
    try:
        renderer.buffer(rest)
        program.enableAttributeArray(2)
        program.setAttributeBuffer(2,0x1406,0,3,12)
        renderer.check('Sport material')
    finally:
        program.release()
        renderer.vao.release()
    renderer.surface.removeAllShaders()
    renderer.surface = program
