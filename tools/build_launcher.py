"""Build RGBMoCap.exe, the console-free launcher of the Git distribution."""
import os,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def build(root=ROOT):
    root=Path(root).resolve()
    compiler=Path(os.environ.get('SystemRoot','C:/Windows'))/'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
    if not compiler.is_file():raise FileNotFoundError('The Windows .NET Framework C# compiler is required')
    output=root/'RGBMoCap.exe'
    with tempfile.TemporaryDirectory(dir=root/'.setup' if (root/'.setup').is_dir() else None) as work:
        temp=Path(work)/'RGBMoCap.exe'
        subprocess.run([str(compiler),'/nologo','/target:winexe','/platform:x64','/optimize+','/codepage:65001','/utf8output',
            '/win32icon:'+str(root/'assets/rgbmocap.ico'),'/r:System.Windows.Forms.dll',
            '/out:'+str(temp),str(root/'installer/Launcher.cs')],check=True,capture_output=True,encoding='utf-8',errors='replace')
        os.replace(temp,output)
    return output

def prepare(root=ROOT):
    """Install/update step: a launcher failure must not fail the installation; RGBMoCap.cmd still works."""
    try:print('Launcher ready: '+str(build(root)),flush=True)
    except (OSError,subprocess.CalledProcessError) as exc:
        detail=getattr(exc,'stdout','') or getattr(exc,'stderr','') or str(exc)
        print('RGBMoCap.exe could not be built; use RGBMoCap.cmd. '+detail.strip(),flush=True)

if __name__=='__main__':
    print(build())
