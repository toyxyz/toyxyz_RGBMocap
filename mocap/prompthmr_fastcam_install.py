"""Find the managed FastCam source, with a fallback for existing manual setups."""
from . import prompthmr_fastcam


def managed_source_folder(root=None):
    if root is None:
        from .paths import ROOT
        root = ROOT
    return root / 'runtime_fastcam' / prompthmr_fastcam.REVISION


def source_folder():
    managed = managed_source_folder()
    if managed.exists():
        try:
            prompthmr_fastcam.source_files(managed)
        except ValueError as error:
            raise ValueError(f'{error} Run Setup_FastCam.cmd to repair FastCam.') from error
        return managed
    try:
        return prompthmr_fastcam.source_folder()
    except ValueError as error:
        raise ValueError('Run Setup_FastCam.cmd to install FastCam for PromptHMR.') from error
