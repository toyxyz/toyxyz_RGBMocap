"""Display names and portable export filenames; stable tracking IDs never change."""
import re
import unicodedata
from pathlib import Path


def validate_name(value):
    if not isinstance(value,str):raise ValueError('Enter a person name.')
    value=value.strip()
    if not value:raise ValueError('The name cannot be empty.')
    if any(unicodedata.category(c)=='Cc' for c in value):
        raise ValueError('The name cannot contain control characters.')
    if len(value.encode('utf-8'))>60:
        raise ValueError('The name is too long (maximum 60 UTF-8 bytes).')
    return value


def export_stem(name):
    name=validate_name(name)
    stem=re.sub(r'[<>:"/\\|?*]', '_', name).strip(' .') or 'Person'
    if stem.split('.')[0].upper() in {'CON','PRN','AUX','NUL',*(f'{p}{n}' for p in ('COM','LPT') for n in range(1,10))}:
        stem='_'+stem
    return stem


def export_path(folder,stem,used,suffix='.fbx',companions=()):
    """Reserve names across both this batch and existing files on Windows.

    companions: suffixes of files written beside the export (a Cascadeur .qrigcasc); they must be free too.
    """
    if suffix not in {'.fbx', '.bvh', '.blend'}:
        raise ValueError('Unsupported source export format')
    def taken(path):
        return any(p.name.casefold() in used or p.exists() for p in (path,*(path.with_suffix(s) for s in companions)))
    candidate=Path(folder)/(stem+suffix);number=2
    while taken(candidate):
        candidate=Path(folder)/(stem+f'_{number}'+suffix);number+=1
    used.update(p.name.casefold() for p in (candidate,*(candidate.with_suffix(s) for s in companions)))
    return candidate
