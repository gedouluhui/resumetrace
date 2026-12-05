"""Generate a small, editable cold-resume experiment without overwriting files."""
from __future__ import annotations

from importlib import resources
from pathlib import Path

_TEMPLATES = {
    Path('experiment.py'): 'experiment.py.tmpl',
    Path('requirements.txt'): 'requirements.txt.tmpl',
    Path('.github/workflows/resume.yml'): 'resume.yml.tmpl',
}


def init_experiment(output: str | Path) -> list[Path]:
    """Create a three-file project in an empty directory and return its files."""
    destination = Path(output).expanduser().absolute()
    if destination.is_symlink():
        raise ValueError('output directory must not be a symlink')
    destination_existed = destination.exists()
    if destination_existed:
        if not destination.is_dir():
            raise NotADirectoryError('output must be a directory')
        if any(destination.iterdir()):
            raise FileExistsError('output directory is not empty; choose a new directory')

    contents = {
        relative: resources.files('resumetrace').joinpath('templates').joinpath(template).read_text(encoding='utf-8')
        for relative, template in _TEMPLATES.items()
    }
    created_files: list[Path] = []
    created_directories: list[Path] = []
    try:
        destination.mkdir(parents=True, exist_ok=True)
        for relative, text in contents.items():
            target = destination / relative
            missing = []
            parent = target.parent
            while not parent.exists():
                missing.append(parent)
                parent = parent.parent
            for directory in reversed(missing):
                directory.mkdir()
                created_directories.append(directory)
            with target.open('x', encoding='utf-8', newline='\n') as stream:
                stream.write(text)
            created_files.append(target)
    except BaseException:
        for path in reversed(created_files):
            path.unlink(missing_ok=True)
        for path in reversed(created_directories):
            path.rmdir()
        if not destination_existed and destination.exists() and not any(destination.iterdir()):
            destination.rmdir()
        raise
    return [destination / relative for relative in _TEMPLATES]
