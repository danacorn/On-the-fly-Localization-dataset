"""Corpus and archive locations for one project."""
from collections.abc import Mapping
from dataclasses import dataclass, field
import json
import os
from pathlib import Path


SPLITS = ('train', 'val', 'test')
PathValue = str | Path
SpeechRoots = PathValue | tuple[PathValue, ...] | list[PathValue]


def _resolve(value, base):
    if not isinstance(value, (str, Path)) or not str(value).strip():
        raise ValueError(f'Expected a nonempty path, got {value!r}')
    return str((base / Path(value).expanduser()).resolve())


def _speech(value, base):
    if isinstance(value, (tuple, list)):
        if not value:
            raise ValueError('Provide at least one speech directory')
        return tuple(_resolve(item, base) for item in value)
    return _resolve(value, base)


@dataclass(frozen=True)
class DataPaths:
    """Locations for OTF speech, directional noise and optional evaluation or archives.

    Provide folders for the splits you use. A shared root can also supply
    standard LibriSpeech and DNS layouts. Relative Python paths use the current
    directory. Relative paths in a JSON file use that file's directory.
    """

    train: SpeechRoots | None = None
    val: SpeechRoots | None = None
    test: SpeechRoots | None = None
    noise: PathValue | None = None
    locata: PathValue | None = None
    root: PathValue | None = None
    archives: dict[str, PathValue] = field(default_factory=dict)
    audio_cache: PathValue | None = None

    def __post_init__(self):
        for name in (*SPLITS, 'noise', 'locata', 'root', 'audio_cache'):
            value = getattr(self, name)
            if value is not None:
                resolve = _speech if name in SPLITS else _resolve
                object.__setattr__(self, name, resolve(value, Path.cwd()))
        if not isinstance(self.archives, Mapping) or set(self.archives) - set(SPLITS):
            raise ValueError('archives accepts train, val and test directories')
        object.__setattr__(self, 'archives', {k: _resolve(v, Path.cwd()) for k, v in self.archives.items()})

    @classmethod
    def from_file(cls, path):
        path = Path(path).expanduser().resolve()
        return cls.load(json.loads(path.read_text(encoding='utf-8')), base_dir=path.parent)

    @classmethod
    def load(cls, value=None, *, base_dir='.'):
        """Accept a DataPaths, a JSON filename, or a mapping."""
        base = Path(base_dir).expanduser().resolve()
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, (str, Path)):
            return cls.from_file(_resolve(value, base))
        if not isinstance(value, Mapping):
            raise ValueError('paths must be a DataPaths, a mapping or a JSON filename')
        unknown = set(value) - cls.__dataclass_fields__.keys()
        if unknown:
            raise ValueError(f'Unknown path keys {sorted(unknown)}')
        resolved = {}
        for name, item in value.items():
            if item is None:
                continue
            if name == 'archives':
                if not isinstance(item, Mapping):
                    raise ValueError('archives must map split names to directories')
                resolved[name] = {s: _resolve(v, base) for s, v in item.items()}
            else:
                resolved[name] = (_speech if name in SPLITS else _resolve)(item, base)
        return cls(**resolved)

    def as_dict(self, *, relative_to=None):
        def encode(path):
            if relative_to is None:
                return str(path)
            try:
                return os.path.relpath(path, relative_to)
            except ValueError:  # Windows paths on different drives
                return str(path)

        result = {}
        for key in (*SPLITS, 'noise', 'locata', 'root', 'audio_cache'):
            value = getattr(self, key)
            if value is not None:
                result[key] = [encode(v) for v in value] if isinstance(value, tuple) else encode(value)
        if self.archives:
            result['archives'] = {key: encode(path) for key, path in self.archives.items()}
        return result
