"""The voices folder: each WAV in it is a voice, named after its file. MOSS copies whoever speaks in the clip."""

import shutil
from pathlib import Path
from typing import Optional, Tuple

DEFAULT_VOICE = "narrator"


class Voices:
    """Reads the folder every time, so a clip dropped in or taken out counts at once."""

    def __init__(self, folder: Path, bundled: Optional[Path] = None):
        self.folder = Path(folder)
        if bundled is not None and not self.folder.exists():
            shutil.copytree(bundled, self.folder)

    def names(self) -> Tuple[str, ...]:
        """The default voice first, then the rest by name."""
        found = [p.stem for p in self._clips()]
        return tuple(sorted(found, key=lambda name: (name != DEFAULT_VOICE, name.lower())))

    def path(self, name: str) -> Path:
        for clip in self._clips():
            if clip.stem == name:
                return clip
        raise ValueError(f"There is no voice called '{name}'. Its clip isn't in {self.folder}.")

    def _clips(self) -> list:
        if not self.folder.is_dir():
            return []
        return [p for p in self.folder.iterdir() if p.suffix.lower() == ".wav" and not p.name.startswith(".")]
