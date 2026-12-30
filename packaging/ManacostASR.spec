import sys
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parent
voice = 'voice.exe' if sys.platform == 'win32' else 'voice'
data = [(str(root / 'models' / f), 'models') for f in ('en-ru-uk.tzf', 'silero_vad.onnx')]
data += [(str(root / 'data' / f), 'data') for f in ('bg_full.json', 'constructed.json', 'bg_core_64.json', 'cards.json.gz', 'context_ru.json')]
data += [(str(p), 'licenses') for p in (root / 'packaging').glob('*.txt')]
data += copy_metadata('miniaudio') + copy_metadata('cffi') + copy_metadata('PySide6-Essentials') + copy_metadata('shiboken6')
a = Analysis([str(root / 'desktop.py')], pathex=[str(root)],
             binaries=[(str(root / 'target/release' / voice), '.')],
             datas=data, hiddenimports=['miniaudio', '_cffi_backend'])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='ManacostASR',
          console=False, icon=str(root / 'packaging/Manacost.png'), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name='ManacostASR', upx=False)
if sys.platform == 'darwin':
    app = BUNDLE(coll, icon=str(root / 'packaging/Manacost.png'), name='ManacostASR.app', bundle_identifier='ru.manacost.dictation',
                 info_plist={'NSMicrophoneUsageDescription': 'Для локальной диктовки по команде пользователя.'})
