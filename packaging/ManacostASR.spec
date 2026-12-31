import sys
from pathlib import Path
from PyInstaller.utils.hooks import copy_metadata

root = Path(SPECPATH).parent
voice = 'voice.exe' if sys.platform == 'win32' else 'voice'
data = [(str(root / 'models' / f), 'models') for f in ('gigaam-v4-ctc.int8.onnx', 'en-ru-uk.tzf', 'silero_vad.onnx')]
data += [(str(root / 'data' / f), 'data') for f in ('bg_full.json', 'constructed.json', 'bg_core_64.json', 'cards.json.gz', 'forms.json.gz', 'context_ru.json', 'punct_ru.json', 'semantic_ru.json')]
data += [(str(p), 'licenses') for p in (root / 'packaging').glob('*.txt')]
data += copy_metadata('miniaudio') + copy_metadata('cffi') + copy_metadata('PySide6-Essentials') + copy_metadata('shiboken6')
a = Analysis([str(root / 'desktop.py')], pathex=[str(root)],
             binaries=[(str(root / 'target/release' / voice), '.')],
             datas=data, hiddenimports=['miniaudio', '_cffi_backend'])
# QWidget + QPainter use raster surfaces. No QtQuick / OpenGL widget is bundled.
# Keep the platform, image, SVG and style plugins, plus Russian Qt translations.
def needed(dest):
    path = dest.replace(chr(92), "/").lower()
    if path.endswith("/opengl32sw.dll"):
        return False
    if "/translations/" in path and path.endswith(".qm"):
        return path.endswith(("_ru.qm","_en.qm"))
    return True

removed_bytes = sum(Path(src).stat().st_size for dst, src, kind in a.binaries + a.datas
                    if not needed(dst) and Path(src).is_file())
print("Optional Qt resources excluded (bytes):", removed_bytes)
a.binaries = [item for item in a.binaries if needed(item[0])]
a.datas = [item for item in a.datas if needed(item[0])]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name='ManacostASR',
          console=False, icon=str(root / 'packaging/Manacost.png'), upx=False)
coll = COLLECT(exe, a.binaries, a.datas, name='ManacostASR', upx=False)
if sys.platform == 'darwin':
    app = BUNDLE(coll, icon=str(root / 'packaging/Manacost.png'), name='ManacostASR.app', bundle_identifier='ru.manacost.dictation',
                 info_plist={'NSMicrophoneUsageDescription': 'Для локальной диктовки по команде пользователя.'})

out = Path(DISTPATH) / ("ManacostASR.app" if sys.platform=="darwin" else "ManacostASR")
print("Uncompressed application (file bytes):", sum(p.stat().st_size for p in out.rglob("*")
      if not p.is_symlink() and p.is_file()))
