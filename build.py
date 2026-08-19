import PyInstaller.__main__
import os
import pathlib
import site
import shutil

print("Building Z1one Desktop Executable...")

_llama_cpp_lib = None
for sp in site.getsitepackages():
    candidate = pathlib.Path(sp) / "llama_cpp" / "lib"
    if candidate.exists():
        _llama_cpp_lib = str(candidate)
        break

if _llama_cpp_lib is None:
    raise RuntimeError(
        "Could not find llama_cpp/lib directory. "
        "Make sure llama-cpp-python is installed in the active environment."
    )

print(f"Found llama_cpp/lib at: {_llama_cpp_lib}")

_llama_dll_flags = [
    f'--add-binary={dll};llama_cpp/lib'
    for dll in pathlib.Path(_llama_cpp_lib).glob("*.dll")
]

PyInstaller.__main__.run([
    'app.py',
    '-y',
    '--name=Z1one',
    '--noconsole',
    '--add-data=templates;templates',
    '--add-data=static;static',
    '--add-data=models/whisper-tiny-en;models/whisper-tiny-en',
    '--collect-all=llama_cpp',
    '--collect-all=openwakeword',
    '--collect-all=onnxruntime',
    '--hidden-import=engineio.async_drivers.threading',
    '--hidden-import=webview',
    '--hidden-import=flask_socketio',
    '--hidden-import=pyaudio',
    '--hidden-import=openwakeword',
    '--exclude-module=PyQt5',
    '--exclude-module=PySide6',
    '--exclude-module=PyQt6',
    '--clean',
    *_llama_dll_flags,
])

dist_models = pathlib.Path("dist") / "Z1one" / "models"
src_models = pathlib.Path("models")

large_model_dirs = ["qwen", "piper", "piper-tts"]
for folder in large_model_dirs:
    src = src_models / folder
    dst = dist_models / folder
    if src.exists():
        if dst.exists():
            shutil.rmtree(dst)
        print(f"Copying {src} -> {dst} ...")
        shutil.copytree(src, dst)
        print(f"  Done: {folder}")
    else:
        print(f"  Skipped (not found): {folder}")

src_onnx = src_models / "zee_on.onnx"
dst_onnx = dist_models / "zee_on.onnx"
if src_onnx.exists():
    print(f"Copying {src_onnx} -> {dst_onnx} ...")
    shutil.copy2(src_onnx, dst_onnx)

print("Build complete. The executable is located in the 'dist' folder.")
