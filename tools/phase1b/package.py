"""Produce the standalone Windows package and check its loader dependencies."""
import hashlib
import io
from pathlib import Path
import re
import subprocess
import zipfile

root = Path(__file__).resolve().parents[2]
binary = root / "build/phase1b/win/phase1b.exe"
dist = root / "dist"
dist.mkdir(exist_ok=True)
target = dist / "ATE-Phase1B-NUC.zip"
info = subprocess.check_output(["x86_64-w64-mingw32-objdump", "-p", str(binary)], text=True)
deps = re.findall(r"DLL Name: (\S+)", info)
if "pei-x86-64" not in info or "(Windows CUI)" not in info:
    raise ValueError("expected Windows x64 console executable")
if not deps or any(not re.fullmatch(r"(?i)(kernel32|advapi32|psapi|msvcrt|api-ms-win-crt-[a-z0-9-]+)\.dll", dep) for dep in deps):
    raise ValueError(f"review runtime library dependencies: {deps}")
launcher = (root / "scripts/windows/run-phase1b.bat").read_text()
model = re.search(r"sha256-([0-9a-f]{64})", (root / "scripts/windows/start-chat.bat").read_text())[1]
if model not in (root / "PROJECT_PLAN.md").read_text():
    raise ValueError("model differs from pinned project hash")
if launcher.count("@MODEL_HASH@") != 1:
    raise ValueError("invalid launcher model placeholder")
launcher = launcher.replace("@MODEL_HASH@",model)
if "@MODEL_HASH@" in launcher or model not in launcher:
    raise ValueError("missing model hash")
license_file = root / "third_party/llama.cpp/LICENSE"
# Do not replace the previous ZIP until every delivery check has passed.
buffer = io.BytesIO()
with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    z.writestr("RUN-NUC.bat", launcher.replace("\n","\r\n").encode("ascii"))
    z.write(binary, "phase1b.exe")
    z.write(root / "docs/PHASE1B.md", "READ-ME.txt")
    z.write(license_file, "llama-cpp-LICENSE.txt")
    z.write(root / "third_party/llama.cpp/licenses/LICENSE-jsonhpp", "json-LICENSE.txt")
    z.writestr("SHA256.txt", hashlib.sha256(binary.read_bytes()).hexdigest() + "  phase1b.exe\r\n")
with zipfile.ZipFile(buffer) as z:
    names = z.namelist()
    if z.testzip() or len(set(names))!=len(names) or any(Path(n).name != n or not z.read(n) for n in names):
        raise ValueError("bad package layout, CRC or empty member")
    exe = z.read("phase1b.exe")
    if exe != binary.read_bytes() or z.read('SHA256.txt').split()[0].decode() != hashlib.sha256(exe).hexdigest():
        raise ValueError("stale executable or checksum")
    bat = z.read("RUN-NUC.bat").decode("ascii")
    if bat.replace("\r\n","\n") != launcher or any(len(line)>8191 for line in bat.splitlines()):
        raise ValueError("invalid batch file or Windows command length")
    if re.search(r"(?<!\r)\n|\r(?!\n)",bat):
        raise ValueError("batch file requires Windows line endings")
    manifest = re.search(r"\$files=@\(([^)]+)\)",bat)[1]
    reports = re.findall(r"'([a-zA-Z0-9_-]+\.(?:txt|csv|log))'",manifest)
    if len(reports) != 11 or len(set(reports))!=len(reports) or any(name not in z.read("READ-ME.txt").decode() for name in reports):
        raise ValueError("launcher and documentation disagree on result files")
    for line in bat.splitlines():
        if line.lower().startswith("powershell.exe ") and (line.count('"')!=2 or line.count("'")%2):
            raise ValueError("unbalanced PowerShell quoting")
    if b"--verified" not in exe or "--verified" not in bat:
        raise ValueError("Windows entry point does not match launcher")
    print("PASS: Windows x64 console, OS dependencies, launcher, verified model hash, report list, executable digest and archive CRC")
pending = target.with_suffix(".zip.tmp")
pending.write_bytes(buffer.getvalue())
pending.replace(target)
print(target, target.stat().st_size, "bytes")
print("SHA256", hashlib.sha256(target.read_bytes()).hexdigest())
