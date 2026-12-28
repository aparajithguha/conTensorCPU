"""Apply the benchmark-only switches to an isolated copy of the pinned ATE runtime."""
import io
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

root = Path(__file__).resolve().parents[2]
stage = root / "build/phase1b/source"
rev = re.search(r"^COMMIT=([a-f0-9]{40})$", (root/"scripts/fetch_llama.sh").read_text(), re.M)[1]
if subprocess.check_output(["git","rev-parse","HEAD"], cwd=root/"third_party/llama.cpp", text=True).strip() != rev:
    raise ValueError("llama.cpp checkout differs from pinned runtime")
archive = subprocess.check_output(["git", "archive", "--format=zip", rev], cwd=root / "third_party/llama.cpp")
patch = root / "patches" / f"llama.cpp-{rev[:9]}-attn-decode.patch"
stage.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory() as temp:
    with zipfile.ZipFile(io.BytesIO(archive)) as src:
        src.extractall(temp)
    # A clean tree avoids dormant patch rejects and stale generated sources.
    subprocess.run(["git", "apply", "--no-index", "--whitespace=nowarn", str(patch)], cwd=temp, check=True,
                   env={**os.environ, "GIT_CEILING_DIRECTORIES": str(Path(temp).parent)})
    if not (Path(temp)/"ggml/src/ggml-cpu/ate/ate_hooks.cpp").is_file() or any(Path(temp).rglob("*.rej")):
        raise ValueError("runtime patch missing or rejected")
    shutil.copytree(temp, stage, dirs_exist_ok=True)
    # Previous failed patch attempts can leave .rej files under the generated hooks.
    for path in (stage / "ggml/src/ggml-cpu/ate").glob("*.rej"):
        if path.with_suffix("").is_file():
            path.unlink()
cpu = stage / "ggml/src/ggml-cpu"
shutil.copyfile(root / "tools/phase1b/probe.hpp", cpu / "probe.hpp")


def overlay(file, edits):
    path = cpu / file
    code = path.read_text()
    for before, after in edits:
        if code.count(before) != 1:
            raise ValueError(f"unexpected runtime source in {file}: {before}")
        code = code.replace(before, after)
    path.write_text(code)


overlay("ops.cpp", [
    ('#include "ate/attn_decode.hpp"', '#include "ate/attn_decode.hpp"\n#include "probe.hpp"'),
    ('static const bool enabled = []() { const char * e = getenv("ATE_ATTN"); return !e || strcmp(e, "0") != 0; }();',
     'const bool enabled = phase1b.mode != 0;'),
    ('if (!usable) {\n        return false;\n    }\n\n    ate::AttnDecode a = {};',
     '''if (params->ith == 0) {
        phase1b.width = (int) n_tok;
        phase1b.attention += usable;
    }
    if (!usable) return false;
    ate::AttnDecode a = {};''')
])
overlay("ate/ate_hooks.cpp", [
    ('#include "ate_hooks.h"', '#include "ate_hooks.h"\n#include "../probe.hpp"'),
    ('static const bool pack = env_is("ATE_PACK", \'1\') && ate::bf16_pack_supported();',
     'const bool pack = phase1b.mode >= 2 && ate::bf16_pack_supported();'),
    ('static const bool enabled = pack || (env_is("ATE_GEMV", \'1\') && ate::gemv_bf16_supported());',
     'const bool enabled = pack && (phase1b.mode == 2 || phase1b.mode == 4 || dst->src[1]->ne[1] == 1);'),
    ('if (table && table->shortlist > 0 && n_vec == 1', 'if (phase1b.mode == 4 && table && table->shortlist > 0 && n_vec == 1'),
    ('shortlist_mul(params, dst, *table);', '''if (params->ith == 0) ++phase1b.shortcut;
        shortlist_mul(params, dst, *table);'''),
    ('packed_mul(params, dst, filter);', '''if (params->ith == 0) ++phase1b.packed;
        packed_mul(params, dst, filter);'''),
    ('if (!said && !filter) {', '++phase1b.gemv;\n        if (!said && !filter) {'),
    ('static const bool on = env_is("ATE_TIMING", \'1\');\n    return on;', 'return phase1b.profile;'),
    ('static const bool registered = atexit([] { g_timing.print(); }) == 0;', 
     '(void) graph; return;\n    static const bool registered = atexit([] { g_timing.print(); }) == 0;'),
    ('if (!g_timing.counting) {', 'phase1b.observe(node, us);\n    if (!g_timing.counting) {')
])
# With the profiler on, protect the just-computed routing indices until the
# observer has read them. The extra barrier is outside all performance samples.
overlay("ggml-cpu.c", [
    ('ggml_ate_time_node(node, ggml_time_us() - ate_t0);\n        }',
     'ggml_ate_time_node(node, ggml_time_us() - ate_t0);\n        }\n        if (ate_timing) ggml_barrier(state->threadpool);')
])
