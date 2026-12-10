Third-party notices for the Open Stats Engine browser workspace
===============================================================

This folder ships beside the runtime files the workspace loads. Each served
file, and the notices that cover it, is listed in files.tsv. Where each notice
came from (archive, member, byte count, SHA-256) is listed in sources.tsv.
Notices that a wheel carries itself are kept unchanged under cpython/, numpy/
and scipy/, in the folders the wheel uses.

Open Stats Engine itself (index.html, worker.js, workspace.*, ose.zip and the
other files we wrote) is under the Apache License 2.0: see ../LICENSE.txt and
../NOTICE.txt. The three fonts in ../atlas/ are under the SIL Open Font
License 1.1: see ../atlas/LICENSE-*.txt.

What the runtime is
-------------------

Pyodide 0.29.4 (https://github.com/pyodide/pyodide/tree/0.29.4), loaded from
the pinned files in pyodide/. Pyodide's own statement is one line: "Pyodide
uses the Mozilla Public License Version 2.0" (docs/project/about.md and
README.md at that tag). It does not list what Pyodide bundles. The rest of this
list comes from the 0.29.4 build files (Makefile.envs, cpython/Makefile) and
from the archives named in sources.tsv.

  pyodide.js, pyodide.asm.js, pyodide.asm.wasm, pyodide-lock.json
      Pyodide, MPL-2.0 (pyodide/LICENSE-MPL-2.0.txt). pyodide.js carries the
      vendored StackFrame modules (pyodide/stackframe.txt). pyodide.asm.js and
      pyodide.asm.wasm are built with Emscripten 4.0.9 and carry its runtime
      libraries (toolchain/): Emscripten, musl, LLVM libc++, libc++abi,
      libunwind, compiler-rt, MiniLZ4, and the hiwire, libffi, zlib and bzip2
      sources Pyodide pins. pyodide.asm.wasm also carries CPython 3.13.2
      (cpython/).
  python_stdlib.zip
      The CPython 3.13.2 standard library, with the notices CPython lists for
      bundled code (cpython/).
  numpy-2.2.5 wheel   numpy/    NumPy's licence files from the wheel, plus the
      bundled-components notices from the matching source release.
  scipy-1.14.1 wheel  scipy/    SciPy's licence files from the wheel, the
      bundled-components notices from the matching source release, and
      scipy/openblas/. The wheel contains scipy.libs/libopenblas.so, which is
      OpenBLAS 0.3.26 linked with Netlib LAPACK and CLAPACK libf2c. The ten
      standard WebAssembly sections of the embedded library match the OpenBLAS
      0.3.26 module that Pyodide publishes; its dynamic-linking section
      differs.

Source for the MPL-2.0 files
----------------------------

The MPL-2.0 files are unmodified Pyodide 0.29.4 release files. Their source is
https://github.com/pyodide/pyodide/tree/0.29.4 (also the archive at
https://codeload.github.com/pyodide/pyodide/tar.gz/refs/tags/0.29.4). Pyodide
patches CPython 3.13.2 for Emscripten; the patches are in
https://github.com/pyodide/pyodide/tree/0.29.4/cpython/patches. We changed none
of these files.

What this folder does not settle
--------------------------------

1. The producer's complete static-link inventory (linker map or build log) for
   pyodide.asm.wasm and the SciPy and NumPy extensions is not available to us.
   The notices above cover every component we could identify from the build
   files and the archives. A component linked in but not named there would be
   missing. We have not guessed one.
2. Files marked "source supplement" in sources.tsv come from the matching
   source release, not from the shipped wheel. They cover components the
   source tree bundles; the wheel may not contain all of them. They are
   included so that no bundled component is left without its notice.
3. Several notice files have no extension (for example LICENSE and COPYING),
   as they are in the wheels. A browser may offer to download them.
