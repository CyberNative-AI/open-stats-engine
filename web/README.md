# Open stats engine in the browser

## Run the generated example

From the repository root, use Python 3.11 or newer and a desktop browser with
JavaScript enabled. The default build uses only the pinned Pyodide runtime and
wheels from jsDelivr. It fetches them once if the build cache is empty. After that
it runs offline and fetches nothing else. Each build starts from a clean staging
directory, so a default build leaves no author files from an earlier opt-in
build.

```sh
python3 web/build.py
python3 web/serve.py
```

Keep the server running and open [the workspace on this machine](http://127.0.0.1:8560/).
The first load is [about 30 MiB](MEASUREMENTS.md), or about 25 seconds to download at 10 Mbit/s, plus time to start the engine.
Leave **100 observations** selected and click **Run do-file** when it becomes
available. The example generates its own data.

Look for **Run complete** in **Run log**. Under `summarize x`, expect this row.

~~~text
Variable |   Obs   Mean   Std. dev.   Min   Max
       x |   100    5.5    3.056703     0    11
~~~

The `x.svg` histogram appears below the log. SVG and PNG exports have a preview
and a download. EPS exports have a download for a PostScript viewer. Use a
`.svg`, `.png` or `.eps` filename to collect an exported graph in the browser.
Choose **Download run log** to save the whole transcript as a text file.

Choose **Blank do-file** to start with your own code. Attach a `.dta` or plain `.csv`
file and use its filename in your do-file, for example `import delimited "data.csv"`.

## Notices and the served-file inventory

Every build also stages `third-party-notices/` (from `web/notices/`), the repository
`LICENSE.txt` and `NOTICE.txt`, beside the page. The notices cover the Pyodide runtime,
CPython, the Emscripten libraries, NumPy and SciPy (with the OpenBLAS inside its wheel) and
the fonts. `third-party-notices/README.txt` says what each runtime file contains and what
is still unresolved; `files.tsv` maps each served file to its notices and `sources.tsv`
records where each notice came from, with its SHA-256.

To list every file the default build serves, with its bytes, SHA-256 and notice:

```sh
python3 web/build.py
python3 web/inventory.py --out inventory.tsv
```

The output is sorted and byte-identical on a rerun of the same build. The command exits 1
and writes nothing if a served file has no notice row, a notice is missing, a link is
present, or an author file is there (`examples/`, `.dta`, `.do`), so it also refuses an
opt-in build. Run `python3 -m unittest tests/unit/test_browser_notices.py` to test the
staging and the inventory without network.

## Optional author replication

Use both flags to prepare and serve a personal replication copy of the author
dataset on loopback. This build also fetches the author scripts, their license
and the dataset from Dataverse. Run the `build.py` command again after any change
to `web/index.html`; the server refuses to start while its replication page is out
of date.

```sh
python3 web/build.py --with-replication-data
python3 web/serve.py --with-replication-data
```

Open the same workspace and choose **Lake Tai · Figure A1** for Qing Li’s
original do-file and summary, or try the longer **Lake Tai · Table 2** example.
The replication data stays in the ignored `web/.replication/` directory and is
served only by the opted-in loopback process. The authors’ license limits
`final.dta` to replication and prohibits redistribution.
[Dataverse deposit](https://doi.org/10.7910/DVN/HNPXO1) · [Author’s license, section 4](https://dataverse.harvard.edu/api/access/datafile/14443860)

The worker keeps attached files, transcripts and exports in memory. **Stop run**
restarts the worker and keeps the editor and selected files. The Figure A1
author script exports PDF, which the browser workspace reports in the log.

[Measurements](MEASUREMENTS.md) · [Desktop histogram](evidence/success-1440.png) · [Mobile histogram](evidence/success-390.png)
