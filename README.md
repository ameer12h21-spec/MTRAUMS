# MTR Attendance and Uniform Management System (MTRAUMS)

**Release 2.1.** Release 2.0 added the launcher checks, the Logs page and the light/dark
themes; 2.1 is the whole interface rebuilt — every page laid out again so the kiosk fills a
laptop screen without scrolling and the console stays usable on a phone. The three exports
became laid-out spreadsheets instead of database dumps, and a database can now be created,
selected or added from a file — forwarded over WhatsApp, mailed, copied off another laptop —
both from Settings and, when a password has been forgotten, from the login page itself.
Release 1.0 is the build handed out before any of that; `RELEASE.txt` in any folder
says which one you are holding.

The name used everywhere on screen and in the launchers is **MTRAUMS**, shortened further to
**AUMS** when someone writes it by hand. All three forms come from `PRODUCT_NAME`,
`PRODUCT_SHORT` and `RELEASE_VERSION` in `app/config.py`, so a new release changes one file
rather than nine pages.

An offline attendance kiosk that recognises students by face, checks their uniform, and
draws both as live bounding boxes over the camera preview. FastAPI, SQLite and the models
all run on the same machine — no camera frame or face template ever leaves the computer.
Each student can be sent one plain-language summary of their own day by e-mail.

**Vision stack (the same approach used in CampusGuard):**

| Job | Engine | Weight file | Size |
| --- | --- | --- | --- |
| Face detection + 5 landmarks | OpenCV `FaceDetectorYN` (YuNet 2023mar) | `models/face/face_detection_yunet_2023mar.onnx` | 228 KB |
| Face embedding (512-d) | InsightFace ArcFace `w600k_mbf` via ONNX Runtime | `models/face/face_embedding_arcface_w600k_mbf.onnx` | 13.6 MB |
| Uniform items (6 classes) | Ultralytics YOLO11n, fine-tuned | `models/uniform/uniform_best.pt` | 5.5 MB |
| Uniform **colours** | HSV reading of each box, graded against the measured uniform palette | `app/uniform.py` | no weight |

Everything runs on CPU. A 2018-era Core i5 laptop is enough; no GPU, no Docker, no
compilers, and no cloud account.

## Contents

- [What this repository holds](#what-this-repository-holds)
- [Which machines this runs on](#which-machines-this-runs-on)
- [Quick start](#quick-start)
- [Moving it to another laptop](#moving-it-to-another-laptop)
- [Handing it out as a compiled release](#handing-it-out-as-a-compiled-release)
- [First sign-in](#first-sign-in)
- [How the live view works](#how-the-live-view-works)
- [Using the kiosk](#using-the-kiosk)
- [Using the dashboard](#using-the-dashboard)
- [Enrollment, and re-enrollment after the engine change](#enrollment-and-re-enrollment-after-the-engine-change)
- [Uniform colours](#uniform-colours)
- [E-mail notifications](#e-mail-notifications)
- [Measured accuracy](#measured-accuracy)
- [Measured speed and how to tune it](#measured-speed-and-how-to-tune-it)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [Architecture](#architecture)
- [API reference](#api-reference)
- [Data, encryption and backups](#data-encryption-and-backups)
- [Testing](#testing)
- [Troubleshooting](#troubleshooting)
- [Limitations and security](#limitations-and-security)

## What this repository holds

The code, the pages, the trained weights and the documentation - and nothing that belongs
to a person. `.gitignore` keeps these out on purpose:

| Kept out | Why |
| --- | --- |
| `data/` | the live databases, the Fernet key in `data\keys\`, backups and the generated administrator passwords |
| `samples/`, `datasets/` | photographs of real students, including the annotated training set |
| `training/runs/` | checkpoints from finished training runs |
| `release/` | the built, compiled deliverables - several gigabytes, and each holds its own copy of `data\` |
| `.venv/`, `wheels/` | the interpreter and the offline dependency pack, rebuilt by `start.bat` and `scripts\fetch_wheels.py` |

Clone this repository and `start.bat` builds everything it needs. To run
`scripts\smoke_test.py` or the accuracy checks, copy a `samples\` folder of two or three
photos of one volunteer's face from a working installation - the script says so and stops
rather than testing nothing. Never commit a `.db` file: even encrypted, it carries the
cohort's biometrics and the stored mail password.

## Which machines this runs on

- Windows 10 or 11, 64-bit, with Python 3.11 to 3.14 (`start.bat` creates the virtual
  environment for you).
- A webcam the browser can see, and camera permission for `http://127.0.0.1`.
- Internet access only the first time — or none at all if you carry the `wheels` folder
  and the `models` folder across (see [Moving it to another laptop](#moving-it-to-another-laptop)).

The web server, face detection, embedding match and uniform grading all run in one CPU
process on the laptop itself. No GPU, no Docker, no compilers, no cloud account.

| | Minimum — it works | Comfortable — it is fast |
| --- | --- | --- |
| Operating system | Windows 10 or 11, 64-bit | the same |
| Python | 3.11 – 3.14 | 3.12 or 3.13 |
| Processor | 2 cores | 4 cores or more, a modern i5/Ryzen 5 |
| Memory | 6 GB | 8 GB or more |
| Free disk | 4 GB | 8 GB or more |
| Camera | any webcam the browser can open | 720p or better, fixed focus |

`start.bat` measures every one of these before it installs anything and stops with
`[FAIL 201]` plus the plain reason when a machine is below the minimum — a 2-core 4 GB
netbook would install perfectly and then take several seconds per student, so it is told
no up front instead of surprising the operator on the first morning.

It also checks one thing that is easy to miss on a clean laptop: the **Microsoft Visual C++
2015-2022 runtime**, which is the DLL pair `torch` loads the uniform model through. Without
it, everything works except the uniform check. A release built with `--with-runtime` carries
those DLLs inside its own `python\` folder and needs nothing installed; a plain install
either has them already or gets them from
[`vc_redist.x64.exe`](https://aka.ms/vs/17/release/vc_redist.x64.exe), and the machine report
says so as a caution rather than letting the mystery surface later. Face attendance never
depends on it.

A 2018-era Core i5 with 8 GB grades a frame in about 0.35 s; see
[Measured speed](#measured-speed-and-how-to-tune-it).

## Quick start

Double-click **`start.bat`** in the project folder. It works through six steps, printing
each one: find Python and create `.venv`, measure the machine, install
`requirements.txt`, fetch the model weights, print a setup report, then start the server:

```text
http://127.0.0.1:8000/            the attendance kiosk
http://127.0.0.1:8000/login       management login
http://127.0.0.1:8000/dashboard   management dashboard
http://127.0.0.1:8000/api/status  engine health, plain JSON
```

Keep the window open — closing it stops the kiosk. To use a different port:

```bat
set PORT=8080 && start.bat
```

Nothing in it closes on its own. A dropped download is retried (3 attempts per round, then
it asks before trying again), every pip line lands in `data\logs\setup.log`, and a laptop
with no internet installs from a `wheels` folder instead of the network. Other switches:

```bat
set CHECK_ONLY=1 && start.bat    set up and verify, but never start the server
set OFFLINE=1 && start.bat       install from wheels\ only, do not touch the network
set PIP_PROXY=host:port && start.bat    behind a college proxy
help start.bat                   print every switch and stop
```

## Moving it to another laptop

Copy the whole project folder — `.venv` excluded, it does not travel — and run `start.bat`
on the new machine. It rebuilds the environment and reports anything still missing. When
the second laptop has slow or no internet, carry the two things it would otherwise
download, in order of how much they save:

```bat
:: 1. on the laptop with a good connection, once (~350 MB)
.\.venv\Scripts\python.exe scripts\fetch_wheels.py

:: 2. copy the project folder INCLUDING wheels\ and models\ to the other laptop

:: 3. on the other laptop, install with no network at all
set OFFLINE=1 && set CHECK_ONLY=1 && start.bat
```

`wheels\FETCHED.txt` records which Python the set was made for: pip matches wheels by
version tag, so fetch with `--python-version 3.12` if that laptop runs 3.12 while this one
runs something else. The same applies to `models\` — those three weight files are the
whole download the first run otherwise makes, so copying them means step 4 needs no
network either.

To prove a laptop is supported before you hand it anything, run either command on it:

```bat
.\.venv\Scripts\python.exe scripts\check_machine_spec.py    RAM, cores, disk, OS, Python
.\.venv\Scripts\python.exe scripts\check_setup.py           what is installed and what is not
```

**`test.bat`** runs the whole verification suite: 252 unit tests, then a real end-to-end run
against the actual weights (login, five-pose enrollment, recognition, attendance, uniform
and colour checks, WebSocket, CSV export, backup) and prints a pass/fail line per check.

Manual equivalent, if you prefer PowerShell:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\download_models.py
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Handing it out as a compiled release

`scripts\build_release.py` builds a folder that runs the kiosk but holds no readable Python:
every module in `app\` and `scripts\` is compiled to `.pyc` bytecode, the `.py` files are
left in this source tree, and `MANIFEST.sha256` records the size and fingerprint of every
shipped file — code, pages, weights. That folder's `start.bat` compares the list before it
starts the server, and the application checks it again on boot, so a copy whose code or weights
were edited, swapped or deleted prints what changed and stops (exit code 70, reported as
**`[FAIL 708]`**). The check cannot be switched off, because it lives inside the compiled
application itself.

Records stay editable, as they must: `data\` and `.env` are outside the manifest, and a fresh
release ships `data\` empty, so the receiving machine creates its own database, encryption key
and administrator password on first run (see *First sign-in*).

```bat
:: self-contained: carries its own Python, so the other laptop installs nothing (~1.3 GB)
:: builds into release\MTRAUMS-2.1 - the name and number come from app\config.py
.\.venv\Scripts\python.exe scripts\build_release.py --with-runtime

:: light: needs the build's Python (3.11-3.14) installed on that laptop
.\.venv\Scripts\python.exe scripts\build_release.py --with-wheels

:: somewhere else, or a second version side by side
.\.venv\Scripts\python.exe scripts\build_release.py --out release\MTRAUMS-2.1-lab --with-runtime
```

Never refresh a folder people are already using with `--force`: it deletes the output folder
first, and `data\` is inside it, so the records, encryption key and evidence go with it. Build
the next version into a new name and copy that version's `data\` folder across — the key that
decrypts the stored face templates travels with it, so the records stay readable.

| | `--with-runtime` | plain build |
| --- | --- | --- |
| size | ~1.3 GB | ~20 MB plus `models\` |
| what the laptop needs | 64-bit Windows 10/11, a camera, nothing else — it carries the Microsoft C++ runtime too | Python exactly matching the build's version, then `start.bat` installs the packages |
| internet on the target | never | never, if built with `--with-wheels` |
| `start.bat` inside it | uses the bundled `python\` folder | finds Python 3.11-3.14, creates `.venv` |

Copy the whole folder across (zip it, or use a pen drive) and run `start.bat` from inside it.
That launcher checks the machine first and stops with **`[FAIL 710]`** on a laptop below the
minimum specification rather than leaving the college with a kiosk that takes ten seconds per
student — see *Which machines this runs on* for the table.

### What lives in `release\`

Every build is named from `PRODUCT_SHORT` and `RELEASE_VERSION` in `app\config.py`, so versions
sit beside each other instead of over each other, and each one keeps its own `data\` — the
records on a handed-out copy never mix with the ones on this machine.

```text
release\MTRAUMS-1.0/                   the first build, left exactly as it was handed out
release\MTRAUMS-2.0/                   the 2.0 build, with the records made on this machine
release\MTRAUMS-2.1/                   the current one: code, pages, weights, its own python\
release\vc-runtime-fix/                the three Microsoft C++ DLLs and fix-vc-runtime.bat
release\MTRAUMS-2.0-dependencies.zip   360 MB: the 68 wheels, the Python 3.14.8 embeddable
                                       interpreter, requirements.txt, the DLL pack, and a
                                       DEPENDENCIES.txt that says what to do with them.
                                       Release 2.1 needs the same packages, so this pack still
                                       serves both - rebuild it only when requirements.txt
                                       changes.
```

That zip is the offline half of a hand-out: on a laptop with no usable internet, extract it,
point `start.bat` at the `wheels\` folder it contains, and every package installs from disk.
To rebuild it after changing `requirements.txt`, run `scripts\fetch_wheels.py` and zip
`wheels\`, `release\python-*-embed-amd64.zip` and `release\vc-runtime-fix\` together again.

### The laptop that still cannot load the uniform model

A clean Windows 11 install often has never had the **Microsoft Visual C++ 2015-2022 runtime**
put on it, and `import torch` dies right there with

```text
OSError: [WinError 126] The specified module could not be found.
Error loading "...\torch\lib\c10.dll" or one of its dependencies.
```

which looks like a broken build but is a missing system DLL: faces still work, the uniform
engine reports itself unavailable. A `--with-runtime` build carries
`vcruntime140.dll`, `vcruntime140_1.dll` and `msvcp140.dll` inside its own `python\` folder
and inside `python\Lib\site-packages\torch\lib\` (Windows searches the folder holding the `.exe`
before it searches System32), so the release survives a laptop with nothing installed. It matters
that all three travel: the embeddable Python already brings `vcruntime140.dll` and
`vcruntime140_1.dll` with it, and it is the third one, `msvcp140.dll`, that `c10.dll` cannot load
without — which is why torch's own "redistributable is not installed" notice can look wrong on a
machine that has two of the three. `start.bat` re-checks it on every start through
`scripts\fix_msvc_runtime.pyc` and puts the copies back if something — usually an antivirus —
removed them. Build it on a machine where torch already runs, or the build says it has no
runtime to carry.

For a folder handed out before that, or a plain build on a laptop with no runtime anywhere,
either install [`vc_redist.x64.exe`](https://aka.ms/vs/17/release/vc_redist.x64.exe), or paste
`release\vc-runtime-fix` inside the release folder and double-click `fix-vc-runtime.bat`. It
copies the three DLLs into `python\` and into `python\Lib\site-packages\torch\lib\`: no
administrator rights, no internet. See *TROUBLESHOOTING.md*, "the uniform model says the C++
runtime is missing".

Prove a build before handing it over. The smoke test works on a temporary database, so the
release folder stays empty:

```bat
cd release\MTRAUMS-2.1
set CHECK_ONLY=1 && start.bat                machine, weights and manifest; nothing started
.\python\python.exe scripts\smoke_test.pyc   full end-to-end run on the compiled code
```

Other switches: `--force` replaces an existing output folder, `--keep-data` ships this
machine's `data\` instead of an empty one (for moving your own records), `--with-wheels`
copies `wheels\` in so even a plain build installs offline, `--embed-zip path\to.zip` uses a
Python zip you already downloaded, and `--list` shows what would ship without building. The
downloaded `python-3.14.8-embed-amd64.zip` is kept beside the release, so rebuilding needs no
internet.

**What this protection is, and what it is not.** There is no source code to read, copy or
hand on, and no way to run a modified build — but `.pyc` is compiled, not encrypted. Bytecode
can be disassembled by someone determined enough, and the weights themselves are always
readable. Keep this source tree yourself: the release is for running, not for giving away the
project. Anyone who needs to change behaviour comes back to you for a rebuilt folder.

## First sign-in

Every SQLite database holds its **own** administrator account and password. The login page
therefore starts with a **Database** picker: choose the file, then enter that database's
password. Signing in also makes the chosen database active for the kiosk, so the server
keeps using it after a restart.

```text
username: admin
password: <the password belonging to that database>
```

For a database created fresh by the server, the password is random and written next to it:

```text
data\databases\initial-admin-password.txt
```

A second, third and fourth database get a note named after themselves
(`term-2-initial-admin-password.txt`), so starting a new file never overwrites the password
you still need for an old one.

That password is an ordinary one — **nothing forces a change at first sign-in**. Change it
from Settings → Security whenever you like, and delete the text file afterwards. To
provision a known password instead, set `FRS_ADMIN_PASSWORD` before the first start (see
[Configuration](#configuration)).

If a password is gone, the login page itself offers the way back in: *Create and open a new
database*, or *Add a database from a file* to bring an earlier one forward and sign into that.
See [Forgotten the password](#using-the-dashboard).

The dashboard header shows which database is open (`🗄 attendance.db`), and
**Settings → Database** can create, select, rename, back up and add files without signing out.

## How the live view works

```text
webcam ──> browser downscales to 640 px ──> WebSocket /ws/live ──> YuNet + ArcFace + YOLO
                ▲                                                        │
                └── canvas overlay <── boxes in normalised coordinates <─┘
```

- The video element and the overlay canvas are the same size, so boxes sit exactly on
  top of what you see, at any window size.
- The preview is mirrored (a normal selfie view). The mirroring is applied to the video
  with CSS and to the boxes in the drawing code, so the caption text stays readable.
- **Face boxes** are green when the student is matched and blue when the face is unknown.
  The chip reads `Name 0.96` or `unknown face 0.82`.
- **Uniform boxes** are drawn per class in fixed colours (`Tie`, `Uniform shirt`,
  `Black shoes`, `College logo badge`, …) with the detector score. A box whose fabric is
  the wrong colour turns **amber** and its caption states what was read and what is
  expected, e.g. `Uniform shirt: black, expected blue`.
- While a **session is locked**, the overlay draws the session's own boxes instead of one
  frame's: every item the camera has confirmed keeps the box it was last seen in for the
  whole session, so `✓ Uniform shirt locked` stays on screen while the student turns to
  show the rest. A box the current frame no longer holds is drawn dashed and slightly
  faded — settled, but not being looked at right now.
- The status card next to the camera is the **session** checklist: all six uniform items as
  seen / wrong colour / still to be seen, filled across frames for the one student the kiosk
  is locked onto. Under it, a **prompt line** says what to show next — "Now show your tie,
  black shoes…" — or, when the framing is too tight to judge the lower body, "Step back so
  the camera sees your uniform trousers and black shoes".
- Enrollment uses the same overlay in `preview` mode, so the operator sees a live box
  before capturing each pose. Preview frames never write attendance.

### Why the boxes stay in step with the video

The browser keeps **one frame in flight**: it sends the next frame only after the engine
has answered the current one. That caps the box delay at a single round trip no matter how
slow the machine gets. A fixed 8 fps sender instead of this is what previously let results
pile up in the socket buffer, which is why the boxes used to trail 1–4 seconds behind and
keep getting worse.

Two more parts of the same design:

- The server queue is a **latest-frame-wins slot**, not a queue: an unfinished frame is
  replaced by a newer one rather than processed in order.
- Waiting for a frame happens on the event loop, never on the inference thread, so the
  thread is only ever doing actual model work.

## Using the kiosk

The kiosk runs one **session** per student rather than judging a single snapshot.

1. Open `/`, allow the camera, press **Start camera**.
2. Stand roughly 1–2 m back so head and torso are both in frame.
3. Recognition runs continuously; **Scan now** forces an immediate frame.
4. When a student is recognised the kiosk **locks onto that student**: every frame from then
   on belongs to them alone, and a second face that wanders into shot is ignored until the
   check ends.
5. The uniform checklist fills **frame by frame** — the shirt may be confirmed on one frame
   and the trousers on the next. A row never falls back to "not seen" and its box stays drawn,
   so turning slightly keeps everything already confirmed visible on the video.
6. The check ends — and only then is the record written and the e-mail queued — when:
   * every item has been confirmed (`COMPLETE`), or
   * an item is twice confirmed in the wrong colour (`NOT IN UNIFORM`; one odd frame is
     treated as a bad read, not a verdict), or
   * the student walks away, or the time limit is reached (`RECORDED`, with whatever was
     gathered in that time).
   The finished card holds for `FRS_KIOSK_SESSION_RESET_SECONDS` and then goes back to
   looking for the next student.
7. Attendance itself is marked on the match, before the uniform check finishes, and once per
   student per day. A second visit returns "already marked today" and creates no duplicate.
8. Turn **Check uniform while scanning** off to skip the YOLO pass when only attendance
   matters (roughly doubles the frame rate); the kiosk then records one frame per student.
9. **Stop camera** when the kiosk is idle.

The three timings are editable on the dashboard's Settings page, so an operator does not
have to touch the environment to tune the queue.

**What the student sees.** The card beside the stage — it moves below the video on a tablet
or phone — moves through these states, and each one is also spoken once (never once per frame):

| Card | Stage | What the kiosk says |
| --- | --- | --- |
| `STAND INSIDE THE GUIDE` / `FACE SEEN` | looking for a face | "Face not recognised", "Hold still", or "Step closer to the camera" |
| `STUDENT RECOGNISED` | the beat after a match, before any clothing is read | "Detecting uniform of *<first name>*" |
| `DETECTING UNIFORM OF <NAME>` | items tick green as each frame confirms one, and each confirmed item keeps its box on the video | the prompt line and the voice name what to show next — "Now show your tie, black shoes…", or "Step back so the camera sees your uniform trousers and black shoes" when the framing is too tight |
| `COMPLETE` | every item confirmed | a high chime, then "Verification complete. Thank you *<first name>*." |
| `NOT IN UNIFORM` | a colour confirmed wrong twice | the item and the colour it should have been |
| `RECORDED` | the student left, or the time ran out | how much was seen, and what was not |

Each item row shows the model's own confidence as a percentage, and a row only animates
on the frame where it changed, so the ticks already settled do not flicker. The stored day
record is the merge of the whole session — the strongest finding per item and the widest
framing reached — so it always agrees with the card the student was shown.

**Standing far away.** A small face is not discarded: the pipeline keeps an enlarged
"hunt" pass running alongside the normal one (see `FRS_FACE_HUNT_RETRY_MS` and
`FRS_FACE_HUNT_COOLDOWN_MS` under configuration), so somebody at the back of the room is
still found. Because enlarged pixels carry less evidence, a hunt match has to clear the
threshold by `FRS_FACE_HUNT_MARGIN` more than a close-up one — distance buys reach, not
leniency. A hunt face that is too weak to record still says so ("You are too far from the
camera… Step closer") instead of failing silently.

The kiosk is deliberately unauthenticated — it is the attendance station. Everything that
can read or change data, including the saved evidence photos, requires a management login.

## Using the dashboard

| Page | Purpose |
| --- | --- |
| Enrollment | Create students, capture the five poses, add accuracy samples. Live box overlay before each capture. |
| Attendance | Per-day records — time and date in the reader's own time zone, the student, department, similarity — newest first, plus the report export. |
| Uniform compliance | Uniform verdicts per student per day, the reason behind a violation, coverage note, a photo test panel, annotated evidence when enabled, plus the report export. |
| Students | Edit, archive, restore, permanently delete. Archive keeps the biometrics; permanent delete cascades. Shows each student's address and sends their daily message on demand. |
| Settings | Threshold, session length, the three kiosk session timings, live uniform, evidence storage, the editable SMTP form and test send, delivery switch, mailing frequency and outbox, database create/select/rename/backup or add one from a file, password. Shows engine health and repair. |
| Logs | Every recognition and every administrator action in one searchable table. |

The active database can also be chosen **before** signing in, from the picker on `/login`.
A database chosen there is only switched to after its own password verifies, so a mistyped
password cannot move the kiosk onto a different file.

**Forgotten the password.** Under the sign-in form, the login page holds the two ways back in,
because losing a password loses that one file and not the system. *Create and open a new
database* makes an empty one, opens it and prints the administrator password it was created
with on the page; that password is also written to a note in `data\databases\`, named after the
database when a note is already there, so a new file never erases the credentials of an old one.
*Add a database from a file* brings a previous database back - one still on this laptop, or
forwarded to it - and only puts it in the folder: it is selected in the picker and opened when
its own password verifies there. Both work with nobody signed in, both are refused a name that
is already taken, and the folder stops at 40 databases so the picker cannot fill up. The records
of the locked file stay inside it; they are simply not the ones the kiosk is reading.

**Add a database from a file.** Settings > Database management has *Add from file and open it*
besides Create and Rename. Choose a `.db` that reached this laptop some other way - a
classmate's WhatsApp forward, an e-mail attachment, a copy off a pen drive - and it is read
in chunks, checked (the SQLite header, `PRAGMA integrity_check`, and the four tables this
system needs), given a safe name taken from the file, and opened. Nothing already in the
folder is overwritten: a name that exists is refused with a message telling you to rename the
file first. A file that is not one of these databases is rejected before it lands, and the
half-written copy and its sidecars are deleted, so the login picker never offers junk. The
imported database keeps its own students, attendance, uniform records, e-mail settings and
administrator password, so sign in again with those credentials afterwards - exactly as when
you switch between two databases already on the machine. Face templates are the one part that
belongs to the laptop that wrote them: they are encrypted with `data\keys\attendance.key`, so
a forwarded file opens with readable records but no matchable faces until those students are
re-enrolled here or that key is copied across. **Settings > Engine health** counts the
students in that case instead of leaving the kiosk quietly recognising nobody.

**Logs.** One row per event, newest first, with the free-text search, category chips
(Attendance, Students, Sign-in, Settings, E-mail, and so on), an Action picker and a Who
picker filled from what actually exists in this database, and a From/To day pair. The days
are read in the browser's own time zone and converted to UTC before the query, so "today"
means the operator's today. Paging is server-side (`limit`/`offset`), and
**Export what I see** writes exactly the filtered set through `/api/export/audit.xlsx`.
The same filters are available headlessly on `/api/audit`.

**Exports.** All three buttons download a spreadsheet, not a database dump. Excel throws away
any layout a CSV can carry, so these are real `.xlsx` files written by `app/spreadsheet.py`
(a zip of XML parts, no new dependency to install on an offline laptop): a dark blue title bar
across the top of the sheet, the moment it was generated and which database it was read from,
the record count, one line explaining the wording, then the table itself - white headers on the
same blue, alternating row shading, a column width fitted to its content, the heading rows
frozen so they stay visible while you scroll, an auto-filter on the header row, repeating title
rows when someone prints it, and landscape fit-to-one-page-wide. Dates and times are split into
two columns in the reader's own time zone and written as text, so Excel cannot turn
`2026-10-18` into `10/18/2026`, while scores are genuine numbers that sort as numbers. Internal
spellings are gone: `wrong_colour` reads `Wrong colour`, `login_failed` reads `Login failed`,
and a detail line reads `date: 2026-10-18, removed: 3`. A file arrives named
`mtraums-uniform-2026-10-18.xlsx` for the day it was taken.

Beside each button is a quieter **or plain CSV** link for the same rows as UTF-8 text with a
byte-order mark and CRLF endings, for anything that reads reports by script.

**Light and dark.** The header's moon/sun button switches the whole interface, the choice
is remembered per computer, and it follows the operating system on the first visit. Colours
are custom properties resolved from `<html data-theme>`, so both themes are the same
components with different values — there is no second stylesheet to fall out of date.

**Fits the screen it is on.** Spacing, type size and the sidebar width are custom properties
too, so the layout is one system rather than six pages of one-off measurements.

- The kiosk is a `100dvh` shell: header, camera stage, controls and footer, with the stage
  taking the leftover height, so a standing student is never asked to scroll.
- The console keeps its sidebar and scrolls only its content column, which is why the topbar
  and navigation stay put while a 200-row table moves under them.
- Below 1100 px the rail narrows to icons; below 980 px it becomes a drawer opened from the
  header and the shell scrolls normally.
- Below 820 px every table stops being a table: a row turns into a card of label/value pairs,
  because six columns cannot be pinched into a phone without losing the data.

Checked at 1920, 1600, 1366, 980, 820 and 390 px in both themes, with no horizontal overflow
and no console errors at any of them.

**Settings → Engine health** reads `/api/diagnostics`: which weights were found, whether
each engine loaded, how many students still hold legacy face data, and a plain-language
recommendation when something is wrong.

## Enrollment, and re-enrollment after the engine change

Earlier builds used dlib/HOG. This build uses ArcFace cosine similarity, which is not
compatible with those vectors, so old enrollments cannot be reused.

Legacy rows are tagged `embedding_version = 'dlib_face_recognition'`, excluded from the
match gallery, and reported on the Settings page as *needs re-enrollment*. Nothing is
deleted: re-capturing the five poses for a student overwrites the old vectors and moves
them onto the new engine. A student who has not enrolled yet is not counted as needing
re-enrollment.

Enrollment requires exactly one clear face per capture, and stores five poses
(`center, left, right, up, down`) plus an optional accuracy sample. The combined template
is the L2-normalised mean of the pose vectors, so a student who turns their head a little
still matches.

## Uniform colours

The YOLO weight knows **categories, not colours**: it can say "that box is a shirt", but
not whether the shirt is the college's blue. So every box gets one extra HSV reading of
its own pixels, compared against a per-class rule. The rules were **measured from the
labelled dataset** (782 boxes) by `scripts/measure_uniform_palette.py`, not guessed, and
`scripts/check_uniform_rules.py` fails the build if any rule drifts below 85% acceptance
of its own class.

| Item | Expected | Why the rule is written that way | Acceptance on own class |
| --- | --- | --- | --- |
| `uniform_shirt` | **blue** | 99% of labelled shirts sit at hue 105-114 and are saturated | 98.6% |
| `uniform_pants` | **black** | trousers read black, dark grey or dark navy, so graded by brightness and against the same frame's shirt | 99.2% |
| `black_shoes` | **black** | same brightness test, looser — shoes are small and sit against a bright floor | 100.0% |
| `tie` | **red** | the tie sits at hue 167, the crimson end of the red family, so the band wraps 140-179 and 0-10; the box is sampled down its centre strip because the shirt behind it leaks in | 90.4% |
| `college_logo_badge` | **blue** | a lighter, sometimes azure blue than the shirt (hue 98-109), so the band starts 4 degrees lower; only saturation is used as the floor | 90.4% |
| `department_year_badge` | **yellow** | golden yellow at hue 20-30, which OpenCV's axis puts at the bottom of the yellow band | 90.4% |

Hue band boundaries were placed so that **every hue a rule accepts is named after the
colour the uniform is supposed to be**. An azure badge is called blue, a golden badge is
called yellow and a crimson tie is called red — the caption agrees with the expectation
instead of arguing with it. `app/uniform.py` documents each boundary.

Outcomes, stored per item in `uniform_records`:

- `present` — the item was found and the colour matches.
- `wrong_colour` — the item was found but the fabric is not regulation. The frame's
  overall status becomes `colour_violation`, and `failure_reason` keeps the sentence,
  e.g. `Uniform shirt is black, expected blue`.
- `not_detected` — the item was never seen.

A wrong colour outranks an incomplete frame in the overall verdict: non-regulation
clothing is the more actionable finding. Set `FRS_UNIFORM_COLOUR_CHECK=0` to grade items by
presence only.

### Worn, not merely in the room

Seeing a tie is not the same as a student wearing one. YOLO reports every garment in shot,
so a borrowed tie held up for the camera, or the spare uniform hanging on the wall behind a
shirtless student, used to complete the checklist. Every detection is now hung off the face
the pipeline matched:

| Item | What makes it *worn* |
| --- | --- |
| `uniform_shirt` | its centre is in the student's column and it starts at that neck — top no further than about one face-length below the chin, bottom reaching past it |
| `tie`, badges | the box lies on that shirt (55% of it inside the shirt box, slightly grown) |
| `uniform_pants` | it hangs under that shirt — starts at its hem, or hangs out past it — and shares its column |
| `black_shoes` | the same test against the trousers, so shoes held up at chest height fail |

Clothing that fails is put in `unworn`, drawn as a dashed grey box on the kiosk and captioned
`NOT WORN` on the evidence photo. It never enters `statuses`, coverage or the checklist, the
reason reads `in the room but not worn: Tie`, and that sentence is what goes into the stored
record, the CSV and the e-mail. Two shoe boxes are two feet, so a class already satisfied
reports only the box it accepted; a class nobody wears reports every box found.

The rules were checked against the labelled photos the same way the colour rules were:
`scripts/check_worn_rules.py` replays every labelled box behind the face the engine finds in
that photo and fails if it turns real students' own clothing into violations (currently 100%
of shirts, trousers, shoes, ties and badges on the anchored frames are still counted as worn).
When no face can be found at all — a photo taken from behind — the frame is graded from the
relationships between the garments alone, exactly as before.

## E-mail notifications

Each student whose record carries an address gets an e-mail queued when their attendance is
recorded — for a kiosk that checks uniforms, that is the moment their session closes and the
merged verdict exists, so the message always carries the full checklist rather than one frame.
**How often** that happens is a Delivery choice: *Once a day* (the default) mails a student from
their first visit only, so a second scan the same day is marked `repeat` and sends nothing;
*Every visit* queues one message per closed session, so a student who comes in for each period
is told about each one. Either way the outbox has a `UNIQUE(student_id, send_date, purpose)`
guard, so retries, restarts and double-clicks cannot produce a duplicate of a message that is
already queued or already sent.

**What the message contains** (plain text *and* a table-based HTML copy, so Gmail and
Outlook both render it):

| Block | Content |
| --- | --- |
| Header | College name from `FRS_EMAIL_ORGANISATION`, "Daily attendance and uniform record" |
| Verdict banner | *Uniform complete* / *Uniform incomplete* / *Wrong colour detected* / *Uniform not detected*, colour-coded |
| Details | Roll number, department, the time marked present shown in the reader's own time zone, recognition confidence |
| Uniform items | One row per required item: **Worn** / **Wrong colour** / **Not seen**, plus the fabric colour actually read ("blue, expected blue") |
| Framing | A note when only the upper body was in frame, so trousers and shoes could not be judged |
| Needs attention | The stored `failure_reason`, verbatim |
| Photo | The annotated scan, boxed and inlined, when evidence storage and the attach toggle are both on |
| Footer | Unmonitored-mailbox notice, the support address, and a line stating the face template never leaves the kiosk |

Subject: `[MTRAUMS] Attendance 2026-10-16 - Uniform incomplete`. The prefix, sender name
and organisation are all configurable.

### Turning it on

1. **Dashboard → Settings → Email (SMTP).** Type the mail server, port, username, the app
   password and the address students see, leave **Use STARTTLS (port 587)** ticked and press
   **Save Email Settings**. For Gmail: enable 2-Step Verification, create an **App Password**
   at <https://myaccount.google.com/apppasswords> and use that as the password — a normal
   Google password is refused. Outlook and Office365 work the same way on port 587; uncheck
   STARTTLS for an implicit-TLS relay on port 465. Nothing has to be restarted, and the
   settings belong to the database that is open, so switching files switches mailbox too.
   `.env` still works and is only the fallback: whatever is saved on this page wins.
2. **Send a test email** in the next block. This posts a fully laid-out example message to an
   address you type, without touching the queue, so the layout and the credentials can be
   checked before any student is mailed.
3. Tick **Send the e-mail automatically** under Delivery and choose **How often is a student
   mailed?** — *Once a day* or *Every visit* — then save. Until that box is ticked nothing is
   mailed, however the mail server is configured.

The password field shows `(unchanged)` when one is already stored: leave it blank to keep it,
type a new one to replace it. It is encrypted with the same key as the face templates, is
never sent back to the browser and never appears in a log or in the audit entry.

The Delivery block shows the queue counters, a **Send everything queued** button that drains
the outbox immediately whatever a retry was waiting for, and the
outbox with each message's status, attempt count and last error, with **Retry** on anything
that failed. On the Students page,
**Send today** (and the per-day **Send** on a student profile) re-renders that day from the
stored records and posts it immediately, even with the automatic switch off.

### When it stops sending

`scripts\check_email_setup.py` walks the path one step at a time — the settings saved in the
open database, DNS, the port, the TLS handshake, the advertised sign-in methods, the sign-in
itself — prints the first step that fails with the fix for it, and never prints the password.
Add `--to someone@example.com` to send one real message through the same code the queue uses.

```powershell
.\.venv\Scripts\python.exe scripts\check_email_setup.py
.\.venv\Scripts\python.exe scripts\check_email_setup.py --to you@example.com
.\.venv\Scripts\python.exe scripts\check_email_setup.py --json
```

Two refusals look alike on the wire and are handled differently:

* A server that **answers "no"** (`535 Username and Password not accepted`) is a wrong
  password. Retrying it is how an account gets locked, so every waiting message is marked
  `failed` at once; save the correct app password and press **Retry**.
* A server that **hangs up during the sign-in** is usually Google either revoking an app
  password — it does that by itself, and whenever two-step settings change — or throttling an
  account that signs in repeatedly. Each message spends one try and backs off, so a temporary
  refusal clears on its own and a permanent one becomes `failed` after `FRS_EMAIL_ATTEMPTS`
  tries. `connection unexpectedly closed` used to be reported here as an unreachable server,
  which left the whole queue at "0 tries" and told the operator nothing.

Gmail hands out nothing but a 16-letter app password, so the advice that comes with either
refusal says so when the saved password is a different length — a character dropped while
typing, or an ordinary account password — before anyone has to guess which of those it was.
Pasting the code exactly as Google shows it, in four groups of four with the spaces, is fine:
those spaces are removed before the password is sent, for Gmail only.

### How it is delivered

`app/mailer.py` keeps four rules:

- **Never on the scan path.** A scan writes one row into the `emails` outbox and returns; a
  single background thread drains it. A slow or unreachable mail server therefore adds no
  latency to a student's frame, and messages written while the server was down go out as
  soon as it is back.
- **Credentials are stored encrypted, never displayed.** The six editable values live in the
  `settings` table of the open database, the password as a Fernet token under the same key as
  the face templates. No endpoint returns it, no log line contains it, and the dashboard only
  ever sees `password_set` and where it came from. A machine with no saved settings falls back
  to `.env`.
- **One recipient per message**, taken from that student's own record. No list, no CC, no
  other student's data. Addresses are validated before use and every header value is
  flattened to one line, so a name like `Ada <ada@x.com>\r\nBcc: someone` cannot inject a
  header. Body text is HTML-escaped.
- **Failures are recorded, not swallowed.** A temporary error is retried with a doubling wait
  (5, 10, 20, 40 minutes) up to `FRS_EMAIL_ATTEMPTS`; a refused recipient or a login the server
  *answered* "no" to is marked `failed` at once, because repeating either only gets the account
  locked. A server that hangs up in the middle of the sign-in is treated as temporary — that is
  what a throttled or newly revoked app password looks like before it is fixed — so the message
  spends one try and waits. The error text stored beside the row has the password scrubbed out
  of it.

Outbox rows live in the same SQLite file as everything else, so a backup carries them.
`DELETE FROM emails` clears the history; the retention sweep does not touch them.

## Measured accuracy

**Face.** `scripts/verify_face_engine.py` measures the engine on the sample photos in
`samples/`:

- Self-similarity across crops and lighting changes of the same photo: **0.925** mean,
  which is why the same student matches reliably from a different frame.
- Different-identity pairs in the sample set scored **below 0.50**; same-identity pairs
  scored **0.53–0.75**. The default threshold of `0.50` sits in that gap.
- The margin is thin at the boundary (the closest different-identity pair scored 0.475),
  so **do not lower the threshold below 0.50** in a real attendance setting. Raise it
  toward 0.55–0.60 if you see wrong-student matches; lower it only if legitimate students
  are being rejected.
- A second candidate within `0.04` of the best one is reported as ambiguous instead of
  guessing.

**Uniform.** `scripts/evaluate_uniform.py` against the labeled validation split
(15 images, 69 instances — small, so read the trend rather than the decimals):

| Input size | mAP@50 | mAP@50-95 | Precision | Recall | YOLO time/frame |
| --- | --- | --- | --- | --- | --- |
| 640 px | 0.721 | 0.403 | 0.805 | 0.808 | 136 ms |
| 512 px | 0.729 | 0.390 | 0.827 | 0.790 | 85 ms |
| **416 px** (default) | **0.751** | **0.416** | 0.795 | 0.821 | **55 ms** |
| 320 px | 0.681 | 0.389 | 0.726 | 0.784 | 41 ms |

The uniform items are large objects, so the smaller input is both faster and slightly more
accurate; `FRS_UNIFORM_IMG_SIZE` defaults to the best row of that table. Per class, the
shirt and trousers are detected well (mAP@50 ≈ 0.6–0.7) while the small items — tie,
badges, shoes — are weaker (0.1–0.5). That is a dataset-size limit, not a code limit:
more labeled frames of ties and badges is the single highest-value improvement available.

A 60-epoch retrain with an augmented dataset was evaluated against the deployed weight and
lost on every metric (mAP@50 0.683 vs 0.751 at the same input size), so it was not
promoted; it is still in `models/uniform/candidates/` for comparison.

## Measured speed and how to tune it

Measured on a Core i5-8365U laptop, CPU only, with the browser loop running:

| Scene | Engine per frame | Box delay | Update rate |
| --- | --- | --- | --- |
| Empty room (face pass only) | 44 ms | ~57 ms | ~13 fps |
| Student in frame (face + uniform at 416 px) | 211 ms | ~267 ms | ~3.2 fps |
| Student in frame, uniform pass off | 67 ms | ~108 ms | ~7 fps |

Box delay stays flat as long as the session runs, because of the one-frame-in-flight rule.
If it ever grows, something is saturating the CPU — check for a training run, a browser
tab doing video work, or antivirus scanning `models\`.

Useful levers, in the order worth trying:

1. **Turn off live uniform checking** in the kiosk — biggest single saving when uniform
   compliance is not needed every second.
2. **`FRS_UNIFORM_IMG_SIZE=320`** — halves YOLO time again, but the measured mAP@50 falls
   to 0.681, so it is a real accuracy trade rather than a free speed win.
3. **`FRS_INFER_SIZE=512`** — faster face detection; keep `FRS_FACE_MIN_PX` at 64 or faces
   become too small to embed reliably.
4. Do not raise `FRS_FACE_SCORE` above 0.75 — YuNet starts missing legitimate faces.

## Configuration

Create a `.env` file in the project folder (see `.env.example`) or set real environment
variables before starting. Every value is optional. The three kiosk session timings, the
match threshold and the session length are also editable on the dashboard's Settings page,
and what is stored there wins over `.env` for the database that is open.

| Variable | Default | Effect |
| --- | --- | --- |
| `FRS_ADMIN_PASSWORD` | *(random)* | Password for the `admin` account created with an empty database. |
| `FACE_DB_PATH` | `data/databases/attendance.db` | Database file, overrides the active-database marker. |
| `FRS_UNIFORM_MODEL` | `uniform/uniform_best.pt` | Uniform weight used, relative to `models/`. |
| `FRS_FACE_MATCH` | `0.50` | Cosine similarity needed to accept a match (higher = stricter). |
| `FRS_FACE_MARGIN` | `0.04` | Gap below which two candidates are treated as ambiguous. |
| `FRS_FACE_SCORE` | `0.75` | Minimum YuNet detection confidence. |
| `FRS_FACE_MIN_PX` | `64` | Smallest face edge, in pixels, that will be embedded. |
| `FRS_FACE_MAX_FACES` | `8` | Cap on faces per frame. |
| `FRS_FACE_HUNT_MIN_PX` | `24` | Smallest face edge the far-field pass will still crop. |
| `FRS_FACE_HUNT_SCORE` | `0.60` | Detection confidence the enlarged crop has to reach. |
| `FRS_FACE_HUNT_TARGET` | `384` | Size the crop is enlarged to before the recogniser sees it. |
| `FRS_FACE_HUNT_CROP` | `4.0` | How much room is cut around the small box. |
| `FRS_FACE_HUNT_TILES` | `2` | Tile grid used when not even a seed box appeared (2 = 4 tiles). |
| `FRS_FACE_HUNT_RETRY_MS` | `120` | Wait after a hunt that found somebody, so their box stays on screen. |
| `FRS_FACE_HUNT_COOLDOWN_MS` | `700` | Wait after a hunt that found nobody, so an empty room stays cheap. |
| `FRS_FACE_HUNT_MARGIN` | `0.04` | Extra similarity a hunted face needs over the normal threshold. |
| `FRS_INFER_SIZE` | `768` | Longest working edge for the face pass. |
| `FRS_UNIFORM_CONF` | `0.40` | Minimum YOLO confidence for a uniform item. |
| `FRS_UNIFORM_IMG_SIZE` | `416` | YOLO input size. |
| `FRS_UNIFORM_COLOUR_CHECK` | `true` | Grade the fabric colour inside each box. |
| `FRS_KIOSK_SESSION_SECONDS` | `30` | Longest one student's uniform check may run. |
| `FRS_KIOSK_SESSION_HOLD_SECONDS` | `4` | How long the lock survives frames with nobody in them before the check closes with what it gathered. |
| `FRS_KIOSK_SESSION_RESET_SECONDS` | `3` | How long the finished card stays up before the kiosk looks for the next student. |
| `FRS_EVIDENCE_DAYS` | `30` | Recognition events older than this are pruned at startup. Evidence photos are kept until the dashboard deletes them. |
| `FRS_SMTP_HOST` | *(unset)* | Mail server. Only used when the Settings page stores nothing. |
| `FRS_SMTP_PORT` | `587` | 465 with `FRS_SMTP_SECURITY=ssl`, 25 or 587 with `starttls`. |
| `FRS_SMTP_SECURITY` | `starttls` | `starttls`, `ssl` or `none`. |
| `FRS_SMTP_USER` / `FRS_SMTP_PASSWORD` | *(unset)* | Mailbox and app password. Use an app password, never a normal one. |
| `FRS_EMAIL_FROM` | `FRS_SMTP_USER` | Address students see. |
| `FRS_EMAIL_FROM_NAME` | `MTRAUMS` | Display name on the `From:` line. |
| `FRS_EMAIL_SUBJECT_PREFIX` | `[MTRAUMS]` | Put in front of every subject. |
| `FRS_EMAIL_ORGANISATION` | `MTRAUMS` | Printed in the mail header and signature. Put your college name here. |
| `FRS_EMAIL_SUPPORT` | *(unset)* | Address students are told to write to. |
| `FRS_SMTP_TIMEOUT` | `20` | Seconds before a mail connection is given up on. |
| `FRS_EMAIL_ATTEMPTS` | `5` | Sends per message before the outbox marks it failed. |
| `FRS_EMAIL_FREQUENCY` | `daily` | `daily` mails a student once a day, `every_visit` one message per closed session. Only the default a fresh database starts with; the Delivery panel overrides it. |
| `FRS_SKIP_WARMUP` | *(off)* | Start without priming the models; used by the test suite. |

Model weights are downloaded by `scripts/download_models.py` and never rebuilt:
YuNet from the OpenCV Zoo, ArcFace `w600k_mbf` from the InsightFace model zoo.

## Project layout

```text
app/        the FastAPI application and the vision code
static/     kiosk, login and dashboard pages, app.js, styles.css
scripts/    operator tools — download, measure, verify, test, release
training/   how to retrain the uniform detector, and its run output
models/     model weights, grouped by what they do (see models/README.md)
datasets/   the labelled uniform dataset, its raw photos and the original export
samples/    face photos the scripts measure against
data/       everything the running system writes: databases, keys, backups, logs
tests/      pytest suite, fake engines on a temporary database
wheels/     optional offline install bundle, made by scripts/fetch_wheels.py
release/    the versioned no-source builds (scripts/build_release.py): MTRAUMS-1.0, 2.0 and
            2.1 side by side, vc-runtime-fix/ - the three Microsoft C++ DLLs for a
            laptop that has never had them - and MTRAUMS-2.0-dependencies.zip, the offline
            bundle of every wheel plus the embeddable Python
pytest.ini  keeps `pytest -q` inside tests/ (a release folder holds its own site-packages)
start.bat   set up and run the kiosk
test.bat    run every check
```

Inside `data/` and `models/`:

```text
models/face/          the two face weights
models/uniform/       the active uniform weight, plus candidates/ and legacy/
models/pretrained/    yolo11n.pt, the COCO backbone training starts from

data/databases/       every .db file, active_database.json, initial-admin-password.txt
data/evidence/        photos left by an older install; new ones are stored inside the .db
data/backups/         copies written by GET /api/data/backup (newest 20 kept)
data/archives/        dated .zip snapshots of retired record sets
data/keys/            attendance.key — the Fernet key for the biometric columns
data/logs/            setup.log — what pip downloaded and what failed

wheels/               optional: every dependency, so a laptop can install with no internet
```

## Architecture

```text
app/
  main.py         FastAPI routes, auth, sessions, WebSocket, attendance + uniform writes
  pipeline.py     one frame: decode, detect, align, embed, match, uniform check
  face_engine.py  YuNet detection, 5-point alignment, ArcFace ONNX session, matching
  uniform.py      YOLO wrapper, colour rules, per-class statuses, coverage
  evidence.py     annotated photos as encrypted BLOBs inside the database, and the
                  one-time move of the photos an older install left in data/evidence/
  kiosk_session.py  one student at a time: the lock, the cross-frame checklist, the box
                    each item keeps, what to ask for next, and what gets saved and sent
  database.py     SQLite schema, migrations, Fernet encryption of biometric columns
  mailer.py       daily attendance message, outbox queue, SMTP worker, HTML template
  security.py     PBKDF2-SHA256 password hashing, session tokens
  integrity.py    SHA-256 manifest of a release build, re-checked every start
  diagnostics.py  weight/engine/database health report and safe repairs
  config.py       every path and tunable, all read from the environment
static/
  index.html      kiosk          login.html   login
  dashboard.html  dashboard      app.js       camera, WebSocket, overlay drawing, pages
  styles.css      light and dark themes      logo.png   the MTRAUMS mark (header, favicon)
scripts/
  check_machine_spec.py   is this laptop strong enough, before anything is installed
  check_setup.py          what is installed and what is still missing
  download_models.py      fetch the face weights and the YOLO backbone
  fetch_wheels.py         save every dependency into wheels/ for an offline laptop
  build_release.py        make a compiled, no-source folder to hand out
  fix_msvc_runtime.py     carry the Microsoft C++ runtime into a release that lost it
  smoke_test.py           end-to-end run against the real engines
  verify_face_engine.py   landmark-ordering and similarity measurements
  evaluate_uniform.py     score uniform checkpoints, optionally promote one
  prepare_dataset.py      normalise a Roboflow export into datasets/uniform
  measure_uniform_palette.py  read the real colour of every labelled class
  check_uniform_rules.py  prove the shipped colour rules still fit the data
  check_worn_rules.py     prove the worn-clothing rules still fit real students
  check_email_setup.py    which step of the mail path fails: DNS, port, TLS or sign-in
training/
  train_uniform.py     produce a candidate without touching the active weight
  activate_model.py    promote a named checkpoint, archiving what it replaces
  MODEL_TRAINING_GUIDE.md, README.md, data.yaml.example
  runs/uniform/        training output (weights, curves, logs)
```

One request path: `POST /api/recognition/recognize` and `WS /ws/live` both end in
`Pipeline.analyze()`, so a frame is never interpreted two different ways. The kiosk writes
attendance; `mode=preview` does not.

Matching is a single matrix multiply: the gallery of decrypted, normalised embeddings is
cached for 3 seconds, so adding students does not slow the loop per frame.

## API reference

Public:

```text
GET  /                          kiosk page
GET  /login                     login page, with the database picker
GET  /api/status                engine availability and the active database name
GET  /api/data/databases/public database filenames only, for the login picker
POST /api/auth/login            sets the HttpOnly attendance_session cookie
WS   /ws/live?mode=kiosk        live frames: locks one student, returns the session verdict
```

`POST /api/auth/login` accepts `{username, password, database}`. `database` is optional;
when present it must be a bare name inside `data/databases/` (letters, numbers, hyphens,
underscores). The password is verified against that file through a read-only handle
**before** anything is switched, so a failed attempt leaves the active database — and its
audit log — untouched except for the `login_failed` entry recorded in the database that was
targeted.

`/api/recognition/recognize` and `/ws/live` are the attendance station and stay public for
the same reason the kiosk page is; they cannot read history or biometrics.

Authenticated (`attendance_session` cookie required):

```text
GET    /dashboard
GET    /api/diagnostics                weights, engines, legacy counts
POST   /api/diagnostics/repair         safe state repairs
GET    /api/auth/me                    username and active database
POST   /api/auth/logout
POST   /api/auth/change-password
GET    /api/students                   active students, no biometrics
POST   /api/students                   create
PUT    /api/students/{pk}              edit
DELETE /api/students/{pk}              archive
POST   /api/students/{pk}/restore
DELETE /api/students/{pk}/permanent    cascade delete, confirmation required
GET    /api/students/{pk}/profile      enrollment state, poses, history
POST   /api/students/{pk}/enroll       one pose per call
POST   /api/vision/preview             detection only, no writes
POST   /api/uniform/check              uniform-only analysis of one image
GET    /api/attendance                 today and history
DELETE /api/attendance/today           clear today's rows
GET    /api/export/attendance.xlsx     ?tz_offset=  - styled report (.csv for the same rows)
GET    /api/uniform-records
GET    /api/export/uniform.xlsx        ?tz_offset=  - report (.csv too)
DELETE /api/uniform/evidence           forget every stored photo (verdicts stay)
GET    /evidence/{name}                one annotated photo, decrypted from the database
GET    /api/audit                      the merged log: category, action, actor, q, since,
                                       until, tz_offset, limit, offset -> rows, total, facets
GET    /api/export/audit.xlsx          the same filters, as a report (up to 20 000 rows)
GET    /api/settings
PUT    /api/settings                   threshold, session minutes
PUT    /api/uniform/settings           live uniform, evidence storage
GET    /api/email                      resolved settings (no secrets) + outbox
PUT    /api/email/connection           mail server, port, STARTTLS, login, sender, password
PUT    /api/email/settings             automatic sending, evidence attachment
POST   /api/email/test                 send one laid-out example, bypassing the queue
POST   /api/email/send                 queue (and immediately drain) one student/day
POST   /api/email/outbox/{id}/retry    re-queue a failed message
POST   /api/email/flush                drain the queue now
GET    /api/data/databases             names, filenames and human-readable sizes
POST   /api/data/databases             create
POST   /api/data/databases/import      multipart `file`: add a database that arrived as a
                                       file, check it, and open it
POST   /api/data/databases/select      switch active database
POST   /api/data/databases/rename
GET    /api/data/databases/public      filenames only, for the sign-in picker
POST   /api/auth/databases             create and open one without signing in; returns the
                                       password it was created with
POST   /api/auth/databases/import      multipart `file`: add one without signing in; it stays
                                       closed until its own password verifies
GET    /api/data/backup                download the active database
```

Biometric columns (`embedding_json`, `enrollment_samples_json`, `accuracy_samples_json`)
are never returned by any endpoint.

## Data, encryption and backups

Any number of `.db` files can live side by side in `data/databases/`; each is a
self-contained installation with its own admins, students, attendance, uniform verdicts,
annotated photos, settings and audit log. They all share the one `data/keys/attendance.key`,
so a database copied to another machine needs that key too.

Everything a record is made of is encrypted at rest with that key: the face templates, the
SMTP password and - since this build - the uniform evidence photos, which are stored as a
BLOB in `evidence_images` next to the row that points at them. One `.db` file really is the
whole record, so a backup, a forwarded database and the import on the login page all carry
the pictures with them. Opening the database file shows ciphertext, not a face. A photo
taken on another laptop decrypts to nothing here, exactly as its face templates do, and is
simply treated as absent. Passwords are PBKDF2-SHA256 with 200,000 iterations; sessions are
hashed tokens in an HttpOnly cookie, and failed logins are rate limited to 8 per five
minutes.

The first run of an older installation lifts its loose `data/evidence/*.jpg` files into the
database it is opening and deletes each source file once the stored copy reads back byte for
byte. A file that belongs to a database nobody has opened yet is left where it is.

What is still in that folder afterwards is an extra frame from a visit whose record already
keeps one photo, or a photo of a database that has not been opened since; nothing can show
it. Open every database once and the folder can go.

The *Delete evidence now* button on the Uniform compliance page forgets every photo and
clears the column, and leaves the verdicts behind.

`GET /api/data/backup` produces a consistent copy while the server is running and keeps the
newest twenty files in `data/backups/`.

## Testing

```bat
test.bat
```

or piecewise:

```powershell
.\.venv\Scripts\python.exe -m pytest -q                      # 252 tests, fake engines, temp database
.\.venv\Scripts\python.exe scripts\smoke_test.py             # real weights, end to end
.\.venv\Scripts\python.exe scripts\check_uniform_rules.py    # colour rules vs the labelled dataset
.\.venv\Scripts\python.exe scripts\check_worn_rules.py       # worn-clothing rules vs the same data
.\.venv\Scripts\python.exe scripts\verify_face_engine.py samples\face_0.jpg samples\face_1.jpg
.\.venv\Scripts\python.exe scripts\evaluate_uniform.py --promote
```

The pytest suite covers auth and password policy, signing straight into a fresh database,
choosing a database at sign-in (a valid switch, a rejected switch that leaves the active
file alone, path-traversal names, and where the failed attempt is audited), anonymous
access being refused on management endpoints, student CRUD, the gallery's handling of
legacy and archived rows, matching (best, below threshold, ambiguous), the full analysis
state machine, enrollment including the legacy reset, uniform statuses, colour readings and
coverage, violations stored with their reason, evidence writing, exports, the WebSocket
contract - including the kiosk session fed two frames that have to accumulate into one
record - warm-up resilience, and the database migrations. `tests/test_kiosk_session.py`
covers the session state machine on its own: the lock ignoring a second face, checklist rows
that never fall back, the box each confirmed item keeps after the frame that found it has
gone, the prompt that asks for what is still missing, a colour read that has to repeat before
it counts, the walk-away and time-limit closes saving what was seen, and the cooldown before
the next student.
`tests/test_email.py` covers the
mailer on its own: address validation, HTML escaping, the header-injection guard, the
inline attachment, the once-a-day and every-visit choices, the back-off after a sign-in that is
cut off and the terminal failures, the saved SMTP
form (encrypted at rest, kept when the field is left blank, rejected before it is stored when
the server name or sender is nonsense), and the fact that no status report or stored error can
contain the SMTP password. Every delivery test
runs against a recorder, so the suite cannot reach a mail server even with `.env` filled
in.

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Boxes trail further and further behind the video | CPU saturation. Close other heavy programs, or turn off live uniform checking. The client itself will not queue more than one frame. |
| `recognition_available: false` | Weights missing — run `scripts\download_models.py`, or start with `start.bat`. |
| Every student shows *needs re-enrollment* | Their vectors are from the old dlib engine. Re-capture the five poses. |
| `model_unavailable` on the uniform page | `models/uniform/uniform_best.pt` missing or its class names do not match `UNIFORM_CLASSES`; `/api/diagnostics` says which. |
| A correctly dressed student is reported as a colour violation | Read the reason in the Uniform page. Bright sunlight and warm indoor light shift hue; if it is systematic, re-measure the palette with `scripts\measure_uniform_palette.py` and adjust the rule in `app/uniform.py`. |
| Login rejected | Pick the right database in the picker on `/login` — each file has its own password. The header badge and `/api/status` show which one is open. |
| No student receives an e-mail | Settings → Delivery has to be ticked *and* the SMTP form filled in (saved on this machine, or `FRS_SMTP_HOST` / `FRS_EMAIL_FROM` in `.env`). The panel says which of the two is missing. |
| Mail says "not detected" for items the student wore | The scan framed only the upper body, so trousers and shoes were never in the picture. The framing line in the message says so; step back for a full-body scan. |
| `NP_SUPPORTED_MODULES` / `torch._dynamo` ImportError | Windows Application Control is blocking `numpy\random\_sfc64.pyd`, which breaks torch's own import. Recognition and uniform detection still work; only the warm-up dummy pass is affected, and it is skipped with a warning. Reinstalling numpy, or allowing that file in the App Control policy, clears it. |
| Camera will not start | Permission for `http://127.0.0.1`, or another app holds the webcam. |
| Port already in use | `set PORT=8080 && start.bat`. |
| Boxes are mirrored relative to the person | Expected: the preview is a mirror, and the boxes follow it. Evidence images are not mirrored. |

The full recovery runbook, for when the developer is not available, is
[TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Limitations and security

- One person at a time at the kiosk; multiple faces are reported rather than guessed.
- Photos of a student on a phone can defeat a 2D face matcher. This build has no liveness
  check; if that matters, an IR camera or blink detection is the next step.
- Uniform accuracy is limited by the 6-class dataset (a few hundred frames). Small items
  such as badges and ties need more labeled examples.
- Colour grading needs a decent patch of fabric inside the box, so a tie worn behind an
  arm or shoes cut off by the frame read as `not_detected` rather than as colours.
- HTTP on localhost only — do not expose the port to a network.
- The encryption key and the databases must be protected by normal Windows account
  permissions; the key protects biometric columns, not the whole file.
- Attendance and uniform records are point-in-time snapshots; editing a student does not
  rewrite history.
