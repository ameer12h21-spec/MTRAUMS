# Troubleshooting and Recovery Runbook

This file is for running the project without the developer present. Work from the project
folder, and use the same Python executable (`.venv\Scripts\python.exe`) for installation,
diagnostics, tests and the server. `start.bat` uses port **8000**; the commands below
assume that port.

## Administrator credentials

Every `.db` file in `data\databases\` is a separate installation with its own administrator
account. The login page at `/login` starts with a **Database** picker for exactly this
reason: choose the file, then enter that file's password. Signing in makes the chosen
database active, and the dashboard header confirms which one is open.

**All previous records were retired on 2026-10-16.** The databases, evidence photos and
backups that existed then were zipped into `data\archives\records_20261016_123632.zip` and
removed from the live folder. The system now starts empty: the first time the server runs
against a name that does not exist yet, it creates the database, makes an `admin` account
with a random password and writes it to

```text
data\databases\initial-admin-password.txt
```

That password is an ordinary one. **Nothing forces a change at first sign-in** — change it
from Settings → Security whenever you like, then delete the text file. A new password must
be at least 10 characters and contain an uppercase letter and a digit. To provision a known
password instead, set `FRS_ADMIN_PASSWORD` before the database is first created.

This runbook deliberately prints no passwords. Read the one for the database you are about
to open straight from disk:

```powershell
dir data\databases\*initial-admin-password.txt
Get-Content data\databases\initial-admin-password.txt
```

The first database created on a computer owns `initial-admin-password.txt`. Every database
created after it gets a note named after itself — `term-2-initial-admin-password.txt` — so
starting a new file cannot destroy the password you still need for an old one.

Older databases keep whatever password was set for them. If it is unknown, see
**Forgotten the password** below; deleting the `.db` file (after a backup) is the last
resort, not the first move, because that file is the records themselves. Clear any test
students from the dashboard before the kiosk is used for a real cohort, and change the password from
Settings → Security before anyone else signs in.

Confirm what is actually on disk right now:

```powershell
Get-Content data\databases\active_database.json
Invoke-RestMethod http://127.0.0.1:8000/api/data/databases/public | ConvertTo-Json -Depth 4
dir data\databases\*.db
```

To recover an old cohort, extract `databases\*.db` out of the archive back into
`data\databases\`, pick it on `/login` and use the password from
`notes\initial-admin-password.txt` inside the same zip. The biometric columns are still
encrypted with `data\keys\attendance.key`, which was **not** deleted, so those databases
open on this computer.

### Forgotten the password

A database cannot be unlocked: there is no reset e-mail, no back door and no second
administrator. What you can do is stop being locked out of the *system* over one file, and
`/login` offers both ways to do that under the sign-in form, with nobody authenticated:

- **Create and open a new database** makes an empty one, opens it and prints the
  administrator password on the page (and in a note beside the files). The kiosk starts
  recording into it immediately; the locked file keeps every record it holds and is still
  listed in the picker.
- **Add a database from a file** puts an earlier `.db` — one still on this laptop, or
  forwarded to it — into the folder and selects it in the picker. It is *not* opened: the
  password set on the computer that made it has to verify on that page first, so nothing a
  stranger drops there can read or change anything.

Both refuse a name that is already taken, and a file that is not one of these databases is
rejected before it lands. `data\databases\` holds up to 40 databases; delete one you no
longer need if that limit is reached.

**Dashboard → Settings → Database management → Add an existing database** does the same job
without leaving the browser: choose a `.db` someone forwarded over WhatsApp, e-mail or a pen
drive and it is read, checked and opened, with its students, attendance, uniform records,
e-mail settings and administrator account. It never replaces a file that is already in the
folder — a second file that cleans to the same name is refused until you rename one of them —
and the name is taken from the file and cleaned of spaces, brackets and the sender's folders.
A refusal is informational: *"That file is not a database made by this system"* means it is a
renamed zip, a document or a download that stopped early; *"That database is damaged and could
not be read"* or *"fails its own check"* means the copy needs re-sending; *"That is a SQLite
file, but not a records database - it has no students table"* means it is somebody else's `.db`
entirely. After any of these nothing is written to `data\databases\`.

Opening a database from another laptop needs that laptop's `data\keys\attendance.key` beside
it: without the key the face templates in the copied file cannot be read, so the kiosk shows
every one of those students as "Not recognised" until they are re-enrolled. **Dashboard →
Settings → Engine health** names that case and counts the students instead of leaving you to
guess why nobody is matched. Signing in after adding or switching a database uses the
**password of the database now open**, not the one you were using before.

## Fast health check

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); import cv2, onnxruntime, numpy, ultralytics, cryptography, fastapi; print('core imports ok')"
Invoke-RestMethod http://127.0.0.1:8000/api/status | ConvertTo-Json -Depth 4
Invoke-RestMethod http://127.0.0.1:8000/api/diagnostics | ConvertTo-Json -Depth 6
```

`/api/status` needs no login. `/api/diagnostics` does, so call it from a browser that is
signed in to the dashboard.

Two scripts answer the same questions without a running server, and neither needs the
dependencies to be installed yet:

```powershell
.\.venv\Scripts\python.exe scripts\check_machine_spec.py   # RAM, cores, disk, OS, Python
.\.venv\Scripts\python.exe scripts\check_setup.py          # every package and weight, pass or miss
```

A healthy system reports:

```json
{
  "offline": true,
  "recognition_available": true,
  "uniform_available": true,
  "engines": { "face": "arcface_w600k_mbf", "uniform": "uniform_best.pt" }
}
```

`/api/diagnostics` lists each weight file with its size, whether the engine loaded, the
active database path, the encryption key path, how many students still hold legacy face
data, and plain-language recommendations. It never exposes passwords, biometric values or
session tokens.

For the mail queue, use the Email panel on the Settings page, or from a signed-in
browser session `GET /api/email`. It returns the host, port, security and from-address it
loaded, `username_set` / `password_set` booleans, where the password came from
(`password_source`: `stored`, `environment` or `none`), the queue counters and the outbox. The
SMTP password itself is never returned by any endpoint - the form posts a new one but reads
back only `(unchanged)`.

## Start the application

The normal way is to double-click **`start.bat`**, which creates the virtual environment,
installs dependencies, downloads the weights and starts the server. Manual equivalent:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

If the port is busy, `start.bat` tells you and stops. To move to another port:

```bat
set PORT=8080 && start.bat
```

Always open the browser on the same port the server is listening on.

## Symptom: `start.bat` on another laptop closes before it finishes installing

That used to be the single most common complaint. `start.bat` now retries, logs, and waits
for you, so if a window still disappears the reason is in `data\logs\setup.log`.

```text
[FAIL 101]  no Python 3.11-3.14 found on that laptop
[FAIL 102]  the project folder is read-only (a USB stick, or a zip still inside the .zip)
[FAIL 201]  that laptop is below the minimum specification - see README, "Which machines
            this runs on"; it will not be fixed by installing again
[FAIL 202]  the machine check could not read this Windows build; setup continued anyway
[FAIL 301]  installed, but something is still missing - the report names it
[FAIL 302]  the download could not be completed (network)
[FAIL 303]  the wheels folder does not contain this Python's packages (wrong version)
[FAIL 401]  model weights missing and no internet to fetch them
[FAIL 601]  the server started and then stopped - read the lines above it
```

Order to try, each one takes a minute:

```bat
:: 1. is the machine even suitable, and what is already installed?
set CHECK_ONLY=1 && start.bat

:: 2. same again, but force the offline bundle
set OFFLINE=1 && set CHECK_ONLY=1 && start.bat

:: 3. on a laptop with internet, make the bundle it needs (about 350 MB, once)
.\.venv\Scripts\python.exe scripts\fetch_wheels.py
```

Then copy `wheels\` **and** `models\` into the project on the quiet laptop and run step 2
again; nothing else touches the network. `wheels\FETCHED.txt` says which Python that bundle
was made for — if the target laptop has a different one, add
`--python-version 3.12` (or whatever it runs) to `fetch_wheels.py`.

Two other things that look like this and are not:

- Running `start.bat` from inside the ZIP preview window. Windows extracts to a temporary
  folder that vanishes. Extract the archive first, then run it.
- The Microsoft Store opening when Python is missing. Install from
  https://www.python.org/downloads/windows/ and tick "Add python.exe to PATH"; that is
  `[FAIL 101]`, not a project problem.

## Symptom: the compiled release will not start

A release built by `scripts\build_release.py` (see README, *Handing it out as a compiled
release*) has no source code and its own launcher, so its numbers are different:

```text
[FAIL 701]  the python\ subfolder is missing - the copy was incomplete
[FAIL 702]  plain build, and this laptop has no Python 3.11-3.14 to make .venv with
[FAIL 703]  .venv could not be created - the release folder must be writable
[FAIL 704]  the bundled wheels are not for this Python version
[FAIL 705]  the dependency download did not finish - run start.bat again
[FAIL 706]  the interpreter found is not the version this bytecode was compiled for
[FAIL 707]  model weights missing and nothing to download them with
[FAIL 708]  this copy was modified after it shipped - the changed files are listed above
[FAIL 709]  the kiosk stopped by itself - read the lines above and data\logs\setup.log
[FAIL 710]  this laptop is below the minimum specification
```

`[FAIL 708]` is the one that is meant to stay. `start.bat` in that folder compares every
shipped file against `MANIFEST.sha256` before it starts, and the application checks the same
list again inside `app\main.pyc` (exit code 70), so a copy whose code, pages or weights were
edited, replaced or deleted is stopped twice over. Nothing short of rebuilding from the source
tree clears it — restore the folder from the original copy, or ask whoever holds the source
for a fresh build. If the message names a file you did *not* touch, check the obvious first:
an antivirus that quarantined a `.pyc`, or a copy that was interrupted.

A release that will not start on a laptop with no internet is nearly always `[FAIL 706]` or
`[FAIL 707]`: either the build was made without `--with-runtime`, or `models\` was left out
when the folder was copied. Both are fixed on the machine that builds, not on the one
receiving it.

## Symptom: the uniform model says the C++ runtime is missing

The kiosk starts, faces are recognised, and `/api/status` shows `recognition_available: true`
with `uniform_available: false`. The error names `c10.dll`, or the console shows this during
warm-up:

```text
OSError: [WinError 126] The specified module could not be found.
Error loading "...\torch\lib\c10.dll" or one of its dependencies.
```

That is not a broken build. `torch` is compiled against the Microsoft Visual C++ 2015-2022
runtime, and a laptop that has never had a C++ program installed does not have it. Nothing in this
project can load the uniform model until those three DLLs are reachable, and the engine's own
status message now says which runtime is missing and where to get it instead of quoting `c10.dll`.

Two of the three are usually present already, which is what makes this confusing: the embeddable
Python ships `vcruntime140.dll` and `vcruntime140_1.dll` inside its own folder, and `msvcp140.dll`
is the one `c10.dll` also needs and nothing ships. So torch's "Microsoft Visual C++ Redistributable
is not installed" notice can appear on a machine that has two of its three DLLs, and dropping only
`msvcp140.dll` in is enough to fix it. The tools below copy all three, so it works either way.

Two ways to fix it on the laptop, neither needs administrator rights more than once:

```bat
:: 1 - the official redistributable (needs internet, one click)
::     https://aka.ms/vs/17/release/vc_redist.x64.exe

:: 2 - carry the DLLs into this build instead (no internet, no install)
::     copy the three files into the folder holding python.exe
.\python\python.exe scripts\fix_msvc_runtime.pyc
```

`scripts\fix_msvc_runtime.py` copies `vcruntime140.dll`, `vcruntime140_1.dll` and
`msvcp140.dll` from `C:\Windows\System32` next to the interpreter it is running under, because
Windows searches that folder before System32. On a laptop with no runtime anywhere, copy the
three DLLs from a working machine — `release\vc-runtime-fix\` in the source tree holds them
with a `fix-vc-runtime.bat` that drops them into `python\` and `python\Lib\site-packages\torch\lib\`.

Check it worked, then restart:

```bat
.\python\python.exe scripts\fix_msvc_runtime.pyc      :: ok, this machine already has the runtime
.\python\python.exe scripts\smoke_test.pyc            :: uniform line passes
```

Prevention, for the next build: `--with-runtime` already carries those DLLs inside `python\`,
and `start.bat` runs `fix_msvc_runtime.pyc` as part of step 3, so a build made on a machine
where torch runs works on a laptop where it never has. A release built on a machine with no
runtime prints `warning  this machine has no Microsoft C++ runtime to carry` — build it
somewhere else. `check_machine_spec.py` reports the same absence as a caution
(`[FAIL 710]` is not raised for it: face attendance still runs fine without the runtime).

## Error: a weight file is missing

`recognition_available` is false, or diagnostics shows `"ok": false` for `yunet` or
`arcface`, or the uniform page says `model_unavailable`.

```powershell
.\.venv\Scripts\python.exe scripts\download_models.py
dir models\face
dir models\uniform
```

Expected files:

```text
models\face\face_detection_yunet_2023mar.onnx              ~228 KB
models\face\face_embedding_arcface_w600k_mbf.onnx          ~13.6 MB
models\uniform\uniform_best.pt                              ~5.5 MB
models\pretrained\yolo11n.pt                                ~5.4 MB   (only needed to retrain)
```

If the download fails (no internet, proxy, blocked host), copy the files from another
installation into exactly those paths. Nothing else needs to change; the paths are fixed in
`app/config.py`. `models\uniform\uniform_best.pt` is never downloaded — it is trained here,
see `training\README.md`.

## Error: `Uniform model failed to load` or missing classes

The YOLO weight must contain all six class names the application expects:

```text
uniform_shirt  uniform_pants  black_shoes  tie  college_logo_badge  department_year_badge
```

Diagnostics prints which ones are absent. Either install the correct weight
(`FRS_UNIFORM_MODEL` selects an alternative file inside `models\`), or retrain against the
dataset with those exact class names — see `training\MODEL_TRAINING_GUIDE.md`. Face
attendance keeps working while the uniform model is unavailable.

## Symptom: the uniform check says the wrong thing about colours

Every box is graded twice: YOLO decides *what* it is, then one HSV reading decides *what
colour* it is. The expected colours are the college's — blue shirt, black trousers and
shoes, red tie, blue college badge, yellow department/year badge — and the accepted ranges
were measured from 782 labelled boxes rather than assumed.

```powershell
.\.venv\Scripts\python.exe scripts\measure_uniform_palette.py   # what the data actually looks like
.\.venv\Scripts\python.exe scripts\check_uniform_rules.py       # do the shipped rules still fit
```

`check_uniform_rules.py` fails if any rule accepts under 85% of its own class. If a
correctly dressed student keeps being flagged, read the reason shown on the Uniform
compliance page (and in the `Why` column of the exported report) and check it against those two
reports before touching `COLOUR_RULES` in `app\uniform.py`.

Bright sunlight and warm indoor light shift hue. If that is what you are seeing, either
tell students to stand further from the window, or set `FRS_UNIFORM_COLOUR_CHECK=0` to
grade items by presence only.

## Symptom: the uniform check counts clothing nobody is wearing

A detector names garments, it does not know who is wearing them. The kiosk therefore hangs
every box off the face it matched: the shirt has to start at that neck, the tie and badges
have to lie on that shirt, the trousers have to hang under it and the shoes under them. A tie
held up in a hand, a classmate's badge in a pocket-sized box across the room or a spare
uniform on a hanger is reported as **in the room but not worn**, drawn as a dashed grey box
with a `NOT WORN` caption on the evidence photo, and never completes the checklist.

```powershell
.\.venv\Scripts\python.exe scripts\check_worn_rules.py        # real students keep their own clothing
```

If that report says the rules are too tight — a properly dressed student losing items — raise
`FACE_PAD`, `CHIN_SLACK`, `SEAM_SLACK` or `MIN_CONTAINMENT` in `app\uniform.py` a little at a
time and re-run it. Loosening them to accept more is the wrong direction: it lets the hanger
back into the verdict.

Two known limits. A uniform hanging *directly* behind the student at the right height is
genuinely hard to separate from their own, and a photo with no detectable face (taken from
behind, or too small for YuNet) is graded from the relationships between the garments alone,
because there is no chin to hang them off.

## Symptom: the kiosk keeps a student standing there, or never says done

The card says *done* only when that student's session closes, and a session closes on one of
four events: every item confirmed, a wrong colour confirmed twice, the student leaving, or the
time limit. Nothing is written to the uniform record before then — an unfinished check has no
row, on purpose.

| What it does | Why, and what to change |
| --- | --- |
| Stays on `DETECTING UNIFORM OF <NAME>` with grey rows | The camera cannot see the rest of the body. The card asks them to step back when the framing is not full-body; if they already are, the item is genuinely missing or the detector is missing it (see the colour and worn sections above). |
| A student walks off and the card keeps following them for a few seconds | That is the hold, so a momentary blur or a turn does not cost the ticks already earned. Lower it if the next student inherits the previous checklist; raise it if a student who steps aside loses their progress. |
| Closes as `RECORDED` with items still unseen | The session hit its time limit. Raise it, or tell students to stand further back. |
| The next student waits an extra beat before being recognised | That is the finished card holding on screen. Shorten it. |

All three timings are on **Dashboard → Settings → Kiosk session** and apply to the next
student without a restart; `FRS_KIOSK_SESSION_SECONDS`, `FRS_KIOSK_SESSION_HOLD_SECONDS` and
`FRS_KIOSK_SESSION_RESET_SECONDS` in `.env` set the defaults for a database that has never
been saved from that form.

## Error: `No module named ...`

Uvicorn is running a Python that does not have the dependencies. The traceback shows the
path — use exactly that executable:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -c "import cv2, onnxruntime, ultralytics; print('vision ok')"
```

Nothing in this project compiles C++ at install time: OpenCV, ONNX Runtime, NumPy,
cryptography and Ultralytics all ship Windows wheels. If pip tries to build from source,
the Python version is too new for the available wheels — create the environment with
`py -3.12 -m venv .venv` instead.

## Error: several virtual environments exist

Only `.venv` should be present; the two broken environments left over from earlier Python
experiments (`.venv_broken_312`, `.venv_broken_314`) were deleted. Do not mix environments —
be explicit about which one you use, and note that `start.bat` always uses `.venv`:

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"
```

## Error: `NP_SUPPORTED_MODULES` / `torch._dynamo` ImportError

```text
ImportError: cannot import name 'NP_SUPPORTED_MODULES' from 'torch._dynamo.utils'
```

This is **not** a torch or torchvision bug. Windows Application Control is blocking
`numpy\random\_sfc64.pyd`, so `np.random` cannot be imported. Torch builds its
`NP_SUPPORTED_MODULES` tuple from `np.random` inside a `try: ... except ImportError: pass`,
the name silently never gets defined, and torchvision then fails to import it.

Confirm the diagnosis:

```powershell
.\.venv\Scripts\python.exe -c "import numpy; print(numpy.__version__); numpy.random.default_rng(1); print('numpy.random ok')"
```

`An Application Control policy has blocked this file` means the diagnosis is right.

Impact on this application: **none at runtime.** Face detection, ArcFace embedding, matching,
attendance and uniform detection all still work — the smoke test passes with this block in
place. Only torch's warm-up dummy pass touches torchvision, and `UniformDetector.warmup()`
catches the failure and logs `Uniform warm-up skipped` instead of propagating it, so start-up
and `POST /api/diagnostics/repair` keep working.

To clear it properly, either reinstall numpy so the extension is rewritten:

```powershell
.\.venv\Scripts\python.exe -m pip install --force-reinstall --no-cache-dir numpy
```

or allow the file in the machine's Application Control / Smart App Control policy. That
second option is a system setting outside this project folder and needs an administrator.

## Error: camera permission denied

1. Allow camera access for `http://127.0.0.1:8000` in the browser (the padlock / camera
   icon in the address bar).
2. Close other applications holding the webcam (Teams, Zoom, the Camera app).
3. Reload the page and press **Start camera** again.

Operating-system camera permissions cannot be repaired by the application. The page shows a
clear message instead of crashing.

## Symptom: the boxes lag further and further behind the video

The browser sends **one frame at a time** and waits for the engine to answer, so box delay
is bounded by a single round trip. Delay that keeps growing means the CPU cannot keep up
and frames are being dropped somewhere else. Work through this order:

1. Read the chip in the kiosk header: `N ms engine / M ms live`. Engine time is model work,
   live time is what the student actually experiences.
2. Look for CPU hogs — a YOLO training run in another window is the usual culprit on a
   laptop and can triple every timing.
3. Turn off **Check uniform while scanning**. Measured on a Core i5-8365U: 211 ms/frame with
   uniform at 416 px, 67 ms/frame without it.
4. Check that the models are warm: the first frames after startup are slow while ONNX
   Runtime and PyTorch prime themselves. `/api/status` stays correct either way.
5. Only then consider lowering `FRS_UNIFORM_IMG_SIZE` or `FRS_INFER_SIZE` in `.env`, and
   re-check accuracy with `scripts\evaluate_uniform.py` afterwards.

Reference numbers on a 2018 Core i5 laptop, CPU only:

| Scene | Engine | Box delay | Rate |
| --- | --- | --- | --- |
| Empty room | 44 ms | ~57 ms | ~13 fps |
| Student, face + uniform | 211 ms | ~267 ms | ~3 fps |
| Student, uniform off | 67 ms | ~108 ms | ~7 fps |

## Symptom: `/api/status` reports the engines unavailable

`recognition_available` or `uniform_available` false while nothing is actually broken was the
shape of one bug: `FRS_SKIP_WARMUP` read an *absent* environment variable as "on", so a normal
start never primed the models and only loaded them on the first enrollment or recognize call.
That is fixed — the switch now only means "skip" when it is really set — but if a status still
comes back false on a laptop:

```bat
:: is it simply still loading? the models take a few seconds after the server appears
curl http://127.0.0.1:8000/api/status

:: or is an environment on the machine setting the switch?
echo "%FRS_SKIP_WARMUP%"
```

Anything set there — a leftover from testing, or in `.env` — makes the first student of the day
wait for the weights to load. Clear it, restart, and the log line
`Engines ready: face=True uniform=True` confirms the models came up on their own. A genuine
failure says so in `face_error` / `uniform_error` instead; follow *Error: a weight file is
missing*, *Error: `Uniform model failed to load`*, or *the uniform model says the C++ runtime
is missing* for those.

## Symptom: recognition never matches

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/diagnostics | ConvertTo-Json -Depth 6
```

- `needs_reenrollment` above zero: those students hold vectors from the old dlib engine and
  are excluded from matching. Re-capture their five poses.
- `recognition_threshold` too high: the default is 0.50 cosine similarity. Different people
  measured below 0.50 and the same person 0.53–0.75, so raising it much above 0.60 starts
  rejecting legitimate students.
- The face must be at least 64 px on a side to be embedded from the normal pass, and
  reasonably sharp; the card reads "Image too blurry" when it is not.
- Confirm the active database is the one holding the students
  (`Get-Content data\databases\active_database.json`).

## Symptom: it stops detecting anybody more than a metre or two away

The camera on a typical laptop cannot cover a whole uniform from across the room, so a
far student can be invisible to the fast pass. The second, enlarged pass exists for exactly
this: it crops around any small box, scales it to `FRS_FACE_HUNT_TARGET` px, lifts contrast
and asks YuNet again, and when not even a seed box appeared it sweeps the frame in
overlapping tiles.

- The card title reads **"Not recognised"** with "You are too far from the camera to read
  you firmly. Step closer." underneath, and the voice says "Step closer to the camera".
  That is the designed answer, not a failure: the hunt found a face but it was too small to
  record attendance against.
- Nothing at all appears, even at the back of the room: raise `FRS_FACE_HUNT_TILES` to `3`
  (9 tiles) or lower `FRS_FACE_HUNT_SCORE` to `0.55`. Both cost time, so do it only if the
  room really needs it — a hunt pass is roughly 100 ms.
- Boxes flicker once a second for a student who is standing still: lower
  `FRS_FACE_HUNT_RETRY_MS` (default 120). An empty room should keep the longer
  `FRS_FACE_HUNT_COOLDOWN_MS` wait, or the search runs constantly for nobody.
- A far student matches *you* instead of themselves: distance weakens the embedding, and
  the hunt margin is deliberately strict (`FRS_FACE_HUNT_MARGIN`, default 0.04 on top of
  `FRS_FACE_MATCH`). Do not reduce it; move the kiosk closer or mark that student from the
  dashboard instead.
- Uniform items are missing while the face is fine: YOLO has no hunt pass. The card says
  which items are still needed and, when only the upper body was in frame, tells the
  student to step back. `coverage` on the record reads `upper_body` in that case, and those
  items are not counted as absent.

## Error: login returns 401

Admin passwords belong to the selected database, not to the installation. Pick the right
file in the **Database** dropdown on `/login` first — see
[Administrator credentials](#administrator-credentials).

```powershell
Get-Content data\databases\active_database.json
Invoke-RestMethod http://127.0.0.1:8000/api/data/databases/public | ConvertTo-Json -Depth 4
```

A wrong password never switches the active database: the server verifies against the chosen
file through a separate read-only handle and only switches once the password checks out. The
failed attempt is written to the audit log **of the database that was targeted**, so
`GET /api/audit` on that database shows who tried to open it.

Eight failed attempts for one username within five minutes returns 429; wait it out rather
than retrying.

If the password is genuinely lost, reset it. This replaces the password only — students,
attendance and audit history are untouched:

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; from app.security import hash_password; c=sqlite3.connect(r'data\databases\attendance.db'); c.execute('UPDATE admins SET password_hash=?', (hash_password('Temp-Usable-2026'),)); c.commit(); print('reset')"
```

Point the path at whichever `.db` file you need to get into. If the account you are resetting
is not `admin`, add `WHERE username='the-real-name'` instead.

## Error: dashboard redirects to login

The session cookie expired, the server restarted, or the active database changed. Log in
again and confirm the browser URL and the server port match exactly.

## Error: an evidence photo will not open

`/evidence/<name>.jpg` is authenticated, because it shows a student's face. It only opens in
a browser that is signed in to the dashboard; a saved link shared with someone else returns
"Authentication required". The picture itself lives inside the `.db` file, encrypted, so a
photo that was taken on another laptop has no readable copy here and shows as missing - the
same thing happens after **Delete evidence now** on the Uniform compliance page, which clears
the photos and leaves the verdicts.

## Symptom: no e-mail reaches a student

The quickest way through this is the diagnostic: it walks the path one step at a time —
the saved settings, DNS, the port, STARTTLS, the sign-in — names the step that fails and
says what to do about it. It reads the settings out of the open database and never prints
the password; only `--to` sends anything, and then exactly one message.

```powershell
.\.venv\Scripts\python.exe scripts\check_email_setup.py
.\.venv\Scripts\python.exe scripts\check_email_setup.py --to you@example.com   # one real test
```

Work down this list; each step says what it rules out.

1. **Is the switch on?** Dashboard → Settings → Delivery. The panel reports
   `enabled` and `configured` separately, and prints the reason under the counters. Both
   have to be true: the SMTP form set up the transport, the tick turns sending on. Under the
   tick, **How often is a student mailed?** chooses *Once a day* (a repeat scan sends nothing)
   or *Every visit* (each closed session has its own message).
2. **Is the mail server saved?** Settings → Email (SMTP) shows the host, port, login and
   sender in use. If the host is empty, type it in and press **Save Email Settings** — no
   restart is needed. Those values are stored in the open database; `.env` is only the
   fallback for a machine that has saved nothing, and it is read once at start-up, so after
   editing it stop `start.bat` with Ctrl+C and start it again (the file must be `.env` in the
   project folder, not `.env.example`, and the lines must not start with `#`).
3. **Does the student have an address?** The Students page shows it, or *not set*. A student
   without one is skipped with `no_valid_address` and no row is written. Only one plain
   address per student is accepted — lists and `Name <a@b>` forms are refused rather than
   guessed.
4. **Was the message queued at all?** The outbox on the same card lists every message with
   its status. `queued` means it is waiting, `sent` means the mail server took it, `failed`
   means it gave up and `last_error` says why. A student scanned before the switch was
   turned on has no row; use **Send today** on the Students page to create one.
5. **Check the spam folder** before believing the mail was never sent. A relay that rewrites
   the sender, or a from-address that does not match the login, is the usual cause.

| `last_error` says | Meaning and fix |
| --- | --- |
| `the mail server or sender address is not set` | Nothing was saved on the SMTP form and `.env` has no fallback. Fill in the form and save. |
| `connection refused` / `timed out` | Wrong host or port, or the network blocks outbound 587/465. Uncheck **Use STARTTLS** and try port 465, which some networks allow when 587 is blocked. |
| `The mail server did not offer STARTTLS` | The port speaks TLS immediately. Uncheck **Use STARTTLS** and save with port 465. |
| `login rejected` | Wrong password. Gmail and Office365 refuse a normal account password — create an **app password** and type it into the form. The college mail administrator may also have to enable SMTP auth for the mailbox. Every waiting message is marked `failed` at once rather than retried, because repeating a bad password is how an account gets locked; save the corrected password, then **Retry** them from the outbox. |
| `login interrupted: The mail server accepted the connection … and then closed it while signing in` | The server is reachable and TLS worked — it hung up on the password. Gmail does this when an app password has been **revoked** (Google revokes them by itself, and whenever two-step settings change), and also when it is throttling an account that signs in repeatedly. When the saved password is not the 16 letters Gmail issues, the message says so and gives its length — that is a mistyped or partial paste, or an ordinary account password, and no amount of waiting fixes it. Pasting Google's code as four groups of four **with** the spaces is fine, they are removed before sending; ask for a new one at myaccount.google.com/apppasswords and use the copy button rather than selecting by hand. Make a fresh app password and save it; if the password is already fresh, wait ten minutes and press **Send everything queued**. Each message spends one try and backs off, so a temporary refusal clears itself and a permanent one ends up `failed` after `FRS_EMAIL_ATTEMPTS` tries instead of sitting at "queued, 0 tries" forever. |
| `refused: … user unknown` | The student's address is bad. Correct it on the Students page, then **Retry**. |
| `Mail server unreachable` in the log, attempts still 0 | The drain never got to try, so no attempt was spent. It retries by itself within a minute. |

Retries double their wait each time — 5, 10, 20, 40 minutes — up to `FRS_EMAIL_ATTEMPTS`,
then the row is marked `failed`. **Send everything queued** drains whatever is waiting in the
outbox right now, back-off and all, which is the button to press right after saving a
corrected mail server. The background worker is gentler: it only attempts messages whose wait
has expired, and a manual drain that finds nothing due says `Nothing sent (waiting): the next
attempt is at 22:41` rather than pretending to have tried.

A message is never duplicated: `emails` has a unique index on `(student_id, send_date,
purpose)`, so a restart mid-drain, a repeat scan or an impatient double-click all resolve to
the same row. What counts as "the same message" is the Delivery choice — *Once a day* keeps one
row per student per day, *Every visit* stamps the time of each closed session into the purpose,
so each visit gets its own row and its own send.

To clear the history (for example before handing the machine to another department):

```powershell
.\.venv\Scripts\python.exe -c "import sqlite3; d=sqlite3.connect('data\databases\attendance.db'); print(d.execute('DELETE FROM emails').rowcount); d.commit()"
```

## Error: encrypted data cannot be read

The database and `data\keys\attendance.key` must come from the same installation state.
Restore them together:

```text
data\databases\<active-database>.db
data\keys\attendance.key
data\databases\active_database.json
```

Never generate a new key and expect old biometric data to decrypt. A key that was genuinely
lost cannot be recovered; students must be re-enrolled. Repairing refuses to continue while a
non-empty database is present without its key, precisely so that this cannot happen silently.

## Error: old UI behaviour is visible

Hard-refresh the page. `index.html`, `login.html` and `dashboard.html` reference
`app.js` and `styles.css` with a `?v=` stamp that is bumped whenever the frontend changes,
so a stale copy is usually just browser cache.

## What `POST /api/diagnostics/repair` does

Sign in through the dashboard first, then call it from the same browser session. It can:

- recreate the `data` folder tree (`databases`, `evidence`, `backups`, `archives`, `keys`)
  and the `models` folders,
- recreate the active-database marker,
- re-run schema creation, migrations and default settings,
- collapse duplicate uniform rows that predate the one-per-day index,
- report missing weights and which engine failed.

It will not: reset a password, delete students or attendance, overwrite biometric data,
replace a missing encryption key, or download a missing weight without internet access.

## Safe recovery order

1. Stop duplicate server processes (only one server should hold the database).
2. Confirm the executable: `.\.venv\Scripts\python.exe -c "import sys; print(sys.executable)"`.
3. Run `/api/status` and `/api/diagnostics`.
4. Fix exactly what diagnostics reports — weights, then packages, then settings.
5. Restart the server and watch the startup log for `Engines ready: face=True uniform=True`.
6. Test the kiosk page, then login and one enrollment.
7. Back up the database **and** `data\keys\attendance.key` before anything destructive.

## Final verification

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\smoke_test.py
.\.venv\Scripts\python.exe scripts\check_uniform_rules.py
```

Or run `test.bat`, which does the first two and prints a pass/fail line per check. The
system is healthy when the 252 unit tests pass, every smoke-test line reads `PASS` —
including `same photo matches`, `bounding box returned`, `graded boxes carry a colour
verdict` and `live websocket streams boxes` — and the rules checker reports PASS with every
class at or above 85%.

## What belongs in the project folder

```text
start.bat  test.bat             launchers
README.md  TROUBLESHOOTING.md    documentation
requirements.txt  .env.example   dependencies and tunables
app/        static/              application code and browser UI
scripts/    tests/               operator tools and the pytest suite
training/                        retraining guide, scripts, and runs/uniform/ output
datasets/                        uniform/ labelled split, raw_photos/, the original export zip
models/     samples/             weights grouped by job; face photos used by the scripts
data/                            databases, evidence, backups, archives, keys, logs
wheels/                          optional offline dependency bundle (scripts/fetch_wheels.py)
release/                         optional compiled build (scripts/build_release.py)
.venv/                           the only virtual environment
```

`wheels\` and `release\` are the two big optional folders. Neither is needed to run the
kiosk here: `wheels\` exists so a laptop with no internet can install, and `release\` holds
the copies that go out to other people. Both are safe to delete and rebuild —
see README → *Moving it to another laptop* and *Handing it out as a compiled release*.

See README → [Project layout](README.md#project-layout) for what lives where and why, and
`models\README.md` for the weights.

Regenerated automatically and safe to delete at any time: `__pycache__\`, `.pytest_cache\`,
`data\backups\*`, and the `-wal` / `-shm` files next to an open database
(delete those only while the server is stopped). `data\evidence\*` is a different case: new
photos go inside the `.db`, so that folder only holds what an older version left there. The
first run of each database moves the photos its own records point at into itself and deletes
each source file once the stored copy reads back. What remains is extra frames from those
same visits, which no record points at and no page can show, plus photos belonging to a
database that has not been opened since. Once every database in `data\databases\` has been
opened on this machine, the rest of that folder can be deleted.

**Tests never touch this folder's records.** Both suites set `FACE_DB_PATH` to a throw-away
database, `remember_database()` refuses to rewrite `data\databases\active_database.json`
while that override is in force, the one-time password file is written beside the database it
was created for, and `scripts\smoke_test.py` redirects evidence and downloaded backups into
its own scratch folder. So `test.bat` can run against a live installation without changing
the active database, the credentials, the evidence set or the backup folder.

Removed as unwanted over the life of this folder: the two broken virtual environments
(`.venv_broken_312` and `.venv_broken_314`), all `__pycache__` and `.pytest_cache` folders, a
stale `tests\test.db`, test evidence images, and the empty root `runs\` tree — training
output now lives under `training\runs\`. Also removed: the unreferenced
`legacy\dlib_recognition.py` (the dlib engine it belonged to was replaced by ArcFace, and the
`dlib_face_recognition` version tag that marks old rows lives in `app/config.py`), and
byte-identical duplicate copies of the uniform weights — each distinct checkpoint now exists
once, under a name that says which one is active.
