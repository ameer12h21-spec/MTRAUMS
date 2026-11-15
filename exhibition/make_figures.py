"""Draws the two proposal figures for the exhibition document.

    .venv\\Scripts\\python.exe exhibition\\make_figures.py

Writes exhibition/figures/fig1_methodology.png and fig2_architecture.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"

INK = "#1F3864"
EDGE = "#2E75B6"
FILL_BLUE = "#DEEAF6"
FILL_GREEN = "#E2EFDA"
FILL_GREY = "#F2F2F2"
FILL_GOLD = "#FFF2CC"


def canvas(width: float, height: float):
    fig, ax = plt.subplots(figsize=(width, height), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig, ax


def box(ax, x, y, w, h, title, detail="", fill=FILL_BLUE, edge=EDGE,
        title_size=9.2, detail_size=7.4, title_colour=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=1.6",
                                linewidth=1.1, edgecolor=edge, facecolor=fill, zorder=2))
    if detail:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_colour, zorder=3)
        ax.text(x + w / 2, y + h * 0.28, detail, ha="center", va="center",
                fontsize=detail_size, color="#333333", zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_colour, zorder=3)


def arrow(ax, start, end, colour=EDGE, style="-|>", width=1.3, connection=None, label=None,
          label_offset=(0, 0), label_size=7.0):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=11,
                                 linewidth=width, color=colour, zorder=1,
                                 connectionstyle=connection or "arc3,rad=0",
                                 shrinkA=0, shrinkB=0))
    if label:
        mid = ((start[0] + end[0]) / 2 + label_offset[0], (start[1] + end[1]) / 2 + label_offset[1])
        ax.text(mid[0], mid[1], label, ha="center", va="center", fontsize=label_size,
                color=colour, style="italic", zorder=4,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none"})


def fig1() -> Path:
    fig, ax = canvas(7.4, 5.6)
    stages = [
        ("1.  Literature review and requirement analysis",
         "attendance and dress-code gaps  ·  CPU-only, offline, privacy-first constraints"),
        ("2.  Uniform dataset preparation",
         "photograph and label six classes  ·  train/validation split  ·  measure the real colour palette"),
        ("3.  Model preparation and selection",
         "YuNet + ArcFace (ONNX)  ·  fine-tune YOLO11n  ·  keep the candidate that wins on every metric"),
        ("4.  System development",
         "FastAPI kiosk and dashboard  ·  five-pose enrolment  ·  live overlay  ·  SQLite records"),
        ("5.  Security and packaging",
         "Fernet at rest  ·  PBKDF2 passwords  ·  compiled bytecode  ·  MANIFEST seal  ·  offline installer"),
        ("6.  Testing and evaluation",
         "293 automated tests  ·  end-to-end smoke run  ·  accuracy, colour rules and latency measured"),
        ("7.  Reporting, exhibition and deployment",
         "compare with Table 1 targets  ·  final report, poster and live kiosk demonstration"),
    ]
    top, height, gap = 95.0, 10.4, 3.4
    left, width = 3.0, 78.0
    fills = [FILL_GREY, FILL_BLUE, FILL_BLUE, FILL_BLUE, FILL_GOLD, FILL_GREEN, FILL_GREEN]
    centres = []
    for i, (title, detail) in enumerate(stages):
        y = top - (i + 1) * height - i * gap
        box(ax, left, y, width, height, title, detail, fill=fills[i])
        centres.append((left + width / 2, y, y + height))
    for i in range(len(stages) - 1):
        arrow(ax, (centres[i][0], centres[i][1]), (centres[i + 1][0], centres[i + 1][2]))

    # Feedback: a missed target sends the work back to the models and the build.
    x = left + width + 3.0
    arrow(ax, (left + width, centres[5][1] + height / 2), (x, centres[5][1] + height / 2),
          colour="#C00000", style="-")
    arrow(ax, (x, centres[5][1] + height / 2), (x, centres[2][1] + height / 2),
          colour="#C00000", style="-")
    arrow(ax, (x, centres[2][1] + height / 2), (left + width, centres[2][1] + height / 2),
          colour="#C00000")
    ax.text(x + 7.5, (centres[5][1] + centres[2][1]) / 2 + height / 2,
            "retrain or tune\nif a target\nis missed", ha="center", va="center",
            fontsize=6.6, color="#C00000", style="italic")

    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "fig1_methodology.png"
    fig.savefig(target, facecolor="white")
    plt.close(fig)
    return target


def fig2() -> Path:
    fig, ax = canvas(7.6, 6.1)

    box(ax, 3, 90, 42, 8.5, "Camera / uploaded photograph",
        "laptop webcam or student photo", fill=FILL_GREY)
    box(ax, 55, 90, 42, 8.5, "Kiosk browser (single-page app)",
        "live overlay over WebSocket · one frame in flight", fill=FILL_GREY)
    arrow(ax, (45, 94.2), (55, 94.2))

    box(ax, 3, 76.5, 94, 9.0, "FastAPI + Uvicorn application server",
        "bound to 127.0.0.1 only · session cookies · login rate limit · audit log on every action",
        fill=FILL_GOLD)
    arrow(ax, (80, 90), (80, 85.5))
    arrow(ax, (62, 85.5), (62, 90))
    ax.text(60.5, 87.8, "live boxes + verdict", ha="right", va="center", fontsize=6.6,
            color=EDGE, style="italic")

    box(ax, 3, 51.5, 45, 21.0, "", "", fill=FILL_BLUE)
    ax.text(25.5, 69.0, "Face recognition pipeline", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=INK)
    for i, line in enumerate([
        "YuNet detector → face box + 5 landmarks",
        "ArcFace w600k_mbf → 512-d embedding",
        "cosine match against the enrolled gallery",
        "threshold 0.50 · ambiguity margin 0.04",
        "five-pose enrolment per student",
    ]):
        ax.text(5.2, 65.0 - i * 2.8, line, ha="left", va="center", fontsize=7.2, color="#333333")

    box(ax, 52, 51.5, 45, 21.0, "", "", fill=FILL_BLUE)
    ax.text(74.5, 69.0, "Uniform compliance pipeline", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=INK)
    for i, line in enumerate([
        "YOLO11n (fine-tuned) at 416 px",
        "six classes: shirt, trousers, shoes, tie,",
        "college badge, department/year badge",
        "anchor to the face → worn items only",
        "HSV colour grading vs measured palette",
    ]):
        ax.text(54.2, 65.0 - i * 2.8, line, ha="left", va="center", fontsize=7.2, color="#333333")

    arrow(ax, (25.5, 76.5), (25.5, 72.5))
    arrow(ax, (74.5, 76.5), (74.5, 72.5))

    box(ax, 3, 39.5, 94, 8.5, "Decision and recording",
        "identity confirmed → attendance marked once per day · uniform verdict per garment · annotated evidence photo",
        fill=FILL_GREEN)
    arrow(ax, (25.5, 51.5), (25.5, 48.0))
    arrow(ax, (74.5, 51.5), (74.5, 48.0))

    box(ax, 3, 23.5, 94, 12.0, "", "", fill=FILL_GOLD)
    ax.text(50, 32.5, "SQLite database (WAL) — single local file, nothing leaves the machine",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=INK)
    ax.text(50, 27.6,
            "students · face embeddings (Fernet) · attendance · uniform records · evidence photos (Fernet)\n"
            "settings · audit log · multiple selectable databases · encrypted backup download",
            ha="center", va="center", fontsize=7.2, color="#333333")
    arrow(ax, (50, 39.5), (50, 35.5))

    outputs = [
        (3, "Operator dashboard", "gallery, logs, diagnostics,\nuniform settings, reports"),
        (35.5, "Exports and e-mail", "styled spreadsheets · one\nplain-language mail per student"),
        (68, "Evidence and audit", "decrypted annotated photo ·\nsearchable, filterable activity log"),
    ]
    for x, title, detail in outputs:
        box(ax, x, 5.5, 29, 13.0, "", "", fill=FILL_GREY)
        ax.text(x + 14.5, 15.0, title, ha="center", va="center", fontsize=8.6,
                fontweight="bold", color=INK)
        ax.text(x + 14.5, 10.0, detail, ha="center", va="center", fontsize=7.0, color="#333333")
        arrow(ax, (x + 14.5, 23.5), (x + 14.5, 18.5))

    target = OUT / "fig2_architecture.png"
    fig.savefig(target, facecolor="white")
    plt.close(fig)
    return target


if __name__ == "__main__":
    for path in (fig1(), fig2()):
        print(f"wrote {path}  {path.stat().st_size / 1024:.0f} KB")