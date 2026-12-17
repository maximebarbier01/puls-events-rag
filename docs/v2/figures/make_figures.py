"""
Figures du rapport de conduite de projet (docs/v2/rapport_conduite_projet.md).

Dépendance hors projet (pas dans pyproject) : matplotlib.
    python -m venv /tmp/rapport && /tmp/rapport/bin/pip install matplotlib
    /tmp/rapport/bin/python docs/v2/figures/make_figures.py
"""

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parent
TEAL, GREY, ORANGE, INK = "#0f766e", "#94a3b8", "#c2410c", "#1e293b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def box(ax, x, y, w, h, text, color=TEAL, filled=True):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            facecolor=color if filled else "white",
            edgecolor=color,
            linewidth=1.5,
        )
    )
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        color="white" if filled else INK,
        fontsize=9,
        wrap=True,
    )


def arrow(ax, x1, y1, x2, y2, label=""):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2)
    )
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.12, label, ha="center", fontsize=8, color=INK)


def flux_v1() -> None:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    steps = [
        (0.1, "Open Agenda\n(API OpenDataSoft)"),
        (2.1, "Nettoyage\n(scripts 00-01)"),
        (4.1, "Découpage\n+ MiniLM (script 02)"),
        (6.1, "Index FAISS\n(reconstruction\nmanuelle)"),
    ]
    for x, t in steps:
        box(ax, x, 2.0, 1.7, 0.9, t)
    for (x, _), (nx, _) in zip(steps, steps[1:]):
        arrow(ax, x + 1.7, 2.45, nx, 2.45)
    box(ax, 0.1, 0.3, 1.7, 0.9, "Question", color=GREY, filled=False)
    box(ax, 2.6, 0.3, 2.2, 0.9, "Recherche top-10\n+ filtre ville\n(pas de date)", color=ORANGE)
    box(ax, 5.6, 0.3, 1.7, 0.9, "Mistral small\n(sans date du jour)", color=ORANGE)
    box(ax, 8.1, 0.3, 1.8, 0.9, "Réponse + sources\nAPI FastAPI (local)", color=GREY, filled=False)
    arrow(ax, 1.8, 0.75, 2.6, 0.75)
    arrow(ax, 6.95, 2.0, 3.7, 1.2)
    arrow(ax, 4.8, 0.75, 5.6, 0.75, "contexte")
    arrow(ax, 7.3, 0.75, 8.1, 0.75)
    ax.set_title("Flux de la v1 : en orange, les étapes à l'origine des écarts", fontsize=11)
    fig.savefig(OUT / "flux_v1.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def architecture_v2() -> None:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch((0.05, 3.0), 9.9, 1.5, boxstyle="round,pad=0.02", fc="#f1f5f9", ec=GREY)
    )
    ax.text(0.2, 4.3, "GitHub Actions — chaque nuit (gratuit)", fontsize=9, color=INK)
    for x, t in [
        (0.3, "Open Agenda\nGrand Est, à venir"),
        (3.3, "Nettoyage + découpage\n+ MiniLM → FAISS"),
        (6.6, "Release « demo-index »\nindex + manifeste sha256"),
    ]:
        box(ax, x, 3.15, 2.6, 0.9, t)
    arrow(ax, 2.9, 3.6, 3.3, 3.6)
    arrow(ax, 5.9, 3.6, 6.6, 3.6)

    ax.add_patch(
        FancyBboxPatch((0.05, 0.05), 9.9, 2.7, boxstyle="round,pad=0.02", fc="#f0fdfa", ec=TEAL)
    )
    ax.text(0.2, 2.55, "Streamlit Community Cloud — démo publique (gratuit)", fontsize=9, color=INK)
    box(ax, 7.4, 1.45, 2.4, 0.8, "Index FAISS\n(téléchargé, vérifié)")
    arrow(ax, 7.9, 3.15, 8.6, 2.25, "toutes les 6 h")
    flow = [
        (0.2, "Question\n(≤ 300 car.)", GREY),
        (1.65, "Limites d'usage\n(20/h/IP, 300/j)", TEAL),
        (3.1, "Ville + période\n(+ date du jour)", TEAL),
        (4.55, "Recherche\nfiltrée top-10", TEAL),
        (6.0, "Mistral small\nrefus-net-2", TEAL),
    ]
    for x, t, c in flow:
        box(ax, x, 0.25, 1.3, 0.9, t, color=c, filled=c != GREY)
    for (x, _, _), (nx, _, _) in zip(flow, flow[1:]):
        arrow(ax, x + 1.3, 0.7, nx, 0.7)
    arrow(ax, 8.0, 1.45, 5.2, 1.15)
    box(
        ax, 7.6, 0.25, 2.2, 0.9, "Réponse + sources\nmentions IA, licence,\nvie privée", GREY, False
    )
    arrow(ax, 7.3, 0.7, 7.6, 0.7)
    ax.set_title("Architecture cible (v2) : même chaîne pour l'évaluation et la démo", fontsize=11)
    fig.savefig(OUT / "architecture_v2.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def gantt() -> None:
    phases = [
        ("0. Cadrage", date(2026, 12, 4), date(2026, 12, 4), TEAL),
        ("1. Filtre temporel", date(2026, 12, 4), date(2026, 12, 4), TEAL),
        ("1 bis. Générateur", date(2026, 12, 4), date(2026, 12, 4), TEAL),
        ("2. Sur-refus", date(2026, 12, 5), date(2026, 12, 5), TEAL),
        ("3. Classement (coupée)", None, None, GREY),
        ("4. Démo publique", date(2026, 12, 5), date(2026, 12, 17), ORANGE),
        ("Release 2.0.0 / 2.0.1", date(2026, 12, 17), date(2026, 12, 17), TEAL),
        ("5. Rapport (en cours)", date(2026, 12, 17), date(2026, 12, 17), GREY),
    ]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for i, (name, start, end, color) in enumerate(phases):
        y = len(phases) - 1 - i
        if start is None:
            ax.text(
                mdates.date2num(date(2026, 12, 4)),
                y,
                "coupée (Could, D18)",
                va="center",
                fontsize=8,
                color=GREY,
            )
            continue
        left = mdates.date2num(start)
        if name.startswith("4."):
            # Phase étalée sur 12 jours calendaires, mais travaillée en 3 séances (05, 12, 17/12).
            ax.plot([left, mdates.date2num(end) + 1], [y, y], color=color, lw=1, ls=":")
            sessions = [date(2026, 12, 5), date(2026, 12, 12), date(2026, 12, 17)]
            ax.broken_barh(
                [(mdates.date2num(d), 1) for d in sessions], (y - 0.275, 0.55), color=color
            )
            continue
        ax.barh(y, mdates.date2num(end) + 1 - left, left=left, color=color, height=0.55)
    ax.set_yticks(range(len(phases)))
    ax.set_yticklabels([p[0] for p in reversed(phases)])
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    ax.set_xlim(mdates.date2num(date(2026, 12, 4)), mdates.date2num(date(2026, 12, 19)))
    plt.setp(ax.get_xticklabels(), rotation=0, fontsize=8)
    ax.grid(axis="x", color="#e2e8f0")
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.set_title(
        "Calendrier réel par séance (orange : phase 4, 3 séances étalées sur 12 jours, D20 et D21)",
        fontsize=11,
    )
    fig.savefig(OUT / "gantt.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    flux_v1()
    architecture_v2()
    gantt()
    print("Figures écrites dans", OUT)
