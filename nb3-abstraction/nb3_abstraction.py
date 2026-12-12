#!/usr/bin/env python3
"""Make Nano Banana 3 invent an abstraction itself, then render it.

The idea: we never describe the picture. Code randomly picks raw "ingredients"
(a non-visual phenomenon, a structural rule, a medium, a palette source), and
the model has to translate them into its own visual system: write a concept
(title, structure, system, violation, HEX palette), then render it. Optional
extra rounds make it critique its own image and push it further.

NB3 rejects temperature/top_p/seed (HTTP 400), so all variety comes from the
ingredients chosen here. --seed fixes OUR choice of ingredients, not the model.

Usage:
  python nb3_abstraction.py --dry-run              # just print the prompt
  python nb3_abstraction.py                        # 1 image
  python nb3_abstraction.py --rounds 3 -n 4        # 4 works, 3 versions each
  python nb3_abstraction.py --free                 # no ingredients, model picks
"""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import re
import sys
from pathlib import Path

MODEL = "gemini-nano-banana-3"

# --- Ingredients ----------------------------------------------------------
# Non-visual things: abstraction = translating these into pure visual structure.
SOURCES = [
    "a dripping tap at 3 a.m. in an otherwise silent flat",
    "the logic of a queue at a post office",
    "forgetting a word in the middle of a sentence",
    "rounding errors slowly accumulating in a long calculation",
    "two people walking side by side, out of step",
    "the smell of rain on hot asphalt",
    "a rumor spreading through a small village",
    "the moment an elevator stops between floors",
    "compound interest over forty years",
    "a chess endgame with only kings and pawns",
    "a tide table for a whole month",
    "an argument that ends in silence",
    "a heartbeat heard through a stethoscope",
    "a train timetable during a strike",
    "the last minute before an exam ends",
    "a choir where one singer is slightly flat",
    "a city's electricity grid at the moment of a blackout",
    "learning to ride a bicycle",
    "a password you almost remember",
    "snow muffling a street",
    "a crowd leaving a stadium",
    "the hum of a refrigerator you only notice when it stops",
    "a seed deciding when to germinate",
    "a long-distance phone call with a delay on the line",
    "dough rising overnight",
    "a migraine aura",
    "a queue of ships waiting outside a port",
    "the weekly rhythm of a market square",
]

# One rule the composition must obey (the model invents the rest).
RULES = [
    "use only straight lines",
    "every shape must touch exactly two other shapes",
    "build everything from one repeated module, with exactly one mutation",
    "density must increase toward one edge only",
    "no more than three colors, one of them used in under 5% of the area",
    "the negative space must be the main shape",
    "the composition is asymmetric but perfectly balanced",
    "everything is arranged on a grid, and the grid is broken once",
    "all shapes are the same size; only their spacing carries meaning",
    "use a single continuous line that never crosses itself",
    "the image is divided into two zones that obey opposite rules",
    "shapes may only overlap where the source phenomenon has tension",
    "nothing may touch the edges of the canvas",
    "use only curves cut from circles of one radius",
    "the main event happens in a small area; the rest is quiet",
]

# A physical medium so the result looks like a made object, not a render.
MEDIA = [
    "cut and torn coloured paper collage",
    "risograph print with slight misregistration",
    "gouache on raw unprimed linen",
    "vitreous enamel on steel",
    "two-colour screenprint on newsprint",
    "masking tape and graphite on board",
    "oil stick on black card",
    "hand-dyed thread embroidery on felt",
    "ceramic tiles in a low relief",
    "letterpress wood blocks (no letters, only shapes)",
    "encaustic wax on wood panel",
    "sun-faded cyanotype",
    "painted plywood offcuts assembled as a relief",
    "stained glass with lead lines",
]

# Palette is derived from a real place/object, never "pick nice colors".
PALETTE_SOURCES = [
    "a rusted bus stop in late autumn",
    "a hospital corridor at night",
    "a 1970s school gym",
    "a fish market at 5 a.m.",
    "a faded beach umbrella",
    "an old banknote",
    "a construction site in winter",
    "a bowl of borscht with sour cream",
    "a subway station tiled in the 1960s",
    "a sunburned field of wheat",
    "a cheap motel's carpet",
    "an X-ray light box",
    "moss on a concrete wall",
]

ASPECT_RATIOS = ["1:1", "4:5", "3:4", "2:3", "16:9", "3:2", "21:9", "9:16"]

BANNED = (
    "glowing neon fluid swirls, purple-teal or orange-teal gradients, bokeh, "
    "light particles, cosmic nebulae, marbled alcohol ink, glossy 3D blobs, "
    "fractals, smoke, generic Kandinsky or Mondrian pastiche"
)

CONCEPT_FORMAT = """TITLE: ...
STRUCTURE: <one sentence: the hidden rhythm/tension/repetition of the source>
SYSTEM: <the shapes and the single rule that arranges them>
VIOLATION: <the one deliberate place where the rule breaks, and why>
PALETTE: #RRGGBB (role), #RRGGBB (role), ..."""

HARD_CONSTRAINTS = f"""Hard constraints:
- Pure abstraction: no recognizable objects, figures, faces, text, letters, numbers, symbols, logos, horizons or landscapes.
- Avoid AI-abstract clichés: {BANNED}.
- It must look like a real physical artwork with honest material texture, not a digital render.
- Show the whole artwork flat and frontal, filling the frame: no frame, no wall, no room, no mock-up."""


def build_prompt(ing: dict[str, str] | None) -> str:
    if ing is None:
        return f"""You are not illustrating anything. You are an abstract artist with full creative authority.
Invent an original abstraction that no one has made before, then render it.

Escape your own defaults first:
1. List 10 non-visual phenomena from everyday life (sounds, processes, rules, feelings, systems) that could become an abstraction. Cross out the first 5 as too obvious. Pick the strangest one that is left.
2. Do the same for a physical medium (10 options, discard the first 5, pick one).
3. Do the same for a real place or object your palette will be taken from.
Show these short lists.

Then:
4. Find the hidden structure of the chosen phenomenon: rhythm, tension, repetition, interruption, scale, direction.
5. Invent a visual system that encodes it: a set of shapes, one rule of arrangement, and one deliberate violation of the rule.
6. Choose 3-5 colors as HEX codes from the palette source.
7. Give the work a title.

Write the concept in exactly this format:
{CONCEPT_FORMAT}

Then render the image.

{HARD_CONSTRAINTS}"""

    return f"""You are not illustrating anything. You are an abstract artist with full creative authority.
Your job is to INVENT an original abstraction from the raw material below, then render it.

Raw material (do not depict it literally; translate it into pure visual structure):
- Source phenomenon: {ing['source']}
- Structural rule you must obey: {ing['rule']}
- Medium and surface: {ing['medium']}
- Derive the palette from: {ing['palette']}

Process:
1. Find the hidden structure of the source phenomenon: rhythm, tension, repetition, interruption, scale, direction.
2. Invent a visual system that encodes that structure: a set of shapes, an arrangement that obeys the rule, and one deliberate violation.
3. Choose 3-5 colors as HEX codes taken from the palette source, each with a role.
4. Give the work a title.

Write the concept in exactly this format:
{CONCEPT_FORMAT}

Then render the image.

{HARD_CONSTRAINTS}"""


def critique_prompt(version: int) -> str:
    return f"""Look at the image you just made as a harsh curator.
1. In one sentence, name honestly what is predictable, decorative or cliché in it.
2. Keep the same STRUCTURE, but invent a more radical SYSTEM that removes that problem: change scale, density, the violation, or the relationship between figure and ground. Keep the medium.
Write CRITIQUE: <your sentence>, then the new concept in the same format, then render version {version}."""


def pick_ingredients(rng: random.Random) -> dict[str, str]:
    return {
        "source": rng.choice(SOURCES),
        "rule": rng.choice(RULES),
        "medium": rng.choice(MEDIA),
        "palette": rng.choice(PALETTE_SOURCES),
    }


# --- API ------------------------------------------------------------------
def make_client():
    from google import genai

    project = os.environ.get("GOOGLE_CLOUD_PROJECT")
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if project:
        # Google Cloud docs: NB3 is served from the global location only.
        return genai.Client(enterprise=True, project=project, location="global")
    if api_key:
        return genai.Client(api_key=api_key)
    sys.exit(
        "Set GOOGLE_CLOUD_PROJECT (and run `gcloud auth application-default login`) "
        "or GEMINI_API_KEY. Or use --dry-run to only print the prompt."
    )


def make_config(aspect: str, size: str, thinking: str):
    from google.genai import types

    return types.GenerateContentConfig(
        response_modalities=["TEXT", "IMAGE"],
        thinking_config=types.ThinkingConfig(thinking_level=thinking),
        image_config=types.ImageConfig(aspect_ratio=aspect, image_size=size),
    )


def save_response(resp, out_dir: Path, stem: str) -> tuple[str, list[Path]]:
    text_parts, images = [], []
    cand = (resp.candidates or [None])[0]
    parts = (cand.content.parts if cand and cand.content else None) or []
    for part in parts:
        if getattr(part, "thought", False):
            continue
        if part.text:
            text_parts.append(part.text.strip())
        elif part.inline_data and part.inline_data.data:
            ext = {"image/jpeg": "jpg", "image/webp": "webp"}.get(part.inline_data.mime_type, "png")
            path = out_dir / f"{stem}{'' if not images else f'_{len(images)}'}.{ext}"
            path.write_bytes(part.inline_data.data)
            images.append(path)
    text = "\n\n".join(text_parts)
    if not images:
        reason = getattr(cand, "finish_reason", None) if cand else "no candidates"
        print(f"  ! no image returned (finish_reason={reason})", file=sys.stderr)
    return text, images


def run_work(client, args, rng: random.Random, out_root: Path, index: int) -> None:
    ing = None if args.free else pick_ingredients(rng)
    aspect = args.aspect or rng.choice(ASPECT_RATIOS)
    work_dir = out_root / f"work_{index:02d}"
    work_dir.mkdir(parents=True, exist_ok=True)

    prompt = build_prompt(ing)
    log = [f"# Work {index}", "", f"aspect: {aspect}, size: {args.size}, thinking: {args.thinking}", ""]
    if ing:
        log += [f"- **{k}**: {v}" for k, v in ing.items()] + [""]
    log += ["## Prompt", "", "```", prompt, "```", ""]

    chat = client.chats.create(model=args.model, config=make_config(aspect, args.size, args.thinking))
    message = prompt
    for v in range(1, args.rounds + 1):
        print(f"[work {index}] version {v}/{args.rounds} ...", flush=True)
        resp = chat.send_message(message)
        text, images = save_response(resp, work_dir, f"v{v}")
        title = re.search(r"TITLE:\s*(.+)", text)
        print(f"  -> {title.group(1).strip() if title else '(no title)'}; {', '.join(p.name for p in images) or 'no image'}")
        log += [f"## Version {v}", "", text, ""] + [f"![v{v}]({p.name})" for p in images] + [""]
        message = critique_prompt(v + 1)

    (work_dir / "concept.md").write_text("\n".join(log), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-n", "--count", type=int, default=1, help="how many independent works")
    ap.add_argument("--rounds", type=int, default=1, help="versions per work (2+ = self-critique)")
    ap.add_argument("--free", action="store_true", help="no ingredients: the model picks everything")
    ap.add_argument("--seed", type=int, help="fix OUR ingredient choice (the model has no seed)")
    ap.add_argument("--aspect", help="aspect ratio, e.g. 4:5 (default: random)")
    ap.add_argument("--size", default="2K", help="1K / 2K / 4K (8K needs Cloud Storage output)")
    ap.add_argument("--thinking", default="HIGH", help="MINIMAL / MEDIUM / HIGH")
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="out", help="output folder")
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and exit")
    args = ap.parse_args()

    rng = random.Random(args.seed)

    if args.dry_run:
        for i in range(1, args.count + 1):
            ing = None if args.free else pick_ingredients(rng)
            print(f"===== work {i} =====\n{build_prompt(ing)}\n")
            if args.rounds > 1:
                print(f"----- then, after each image -----\n{critique_prompt(2)}\n")
        return

    client = make_client()
    out_root = Path(args.out) / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    for i in range(1, args.count + 1):
        run_work(client, args, rng, out_root, i)
    print(f"Done: {out_root}/")


if __name__ == "__main__":
    main()
