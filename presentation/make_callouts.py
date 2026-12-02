#!/usr/bin/env python3
"""Crop UI screenshots into small annotated callouts for the deck."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
SHOTS = ROOT / "screenshots"
OUT = ROOT / "callouts"


def crop(name: str, box: tuple[int, int, int, int], save_as: str) -> Image.Image:
    im = Image.open(SHOTS / name).convert("RGBA")
    c = im.crop(box)
    c.save(OUT / save_as)
    print(save_as, c.size)
    return c


def badge(text: str, w: int = 210, h: int = 32) -> Image.Image:
    img = Image.new("RGBA", (w, h), (229, 229, 229, 235))
    d = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    d.text((10, 8), text, fill=(10, 10, 10, 255), font=font)
    return img


def main() -> None:
    OUT.mkdir(exist_ok=True)

    crop("04-predict.png", (16, 148, 463, 248), "stepper.png")
    crop("04-predict.png", (16, 248, 463, 400), "map-select.png")
    crop("05-results.png", (16, 270, 463, 610), "budget-controls.png")
    crop("06-coverage-chat.png", (16, 36, 463, 275), "why-not-guess.png")
    crop("06-coverage-chat.png", (16, 275, 463, 605), "coverage-map.png")
    crop("01-splash.png", (30, 170, 450, 430), "splash-brand.png")
    crop("02-home.png", (16, 190, 463, 530), "home-actions.png")

    # Mark TX on coverage crop — find brightest red pixel cluster
    im = Image.open(OUT / "coverage-map.png").convert("RGBA")
    draw = ImageDraw.Draw(im)
    w, h = im.size
    rgb = im.convert("RGB")
    best = (0, 0, 0)  # score, x, y
    for y in range(40, h - 10, 2):
        for x in range(10, w - 10, 2):
            r, g, b = rgb.getpixel((x, y))
            # red TX marker: high R, low G/B
            score = r - max(g, b) * 2
            if score > best[0] and r > 140 and g < 90 and b < 90:
                best = (score, x, y)
    tx_x, tx_y = (best[1], best[2]) if best[0] > 0 else (int(w * 0.22), int(h * 0.72))
    pad = 28
    draw.ellipse(
        [tx_x - pad, tx_y - pad, tx_x + pad, tx_y + pad],
        outline=(255, 90, 90, 255),
        width=3,
    )
    # pointer line to badge
    draw.line([(tx_x + pad, tx_y - 8), (min(w - 20, tx_x + 90), max(20, tx_y - 70))], fill=(255, 90, 90, 220), width=2)
    im.alpha_composite(badge("A  TX site (red)"), (min(w - 220, tx_x + 70), max(8, tx_y - 95)))
    im.alpha_composite(badge("Bright = signal", 150), (10, h - 42))
    im.save(OUT / "coverage-map-marked.png")
    print("coverage-map-marked.png", im.size, "tx@", tx_x, tx_y)

    # Mark baselines card
    im = Image.open(OUT / "why-not-guess.png").convert("RGBA")
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, 5, im.height], fill=(229, 229, 229, 255))
    im.alpha_composite(badge("B  vs center / random", 190), (10, 8))
    # underline ground-truth line region near bottom
    draw.rectangle([12, im.height - 52, im.width - 12, im.height - 8], outline=(120, 120, 120, 255), width=2)
    im.alpha_composite(badge("C  GT % of oracle", 150), (im.width - 160, im.height - 48))
    im.save(OUT / "why-not-guess-marked.png")
    print("why-not-guess-marked.png", im.size)

    # Mark budget controls
    im = Image.open(OUT / "budget-controls.png").convert("RGBA")
    draw = ImageDraw.Draw(im)
    im.alpha_composite(badge("1  Budget", 100), (10, 8))
    im.alpha_composite(badge("2  Plan options", 130), (10, 125))
    im.alpha_composite(badge("3  Run planner", 120), (10, im.height - 58))
    draw.rectangle([8, 38, im.width - 8, 118], outline=(180, 180, 180, 180), width=2)
    draw.rectangle([8, 155, im.width - 8, 235], outline=(180, 180, 180, 180), width=2)
    draw.rectangle([8, im.height - 55, im.width - 8, im.height - 8], outline=(180, 180, 180, 180), width=2)
    im.save(OUT / "budget-controls-marked.png")
    print("budget-controls-marked.png", im.size)

    # Mark stepper
    im = Image.open(OUT / "stepper.png").convert("RGBA")
    im.alpha_composite(badge("Flow: Map → Plan → Explain", 220), (10, 8))
    im.save(OUT / "stepper-marked.png")
    print("stepper-marked.png", im.size)


if __name__ == "__main__":
    main()
