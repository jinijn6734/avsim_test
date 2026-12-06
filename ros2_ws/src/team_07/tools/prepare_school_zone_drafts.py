"""명확히 읽히는 보호구역 표지와 붉은 노면의 AI 주석 초안을 저장한다."""
from pathlib import Path
import os
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / "datasets/prepared/school_zone_drafts"
SAMPLES = [
    ("docs_school_zone", ROOT / "datasets/docs_samples/images/school-zone.jpg",
     (399/640, 143/480, 452/640, 209/480),
     [(311/640,220/480),(329/640,220/480),(386/640,293/480),(253/640,287/480)]),
    ("incheon_school_zone", ROOT / "datasets/public/korean_signs/wikimedia_school_zones/Incheon_City_Ongjin-gun_Yeongheung-ro_School_Zone_20241102.jpg",
     (0.455,0.555,0.476,0.601),
     [(0.358,0.665),(0.450,0.668),(0.595,0.687),(0.664,0.709),
      (0.752,0.736),(0.348,0.735),(0.359,0.727),(0.381,0.707),(0.388,0.690)]),
    ("singil_school_zone", ROOT / "datasets/public/korean_signs/wikimedia_school_zones/Singiljungang-ro_3-gil_School_Zone_20240719_(01).jpg",
     (0.375,0.397,0.532,0.465), None),
]


def main():
    for folder in ("images", "labels_sign", "labels_road", "overlays"):
        (OUT / folder).mkdir(parents=True, exist_ok=True)
    for name, source, box, polygon in SAMPLES:
        image = Image.open(source).convert("RGB")
        if Image.open(source).getexif().get(274) not in (None, 1):
            raise ValueError(f"회전 좌표를 다시 정해야 하는 이미지: {source}")
        link = OUT / "images" / f"{name}.jpg"
        if not link.exists():
            link.symlink_to(os.path.relpath(source, link.parent))
        x0,y0,x1,y1 = box
        (OUT / "labels_sign" / f"{name}.txt").write_text(
            f"0 {(x0+x1)/2:.6f} {(y0+y1)/2:.6f} {x1-x0:.6f} {y1-y0:.6f}\n")
        if polygon:
            points = " ".join(f"{value:.6f}" for point in polygon for value in point)
            (OUT / "labels_road" / f"{name}.txt").write_text(f"0 {points}\n")
        image.thumbnail((1200,900))
        draw = ImageDraw.Draw(image, "RGBA")
        draw.rectangle((x0*image.width,y0*image.height,x1*image.width,y1*image.height),
                       outline=(255,160,0,255), width=3)
        if polygon:
            draw.polygon([(x*image.width,y*image.height) for x,y in polygon],
                         fill=(0,100,255,65), outline=(0,100,255,255), width=2)
        image.save(OUT / "overlays" / f"{name}.jpg", quality=90)
    (OUT / "classes_sign.txt").write_text("school_zone_sign\n")
    (OUT / "classes_road.txt").write_text("school_zone_road\n")
    print("보호구역 초안: 이미지 3장, 표지 상자 3개, 붉은 노면 다각형 2개")


if __name__ == "__main__":
    main()
