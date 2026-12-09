from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

FILES = [
    "M4_pretrained_efficientnetb_best.zip",
    "M5_efficientnetb3_u_net_see_best.zip",
    "Q3_efficientnetb4_u_net_see_best.zip",
    "Q2_pretrained_efficientnetb_best.zip",
    "M6_efficientnetb4_u_net_see_best.zip",
]

for filename in FILES:
    source = Path(filename)
    if not source.exists():
        print(f"Missing: {filename}")
        continue

    output = source.with_suffix(".pt")
    with ZipFile(source, "r") as original, ZipFile(output, "w", ZIP_DEFLATED) as rebuilt:
        for item in original.infolist():
            if item.is_dir():
                continue
            parts = item.filename.split("/", 1)
            if len(parts) != 2:
                continue
            rebuilt.writestr(f"archive/{parts[1]}", original.read(item.filename))

    print(f"Created: {output}")
