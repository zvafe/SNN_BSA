import os
from PIL import Image, ImageDraw, ImageFont

def generate_textures():
    out_dir = os.path.expanduser('~/Desktop/factory_ws/src/factory_worlds/materials/textures')
    os.makedirs(out_dir, exist_ok=True)

    for i in range(6):
        img = Image.new('RGB', (512, 512), color=(20, 140, 220))
        draw = ImageDraw.Draw(img)

        # Draw outer borders
        draw.rectangle([10, 10, 501, 501], outline=(255, 255, 255), width=16)
        draw.rectangle([30, 30, 481, 481], outline=(10, 50, 100), width=8)

        # Draw header text "DOCK"
        # Use default font scaled or drawn with large blocks
        # Large numeral in center
        num_str = str(i)
        
        # Center circle for high-contrast backing
        draw.ellipse([100, 100, 412, 412], fill=(255, 255, 255), outline=(10, 50, 100), width=12)

        # Draw numeral in center
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 220)
            font_small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 54)
        except Exception:
            font = ImageFont.load_default()
            font_small = font

        # Center number
        bbox = draw.textbbox((0, 0), num_str, font=font)
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]
        x = (512 - w) / 2
        y = (512 - h) / 2 - 20
        draw.text((x, y), num_str, fill=(10, 40, 90), font=font)

        # "DOCK" label at top
        bbox_lbl = draw.textbbox((0, 0), "DOCK", font=font_small)
        w_lbl = bbox_lbl[2] - bbox_lbl[0]
        draw.text(((512 - w_lbl) / 2, 45), "DOCK", fill=(255, 255, 255), font=font_small)

        out_path = os.path.join(out_dir, f"dock_{i}.png")
        img.save(out_path)
        print(f"Generated {out_path}")

if __name__ == '__main__':
    generate_textures()
