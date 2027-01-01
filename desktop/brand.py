"""Supplied JR-CORE logo, embedded for source and frozen Qt apps."""
import base64
import io
from functools import lru_cache
from pathlib import Path

# Exact supplied WebP bytes; Pillow converts to PNG in memory once at startup.
LOGO_B64 = (
    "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"
    "LSeGgkhMAOvjwvopacx6eB5LuWEAAAAAAAA="
)

def original_bytes():
    return base64.b64decode(LOGO_B64,validate=True)

@lru_cache(maxsize=1)
def image_bytes():
    from PIL import Image
    output=io.BytesIO()
    Image.open(io.BytesIO(original_bytes())).convert("RGBA").save(output,format="PNG")
    return output.getvalue()

def pixmap():
    from qt_compat import QtGui
    result=QtGui.QPixmap()
    if not result.loadFromData(image_bytes(),"PNG"):
        raise RuntimeError("MicroVision logo failed to load")
    return result

def app_icon():
    from qt_compat import Qt
    from qt_compat import QtGui
    source=pixmap()
    tile=QtGui.QPixmap(256,256);tile.fill(Qt.transparent)
    art=source.scaled(256,256,Qt.KeepAspectRatio,Qt.SmoothTransformation)
    painter=QtGui.QPainter(tile)
    painter.drawPixmap((256-art.width())//2,(256-art.height())//2,art)
    painter.end()
    return QtGui.QIcon(tile)

def write_icon(path):
    """Square transparent padding, not a redraw; Windows multi-size ICO."""
    from PIL import Image
    logo=Image.open(io.BytesIO(original_bytes())).convert("RGBA")
    logo.thumbnail((256,256),Image.Resampling.LANCZOS)
    tile=Image.new("RGBA",(256,256),(0,0,0,0))
    tile.alpha_composite(logo,((256-logo.width)//2,(256-logo.height)//2))
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tile.save(path,format="ICO",sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-icon",required=True,type=Path)
    write_icon(parser.parse_args().write_icon)
