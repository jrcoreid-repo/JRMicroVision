"""Render the exact production OLED pixels to a larger review sheet (Pillow only)."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from oled_ui import screen
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=Path("oled_ui_preview.png"));args=p.parse_args()
    sample={'capture':15.0,'ai':14.9,'cpu':26.1,'temp':43.8,'archive':10.0,'recording':True,'ethernet':{'available':True,'tx_bps':18.3e6,'rx_bps':126000}}
    pages=['boot','pair','system','network','record','stop']
    canvas=Image.new('RGB',(1240,1170),(18,23,28));d=ImageDraw.Draw(canvas)
    font=ImageFont.load_default(size=25)
    title=ImageFont.load_default(size=34)
    d.text((30,24),'JR-CORE  /  OLED interface',font=title,fill=(245,249,249))
    d.text((30,73),'Native 128x64 monochrome display  |  Illustrative telemetry',font=font,fill=(148,163,172))
    names=['01  Boot','02  Pairing PIN','03  Live system','04  Ethernet traffic','05  Recording','06  Engine stopped']
    for i,page in enumerate(pages):
        x=30+(i%2)*610;y=129+(i//2)*342
        d.text((x,y),names[i],font=font,fill=(210,220,225))
        d.rounded_rectangle((x,y+38,x+576,y+329),radius=18,fill=(35,42,48),outline=(63,75,85),width=2)
        img=screen(page,'831204','10.77.0.2',sample)
        assert img.mode=='1' and img.size==(128,64)
        mask=img.resize((512,256),Image.Resampling.NEAREST)
        panel=Image.new('RGB',mask.size,(0,0,0));panel.paste((222,247,255),(0,0,512,256),mask)
        canvas.paste(panel,(x+32,y+56))
    canvas.save(args.out)

if __name__=="__main__":main()
