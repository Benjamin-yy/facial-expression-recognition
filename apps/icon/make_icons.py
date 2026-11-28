"""EmoNexus（灵犀）图标生成：眼睛轮廓 + 7 根波形条（代表 7 类情绪）。
生成 Windows .ico、网页 favicon 和预览 PNG。Android 端用同样几何的矢量图（res/drawable/ic_launcher_*.xml）。
用法：python apps/icon/make_icons.py   （需要 Pillow）
"""
import os
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BG0, BG1 = (0xF5, 0xF7, 0xFF), (0xDD, 0xE3, 0xFF)
EYE = (0xA5, 0xB4, 0xF5)
# 7 根条：边缘浅长春花色 → 中间深靛蓝；高度对称，中间最高（108 坐标系）
BAR_COLORS = ["#A9B8F7", "#8696EE", "#6575E3", "#3F4FCB", "#6575E3", "#8696EE", "#A9B8F7"]
BAR_H = [6, 12, 19, 25, 19, 12, 6]
BAR_W, BAR_GAP = 4.4, 7.2


def hexrgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def render(px, zoom=1.22, small=False):
    ss = 4 if px < 512 else 2
    S = px * ss
    # 对角渐变背景
    g = Image.linear_gradient("L").rotate(45, resample=Image.BICUBIC, expand=True)
    w = g.size[0]
    g = g.crop((w * 0.2, w * 0.2, w * 0.8, w * 0.8)).resize((S, S), Image.BICUBIC)
    img = Image.composite(Image.new("RGBA", (S, S), BG1 + (255,)), Image.new("RGBA", (S, S), BG0 + (255,)), g)
    # 顶部柔和高光
    hl = Image.new("L", (S, S), 0)
    ImageDraw.Draw(hl).ellipse([-S * 0.3, -S * 0.75, S * 1.3, S * 0.45], fill=60)
    hl = hl.filter(ImageFilter.GaussianBlur(S * 0.08))
    img = Image.composite(Image.new("RGBA", (S, S), (255, 255, 255, 255)), img, hl)
    d = ImageDraw.Draw(img)
    k = S / 108 * zoom
    cx = cy = S / 2
    P = lambda u, v: (cx + (u - 54) * k, cy + (v - 54) * k)
    # 眼睛（两条二次贝塞尔）
    pts = []
    for sign in (-1, 1):
        for i in range(161):
            tt = i / 160
            u = 22 + 64 * tt
            v = 54 + sign * 2 * tt * (1 - tt) * 30
            pts.append(P(u, v))
    sw = (3.6 if small else 2.0) * k
    for half in (pts[:161], pts[161:]):
        d.line(half, fill=EYE + (255,), width=max(1, round(sw)), joint="curve")
    for end in (P(22, 54), P(86, 54)):
        r = sw / 2
        d.ellipse([end[0] - r, end[1] - r, end[0] + r, end[1] + r], fill=EYE + (255,))
    bw = (5.4 if small else BAR_W)
    for i, (c, h) in enumerate(zip(BAR_COLORS, BAR_H)):
        u = 54 + (i - 3) * BAR_GAP
        x0, y0 = P(u - bw / 2, 54 - h / 2)
        x1, y1 = P(u + bw / 2, 54 + h / 2)
        d.rounded_rectangle([x0, y0, x1, y1], radius=bw * k / 2, fill=hexrgb(c) + (255,))
    # 圆角方形（squircle 近似）蒙版
    m = Image.new("L", (S, S), 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, S - 1, S - 1], radius=S * 0.225, fill=255)
    img.putalpha(m)
    return img.resize((px, px), Image.LANCZOS)


def main():
    big = render(1024)
    out_win = os.path.join(ROOT, "apps", "windows", "assets")
    out_web = os.path.join(ROOT, "docs")
    os.makedirs(out_win, exist_ok=True)
    big.save(os.path.join(ROOT, "apps", "icon", "icon-1024.png"))
    render(256).save(os.path.join(out_win, "icon.png"))
    sizes = [16, 24, 32, 48, 64, 128, 256]
    imgs = [render(s, zoom=1.42 if s <= 32 else 1.22, small=s <= 32) for s in sizes]
    imgs[-1].save(os.path.join(out_win, "icon.ico"), sizes=[(s, s) for s in sizes], append_images=imgs[:-1])
    imgs[2].save(os.path.join(out_web, "favicon.ico"), sizes=[(16, 16), (32, 32), (48, 48)], append_images=[imgs[0], imgs[3]])
    render(180, zoom=1.15).convert("RGB").save(os.path.join(out_web, "apple-touch-icon.png"))
    render(192).save(os.path.join(out_web, "icon-192.png"))
    print("ok")


if __name__ == "__main__":
    main()
