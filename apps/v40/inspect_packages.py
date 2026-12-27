"""4.0: open the real APK and ZIP: exactly one emotion model, byte-identical to 3.1 fast (as in 3.2/3.3), no MobileViT, smaller than 3.1."""
import hashlib, json, sys, zipfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SHA = "32bb1c7293e407c8814adbdf3557eb88587afefd2f5128f0c433405fa8a3f07c"
V31_SIZES = {"EmoNexus-Android.apk": 50772847, "EmoNexus-Windows-x64.zip": 114415809}

def inspect(path, prefix, android=False):
    cfg_expected = (ROOT / "docs/model/v31/fast/config.json").read_bytes()
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        models = [n for n in names if n.startswith(prefix) and n.endswith(".onnx")]
        assert models == [prefix + "models/mbf/emotion.onnx"], (path, models)
        assert hashlib.sha256(z.read(models[0])).hexdigest() == SHA, path
        assert z.read(prefix + "fast/config.json") == cfg_expected, path
        assert not any(n.startswith(prefix + "balanced/") for n in names), path
        assert not any("mobilevit" in n.lower() for n in names), path
        for name in ["NOTICE.txt", "EmotiEffLib-LICENSE.txt", "model-manifest.json"]:
            assert z.getinfo(prefix + name).file_size > 0, (path, name)
        manifest = json.loads(z.read(prefix + "model-manifest.json"))
        assert manifest["single_model"] is True and manifest["sha256"] == SHA and manifest["version"] == "4.0"
        if android:
            assert not any(n.startswith("lib/x86") for n in names), "Unexpected test ABI in release APK"
            report = z.read("assets/report.html")
        else:
            found = [n for n in names if n.endswith("assets/report.html")]
            assert len(found) == 1, (path, found)
            report = z.read(found[0])
        norm = lambda b: b.replace(b"\r\n", b"\n")  # Windows runners check out text with CRLF
        assert norm(report) == norm((ROOT / "apps/shared/report.html").read_bytes()), (path, "packaged report template differs from apps/shared/report.html")
        assert "motionSec" in report.decode("utf-8"), (path, "4.0 report must carry the motion section")
    size = Path(path).stat().st_size
    old = V31_SIZES[Path(path).name]
    assert size < old, (path, "package must be smaller than 3.1", size, old)
    print("V40_PACKAGE_SINGLE_FAST_MODEL_VERIFIED", Path(path).name, models[0], SHA, size, "bytes vs 3.1", old, flush=True)

if __name__ == "__main__":
    folder = Path(sys.argv[1] if len(sys.argv) > 1 else "out")
    inspect(folder / "EmoNexus-Android.apk", "assets/model/", True)
    inspect(folder / "EmoNexus-Windows-x64.zip", "EmoNexus/model/")
