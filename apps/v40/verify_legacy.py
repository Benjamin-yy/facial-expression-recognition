"""Actually download all prior installers and compare immutable SHA256 digests."""
import hashlib,json,os,pathlib,subprocess
expected={"v3.3":{"EmoNexus-Android.apk":"sha256:53499a5d2183c0b3742324977508cc3d89786950d1a583e62812e2d89a384bd6","EmoNexus-Windows-x64.zip":"sha256:00ceeed0dcd6468e790817b89ffa77b62aaba6866c0048d2cf5095842feb5fa4"},"v3.2":{"EmoNexus-Android.apk":"sha256:d7174c2487cfba78c9c487306ce45c8ea85162ae65385391fd7efcaffa52f6c0","EmoNexus-Windows-x64.zip":"sha256:82db4ecb9ce938ed08fa316117552b5c6dc21445a7a255ea142834e0ec60c93b"},"v3.1":{"EmoNexus-Android.apk":"sha256:f3add817b151fb3b7700f8e356a7368f7be4585a4992392608e30d2480b9ad78","EmoNexus-Windows-x64.zip":"sha256:276cf4b3c012e25f012540792b13e1508005db4da365392d11a8c2b641b8cabd"},"v3.0":{"EmoNexus-Android.apk":"sha256:0116c97c8a94b4ca7b0ffe37c2347dc14c9381231f60e56ff3b3c0957b320a51","EmoNexus-Windows-x64.zip":"sha256:dfc227f72da89fd5a1be42d365f0c860c172fb071c69499544a1bafd40616ff5"},"v2.2":{"EmoNexus-Android.apk":"sha256:6186b2f8908037ad727b2d0fce57a48eeb6c9e5d9bc4c536336b08d5e360f21e","EmoNexus-Windows-x64.zip":"sha256:170738c377d59d856d9be5b5fc6864603862fdc2bbf4b71de9987eb6d9ee244b"},"v2.1":{"EmoNexus-Android.apk":"sha256:9b066cf0cbdf8aa75de006a38c9728f0b665153747ece668e957475e8a0442d1","EmoNexus-Windows-x64.zip":"sha256:eddd081cd7deccb3ab4c4ad6fc5c65a84b89a2f7835b1291c2188e39ab9aca24"},"v2.0":{"EmoNexus-Android.apk":"sha256:5a7659dcd92c734e6a18e2994ee017a0550c1c72764a95c7f13460fb08914934","EmoNexus-Windows-x64.zip":"sha256:80ad7be43856539e2679e4723cc5a56e7abec1d1c3abd0c2e9b0c5f561374cb0"},"v1.0":{"FER-Android.apk":"sha256:0a28ddf78e3450b82831ecb6b6674f35c6e3973449b86a723cf98cbea0dfa9ee","FER-Windows-x64.zip":"sha256:efcf4ae95c0a48dbc1ef6c7e374123005e4b9e679c3cf5eacf7cec6ff983253b"}}
root=pathlib.Path("legacy-downloads");root.mkdir(exist_ok=True)
for tag,assets in expected.items():
    dest=root/tag;dest.mkdir(exist_ok=True)
    subprocess.run(["gh","release","download",tag,"--repo",os.environ["GITHUB_REPOSITORY"],"--dir",str(dest)],check=True)
    for name,digest in assets.items():
        actual="sha256:"+hashlib.sha256((dest/name).read_bytes()).hexdigest()
        assert actual==digest,(tag,name,actual)
        print("LEGACY_DOWNLOAD_VERIFIED",tag,name,actual,flush=True)
# Releases v1.0-v3.3 must stay published, unmodified, with exactly their original assets.
for tag,assets in expected.items():
    info=json.loads(subprocess.run(["gh","api",f"repos/{os.environ['GITHUB_REPOSITORY']}/releases/tags/{tag}"],check=True,capture_output=True,text=True).stdout)
    assert {a["name"] for a in info["assets"]}==set(assets),(tag,[a["name"] for a in info["assets"]])
    assert not info["draft"] and not info["prerelease"],tag
    print("LEGACY_RELEASE_INTACT",tag,info["name"],flush=True)
pathlib.Path("legacy-verification.json").write_text(json.dumps(expected,indent=2))
