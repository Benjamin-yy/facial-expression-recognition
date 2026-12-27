# 灵犀EmoNexus 4.0 发布流程（安卓离线签名，沿用 3.3 的发布密钥）

3.1／3.2 的安卓签名密钥（证书 SHA-256 `ed84a90f…6842b`）只保存在 GitHub Actions 缓存中，缓存超过 7 天未使用被自动清除，无法找回。自 3.3 起改用新的发布密钥（证书 SHA-256 `d1c09b81166f04893f321c6b2918086258cf3950ccfc024932cb25a1b1fe4a02`）。密钥**不在仓库中**，也不放在 Actions 缓存或 Secrets 中，由维护者离线保管。

1. 推送到 `release/v2.1` 触发 `build-v40.yml`：模型校验、Windows 打包自检、安卓单元／布局测试、模拟器原生推理、网页 Playwright、历史版本下载校验、安装包审查全部通过；安卓产物为**未签名**、已 `zipalign -P 16 4` 的 `EmoNexus-Android-unsigned.apk`（工件 `v40-android-unsigned`）。
2. 离线签名（维护者本机，密钥库 PKCS12，别名 `emonexus`）：
   ```
   apksigner sign --ks emonexus-release.p12 --ks-type PKCS12 --ks-key-alias emonexus \
     --v1-signing-enabled true --v2-signing-enabled true --v3-signing-enabled true \
     --out EmoNexus-Android.apk EmoNexus-Android-unsigned.apk
   apksigner verify --print-certs EmoNexus-Android.apk   # 必须为 d1c09b81…
   ```
3. 以草稿 Release `v4.0` 上传签名后的 APK 与 CI 产出的 Windows ZIP（仅这两个附件）。
4. 推送 `publish-v40.yml` 触发发布校验：签名证书、zipalign、包名／版本／名称、APK 除签名外与 CI 未签名产物逐项一致、ZIP 与 CI 产物一致、单一模型逐字节相同、模拟器安装启动、历史版本 v1.0–v3.3 完好；全部通过后将草稿发布为 Latest，标题「灵犀EmoNexus v4.0」，并重新下载核对。

4.0 使用与 3.3 相同的密钥签名，可直接覆盖升级 3.3；versionCode 必须大于 3.3 的 35006（4.0 为 40000＋2000＋CI 运行序号）。
