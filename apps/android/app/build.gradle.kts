plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "io.github.benjaminyy.fer"
    compileSdk = 34

    defaultConfig {
        applicationId = "io.github.benjaminyy.fer.v21"
        minSdk = 24
        targetSdk = 34
        versionCode = 33000 + (System.getenv("VERSION_CODE") ?: "1").toInt()
        versionName = System.getenv("VERSION_NAME") ?: "3.3"
        ndk { abiFilters += (System.getenv("CI_ANDROID_ABI")?.let { listOf(it) } ?: listOf("arm64-v8a", "armeabi-v7a")) }
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    // 3.3: CI builds the release APK UNSIGNED (EMX_UNSIGNED_RELEASE=1); it is zipaligned in CI and signed offline
    // with the EmoNexus release key (see apps/v33/RELEASE_PROCESS.md). A local build may instead pass the keystore
    // via EMX_KEYSTORE + EMX_KEYSTORE_PASSWORD; otherwise it falls back to the debug key.
    val unsignedRelease = System.getenv("EMX_UNSIGNED_RELEASE") == "1"
    val releaseKeystore = System.getenv("EMX_KEYSTORE")?.takeIf { it.isNotBlank() && file(it).isFile }
    signingConfigs {
        if (releaseKeystore != null) create("emx") {
            storeFile = file(releaseKeystore)
            storePassword = System.getenv("EMX_KEYSTORE_PASSWORD")
            keyAlias = System.getenv("EMX_KEY_ALIAS") ?: "emonexus"
            keyPassword = System.getenv("EMX_KEYSTORE_PASSWORD")
            storeType = "pkcs12"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = if (unsignedRelease) null else signingConfigs.getByName(if (releaseKeystore != null) "emx" else "debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions { jvmTarget = "17" }

    androidResources { noCompress += listOf("onnx") }
    testOptions {
        unitTests.isReturnDefaultValues = true
        unitTests.isIncludeAndroidResources = true
    }
    packaging { jniLibs { useLegacyPackaging = true } }
}

dependencies {
    androidTestImplementation("androidx.test:runner:1.6.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    testImplementation("junit:junit:4.13.2")
    testImplementation("org.robolectric:robolectric:4.13")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.core:core-splashscreen:1.0.1")
    implementation("androidx.exifinterface:exifinterface:1.3.7")
    val camerax = "1.3.4"
    implementation("androidx.camera:camera-core:$camerax")
    implementation("androidx.camera:camera-camera2:$camerax")
    implementation("androidx.camera:camera-lifecycle:$camerax")
    implementation("androidx.camera:camera-view:$camerax")
    // ML Kit 人脸检测（模型打包在 APK 内，不依赖 Google Play 服务）
    implementation("com.google.mlkit:face-detection:16.1.7")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
}

tasks.register("signingPath") {
    doLast { println("SIGNING_FILE=" + android.signingConfigs.getByName("debug").storeFile!!.absolutePath) }
}

tasks.withType<org.gradle.api.tasks.testing.Test>().configureEach {
    maxHeapSize = "1536m"
    testLogging.showStandardStreams = true
}
