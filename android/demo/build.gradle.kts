plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace  = "com.stratumsystem.stratummark.demo"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.stratumsystem.stratummark.demo"
        minSdk        = 26
        targetSdk     = 35
        versionCode   = 1
        versionName   = "0.1.0"
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    buildFeatures { compose = true }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    kotlinOptions { jvmTarget = "11" }
    packaging {
        resources { excludes += "/META-INF/{AL2.0,LGPL2.1}" }
        // ggml CPU variants are dlopen()ed from nativeLibraryDir: keep them extracted
        jniLibs { useLegacyPackaging = true }
    }
}

dependencies {
    implementation(project(":stratum-mark"))
    implementation(platform(libs.compose.bom))
    implementation(libs.compose.ui)
    implementation(libs.compose.ui.tooling.prev)
    implementation(libs.compose.material3)
    implementation(libs.activity.compose)
    implementation(libs.lifecycle.viewmodel)
    implementation(libs.coroutines.android)
    debugImplementation(libs.compose.ui.tooling)
}
