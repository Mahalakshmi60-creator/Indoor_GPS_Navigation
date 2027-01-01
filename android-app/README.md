# IndoorNav Android Logger & Live PDR App

A local-only Kotlin + Jetpack Compose Android application matching the `indoor_nav` Python pipeline schema.

## Features
- Records accelerometer, gyroscope, magnetometer, and barometer (when available) using Android's monotonic sensor clock (`event.timestamp` in nanoseconds).
- Clearly flags unavailable sensors (e.g., phones without a barometer).
- Exports `sensors.csv` and `metadata.json` via Android's standard share sheet (`FileProvider`).
- Includes all 6 screens: **Session**, **Sensors**, **Live Nav**, **Floor Plan**, **Summary**, and **Settings**.
- Runs an on-device **raw PDR fallback** live path plot with an explicit notice when no ML checkpoint is installed.
- Requires **no location permission, no account, and no cloud server**.

## Build & Install (Requires Android Studio / SDK 34 + JDK 17)
1. Open `android-app/` in Android Studio (Koala or newer).
2. Let Gradle sync (downloads Compose BOM and AndroidX dependencies).
3. Connect an Android device (API 26+) or start an emulator and click **Run**.

> **Validation Status:** This Windows workspace does not currently have Java/Gradle/Android SDK installed, so Gradle compilation and physical-device testing could not be executed here and remain outstanding on a machine with Android Studio.
