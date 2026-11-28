# Conventions for apps built from this template

- Kotlin + Jetpack Compose + Material3; minSdk 26, target/compile 35; JDK 17.
- Dependencies go in `android/gradle/libs.versions.toml`; no hard-coded versions in build files.
- Never hard-code the GitHub repo: use `BuildConfig.UPDATE_REPO`.
- Releases are only made by CI (`build-N` tags). Don't hand-upload APKs; don't change the signing key alias (`release`).
- The signing key lives in `~/.config/<repo-slug>/release.p12` + `release.pass`; never commit it.
- Keep the Updater + UpdateCard in every app; show `UpdateCard(always = true)` on a settings screen.
- Local compile check: `cd android && ./gradlew assembleDebug` (JDK/SDK may live in `~/android-tools`).
