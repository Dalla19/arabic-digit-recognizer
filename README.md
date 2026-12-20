# Arabic-Indic Digit Recognizer (offline)

Flutter Android app that reads a handwritten Arabic-Indic number from a photo and
recognises it entirely on the phone. The trained model (`assets/models/digit_cnn.tflite`,
864 KB) ships inside the APK, so the app works with no internet and no server.

- **Model:** the Custom CNN from the notebook (28x28x1 input, 10 softmax outputs),
  converted from `custom_cnn.keras` to TFLite and verified against the Keras model.
- **Preprocessing** (`lib/digit_pipeline.dart`): blue ink first, dark ink as fallback,
  adaptive threshold, morphological close, ruled-line removal, connected components,
  row grouping, box merging, crop, scale the long side to 20 px, centre on a 28x28
  white canvas.
- **No network:** the app declares no INTERNET permission.

## Push this to a new GitHub repo

From inside this folder:

```bash
git init
git add .
git commit -m "Offline Arabic-Indic digit recognizer"
git branch -M main
git remote add origin https://github.com/<your-username>/<new-repo>.git
git push -u origin main
```

Create the empty repo on GitHub first (no README, no .gitignore), then run the
commands above. The push starts the build automatically.

## Get the APK

1. Open the repo on GitHub, then the **Actions** tab.
2. The run **Build release APK** takes about 5-10 minutes.
3. Open the finished run and download the artifact **arabic-digit-recognizer-apk**.
4. Unzip it: `app-release.apk`. Copy that to the phone and install it
   (allow "install unknown apps" for your file manager).

The release build is signed with the debug key, which is normal for a private
sideloaded app. It installs fine; it just cannot be published on Google Play as is.

## Build locally (optional)

```bash
flutter pub get
flutter test
flutter build apk --release
```

Requires Flutter 3.50.3 (the version the workflow pins) and JDK 17.

## Layout

```
lib/main.dart             UI: camera/gallery, results, Arabic RTL
lib/digit_pipeline.dart   photo -> digit boxes -> 28x28 model inputs (pure Dart)
assets/models/digit_cnn.tflite
test/digit_pipeline_test.dart
.github/workflows/build_apk.yml
```
