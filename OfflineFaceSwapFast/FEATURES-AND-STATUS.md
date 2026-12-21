# Offline Face Swap — Fast project

## Requested product requirements
- Fully offline after installation; no accounts, API keys, tokens, credits, subscriptions, watermarks, or daily generation quotas.
- No artificial app-imposed daily generation limit. Practical limits remain phone RAM, heat, battery, storage, and processing time.
- Photo face swapping and video face swapping.
- Multiple faces per photo/video, with per-person source assignment and preview.
- Compressed JPG/PNG and MP4 export; selectable 480p, 720p, and 1080p video output.
- No network permission in the Android manifest.

## Actual implementation status — read before building
This is an **experimental prototype**, not the requested complete app. It currently attempts a single-reference-face geometric overlay on video frames using Android's legacy `FaceDetector`. It does **not** implement multi-face selection/assignment, photo output, identity-preserving neural face swapping, face tracking, blending, or audio preservation. The generated video is intended to be silent. Encoder behavior and APK build/runtime have not been verified.

## Build using GitHub Actions from a phone
1. Extract this ZIP on your Android phone.
2. Create a separate GitHub repository for this project.
3. Upload the extracted contents, preserving paths and including the hidden `.github/workflows/build.yml` file. Do not upload only the ZIP.
4. Commit to `main`, then open **Actions** and run **Build APK**.
5. If the workflow succeeds, download the corresponding artifact and extract the APK.

## Licensing and use
The app itself does not impose an online quota or perform online moderation. This does not remove applicable laws, consent requirements, or third-party model/software license terms. Only use images and videos you have permission to edit. No claim is made that either project is a tested or unrestricted production application.
