[app]
title = Daud
package.name = daud
package.domain = org.daud
source.dir = .
source.include_exts = py,png,tflite,db
version = 1.0.0
requirements = python3, opencv-python, numpy, mediapipe, tensorflow, sqlite3, requests
orientation = landscape
android.permissions = CAMERA, INTERNET
android.api = 31
android.minapi = 21
android.ndk = 25b
android.sdk = 31
android.build_tools_version = 34.0.0
android.skip_update = True
android.arch = arm64-v8a
icon.filename = icon.png

[buildozer]
log_level = 2