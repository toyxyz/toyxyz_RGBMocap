# macOS standalone app build

`installer/macos/build_app.sh` produces a distributable `RGB Mo Cap.app` for
Apple Silicon. It is a bootstrap bundle: it ships the application source, a
self-contained FFmpeg and the prebuilt native motion-correction module, then
installs the pinned Python runtimes on first launch.

Users need **no Homebrew, no CMake and no Xcode command line tools**.

## Requirements

- Apple Silicon Mac (arm64). Intel is not supported.
- macOS 14 or newer (developed and tested on macOS 27.0.1).
- ~1 GB of download and ~7 GB of free disk on first launch.
- Blender is optional and only needed for Blender project export and retargeting.

## Build

```sh
installer/macos/build_app.sh --version 1.0.0
```

Outputs into `build/macos/`:

- `RGB Mo Cap.app` — the bundle (~84 MB)
- `RGB-Mo-Cap-<version>-macos-arm64.zip` — distributable (~39 MB)

`installer/macos/Info.plist` ships the placeholder identifier
`com.example.rgbmocap`. `example.com` is reserved by RFC 2606, so the default can
never collide with a real vendor, and the template stays free of anyone's
personal domain. Pass `--bundle-id` to set your own reverse-DNS identifier when
publishing:

```sh
installer/macos/build_app.sh --version 1.0.0 --bundle-id com.yourcompany.rgbmocap
```

The identifier is what LaunchServices, the privacy (TCC) entries and any future
App Store/Sparkle identity key off, so choose one you control and keep using it:
changing it later makes macOS treat the app as a different application.

The build machine needs `ffmpeg` and `ffprobe` on `PATH` (Homebrew is fine
here, at build time only). They are copied into the bundle with their
non-system dylibs, relinked to `@loader_path`, and ad-hoc signed. Users never
install FFmpeg themselves.

No model weights are bundled. Users obtain them through **Model Manager**;
SMPL-X and MANO require registration with the Max Planck Institute and are
licensed for non-commercial research use only.

## Sign and notarize

Both are required for a download that opens without a Gatekeeper warning:

```sh
installer/macos/build_app.sh --version 1.0.0 \
    --bundle-id com.yourcompany.rgbmocap \
    --sign "Developer ID Application: <Name> (<TEAMID>)" \
    --notary-profile rgbmocap
```

Create the notarization profile once with `xcrun notarytool store-credentials`
(an App Store Connect API key or an app-specific password). The script signs
nested code first, then the app with the hardened runtime and the entitlements
in `installer/macos/entitlements.plist` (JIT and unsigned executable memory,
which Python and PyTorch require), submits for notarization, staples the
ticket, and checks the result with `spctl`.

Without `--sign` the bundle is ad-hoc signed: it runs on the build machine but
Gatekeeper blocks it elsewhere.

## How the bundle works

- `Contents/MacOS/RGBMoCap` is a small Mach-O launcher (`main.c`). A Mach-O
  entry point is required for the hardened runtime and notarization; it execs
  `Contents/Resources/launcher.sh` and keeps the bundle identity, so the Dock
  and menu bar show "RGB Mo Cap" rather than the interpreter.
- On first launch the launcher copies the payload to
  `~/Library/Application Support/RGB Mo Cap/app` and runs `install.sh` there.
  Nothing is written inside the signed bundle, so the signature stays valid and
  the app can repair itself.
- Later launches start immediately.
- Logs: `~/Library/Logs/RGBMoCap.log`.

## Licensing

The bundled FFmpeg build identifies as GPLv3+; redistribution obligations
remain, as already noted in `THIRD_PARTY_NOTICES.md`. SMPL-X, MANO and SMPL-H
are distributed by the Max Planck Institute under non-commercial research
licences and are not included.
