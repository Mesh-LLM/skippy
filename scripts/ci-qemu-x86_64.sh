#!/usr/bin/env bash
# Ubuntu 24.04's QEMU 8.2 can crash before the CLI even prints its version.
# Use the static emulator from Ubuntu 26.04 without changing the build host.
set -euo pipefail

directory="$(mktemp -d "${RUNNER_TEMP:?}/skippy-qemu.XXXXXXXX")"
archive="$directory/qemu-user.deb"
trap 'rm -f "$archive"' EXIT

package=qemu-user_10.2.1+ds-1ubuntu3_amd64.deb
checksum=e6bdaac070232a44b8657cad84ac0853d84b7167b55af82370af040291f55bd8
curl --fail --location --proto '=https' --silent --show-error --retry 3 --max-time 180 \
  --output "$archive" "https://archive.ubuntu.com/ubuntu/pool/universe/q/qemu/$package"
printf '%s  %s\n' "$checksum" "$archive" | sha256sum --check --quiet
dpkg-deb --fsys-tarfile "$archive" | tar -x -C "$directory" --strip-components=3 ./usr/bin/qemu-x86_64
"$directory/qemu-x86_64" --version
printf '%s\n' "$directory" >> "${GITHUB_PATH:?}"
