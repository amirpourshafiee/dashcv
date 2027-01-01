#!/bin/bash
# Android phone, from a Mac or Linux computer with the phone on USB:   bash run-android.sh          (add --quick for a trial)
# It copies the test to the phone's folder for temporary files, runs it, fetches the result and removes the test. Nothing is installed.
cd "$(dirname "$0")" || exit 1
say() { printf '%s\n' "$*"; }
adb=$(command -v adb || true); for p in "$HOME/Library/Android/sdk/platform-tools/adb" "$HOME/Android/Sdk/platform-tools/adb" /opt/homebrew/bin/adb /usr/local/bin/adb; do [ -n "$adb" ] || { [ -x "$p" ] && adb=$p; }; done
if [ -z "$adb" ]; then say "The program adb is missing. On a Mac with Homebrew: brew install --cask android-platform-tools"; say "Or download it from https://developer.android.com/tools/releases/platform-tools"; exit 1; fi
state=$("$adb" get-state 2>&1)
if [ "$state" != device ]; then say "No phone is ready ($state)."; say "On the phone: Settings, About phone, tap Build number seven times. Then Settings, System, Developer options, turn on USB debugging."; say "Plug it in, unlock it and allow this computer. If several phones are connected, unplug the others."; exit 1; fi
sh() { "$adb" shell "$@" < /dev/null; }
name=$(sh getprop ro.product.model | tr -d '\r'); system=$(sh getprop ro.build.version.release | tr -d '\r'); bits=$(sh getprop ro.product.cpu.abilist64 | tr -d '\r')
case $bits in *arm64-v8a*) ;; *) say "$name has no 64-bit ARM system."; exit 1 ;; esac
say "$name, Android $system. Copying about 160 MB."
there=/data/local/tmp/devicetest; awake=$(sh settings get global stay_on_while_plugged_in | tr -d '\r')
clean() { case $awake in ''|null) sh settings delete global stay_on_while_plugged_in ;; *) sh settings put global stay_on_while_plugged_in "$awake" ;; esac > /dev/null 2>&1; sh rm -rf $there; }
trap clean EXIT; trap 'exit 1' INT TERM
sh rm -rf $there; sh mkdir -p $there && "$adb" push android/devicetest android/libonnxruntime.so data $there > /dev/null || { say "Copying failed."; exit 1; }
sh svc power stayon true; sh input keyevent KEYCODE_WAKEUP  # with the screen off, the phone would move the test to its slow cores
say "Airplane mode on, other apps closed, phone out of its case. Leave it alone until the end."
more=$( [ $# = 0 ] || printf " %q" "$@")
sh "cd $there && chmod 755 devicetest && DEVICE_NAME='$name, Android $system' LD_LIBRARY_PATH=$there ./devicetest data result.jsonl$more"; code=$?
out=result-$(printf %s "$name" | tr -c 'A-Za-z0-9\n' -)-$(date +%Y%m%d-%H%M).jsonl
"$adb" pull $there/result.jsonl "$out" > /dev/null || { say "No result to fetch. Please send the text above."; exit 1; }
[ $code = 0 ] || say "It ended early (code $code); the file holds what was measured."
say "Send back this file: $PWD/$out"
