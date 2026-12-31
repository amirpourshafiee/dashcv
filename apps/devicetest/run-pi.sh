#!/bin/bash
# Raspberry Pi or another ARM board with 64-bit Linux:   bash run-pi.sh          (add --quick for a trial of about a minute)
cd "$(dirname "$0")" || exit 1
say() { printf '%s\n' "$*"; }
if [ "$(uname -m)" != aarch64 ] || [ "$(getconf LONG_BIT)" != 64 ]; then say "This system is $(uname -m), $(getconf LONG_BIT)-bit, and the test needs 64-bit ARM. On a Raspberry Pi install the 64-bit Raspberry Pi OS: in Raspberry Pi Imager choose 'Raspberry Pi OS (64-bit)'."; exit 1; fi
say "Close other programs. Use the board's own power supply. The full test takes a while on a Raspberry Pi 3, perhaps an hour or more."
out=result-$(hostname | tr -cd 'A-Za-z0-9-')-$(date +%Y%m%d-%H%M).jsonl
chmod +x linux/devicetest 2>/dev/null
linux/devicetest data "$out" "$@" || { say "It stopped. Please send the text above."; exit 1; }
say "Send back this file: $PWD/$out"
