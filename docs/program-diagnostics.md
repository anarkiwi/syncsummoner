# Attributing a capture failure

Save a report with the program loaded. Repeat after changing one of firmware,
program, or rig configuration. Keep the same local program mirror for each
capture as the one used to provision the card.

```sh
syncsummoner device doctor --format 1080p30 > before.json
syncsummoner device doctor --format 1080p30 --baseline before.json > after.json
```

Read the device ID and firmware alongside the local reference hashes. A
local hash identifies the candidate file on the host. It cannot verify the
bytes running on the FPGA. New takes retain the available identity at capture
time. Missing historical fields stay unknown. For a sweep the latest attempt
is inspected, including a recorded load fault even when no video was saved.

Use the same prepared clip and format for a Passthru control and each suspect
program. Keep the video with its sidecars. Offline reports need no hardware.

```sh
syncsummoner device doctor --takes control.mkv suspect.mkv > first.json
syncsummoner device doctor --baseline first.json --takes control2.mkv suspect2.mkv > second.json
```

Compare one take per program. Reports with issues exit 1 and still contain JSON.
The comparison lists changes in live checks or in recorded identity and issue
categories. Read individual capture counts for severity. Loss spans use
zero-based clip frames and exclude the end. Missing and signal-loss counts can
overlap. Do not sum them.

* Missed flips implicate source cadence. Sequence gaps indicate missing
  camera buffers. Check transport and host load before blaming the program.
* Error buffers and signal loss confined to one program with clean sequence
  numbers warrant a repeat with fixed settings and a known-good program.
  They cannot isolate firmware, bitstream, signal path or card by themselves.
* With competing clock solutions, extend the moving clip and check the
  Passthru leads. Keep ambiguous samples out of training.
