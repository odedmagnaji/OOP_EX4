# Video recording compatibility

`RaceSessionRecorder` tries the configured codec first (H.264 `avc1` by default),
then verifies each candidate by encoding and decoding four frames through the
active OpenCV backend. If H.264 fails that runtime check, it falls back to
`mp4v`; recording finalization independently decodes every output frame and
checks the selected codec, dimensions, and frame rate.

On the Windows environment tested for Stage 6B, the project virtual environment
uses Python 3.14.3 and OpenCV 5.1.0 with its FFmpeg backend enabled. An `avc1`
MP4 encoded four frames, reported `h264` on decode, and decoded all four frames.
The `H264` alias also encoded and decoded four frames; OpenCV mapped it to the
`avc1` MP4 tag. The verified fallback `mp4v` decoded four frames and reported
`FMP4`. OpenCV emitted a missing `openh264-2.7.0-win64.dll` warning during the
H.264 probe, but the produced MP4 still passed the runtime encode/decode check.

The system `ffmpeg` executable is not installed (`Get-Command ffmpeg` returned
no result). OpenCV's VideoWriter does not expose MP4 `faststart` metadata
placement, so this environment cannot remux recordings with `-movflags
+faststart`. When the system `ffmpeg` executable is available, finalization
copies the encoded streams into faststart MP4 files and verifies those files
again. The current environment produces H.264 MP4 files without that remux.
