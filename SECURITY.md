# Security Policy

## Scope and Design Guarantees

MotionGraph is designed for strictly local video processing, training, and evaluation:

- **No telemetry or hidden network calls:** MotionGraph never uploads videos, predictions, or usage data to external servers.
- **Safe model serialization:** Model weights are stored in `.safetensors` format alongside plain JSON configuration sidecars; arbitrary `pickle` deserialization is avoided for MotionGraph checkpoints.
- **Safe subprocess handling:** External commands are never invoked via `shell=True`.
- **Bounded video buffering:** Video streaming enforces configurable frame and clip buffer bounds (`max_frames_in_memory`) to prevent uncontrolled memory exhaustion on long or malformed videos.
- **No facial recognition or identity tracking:** MotionGraph recognizes action patterns only and does not identify individuals.

## Reporting a Vulnerability

If you discover a security issue, please open a private security advisory on the GitHub repository (`waybe123/MotionGraph`) or contact the maintainer before public disclosure.
