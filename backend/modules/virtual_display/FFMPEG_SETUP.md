# FFmpeg Configuration for spatial_audio.py

## If you get FFmpeg-related errors

The `spatial_audio.py` module now includes detailed error logging. If pydub cannot find FFmpeg, you'll see error messages in the console.

### Option 1: Add FFmpeg to System PATH (Recommended)

1. Download FFmpeg from: https://ffmpeg.org/download.html
2. Extract to a folder (e.g., `C:\ffmpeg`)
3. Add `C:\ffmpeg\bin` to your system PATH environment variable
4. Restart your terminal/IDE

### Option 2: Set FFmpeg Path Explicitly in Code

Edit `spatial_audio.py` and uncomment/modify lines 17-19:

```python
# Configure FFmpeg path for Windows (uncomment and set path if needed)
AudioSegment.converter = r"C:\ffmpeg\bin\ffmpeg.exe"
AudioSegment.ffmpeg = r"C:\ffmpeg\bin\ffmpeg.exe"
AudioSegment.ffprobe = r"C:\ffmpeg\bin\ffprobe.exe"
```

Replace `C:\ffmpeg\bin\` with your actual FFmpeg installation path.

### Verify FFmpeg Installation

Run this command in your terminal:
```bash
ffmpeg -version
```

If it shows version information, FFmpeg is properly installed and accessible.

## Troubleshooting

### The script logs detailed error messages now:

- **gTTS errors**: Issues generating speech from text
- **File access errors**: Race conditions or permission issues
- **FFmpeg errors**: Missing or misconfigured FFmpeg
- **Export errors**: Issues creating the final WAV file

### Common Issues:

1. **"FFmpeg verification failed"** on initialization
   - FFmpeg is not installed or not in PATH
   - Follow Option 1 or 2 above

2. **"Pydub failed to load MP3"** 
   - FFmpeg cannot be found
   - The temp MP3 file is corrupted (check file size in logs)

3. **Empty or corrupted temp file**
   - Network issues with gTTS
   - Antivirus blocking file creation
   - Check the logged file size

4. **File lock errors on Windows**
   - The code now includes a `time.sleep(0.1)` delay after gTTS saves
   - This should prevent race conditions
   - If issues persist, increase the delay value

## Testing

After configuration, the `_verify_ffmpeg()` method runs automatically when you create a `SpatialAudioEngine` instance. Check the console for:

```
INFO:__main__:Spatial Audio Engine Initialized.
INFO:__main__:FFmpeg verification successful.
```

If you see these messages, FFmpeg is working correctly.
