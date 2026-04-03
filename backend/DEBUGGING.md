# Debugging Guide for ViDocX Backend

## Recent Improvements

Both `main.py` and `spatial_audio.py` have been updated with comprehensive logging and error handling.

## Running the Server

```bash
cd backend
uvicorn main:app --reload
```

## What to Look For

### 1. Server Startup Logs

When the server starts, you should see:

```
INFO:__main__:Booting up AI and Audio models...
INFO:__main__:Document classifier initialized successfully
INFO:__main__:Spatial Audio Engine Initialized.
INFO:__main__:FFmpeg verification successful.
INFO:__main__:Audio engine initialized successfully
```

**If FFmpeg verification fails:**
- See `backend/modules/virtual_display/FFMPEG_SETUP.md`
- The error message will tell you exactly what's wrong

### 2. Document Processing Logs

When you upload a document via `/api/v1/document/process`, you'll see detailed logs:

```
INFO:__main__:Processing document: sample.pdf
INFO:__main__:File saved to: data/temp/sample.pdf
INFO:__main__:Starting PDF ingestion...
INFO:__main__:PDF ingestion complete: 5 pages
INFO:__main__:Processing page 1...
INFO:__main__:Page 1 classified: 247 words detected
INFO:__main__:Generating Spatial Audio for first 3 words (testing mode)...
INFO:__main__:Generating speech for element 'page0_word0': Hello...
INFO:__main__:gTTS saved temp file: data/audio/temp_page0_word0.mp3
INFO:__main__:Temp file verified: 4523 bytes
INFO:__main__:Loading audio file with pydub...
INFO:__main__:Audio loaded successfully: 1250ms duration
INFO:__main__:Applying spatial effects (pan=0.35, volume=-4.25dB)...
INFO:__main__:Spatial effects applied successfully
INFO:__main__:Exporting final WAV file: data/audio/spatial_page0_word0.wav
INFO:__main__:WAV export successful: data/audio/spatial_page0_word0.wav
INFO:__main__:Cleaned up temp file: data/audio/temp_page0_word0.mp3
INFO:__main__:Element 'page0_word0' rendered successfully
INFO:__main__:Audio 1/3 generated successfully
```

### 3. Common Error Scenarios

#### FFmpeg Not Found

```
ERROR:spatial_audio:Pydub failed to load MP3. This usually means FFmpeg is not found or configured correctly.
ERROR:spatial_audio:Error details: FileNotFoundError: [WinError 2] The system cannot find the file specified
```

**Solution:** Configure FFmpeg (see FFMPEG_SETUP.md)

#### Corrupted MP3 File

```
ERROR:spatial_audio:gTTS created empty file: data/audio/temp_page0_word0.mp3
```

**Possible causes:**
- Network issues with gTTS Google servers
- Antivirus blocking file creation
- Disk space issues

#### File Lock/Race Condition

```
ERROR:spatial_audio:Pydub could not find file: [Errno 13] Permission denied
```

**Solution:** The code now includes `time.sleep(0.1)`. If this persists, increase the delay in `spatial_audio.py` line 88.

## Testing Individual Components

### Test Spatial Audio Directly

Create a test script `test_audio.py`:

```python
from modules.virtual_display.spatial_audio import SpatialAudioEngine

engine = SpatialAudioEngine()

# Test with a simple word
bbox = [250, 100, 350, 120]  # [x1, y1, x2, y2]
audio_path = engine.render_element("Hello", bbox, "test_word")
print(f"Audio created: {audio_path}")
```

Run:
```bash
python test_audio.py
```

### Check FFmpeg Installation

```bash
ffmpeg -version
```

Should show version info if properly installed.

## Log Levels

To see more detailed logs, set the log level in the code:

```python
logging.basicConfig(level=logging.DEBUG)  # Change from INFO to DEBUG
```

## File Cleanup

The system now automatically cleans up:
- ✅ Temp MP3 files (always deleted after processing)
- ✅ Temp uploaded PDFs (deleted after processing)
- ✅ Partial files on errors (cleaned up automatically)

Final WAV files are kept in `data/audio/spatial_*.wav` for the frontend to use.

## Getting Help

If you encounter errors:

1. Check the console logs - they now show the exact step that failed
2. Look for the error type (FileNotFoundError, FFmpegNotFound, etc.)
3. Check the file sizes in the logs - helps identify empty/corrupted files
4. Review the full traceback for the exact line number

The logging is designed to be self-explanatory and point you to the solution.
