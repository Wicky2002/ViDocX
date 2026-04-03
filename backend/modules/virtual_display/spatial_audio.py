from pydub import AudioSegment
from gtts import gTTS
import os
import time
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Setup temporary directory for audio files
AUDIO_DIR = Path("data/audio")
AUDIO_DIR.mkdir(parents=True, exist_ok=True)

# Configure FFmpeg path for Windows (uncomment and set path if needed)
# Example: AudioSegment.converter = r"C:\ffmpeg\bin\ffmpeg.exe"
# Example: AudioSegment.ffmpeg = r"C:\ffmpeg\bin\ffmpeg.exe"
# AudioSegment.ffprobe = r"C:\ffmpeg\bin\ffprobe.exe"

class SpatialAudioEngine:
    def __init__(self):
        logger.info("Spatial Audio Engine Initialized.")
        self._verify_ffmpeg()

    def _verify_ffmpeg(self):
        """Verify FFmpeg is accessible by pydub."""
        try:
            # Try to create a simple audio segment to verify FFmpeg works
            test_audio = AudioSegment.silent(duration=100)
            logger.info("FFmpeg verification successful.")
        except Exception as e:
            logger.error(f"FFmpeg verification failed: {e}")
            logger.error("Please install FFmpeg and/or set the path explicitly:")
            logger.error("  AudioSegment.converter = r'C:\\path\\to\\ffmpeg.exe'")
            logger.error("  AudioSegment.ffmpeg = r'C:\\path\\to\\ffmpeg.exe'")
            logger.error("  AudioSegment.ffprobe = r'C:\\path\\to\\ffprobe.exe'")

    def calculate_pan(self, bbox):
        """
        Maps the X-axis (0-1000) to Audio Pan (-1.0 to 1.0)
        bbox = [x1, y1, x2, y2]
        """
        # Find the center X of the bounding box
        center_x = (bbox[0] + bbox[2]) / 2
        
        # Convert 0 -> 1000 range to -1.0 (Left) -> 1.0 (Right)
        pan_value = (center_x - 500) / 500.0
        
        # Clamp values just to be safe
        return max(-1.0, min(1.0, pan_value))

    def calculate_volume(self, bbox):
        """
        Maps the Y-axis (0-1000) to Volume depth.
        Items at the top of the page (Y=0) are foreground (louder).
        Items at the bottom (Y=1000) are background (quieter).
        """
        center_y = (bbox[1] + bbox[3]) / 2
        
        # Attenuate up to -15 dB for items at the very bottom of the page
        max_attenuation_db = -15.0 
        volume_change = (center_y / 1000.0) * max_attenuation_db
        
        return volume_change

    def render_element(self, text: str, bbox: list, element_id: str):
        """
        Takes text and its bounding box, generates speech, and applies spatial mapping.
        """
        temp_file = AUDIO_DIR / f"temp_{element_id}.mp3"
        output_file = AUDIO_DIR / f"spatial_{element_id}.wav"
        
        try:
            # 1. Generate Mono Speech using gTTS
            logger.info(f"Generating speech for element '{element_id}': {text[:50]}...")
            
            try:
                tts = gTTS(text=text, lang='en', slow=False)
                tts.save(str(temp_file))
                logger.info(f"gTTS saved temp file: {temp_file}")
            except Exception as e:
                logger.error(f"gTTS failed to generate speech: {e}")
                raise
            
            # Wait for file to be fully written and released by gTTS
            # This prevents race conditions on Windows where file locks may persist
            time.sleep(0.1)
            
            # Verify the file exists and has content
            if not temp_file.exists():
                raise FileNotFoundError(f"gTTS did not create temp file: {temp_file}")
            
            file_size = temp_file.stat().st_size
            if file_size == 0:
                raise ValueError(f"gTTS created empty file: {temp_file}")
            
            logger.info(f"Temp file verified: {file_size} bytes")
            
            # 2. Load the audio into PyDub
            try:
                logger.info(f"Loading audio file with pydub...")
                audio = AudioSegment.from_mp3(str(temp_file))
                logger.info(f"Audio loaded successfully: {len(audio)}ms duration")
            except FileNotFoundError as e:
                logger.error(f"Pydub could not find file: {e}")
                logger.error(f"File exists: {temp_file.exists()}, Size: {temp_file.stat().st_size if temp_file.exists() else 'N/A'}")
                raise
            except Exception as e:
                logger.error(f"Pydub failed to load MP3. This usually means FFmpeg is not found or configured correctly.")
                logger.error(f"Error details: {type(e).__name__}: {e}")
                logger.error(f"File path: {temp_file}")
                logger.error(f"File exists: {temp_file.exists()}")
                if temp_file.exists():
                    logger.error(f"File size: {temp_file.stat().st_size} bytes")
                raise

            # 3. Apply the Spatial Translation Algorithm
            logger.info(f"Applying spatial effects (pan={self.calculate_pan(bbox):.2f}, volume={self.calculate_volume(bbox):.2f}dB)...")
            
            try:
                pan_value = self.calculate_pan(bbox)
                volume_change = self.calculate_volume(bbox)

                # Apply panning (Left/Right)
                spatial_audio = audio.pan(pan_value)
                
                # Apply depth (Volume fade)
                spatial_audio = spatial_audio + volume_change
                
                logger.info(f"Spatial effects applied successfully")
            except Exception as e:
                logger.error(f"Failed to apply spatial effects: {e}")
                raise

            # 4. Save the spatially rendered file
            try:
                logger.info(f"Exporting final WAV file: {output_file}")
                spatial_audio.export(str(output_file), format="wav")
                logger.info(f"WAV export successful: {output_file}")
            except Exception as e:
                logger.error(f"Failed to export WAV file: {e}")
                raise

            # 5. Clean up the temp file
            try:
                if temp_file.exists():
                    os.remove(temp_file)
                    logger.info(f"Cleaned up temp file: {temp_file}")
            except Exception as e:
                logger.warning(f"Failed to delete temp file {temp_file}: {e}")
                # Don't raise - the main operation succeeded

            logger.info(f"Element '{element_id}' rendered successfully")
            return str(output_file)
            
        except Exception as e:
            logger.error(f"render_element failed for '{element_id}': {type(e).__name__}: {e}")
            
            # Clean up any partial files
            try:
                if temp_file.exists():
                    logger.info(f"Cleaning up temp file after error: {temp_file}")
                    os.remove(temp_file)
            except Exception as cleanup_error:
                logger.warning(f"Could not clean up temp file: {cleanup_error}")
            
            try:
                if output_file.exists():
                    logger.info(f"Cleaning up partial output file: {output_file}")
                    os.remove(output_file)
            except Exception as cleanup_error:
                logger.warning(f"Could not clean up output file: {cleanup_error}")
            
            raise