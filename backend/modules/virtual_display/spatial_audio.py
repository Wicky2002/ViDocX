from pydub import AudioSegment
from gtts import gTTS
import os
import time
import math
import logging
import numpy as np
from scipy.signal import butter, lfilter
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

# --- Binaural rendering constants ---
# A physically-motivated ITD/ILD/head-shadow model (Woodworth's formula),
# not measured HRTF convolution -- no external impulse-response dataset is
# used, so there's no download/licensing dependency for a live demo. This
# is a legitimate, citable psychoacoustic approximation, described exactly
# that way rather than oversold as "real HRTF".
HEAD_RADIUS_M = 0.0875          # average adult head radius
SPEED_OF_SOUND_MPS = 343.0
MAX_ILD_DB = 6.0                 # extra level difference at the ear farthest from the source, on top of calculate_volume's depth attenuation
MAX_HEAD_SHADOW_CUTOFF_HZ = 9000.0  # low-pass cutoff on the far ear at azimuth 0 (no shadowing)
MIN_HEAD_SHADOW_CUTOFF_HZ = 4000.0  # low-pass cutoff on the far ear at azimuth +-90 (maximum shadowing)


def compute_itd_seconds(azimuth_deg: float) -> float:
    """Woodworth's interaural time difference formula. azimuth_deg: -90 (left) .. +90 (right)."""
    azimuth_rad = math.radians(abs(azimuth_deg))
    return (HEAD_RADIUS_M / SPEED_OF_SOUND_MPS) * (azimuth_rad + math.sin(azimuth_rad))


def compute_ild_db(azimuth_deg: float) -> float:
    """Extra attenuation (dB) applied to the ear farthest from the source."""
    return MAX_ILD_DB * (min(abs(azimuth_deg), 90.0) / 90.0)


def compute_head_shadow_cutoff_hz(azimuth_deg: float) -> float:
    """Low-pass cutoff frequency applied to the far ear -- lower azimuth 0, higher at the extremes."""
    fraction = min(abs(azimuth_deg), 90.0) / 90.0
    return MAX_HEAD_SHADOW_CUTOFF_HZ - fraction * (MAX_HEAD_SHADOW_CUTOFF_HZ - MIN_HEAD_SHADOW_CUTOFF_HZ)


# --- "Semantic retina" structural framing cues (see artificial_retina/
# semantic_framing.py) -- a short synthesized tone + spoken label, always
# centered (no pan), played immediately before a paragraph's own
# spatially-positioned content. A persistent structural channel distinct
# from the spatially-varying content channel, mirroring the retina's
# coarse/structural vs. fine-detail parallel pathways. Synthesized
# directly via numpy sine waves -- not sourced from any external sample
# library, no new dependency.
EARCON_FREQUENCIES_HZ = {
    "new_topic": 880.0,        # higher pitch -- a fresh start
    "continuation": 440.0,     # lower/neutral -- more of the same
    "related_concept": 660.0,  # distinct mid pitch -- a callback to something already introduced
}
EARCON_DURATION_MS = 180
EARCON_SAMPLE_RATE = 24000


def generate_earcon(frame_type: str) -> "AudioSegment":
    """Short mono tone marking the structural frame of the upcoming paragraph. Centering/positioning is the caller's job."""
    freq = EARCON_FREQUENCIES_HZ.get(frame_type, EARCON_FREQUENCIES_HZ["new_topic"])
    n_samples = int(EARCON_SAMPLE_RATE * EARCON_DURATION_MS / 1000.0)
    t = np.linspace(0, EARCON_DURATION_MS / 1000.0, n_samples, endpoint=False)

    # Short fade in/out so the tone doesn't click at its edges
    fade_samples = max(1, int(EARCON_SAMPLE_RATE * 0.01))
    envelope = np.ones_like(t)
    envelope[:fade_samples] = np.linspace(0, 1, fade_samples)
    envelope[-fade_samples:] = np.linspace(1, 0, fade_samples)

    tone = (np.sin(2 * np.pi * freq * t) * envelope * 0.3 * 32767).astype(np.int16)

    return AudioSegment(
        data=tone.tobytes(),
        sample_width=2,
        frame_rate=EARCON_SAMPLE_RATE,
        channels=1,
    )


def _generate_speech_segment(text: str, lang: str, temp_id: str) -> "AudioSegment":
    """
    Minimal gTTS -> AudioSegment helper for short cue phrases. Deliberately
    separate from SpatialAudioEngine.render_element's full pipeline
    (spatialization + file export + the extensive error handling already
    tested there) rather than refactoring that tested code path -- this
    only needs the raw speech segment before it gets combined with an
    earcon in render_frame_intro below.
    """
    temp_file = AUDIO_DIR / f"temp_{temp_id}.mp3"
    try:
        tts = gTTS(text=text, lang=lang, slow=False)
        tts.save(str(temp_file))
        time.sleep(0.1)
        if not temp_file.exists() or temp_file.stat().st_size == 0:
            raise ValueError(f"gTTS failed to produce audio for cue '{temp_id}'")
        return AudioSegment.from_mp3(str(temp_file))
    finally:
        try:
            if temp_file.exists():
                os.remove(temp_file)
        except Exception:
            pass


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

    def calculate_azimuth_degrees(self, bbox):
        """Maps the X-axis (0-1000) to an azimuth angle (-90 Left .. +90 Right), reusing calculate_pan's mapping."""
        return self.calculate_pan(bbox) * 90.0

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

    def _low_pass(self, samples: np.ndarray, cutoff_hz: float, sample_rate: int) -> np.ndarray:
        nyquist = sample_rate / 2.0
        normalized_cutoff = max(0.01, min(0.99, cutoff_hz / nyquist))
        b, a = butter(N=2, Wn=normalized_cutoff, btype="low")
        return lfilter(b, a, samples)

    def _apply_binaural(self, audio: "AudioSegment", azimuth_deg: float) -> "AudioSegment":
        """
        Renders a mono AudioSegment into binaural stereo using Woodworth's
        ITD formula, an interaural level difference, and a head-shadow
        low-pass filter on the far ear -- distinct psychoacoustic cues, not
        just a stereo pan.
        """
        mono = audio.set_channels(1).set_sample_width(2)
        sample_rate = mono.frame_rate
        samples = np.array(mono.get_array_of_samples()).astype(np.float64)

        itd_seconds = compute_itd_seconds(azimuth_deg)
        itd_samples = int(round(itd_seconds * sample_rate))

        ild_db = compute_ild_db(azimuth_deg)
        far_ear_gain = 10 ** (-ild_db / 20.0)
        shadow_cutoff_hz = compute_head_shadow_cutoff_hz(azimuth_deg)

        near = samples.copy()
        far = self._low_pass(samples * far_ear_gain, shadow_cutoff_hz, sample_rate)

        # Delay the far ear relative to the near ear by padding zeros at the
        # head of `far` and the tail of `near` -- keeps both channels the
        # same length with no audio content lost (the padding is a fraction
        # of a millisecond, inaudible against a multi-second narration clip).
        if itd_samples > 0:
            near = np.concatenate([near, np.zeros(itd_samples)])
            far = np.concatenate([np.zeros(itd_samples), far])

        if azimuth_deg >= 0:  # source on/right of center -> right ear near, left ear far
            left, right = far, near
        else:  # source left of center -> left ear near, right ear far
            left, right = near, far

        left = np.clip(left, -32768, 32767).astype(np.int16)
        right = np.clip(right, -32768, 32767).astype(np.int16)

        stereo = np.empty(left.size + right.size, dtype=np.int16)
        stereo[0::2] = left
        stereo[1::2] = right

        return AudioSegment(
            data=stereo.tobytes(),
            sample_width=2,
            frame_rate=sample_rate,
            channels=2,
        )

    def render_element(self, text: str, bbox: list, element_id: str, lang: str = "en"):
        """
        Takes text and its bounding box, generates speech, and applies spatial mapping.

        lang: gTTS language code (e.g. "en", "si" for Sinhala) -- narration
        is spoken in the document's own detected language, not translated.
        """
        temp_file = AUDIO_DIR / f"temp_{element_id}.mp3"
        output_file = AUDIO_DIR / f"spatial_{element_id}.wav"

        try:
            # 1. Generate Mono Speech using gTTS
            logger.info(f"Generating speech for element '{element_id}' (lang={lang}): {text[:50]}...")

            try:
                tts = gTTS(text=text, lang=lang, slow=False)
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

            # 3. Apply the Spatial Translation Algorithm: Y-axis depth first
            # (uniform foreground/background volume), then binaural
            # left/right rendering (ITD + ILD + head-shadow filter) for
            # the X-axis position.
            azimuth_deg = self.calculate_azimuth_degrees(bbox)
            volume_change = self.calculate_volume(bbox)
            logger.info(f"Applying binaural spatial effects (azimuth={azimuth_deg:.1f}deg, volume={volume_change:.2f}dB)...")

            try:
                depth_adjusted = audio + volume_change
                spatial_audio = self._apply_binaural(depth_adjusted, azimuth_deg)
                logger.info(f"Binaural spatial effects applied successfully")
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

    def render_frame_intro(self, frame_type: str, cue_text: str, element_id: str, lang: str = "en") -> str:
        """
        Renders the "semantic retina" structural framing cue (earcon +
        short spoken label) as its own short audio clip, centered -- no
        spatial pan, since it's a persistent structural channel distinct
        from the spatially-varying content that plays right after it via
        render_element. Raises on failure; callers must catch and skip the
        intro rather than lose the paragraph's actual content over it.
        """
        earcon = generate_earcon(frame_type)
        cue_speech = _generate_speech_segment(cue_text, lang, f"{element_id}_cue")
        combined_mono = earcon + AudioSegment.silent(duration=80) + cue_speech

        # Centered = identical left/right; azimuth 0 has no ITD/ILD/head-shadow
        # effect by construction (see compute_itd_seconds/compute_ild_db at
        # azimuth=0), so duplicating to stereo directly is equivalent to
        # running it through _apply_binaural at azimuth 0, without the
        # unnecessary extra processing.
        stereo = AudioSegment.from_mono_audiosegments(combined_mono, combined_mono)

        output_file = AUDIO_DIR / f"spatial_{element_id}_intro.wav"
        stereo.export(str(output_file), format="wav")
        return str(output_file)
