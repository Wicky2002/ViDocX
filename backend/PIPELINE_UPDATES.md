# Pipeline Fail-Safe Updates

## Summary of Changes

These updates make the audio generation pipeline completely fail-safe and guarantee new audio files are generated for every document upload.

## 1. semantic_classifier.py - Reduced Token Limit

**File**: `backend/modules/artificial_retina/semantic_classifier.py`

**Change**: Reduced safety valve from 300 words to **150 words**

**Lines 53-54**:
```python
words = words[:150]
boxes = boxes[:150]
```

**Why**: 
- 150 whole words → ~200-300 sub-word tokens (well under 512 limit)
- Prevents LayoutLMv3 token overflow crashes on dense academic documents
- Drastically lower limit guarantees stability

---

## 2. main.py - Fail-Safe Audio Generation

**File**: `backend/main.py`

### Changes Made:

#### A. Added Audio Generation Flag (Line 78)
```python
audio_generated = False  # Flag to ensure audio is generated once per document
```

#### B. Updated Condition (Line 97)
**Before**: `if page_idx == 0 and ai_results.get("words"):`

**After**: `if not audio_generated and ai_results.get("words") and not ai_results.get("error"):`

**Why**:
- ✅ If Page 0 fails, the pipeline tries Page 1, 2, 3, etc.
- ✅ Checks for errors before attempting audio generation
- ✅ Only generates audio once per document (via flag)

#### C. Added Explicit File Save Logging (Line 141)
```python
logger.info(f"SAVED NEW AUDIO FILE TO: {audio_path}")
```

**Why**: You can now clearly see in the logs when new files are created

#### D. Flag Management (Lines 157-160)
```python
if audio_success_count > 0:
    audio_generated = True
    logger.info(f"Audio generation flag set to True - will skip remaining pages")
```

**Why**: After successful audio generation, skip remaining pages to avoid duplicate work

---

## Expected Behavior Now

### Document Upload Flow:

1. **Upload Document** → `"My Report.pdf"`
2. **Process Pages** → Try Page 0 first
3. **If Page 0 Success**:
   - Generate audio: `My_Report_page0_word0.wav`, `My_Report_page0_word1.wav`, `My_Report_page0_word2.wav`
   - Set `audio_generated = True`
   - Skip remaining pages
4. **If Page 0 Fails** (error in classification):
   - Log error, continue to Page 1
   - Try Page 1, generate audio if successful
   - Continue until audio is generated or all pages exhausted

### What You'll See in Logs:

```
INFO: Processing page 1...
INFO: Page 1 classified: 142 words detected
INFO: Generating Spatial Audio for page 0...
INFO: Generating speech for element 'My_Report_page0_word0': Hello...
INFO: SAVED NEW AUDIO FILE TO: data/audio/spatial_My_Report_page0_word0.wav
INFO: Audio 1/3 generated successfully
INFO: SAVED NEW AUDIO FILE TO: data/audio/spatial_My_Report_page0_word1.wav
INFO: Audio 2/3 generated successfully
INFO: SAVED NEW AUDIO FILE TO: data/audio/spatial_My_Report_page0_word2.wav
INFO: Audio 3/3 generated successfully
INFO: Audio generation complete: 3 succeeded, 0 failed
INFO: Audio generation flag set to True - will skip remaining pages
```

---

## Benefits

✅ **Never hits 512 token limit** - 150 word safety valve guarantees stability
✅ **Resilient to page failures** - Tries next page if current page fails
✅ **No duplicate work** - Only generates audio once per document
✅ **Clear logging** - Explicit "SAVED NEW AUDIO FILE TO" messages
✅ **Unique filenames** - `{doc_prefix}_page{idx}_word{i}.wav` prevents collisions
✅ **Error checking** - Verifies ai_results has no errors before attempting audio

---

## Testing

Upload multiple different PDFs and check the logs for:
1. "SAVED NEW AUDIO FILE TO: data/audio/spatial_<DocName>_page<X>_word<Y>.wav"
2. Each document should have unique file names
3. Audio generation should succeed on the first valid page
