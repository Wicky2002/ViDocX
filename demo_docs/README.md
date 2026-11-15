# Demonstration documents

The documents used in the viva demonstration. All except the Tamil lesson are pages of Sri Lankan government
textbooks from the official e-textbook catalogue (the same source as the benchmarks, `backend/eval/real_documents/`).

| File | Pages | Used for |
|---|---|---|
| `Lesson 7 English - Using the Internet (Grade 7 ICT).pdf` | 21 | The main lesson: the artificial retina, the artificial finger, pictures, page turns, questions about the book, questions asked in Sinhala or Tamil, and the end-of-lesson questions. Grade 7 ICT reading book, PDF pages 97 to 117. Page 16 is Page A of the 26 October study. |
| `Lesson 7 Sinhala - Using the Internet (Grade 7 ICT).pdf` | 21 | The same lesson from the Sinhala-medium book. Set in a pre-Unicode Sinhala font, so it is read with OCR. |
| `Lesson 7 Tamil - Using the Internet safely (synthetic).pdf` | 3 | Written for the demonstration to show Tamil (no Tamil textbook was in the collection): headings, a picture, a list and a table. |
| `Showcase - Equations Table Graphs Flowcharts (Grade 7).pdf` | 6 | Reading the hard parts. Pages 1 and 2: solving simple equations (Grade 7 Mathematics Part II, chapter 15). Page 3: a table. Page 4: a column graph and a bar graph (chapter 26). Pages 5 and 6: flowcharts with a decision and a repeat (Grade 7 ICT, lesson 5). |
| `Live upload - Grade 7 ICT page 112 (English).pdf` | 1 | Uploaded live during the demonstration, so the panel sees a document processed from scratch while the lesson is shown. |
| `Children - Grade 3 English Pupils Book (pictures).pdf` | 5 | For young children: picture pages from the Grade 3 English pupil's book (PDF pages 25, 39, 51, 56, 62: my pets, my house, the computer, how we come to school, fruits). Picture descriptions and a child's simple questions ("where is the dog?", "what is above the door?"). |
| `Children - Grade 2 Sinhala Reader (picture story).pdf` | 6 | For young children in Sinhala: a picture story from the Grade 2 Sinhala reader (PDF pages 26 to 31). Set in a pre-Unicode font, so read with OCR. |
| `Grade 11 Maths - Pyramids (English).pdf` | 6 | The page of the opening video (book page 53, Pythagoras), read by ViDocX instead of a screen reader. Grade 11 Mathematics Part I. |

Process the lessons and the showcase before the session; processed documents are kept across restarts.

The end-of-lesson questions for the English and Tamil lessons are in `backend/data/quizzes/`; they match a document
by the words "lesson 7 english" and "lesson 7 tamil" in its file name, so keep these names when uploading. Other
documents get questions read off their page layout only.
