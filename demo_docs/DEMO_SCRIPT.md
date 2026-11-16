# ViDocX viva demo: files, prompts and script

Ten minutes, after the five-minute presentation. Every prompt below was run on this laptop on 15–16 November 2026 and
the answer shown is what ViDocX said. Say the prompts by holding **Space** (release to send) or type them in the
"Talk to it" box; both take the same path.

Wording matters in a few places, and those are marked **Say exactly**.

## The files

All in `D:\ViDocX\demo_docs`, already processed and assigned to the demo class.

| Book in the list | What it shows |
|---|---|
| Lesson_7_English - Using the Internet (Grade 7 ICT), 21 pages | Main lesson: overview, reading, interrupting, the finger, pictures, questions about the book, declining |
| Showcase - Equations Table Graphs Flowcharts (Grade 7), 6 pages | Bar chart (p4), flowchart (p5), worked equation (p2) |
| Children - Grade 3 English Pupils Book (pictures), 5 pages | A child's questions about a picture (p2 "My House"; p1 "My pets") |
| Children - Grade 2 Sinhala Reader (picture story), 6 pages | Sinhala picture story: the deer and the lion (p3, p4) |
| Lesson 7 Tamil - Using the Internet safely (synthetic), 3 pages | Tamil page, Tamil table, a question in Tamil |
| Lesson 7 Sinhala - excerpt (pages 2 3 15), 3 pages | The same lesson in Sinhala (legacy font, read with OCR); a question in Sinhala |
| Live upload - Grade 7 ICT page 112 (English), 1 page | Optional: process a page live |
| Grade 11 Maths - Pyramids (English), 6 pages | The opening-video page (book p53, PDF p3), now read with its equations; p2 has an 8-line worked example |

Demo class: **Grade 7 ICT - Demo class**. The PIN and the student codes are in `demo_docs/DEMO_CLASS.local.txt`
(not on GitHub). Use student **S1** for the demo.

## Before the panel comes in (15 minutes)

1. Plug in the laptop; headphones or two speakers placed left and right.
2. Start the server in a terminal (keep it open):
   ```
   cd D:\ViDocX\backend
   $env:USE_LLM_TIER="true"; $env:HF_HUB_OFFLINE="1"; $env:DETECTOR_DEVICE="cuda"; $env:AUTO_LANGUAGE="false"
   .\venv\Scripts\python.exe -m uvicorn main:app --port 8000
   ```
   Wait for `Uvicorn running on http://127.0.0.1:8000`, then about 30 seconds more: the speech recogniser and the
   Sinhala voice load in the background. `AUTO_LANGUAGE=false` halves the time of a spoken command (about 4 s instead
   of 7); you choose the language with the keys instead (**2** Sinhala, **3** Tamil, **1** English).
3. Browser window 1, the student page: `http://localhost:8000/demo/`. Join with S1's code.
4. Browser window 2, the teacher console: `http://localhost:8000/demo/teacher.html`. In **Class** choose
   **Grade 7 ICT - Demo class** (not "Demo class (sample data)", whose PIN is different), then the PIN. The console
   remembers the class after the first sign-in. Press **Ctrl+Shift+R** once on both pages so Chrome loads today's
   version.
   Tick **Read every message aloud**.
5. Warm up (the first answer after a start is slow): open the English lesson and ask "what is a virus?" once, then
   type "simplify this" once (loads the summary model, about 20 s the first time).
6. **Switch Wi-Fi off.** Say so when you start the demo.

**Voice.** Hold **Space** for the whole command and let go after the last word; a tap is ignored ("Too short").
Speak the **English** commands. **Type the Sinhala and Tamil ones** in the "Talk to it" box: the speech recogniser
(Whisper small) is weak at Sinhala and may reject the clip. The books are listed in demo order; the first one is
**Lesson_7_English**.

## Timing plan (10 minutes)

The script below has about 13 minutes of material. Do the **core** parts in order; drop the **optional** ones if
you are behind. Check the clock at the start of part 6: you should be at about 4:30.

| Part | Core (min) | Optional, drop first |
|---|---|---|
| 1 Offline and joining | 0:30 | — |
| 2 Overview first (retina) | 0:50 | "where am I" |
| 3 Reading, interrupting, exact words | 1:00 | "simplify this" |
| 4 Finger and sound | 1:10 | "go inside the figure", the audio pointer |
| 5 Questions and refusal | 0:50 | the second question |
| 6 Chart, flowchart, equation, table | 2:00 | Showcase p2 equation (keep the Grade 11 one), the flowchart branch |
| 7 Children's pictures | 0:50 | the Sinhala story |
| 8 Tamil and Sinhala lessons | 0:50 | the Sinhala lesson |
| 9 Teacher | 1:30 | announcement |
| 10 Close | 0:10 | — |

## The script

### 1. Offline and joining (0:00–0:40)

| Do | Say exactly | ViDocX says |
|---|---|---|
| Show Wi-Fi is off | "This laptop is offline. Everything runs on it." | — |
| Student page: the joined class shows | — | "Welcome to Grade 7 ICT - Demo class." |
| Open **Lesson_7_English** | — | Processing is already done; the page graph is drawn |

### 2. The page, overview first: the artificial retina (0:40–1:40)

| Say exactly | ViDocX says |
|---|---|
| "go to page 16" | "Page 16. Heading: Protection from Virus Attacks. It has: two columns of text; 2 figures (Top; Left)." |
| "skim this page" | The five most important parts with where each is: heading top left, a picture at the top, a picture on the left (the signboard), … |
| "where am I" | "In Lesson 7 English… Page 16. Top left: a heading: Protection from Virus Attacks. Item 1 of 14 on this page." |

Point to make: *the student hears what is on the page, how many of each and where, before any content.*

### 3. Reading, interrupting, repeating, the book's own words (1:40–2:40)

| Do / say | ViDocX does |
|---|---|
| "go to the picture" | "Page 16. Top: figure: This is a drawing. A person is pointing. There is a computer." |
| "what is below" | "Below: a paragraph: Computer viruses infect computers, causing them to slow down, lose data, and …" |
| **Say exactly** "next" | Reads that paragraph from its place (a short tone, then its summary: "Computer viruses infect computers, causing them to slow down, lose data, and perform tasks incorrectly.") |
| Press **Space** mid-sentence | Narration stops at once (that is the interrupt) |
| **Say exactly** "play that part again" (or press **P**) | "Again from the start of this part." and the paragraph again |
| Press **Space**, then **say exactly** "read it exactly as written" | The book's own words: "Computer viruses distupt the activities in a computer. When a virus enters a computer, it duplicates the virus inside the computer. It reduces the efficiency of the computer. It also corrupts data and sometimes deletes them." |
| "simplify this" | "Computer viruses infect computers, causing them to slow down, lose data, and perform tasks incorrectly." (the plain version of the book's four sentences) |

Do **not** say "read that exactly" (heard as a section jump), "repeat that" (it repeats ViDocX's last reply, not the
paragraph) or "start" after moving (it reads from page 1). Do not press "next" straight after "go to page 16": the
first paragraph's summary adds a line the book does not say.

### 4. Where things are: the artificial finger and the sound (2:40–3:50)

| Say exactly | ViDocX says |
|---|---|
| Press **Space**, then "go to the picture" | Back on the picture at the top of page 16 |
| "what is in the picture" | "In the middle, there is a computer. On the right, a person is pointing." |
| "go inside the figure" | "Inside the figure: Middle: computer; Right: person." |
| "go back out" then "what is below" | "Below: a paragraph: Computer viruses infect computers…" |
| "go to page 3" | "Page 3. Heading: Let's learn about Uniform Resource Locator… 3 figures (Top left; Top right; Middle)…" |
| "take me to the figure" | "Top left: figure: A flowchart with 5 steps. It starts at web pages and ends at website." (heard on the **left**) |
| "what is to the right" | "Right: figure: A flowchart with 4 steps. It starts at website…" (heard on the **right**) |
| Slide the mouse over the page pad (audio pointer) | A tone follows, left–right and higher at the top; resting on a part speaks it from its place |

Tell the panel which ear to listen with **before** you say the command.

### 5. Questions about the book, and honest refusal (3:50–4:40)

| Say | ViDocX says |
|---|---|
| "what is a virus?" | "a type of malware software. The book says: A virus is a type of malware software." |
| "how can I protect my computer from viruses?" | "Update the antivirus software installed in the computer." |
| "who invented the internet?" | "I couldn't find anything in the document related to that question." |

Point to make: *answers are quoted from the book; what the book doesn't say is declined.*

### 6. The hard parts: chart, flowchart, equation, table (4:40–6:20)

Open **Showcase**.

| Say exactly | ViDocX says |
|---|---|
| "go to page 4" then "take me to the figure" | "A bar chart of Number of Employees with 4 bars. Train: 6; Motorcycle: 8; Bus: 15; Other: 10. The highest is Bus, the lowest Train." |
| "which bar is the highest" | "The highest is Bus, at 15." |
| "go to page 5" then "take me to the figure" | "A flowchart with 6 steps and 1 decision. It starts at Start and ends at Stop." |
| "go inside the figure" | "The flowchart starts at Start… Next: switch on." |
| "what happens next" (twice) | "Step: Is power available. This is a choice: No goes to Fan is not functioning; Yes goes to Fan is functioning." |
| "follow the no branch" | "Step: Fan is not functioning. Next: Stop." |
| "go to page 2" | "Page 2. Heading: Example 1. It has: one column of text; 4 equations (Top; Top left; Middle; Bottom)." |
| **Say exactly** "go to the third equation" | "Middle: in a box, an equation: Worked maths, 6 lines. It starts: Solve 3 y, minus 2, equals 10. It ends: therefore y, equals 4. Say explain the equation to go through each step." |
| **Say exactly** "explain the equation" | "This working has 6 steps. It starts with Solve 3 y, minus 2, equals 10. Next, 3 y, minus 2, equals 10. Next, 3 y, minus 2, plus 2, equals 10, plus 2, because the book says: let us add 2 to both sides. Next, 3 y, equals 12. Next, 3 y over 3, equals 12 over 3, because the book says: let us divide both sides by 3. Therefore y, equals 4." |
| "go inside the equation", then "go down" | One line at a time: "Line 1 of 6: Solve 3 y, minus 2, equals 10." … |

Point to make: *the fraction bars and the reasons are rebuilt from the page itself; every step and every reason is the book's, nothing is generated.*

**The opening video, answered.** Open **Grade 11 Maths - Pyramids**: "Remember the page from the start of my talk? Here it is in ViDocX."

| Say exactly | ViDocX says |
|---|---|
| "go to page 3" | "Page 3. Heading: Exercise 4.1. It has: one column of text; 3 equations (Top left; Top; Middle)." |
| "take me to the equation" | "Top left: an equation: Worked maths, 5 lines. It starts: l squared, equals 8 squared, plus 6 squared. It ends: equals 10. Say explain the equation to go through each step." |
| "explain the equation" | "This working has 5 steps. It starts with l squared, equals 8 squared, plus 6 squared. Next, equals 64, plus 36. Next, equals 100. Next, therefore l, equals the square root of 100. So, equals 10." |

Point to make: *the screen reader said "l2 equals 82 plus 62". ViDocX rebuilt the squares from the raised digits on the page.*

Then a table, back in **Showcase**:

| Say exactly | ViDocX says |
|---|---|
| "go to page 3" | "Page 3. Heading: 26 Data Representation and Interpretation. It has: one column of text; 1 figure (Top left); 2 tables (Right; Bottom)." |
| "explore the table" | "Inside the table: 5 rows and 2 columns. Row 2, Mode of Transport: Train." |
| "go down" | "Row 3, Mode of Transport: Motorcycle." |
| "read this row" | "Row 3: Motorcycle; Number of Employees: 8." |

Point to make: *each cell is spoken with its row and column headers, like a sighted student reading along a row.*

### 7. Young children and pictures (6:20–7:10)

Open **Children - Grade 3 English**.

| Say | ViDocX says |
|---|---|
| "go to page 2" then "what is on this page" | "On the left, there is a tree. On the left, there is a window. In the middle, there is a house. On the right, there is a door. At the top, there is a wall. At the bottom, a few potted plants are standing. The place looks like a home." |
| "where is the window" | "On the left, there is a window." |
| "is there an elephant" (on page 1) | "I didn't find an elephant in this picture." |

Open **Children - Grade 2 Sinhala**, switch to Sinhala (say "සිංහල" or press 2 before opening a book):

| Say | ViDocX says |
|---|---|
| "4 වන පිටුවට යන්න" (go to page 4) | "පිටුව 4. … රූප 1ක් (මැද)." |
| "පින්තූරයේ මොනවාද තියෙන්නේ" (what is in the picture) | "මැද සිංහයෙක් හිටගෙන ඉන්නවා." (In the middle, a lion is standing.) |

### 8. Tamil and Sinhala lessons (7:10–8:10)

Open **Lesson 7 Tamil** (choose Tamil: say "தமிழ்" or press 3).

| Say | ViDocX says |
|---|---|
| "இந்தப் பக்கத்தை விவரி" (describe this page) | "பக்கம் 1. தலைப்பு: பாடம் 7: இணையப் பாதுகாப்பு. … ஒரு படம் (நடுவில்)." |
| "go to page 3" then "explore the table" | "அட்டவணையின் உள்ளே: 4 வரிசைகள், 2 நெடுவரிசைகள். வரிசை 2, சொல்: வைரஸ்." (inside the table: 4 rows, 2 columns; row 2, word: virus) |
| "வைரஸ் என்றால் என்ன?" (what is a virus?) | "… புத்தகத்தில் உள்ளது: வைரஸ்: கணினிக்குத் தீங்கு செய்யும் மென்பொருள்." (the book says: virus: software that harms a computer) |

Open **Lesson 7 Sinhala - excerpt** (Sinhala).

| Say | ViDocX says |
|---|---|
| "වෛරසයක් යනු කුමක්ද?" (what is a virus?) | "පිළිතුර ගැන මට විශ්වාස නැහැ. පොතේ ළඟම කොටස: වෛරසයක් යනු අනිෂ්ට මෘදුකාංග වර්ගයකි." (I'm not sure; the closest part of the book: a virus is a type of malware software.) |
| "අන්තර්ජාලය සොයා ගත්තේ කවුද?" (who invented the internet?) | "එම ප්‍රශ්නයට අදාළ කිසිවක් ලේඛනයේ සොයාගත නොහැකි විය." (nothing in the document about that) |

Point to make: *this book is in an old Sinhala font; the screen reader reads it as gibberish, ViDocX re-reads it with OCR.*

### 9. The teacher (8:10–9:40)

Teacher console, signed in, **Read every message aloud** ticked.

| Do | What happens |
|---|---|
| Books & tasks → **Review** on Lesson_7_English | The readiness list: what a student would miss, picture by picture |
| On "page 16, left: This picture has no description" press **Fix** | "What the student hears: This is a figure. Refer to the surrounding text for context." |
| Type: *A wooden signboard that says: Actions that can be taken to protect from virus attacks.* → **Save my version** | After a few seconds: "Saved. Students will now hear your version." |
| Student page: "go to page 16" then "skim this page" | "… Left: figure: A wooden signboard that says: Actions …" |
| Students tab → **Refresh** | S1's turns, places reached, last active |
| Classroom → message to every student: "Five minutes left." → **Send** | Spoken on the student page |

Point to make: *the school's ICT instructor is blind; every message in this console is read aloud.*

### 10. Close (9:40–10:00)

"Software only, offline, one laptop, three languages, and every word traceable to the book."

## If something goes wrong

| Problem | Do this |
|---|---|
| No sound | Check the headphones; type the command so the panel can read the reply |
| A spoken command is misheard | Type it in the "Talk to it" box |
| An answer is slow (first question after a start) | "The first question loads the model; the next ones take a quarter of a second." |
| A summary sounds off | "read it exactly as written": the book's words are always one command away |
| The server stopped | Run step 2 again; every book is kept and opens at once |

## Avoid in the demo

- English lesson pages 5 and 6 (one picture is described as "a candy corn"), and pages with a "This is a figure" picture.
- Asking about the English lesson in Sinhala.
- "start" after moving the finger (it starts from page 1).
- Running the live upload while showing "simplify" (they share the GPU).
- The Sinhala lesson's page 2 picture (the cartoon globe is called "the moon").
