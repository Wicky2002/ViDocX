"""
Controlled vocabulary for describing a picture in English, Sinhala and Tamil.

Why a closed vocabulary: the vision model writes fluent English but unreliable Sinhala and Tamil,
and a free-text translation of a hallucination is still a hallucination. So the model fills a
fixed schema (scene.py) from the lists below, and the sentences are built from these entries by
templates. Anything outside the lists is dropped (actions, settings, moods) or kept in English
(nouns), never invented.

EVERY Sinhala and Tamil string here was written by the developer, not a native speaker, and is
unreviewed. Sinhala uses the simple spoken register ("... ඉන්නවා") that children's books use;
Tamil uses full agreement (gender / honorific / plural) so its sentences are grammatical. A native
speaker should read this one file before the wording is used with children or cited. Each entry is
on one line to make that review quick.

Noun entries:
    key (English singular): {
        "en": (singular, plural),
        "si": (indefinite singular, plural, kind)      kind: "human" | "animal" | "thing"
        "ta": (singular, plural, class)                class: "m" man/boy, "f" woman/girl,
                                                       "r" respectful/professional, "n" neuter
        "unique": True    (optional) one of a kind: "the sun", no article/quantity
    }
"""

NOUNS = {
    # people
    "boy": {"en": ("boy", "boys"), "si": ("පිරිමි ළමයෙක්", "පිරිමි ළමයින්", "human"), "ta": ("சிறுவன்", "சிறுவர்கள்", "m")},
    "girl": {"en": ("girl", "girls"), "si": ("ගැහැණු ළමයෙක්", "ගැහැණු ළමයින්", "human"), "ta": ("சிறுமி", "சிறுமிகள்", "f")},
    "child": {"en": ("child", "children"), "si": ("ළමයෙක්", "ළමයින්", "human"), "ta": ("குழந்தை", "குழந்தைகள்", "n")},
    "baby": {"en": ("baby", "babies"), "si": ("ළදරුවෙක්", "ළදරුවන්", "human"), "ta": ("கைக்குழந்தை", "கைக்குழந்தைகள்", "n")},
    "man": {"en": ("man", "men"), "si": ("මිනිසෙක්", "මිනිසුන්", "human"), "ta": ("மனிதன்", "மனிதர்கள்", "m")},
    "woman": {"en": ("woman", "women"), "si": ("කාන්තාවක්", "කාන්තාවන්", "human"), "ta": ("பெண்", "பெண்கள்", "f")},
    "person": {"en": ("person", "people"), "si": ("පුද්ගලයෙක්", "පුද්ගලයින්", "human"), "ta": ("நபர்", "நபர்கள்", "r")},
    "teacher": {"en": ("teacher", "teachers"), "si": ("ගුරුවරයෙක්", "ගුරුවරුන්", "human"), "ta": ("ஆசிரியர்", "ஆசிரியர்கள்", "r")},
    "student": {"en": ("student", "students"), "si": ("ශිෂ්‍යයෙක්", "ශිෂ්‍යයන්", "human"), "ta": ("மாணவர்", "மாணவர்கள்", "r")},
    "doctor": {"en": ("doctor", "doctors"), "si": ("වෛද්‍යවරයෙක්", "වෛද්‍යවරුන්", "human"), "ta": ("மருத்துவர்", "மருத்துவர்கள்", "r")},
    "nurse": {"en": ("nurse", "nurses"), "si": ("හෙදියක්", "හෙදියන්", "human"), "ta": ("செவிலியர்", "செவிலியர்கள்", "r")},
    "farmer": {"en": ("farmer", "farmers"), "si": ("ගොවියෙක්", "ගොවීන්", "human"), "ta": ("விவசாயி", "விவசாயிகள்", "r")},
    "monk": {"en": ("monk", "monks"), "si": ("භික්ෂුවක්", "භික්ෂූන්", "human"), "ta": ("பிக்கு", "பிக்குகள்", "r")},
    "policeman": {"en": ("police officer", "police officers"), "si": ("පොලිස් නිලධාරියෙක්", "පොලිස් නිලධාරීන්", "human"), "ta": ("காவலர்", "காவலர்கள்", "r")},
    "driver": {"en": ("driver", "drivers"), "si": ("රියදුරෙක්", "රියදුරන්", "human"), "ta": ("ஓட்டுநர்", "ஓட்டுநர்கள்", "r")},
    # animals
    "dog": {"en": ("dog", "dogs"), "si": ("බල්ලෙක්", "බල්ලෝ", "animal"), "ta": ("நாய்", "நாய்கள்", "n")},
    "cat": {"en": ("cat", "cats"), "si": ("පූසෙක්", "පූසන්", "animal"), "ta": ("பூனை", "பூனைகள்", "n")},
    "bird": {"en": ("bird", "birds"), "si": ("කුරුල්ලෙක්", "කුරුල්ලෝ", "animal"), "ta": ("பறவை", "பறவைகள்", "n")},
    "cow": {"en": ("cow", "cows"), "si": ("ගවයෙක්", "ගවයෝ", "animal"), "ta": ("பசு", "பசுக்கள்", "n")},
    "elephant": {"en": ("elephant", "elephants"), "si": ("අලියෙක්", "අලි", "animal"), "ta": ("யானை", "யானைகள்", "n")},
    "rabbit": {"en": ("rabbit", "rabbits"), "si": ("හාවෙක්", "හාවුන්", "animal"), "ta": ("முயல்", "முயல்கள்", "n")},
    "fish": {"en": ("fish", "fish"), "si": ("මාළුවෙක්", "මාළු", "animal"), "ta": ("மீன்", "மீன்கள்", "n")},
    "monkey": {"en": ("monkey", "monkeys"), "si": ("වඳුරෙක්", "වඳුරෝ", "animal"), "ta": ("குரங்கு", "குரங்குகள்", "n")},
    "horse": {"en": ("horse", "horses"), "si": ("අශ්වයෙක්", "අශ්වයෝ", "animal"), "ta": ("குதிரை", "குதிரைகள்", "n")},
    "goat": {"en": ("goat", "goats"), "si": ("එළුවෙක්", "එළුවෝ", "animal"), "ta": ("ஆடு", "ஆடுகள்", "n")},
    "hen": {"en": ("hen", "hens"), "si": ("කුකුළෙක්", "කුකුළෝ", "animal"), "ta": ("கோழி", "கோழிகள்", "n")},
    "butterfly": {"en": ("butterfly", "butterflies"), "si": ("සමනලයෙක්", "සමනලයෝ", "animal"), "ta": ("வண்ணத்துப்பூச்சி", "வண்ணத்துப்பூச்சிகள்", "n")},
    "snake": {"en": ("snake", "snakes"), "si": ("සර්පයෙක්", "සර්පයෝ", "animal"), "ta": ("பாம்பு", "பாம்புகள்", "n")},
    "deer": {"en": ("deer", "deer"), "si": ("මුවෙක්", "මුවෝ", "animal"), "ta": ("மான்", "மான்கள்", "n")},
    "turtle": {"en": ("turtle", "turtles"), "si": ("ඉබ්බෙක්", "ඉබ්බෝ", "animal"), "ta": ("ஆமை", "ஆமைகள்", "n")},
    "lion": {"en": ("lion", "lions"), "si": ("සිංහයෙක්", "සිංහයෝ", "animal"), "ta": ("சிங்கம்", "சிங்கங்கள்", "n")},
    "peacock": {"en": ("peacock", "peacocks"), "si": ("මොනරෙක්", "මොනරු", "animal"), "ta": ("மயில்", "மயில்கள்", "n")},
    # things
    "ball": {"en": ("ball", "balls"), "si": ("පන්දුවක්", "පන්දු", "thing"), "ta": ("பந்து", "பந்துகள்", "n")},
    "book": {"en": ("book", "books"), "si": ("පොතක්", "පොත්", "thing"), "ta": ("புத்தகம்", "புத்தகங்கள்", "n")},
    "tree": {"en": ("tree", "trees"), "si": ("ගසක්", "ගස්", "thing"), "ta": ("மரம்", "மரங்கள்", "n")},
    "flower": {"en": ("flower", "flowers"), "si": ("මලක්", "මල්", "thing"), "ta": ("பூ", "பூக்கள்", "n")},
    "plant": {"en": ("plant", "plants"), "si": ("පැළයක්", "පැළ", "thing"), "ta": ("செடி", "செடிகள்", "n")},
    "leaf": {"en": ("leaf", "leaves"), "si": ("කොළයක්", "කොළ", "thing"), "ta": ("இலை", "இலைகள்", "n")},
    "house": {"en": ("house", "houses"), "si": ("ගෙයක්", "ගෙවල්", "thing"), "ta": ("வீடு", "வீடுகள்", "n")},
    "school": {"en": ("school", "schools"), "si": ("පාසලක්", "පාසල්", "thing"), "ta": ("பாடசாலை", "பாடசாலைகள்", "n")},
    "temple": {"en": ("temple", "temples"), "si": ("විහාරයක්", "විහාර", "thing"), "ta": ("விகாரை", "விகாரைகள்", "n")},
    "kovil": {"en": ("kovil", "kovils"), "si": ("කෝවිලක්", "කෝවිල්", "thing"), "ta": ("கோயில்", "கோயில்கள்", "n")},
    "church": {"en": ("church", "churches"), "si": ("පල්ලියක්", "පල්ලි", "thing"), "ta": ("தேவாலயம்", "தேவாலயங்கள்", "n")},
    "mosque": {"en": ("mosque", "mosques"), "si": ("මුස්ලිම් පල්ලියක්", "මුස්ලිම් පල්ලි", "thing"), "ta": ("பள்ளிவாசல்", "பள்ளிவாசல்கள்", "n")},
    "bridge": {"en": ("bridge", "bridges"), "si": ("පාලමක්", "පාලම්", "thing"), "ta": ("பாலம்", "பாலங்கள்", "n")},
    "road": {"en": ("road", "roads"), "si": ("පාරක්", "පාරවල්", "thing"), "ta": ("சாலை", "சாலைகள்", "n")},
    "river": {"en": ("river", "rivers"), "si": ("ගඟක්", "ගංගා", "thing"), "ta": ("ஆறு", "ஆறுகள்", "n")},
    "mountain": {"en": ("mountain", "mountains"), "si": ("කන්දක්", "කඳු", "thing"), "ta": ("மலை", "மலைகள்", "n")},
    "wall": {"en": ("wall", "walls"), "si": ("බිත්තියක්", "බිත්ති", "thing"), "ta": ("சுவர்", "சுவர்கள்", "n")},
    "door": {"en": ("door", "doors"), "si": ("දොරක්", "දොරවල්", "thing"), "ta": ("கதவு", "கதவுகள்", "n")},
    "window": {"en": ("window", "windows"), "si": ("ජනේලයක්", "ජනේල", "thing"), "ta": ("ஜன்னல்", "ஜன்னல்கள்", "n")},
    "bus": {"en": ("bus", "buses"), "si": ("බසයක්", "බස්", "thing"), "ta": ("பேருந்து", "பேருந்துகள்", "n")},
    "car": {"en": ("car", "cars"), "si": ("මෝටර් රථයක්", "මෝටර් රථ", "thing"), "ta": ("கார்", "கார்கள்", "n")},
    "bicycle": {"en": ("bicycle", "bicycles"), "si": ("බයිසිකලයක්", "බයිසිකල්", "thing"), "ta": ("மிதிவண்டி", "மிதிவண்டிகள்", "n")},
    "boat": {"en": ("boat", "boats"), "si": ("බෝට්ටුවක්", "බෝට්ටු", "thing"), "ta": ("படகு", "படகுகள்", "n")},
    "train": {"en": ("train", "trains"), "si": ("දුම්රියක්", "දුම්රිය", "thing"), "ta": ("புகையிரதம்", "புகையிரதங்கள்", "n")},
    "plane": {"en": ("aeroplane", "aeroplanes"), "si": ("ගුවන් යානයක්", "ගුවන් යාන", "thing"), "ta": ("விமானம்", "விமானங்கள்", "n")},
    "table": {"en": ("table", "tables"), "si": ("මේසයක්", "මේස", "thing"), "ta": ("மேசை", "மேசைகள்", "n")},
    "chair": {"en": ("chair", "chairs"), "si": ("පුටුවක්", "පුටු", "thing"), "ta": ("நாற்காலி", "நாற்காலிகள்", "n")},
    "bed": {"en": ("bed", "beds"), "si": ("ඇඳක්", "ඇඳන්", "thing"), "ta": ("கட்டில்", "கட்டில்கள்", "n")},
    "cup": {"en": ("cup", "cups"), "si": ("කෝප්පයක්", "කෝප්ප", "thing"), "ta": ("கோப்பை", "கோப்பைகள்", "n")},
    "glass": {"en": ("glass", "glasses"), "si": ("වීදුරුවක්", "වීදුරු", "thing"), "ta": ("குவளை", "குவளைகள்", "n")},
    "plate": {"en": ("plate", "plates"), "si": ("පිඟානක්", "පිඟන්", "thing"), "ta": ("தட்டு", "தட்டுகள்", "n")},
    "fruit": {"en": ("fruit", "fruits"), "si": ("පලතුරක්", "පලතුරු", "thing"), "ta": ("பழம்", "பழங்கள்", "n")},
    "apple": {"en": ("apple", "apples"), "si": ("ඇපල් ගෙඩියක්", "ඇපල් ගෙඩි", "thing"), "ta": ("ஆப்பிள்", "ஆப்பிள்கள்", "n")},
    "banana": {"en": ("banana", "bananas"), "si": ("කෙසෙල් ගෙඩියක්", "කෙසෙල් ගෙඩි", "thing"), "ta": ("வாழைப்பழம்", "வாழைப்பழங்கள்", "n")},
    "mango": {"en": ("mango", "mangoes"), "si": ("අඹ ගෙඩියක්", "අඹ ගෙඩි", "thing"), "ta": ("மாம்பழம்", "மாம்பழங்கள்", "n")},
    "coconut": {"en": ("coconut", "coconuts"), "si": ("පොල් ගෙඩියක්", "පොල් ගෙඩි", "thing"), "ta": ("தேங்காய்", "தேங்காய்கள்", "n")},
    "bag": {"en": ("bag", "bags"), "si": ("බෑගයක්", "බෑග්", "thing"), "ta": ("பை", "பைகள்", "n")},
    "pencil": {"en": ("pencil", "pencils"), "si": ("පැන්සලක්", "පැන්සල්", "thing"), "ta": ("பென்சில்", "பென்சில்கள்", "n")},
    "clock": {"en": ("clock", "clocks"), "si": ("ඔරලෝසුවක්", "ඔරලෝසු", "thing"), "ta": ("கடிகாரம்", "கடிகாரங்கள்", "n")},
    "lamp": {"en": ("lamp", "lamps"), "si": ("ලාම්පුවක්", "ලාම්පු", "thing"), "ta": ("விளக்கு", "விளக்குகள்", "n")},
    "umbrella": {"en": ("umbrella", "umbrellas"), "si": ("කුඩයක්", "කුඩ", "thing"), "ta": ("குடை", "குடைகள்", "n")},
    "flag": {"en": ("flag", "flags"), "si": ("කොඩියක්", "කොඩි", "thing"), "ta": ("கொடி", "கொடிகள்", "n")},
    "kite": {"en": ("kite", "kites"), "si": ("සරුංගලයක්", "සරුංගල්", "thing"), "ta": ("பட்டம்", "பட்டங்கள்", "n")},
    "toy": {"en": ("toy", "toys"), "si": ("සෙල්ලම් බඩුවක්", "සෙල්ලම් බඩු", "thing"), "ta": ("விளையாட்டுப் பொருள்", "விளையாட்டுப் பொருட்கள்", "n")},
    "doll": {"en": ("doll", "dolls"), "si": ("බෝනික්කෙක්", "බෝනික්කන්", "thing"), "ta": ("பொம்மை", "பொம்மைகள்", "n")},
    "star": {"en": ("star", "stars"), "si": ("තරුවක්", "තරු", "thing"), "ta": ("நட்சத்திரம்", "நட்சத்திரங்கள்", "n")},
    "cloud": {"en": ("cloud", "clouds"), "si": ("වලාකුළක්", "වලාකුළු", "thing"), "ta": ("மேகம்", "மேகங்கள்", "n")},
    "family": {"en": ("family", "families"), "si": ("පවුලක්", "පවුල්", "human"), "ta": ("குடும்பம்", "குடும்பங்கள்", "n")},
    "passenger": {"en": ("passenger", "passengers"), "si": ("මගියෙක්", "මගීන්", "human"), "ta": ("பயணி", "பயணிகள்", "r")},
    "food": {"en": ("food", "foods"), "si": ("ආහාරයක්", "ආහාර", "thing"), "ta": ("உணவு", "உணவுகள்", "n")},
    "egg": {"en": ("egg", "eggs"), "si": ("බිත්තරයක්", "බිත්තර", "thing"), "ta": ("முட்டை", "முட்டைகள்", "n")},
    "building": {"en": ("building", "buildings"), "si": ("ගොඩනැගිල්ලක්", "ගොඩනැගිලි", "thing"), "ta": ("கட்டிடம்", "கட்டிடங்கள்", "n")},
    "computer": {"en": ("computer", "computers"), "si": ("පරිගණකයක්", "පරිගණක", "thing"), "ta": ("கணினி", "கணினிகள்", "n")},
    "pot": {"en": ("pot", "pots"), "si": ("මුට්ටියක්", "මුට්ටි", "thing"), "ta": ("பானை", "பானைகள்", "n")},
    "traffic light": {"en": ("traffic light", "traffic lights"), "si": ("සංඥා පහනක්", "සංඥා පහන්", "thing"), "ta": ("போக்குவரத்து விளக்கு", "போக்குவரத்து விளக்குகள்", "n")},
    "sheep": {"en": ("sheep", "sheep"), "si": ("බැටළුවෙක්", "බැටළුවෝ", "animal"), "ta": ("செம்மறி ஆடு", "செம்மறி ஆடுகள்", "n")},
    "shepherd": {"en": ("shepherd", "shepherds"), "si": ("ගොපල්ලෙක්", "ගොපල්ලෝ", "human"), "ta": ("இடையன்", "இடையர்கள்", "m")},
    "swan": {"en": ("swan", "swans"), "si": ("හංසයෙක්", "හංසයෝ", "animal"), "ta": ("அன்னம்", "அன்னங்கள்", "n")},
    "duck": {"en": ("duck", "ducks"), "si": ("තාරාවෙක්", "තාරාවෝ", "animal"), "ta": ("வாத்து", "வாத்துகள்", "n")},
    "pig": {"en": ("pig", "pigs"), "si": ("ඌරෙක්", "ඌරෝ", "animal"), "ta": ("பன்றி", "பன்றிகள்", "n")},
    "rat": {"en": ("rat", "rats"), "si": ("මීයෙක්", "මීයෝ", "animal"), "ta": ("எலி", "எலிகள்", "n")},
    "mouse": {"en": ("mouse", "mice"), "si": ("මීයෙක්", "මීයෝ", "animal"), "ta": ("எலி", "எலிகள்", "n")},
    "frog": {"en": ("frog", "frogs"), "si": ("ගෙම්බෙක්", "ගෙම්බෝ", "animal"), "ta": ("தவளை", "தவளைகள்", "n")},
    "bear": {"en": ("bear", "bears"), "si": ("වලසෙක්", "වලසුන්", "animal"), "ta": ("கரடி", "கரடிகள்", "n")},
    "wolf": {"en": ("wolf", "wolves"), "si": ("වෘකයෙක්", "වෘකයෝ", "animal"), "ta": ("ஓநாய்", "ஓநாய்கள்", "n")},
    "fox": {"en": ("fox", "foxes"), "si": ("නරියෙක්", "නරියෝ", "animal"), "ta": ("நரி", "நரிகள்", "n")},
    "owl": {"en": ("owl", "owls"), "si": ("බකමූණෙක්", "බකමූණෝ", "animal"), "ta": ("ஆந்தை", "ஆந்தைகள்", "n")},
    "crab": {"en": ("crab", "crabs"), "si": ("කකුළුවෙක්", "කකුළුවෝ", "animal"), "ta": ("நண்டு", "நண்டுகள்", "n")},
    "whale": {"en": ("whale", "whales"), "si": ("තල්මසෙක්", "තල්මසුන්", "animal"), "ta": ("திமிங்கிலம்", "திமிங்கிலங்கள்", "n")},
    "dragon": {"en": ("dragon", "dragons"), "si": ("මකරෙක්", "මකරුන්", "animal"), "ta": ("டிராகன்", "டிராகன்கள்", "n")},
    "king": {"en": ("king", "kings"), "si": ("රජෙක්", "රජවරු", "human"), "ta": ("அரசன்", "அரசர்கள்", "m")},
    "queen": {"en": ("queen", "queens"), "si": ("රැජිනක්", "රැජිනියෝ", "human"), "ta": ("அரசி", "அரசிகள்", "f")},
    "prince": {"en": ("prince", "princes"), "si": ("කුමාරයෙක්", "කුමාරවරු", "human"), "ta": ("இளவரசன்", "இளவரசர்கள்", "m")},
    "princess": {"en": ("princess", "princesses"), "si": ("කුමාරිකාවක්", "කුමාරිකාවෝ", "human"), "ta": ("இளவரசி", "இளவரசிகள்", "f")},
    "fairy": {"en": ("fairy", "fairies"), "si": ("සුරංගනාවියක්", "සුරංගනාවියෝ", "human"), "ta": ("தேவதை", "தேவதைகள்", "f")},
    "angel": {"en": ("angel", "angels"), "si": ("දේවදූතයෙක්", "දේවදූතයෝ", "human"), "ta": ("தேவதூதர்", "தேவதூதர்கள்", "r")},
    "giant": {"en": ("giant", "giants"), "si": ("යෝධයෙක්", "යෝධයෝ", "human"), "ta": ("ராட்சதன்", "ராட்சதர்கள்", "m")},
    "witch": {"en": ("witch", "witches"), "si": ("මායාකාරියක්", "මායාකාරියෝ", "human"), "ta": ("சூனியக்காரி", "சூனியக்காரிகள்", "f")},
    "basket": {"en": ("basket", "baskets"), "si": ("කූඩයක්", "කූඩ", "thing"), "ta": ("கூடை", "கூடைகள்", "n")},
    "crown": {"en": ("crown", "crowns"), "si": ("කිරුළක්", "කිරුළු", "thing"), "ta": ("கிரீடம்", "கிரீடங்கள்", "n")},
    "castle": {"en": ("castle", "castles"), "si": ("මාලිගාවක්", "මාලිගා", "thing"), "ta": ("அரண்மனை", "அரண்மனைகள்", "n")},
    "ship": {"en": ("ship", "ships"), "si": ("නැවක්", "නැව්", "thing"), "ta": ("கப்பல்", "கப்பல்கள்", "n")},
    "cart": {"en": ("cart", "carts"), "si": ("ගැලක්", "ගැල්", "thing"), "ta": ("வண்டி", "வண்டிகள்", "n")},
    "sword": {"en": ("sword", "swords"), "si": ("කඩුවක්", "කඩු", "thing"), "ta": ("வாள்", "வாள்கள்", "n")},
    "rose": {"en": ("rose", "roses"), "si": ("රෝස මලක්", "රෝස මල්", "thing"), "ta": ("ரோஜா", "ரோஜாக்கள்", "n")},
    "sun": {"en": ("sun", "suns"), "si": ("ඉර", "ඉර", "thing"), "ta": ("சூரியன்", "சூரியன்கள்", "n"), "unique": True},
    "moon": {"en": ("moon", "moons"), "si": ("සඳ", "සඳ", "thing"), "ta": ("நிலா", "நிலாக்கள்", "n"), "unique": True},
}

# What a person or animal is doing. Key = English phrase after "is"; si = participle used before
# "ඉන්නවා"; ta = verbal participle used before the agreeing form of "இரு" (to be). Only people and
# animals take an action; for a thing the action is dropped (scene.py).
ACTIONS = {
    "standing": ("හිටගෙන", "நின்றுகொண்டு"),
    "sitting": ("වාඩි වෙලා", "அமர்ந்துகொண்டு"),
    "walking": ("ඇවිදිමින්", "நடந்துகொண்டு"),
    "running": ("දුවමින්", "ஓடிக்கொண்டு"),
    "playing": ("සෙල්ලම් කරමින්", "விளையாடிக்கொண்டு"),
    "kicking a ball": ("පන්දුවට පයින් ගසමින්", "பந்தை உதைத்துக்கொண்டு"),
    "throwing something": ("යමක් විසි කරමින්", "ஏதோ ஒன்றை எறிந்துகொண்டு"),
    "eating": ("කමින්", "சாப்பிட்டுக்கொண்டு"),
    "drinking": ("බොමින්", "குடித்துக்கொண்டு"),
    "reading": ("කියවමින්", "படித்துக்கொண்டு"),
    "writing": ("ලියමින්", "எழுதிக்கொண்டு"),
    "talking": ("කතා කරමින්", "பேசிக்கொண்டு"),
    "smiling": ("සිනාසෙමින්", "புன்னகைத்துக்கொண்டு"),
    "laughing": ("හිනාවෙමින්", "சிரித்துக்கொண்டு"),
    "crying": ("අඬමින්", "அழுதுகொண்டு"),
    "carrying something": ("යමක් රැගෙන", "ஏதோ ஒன்றைச் சுமந்துகொண்டு"),
    "holding something": ("යමක් අල්ලාගෙන", "ஏதோ ஒன்றைப் பிடித்துக்கொண்டு"),
    "hugging": ("වැළඳගනිමින්", "கட்டிப்பிடித்துக்கொண்டு"),
    "riding": ("ගමන් කරමින්", "சவாரி செய்துகொண்டு"),
    "driving": ("පදවමින්", "ஓட்டிக்கொண்டு"),
    "climbing": ("නගිමින්", "ஏறிக்கொண்டு"),
    "sleeping": ("නිදාගෙන", "தூங்கிக்கொண்டு"),
    "swimming": ("පීනමින්", "நீந்திக்கொண்டு"),
    "flying": ("පියාසර කරමින්", "பறந்துகொண்டு"),
    "working": ("වැඩ කරමින්", "வேலை செய்துகொண்டு"),
    "praying": ("ප්‍රාර්ථනා කරමින්", "பிரார்த்தனை செய்துகொண்டு"),
    "singing": ("ගී ගයමින්", "பாடிக்கொண்டு"),
    "dancing": ("නටමින්", "நடனமாடிக்கொண்டு"),
    "looking": ("බලමින්", "பார்த்துக்கொண்டு"),
    "pointing": ("ඇඟිල්ල දිගු කරමින්", "சுட்டிக்காட்டிக்கொண்டு"),
    "waving": ("අත වනමින්", "கை அசைத்துக்கொண்டு"),
    "cooking": ("උයමින්", "சமைத்துக்கொண்டு"),
    "cleaning": ("පිරිසිදු කරමින්", "சுத்தம் செய்துகொண்டு"),
    "washing": ("සෝදමින්", "கழுவிக்கொண்டு"),
    "sweeping": ("ඇමදමින්", "பெருக்கிக்கொண்டு"),
    "bathing": ("නාමින්", "குளித்துக்கொண்டு"),
    "watering plants": ("ගස්වලට වතුර දමමින්", "செடிகளுக்குத் தண்ணீர் ஊற்றிக்கொண்டு"),
    "planting": ("පැළ සිටුවමින්", "செடி நட்டுக்கொண்டு"),
    "fishing": ("මාළු අල්ලමින්", "மீன் பிடித்துக்கொண்டு"),
    "shopping": ("සාප්පු යමින්", "பொருட்கள் வாங்கிக்கொண்டு"),
}

# Where in the picture, as the listener would hear it. Key -> (en, si, ta); the order is the
# order a walk-through reads them in (left to right, then the depth and vertical positions).
POSITIONS = {
    "left": ("On the left,", "වම් පැත්තේ", "இடது பக்கத்தில்"),
    "center": ("In the middle,", "මැද", "நடுவில்"),
    "right": ("On the right,", "දකුණු පැත්තේ", "வலது பக்கத்தில்"),
    "top": ("At the top,", "ඉහළ", "மேலே"),
    "bottom": ("At the bottom,", "පහළ", "கீழே"),
    "background": ("In the background,", "පසුබිමේ", "பின்னணியில்"),
    "foreground": ("In the front,", "ඉදිරියේ", "முன்னணியில்"),
}

# What the picture is. "decorative" (a page-number badge, a divider, a fragment) is not narrated.
KINDS = {
    "drawing": ("This is a drawing.", "මෙය චිත්‍රයකි.", "இது ஒரு ஓவியம்."),
    "painting": ("This is a painting.", "මෙය සිතුවමකි.", "இது ஒரு சித்திரம்."),
    "photo": ("This is a photograph.", "මෙය ඡායාරූපයකි.", "இது ஒரு புகைப்படம்."),
    "comic": ("This is a picture story.", "මෙය චිත්‍ර කතාවකි.", "இது ஒரு படக்கதை."),
    "map": ("This is a map.", "මෙය සිතියමකි.", "இது ஒரு நிலப்படம்."),
    "diagram": ("This is a diagram.", "මෙය රූප සටහනකි.", "இது ஒரு விளக்கப்படம்."),
    "other": ("This is a picture.", "මෙය පින්තූරයකි.", "இது ஒரு படம்."),
}
DECORATIVE = "decorative"
TEXT = "text"       # a picture that is only words or numbers: read by OCR elsewhere, nothing to describe as a scene

# Where it looks like it is. Key -> (en phrase after "looks like", si indefinite, ta nominative).
SETTINGS = {
    "park": ("a park", "උද්‍යානයක්", "பூங்கா"),
    "school": ("a school", "පාසලක්", "பாடசாலை"),
    "classroom": ("a classroom", "පන්ති කාමරයක්", "வகுப்பறை"),
    "home": ("a home", "ගෙයක්", "வீடு"),
    "kitchen": ("a kitchen", "මුළුතැන්ගෙයක්", "சமையலறை"),
    "road": ("a road", "පාරක්", "சாலை"),
    "street": ("a street", "වීථියක්", "தெரு"),
    "forest": ("a forest", "කැලයක්", "காடு"),
    "garden": ("a garden", "උයනක්", "தோட்டம்"),
    "field": ("a field", "කෙතක්", "வயல்"),
    "farm": ("a farm", "ගොවිපළක්", "பண்ணை"),
    "beach": ("a beach", "වෙරළක්", "கடற்கரை"),
    "sea": ("the sea", "මුහුදක්", "கடல்"),
    "river": ("a river", "ගඟක්", "ஆறு"),
    "village": ("a village", "ගමක්", "கிராமம்"),
    "city": ("a city", "නගරයක්", "நகரம்"),
    "market": ("a market", "වෙළඳපොළක්", "சந்தை"),
    "hospital": ("a hospital", "රෝහලක්", "மருத்துவமனை"),
    "temple": ("a temple", "විහාරයක්", "விகாரை"),
    "church": ("a church", "පල්ලියක්", "தேவாலயம்"),
    "mountains": ("the mountains", "කඳුකරයක්", "மலைப்பகுதி"),
    "sky": ("the sky", "අහසක්", "வானம்"),
    "indoors": ("a room indoors", "කාමරයක්", "அறை"),
    "outdoors": ("somewhere outdoors", "එළිමහනක්", "வெளியிடம்"),
}

# How the scene feels. Key -> (en adjective, si predicate, ta adverb).
MOODS = {
    "happy": ("happy", "සතුටුදායකයි", "மகிழ்ச்சியாக"),
    "sad": ("sad", "දුක්බරයි", "சோகமாக"),
    "scared": ("scary", "බියජනකයි", "பயமாக"),
    "excited": ("exciting", "උද්යෝගිමත්", "உற்சாகமாக"),
}
