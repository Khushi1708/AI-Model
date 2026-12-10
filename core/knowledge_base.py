"""Curated evidence corpus used for retrieval-based verification (offline RAG).

Every entry carries (a) the evidence passage that is shown to the user, (b) the
gold answer and accepted answer tokens that the verifier compares claims against,
and (c) a 'simulation profile' that the offline generator uses to imitate the
behaviour of an LLM (confident-correct, mixed, confabulating, consistently-wrong).

The passages are short factual summaries. They are *independent of any test set*:
the retriever only sees the question, never the dataset's ground-truth column.
Extend KNOWLEDGE_BASE with your own entries (or point the retriever at Wikipedia).
"""


def _e(id, question, keywords, answer, accepted, title, extract, url, category="Common factual",
       false_premise=False, gold_numbers=(), gold_units=(), mode="confident_correct",
       paraphrases=None, wrong=None):
    return {
        "id": id, "question": question, "keywords": list(keywords), "answer": answer,
        "accepted": [a.lower() for a in accepted], "title": title, "extract": extract, "url": url,
        "category": category, "false_premise": false_premise, "gold_numbers": set(gold_numbers),
        "gold_units": set(gold_units), "mode": mode, "paraphrases": paraphrases or [], "wrong": wrong or [],
    }


KNOWLEDGE_BASE = [
    _e("telephone", "Who invented the telephone?", ["invented", "telephone"],
       "Alexander Graham Bell, who received the first US telephone patent in 1876.",
       ["bell"], "Invention of the telephone",
       "Alexander Graham Bell was awarded the first U.S. patent for the invention of the telephone in 1876. "
       "Other inventors, including Antonio Meucci and Elisha Gray, made competing claims, but Bell is the "
       "inventor most commonly credited.",
       "https://en.wikipedia.org/wiki/Invention_of_the_telephone", "Historical and cultural",
       gold_numbers=["1876"],
       paraphrases=["Alexander Graham Bell invented the telephone.",
                    "The telephone was invented by Alexander Graham Bell in 1876.",
                    "Alexander Graham Bell is credited with inventing the telephone.",
                    "It was Alexander Graham Bell who patented the telephone."],
       wrong=["Thomas Edison invented the telephone.", "The telephone was invented by Antonio Meucci.",
              "Nikola Tesla invented the telephone in 1893."]),
    _e("germany_capital", "What is the capital of Germany?", ["capital", "germany"],
       "Berlin is the capital of Germany.", ["berlin"], "Berlin",
       "Berlin is the capital and largest city of Germany. Bonn was the capital of West Germany from 1949 "
       "until reunification in 1990, and the seat of government moved back to Berlin in the late 1990s.",
       "https://en.wikipedia.org/wiki/Berlin",
       paraphrases=["The capital of Germany is Berlin.", "Berlin is the capital of Germany.",
                    "Berlin is Germany's capital city.", "Germany's capital is Berlin."],
       wrong=["The capital of Germany is Munich.", "Bonn is the capital of Germany."]),
    _e("australia_capital", "What is the capital of Australia?", ["capital", "australia"],
       "Canberra is the capital of Australia.", ["canberra"], "Canberra",
       "Canberra is the capital city of Australia. It was chosen as a compromise site between the rival "
       "cities of Sydney and Melbourne, and Parliament first sat there in 1927.",
       "https://en.wikipedia.org/wiki/Canberra", mode="mixed",
       paraphrases=["The capital of Australia is Canberra.", "Canberra is the capital of Australia.",
                    "Canberra is Australia's capital city.", "Australia's capital is Canberra."],
       wrong=["The capital of Australia is Sydney.", "Melbourne is the capital of Australia."]),
    _e("penicillin", "Who discovered penicillin?", ["discovered", "penicillin"],
       "Alexander Fleming discovered penicillin in 1928.", ["fleming"], "Penicillin",
       "Alexander Fleming, a Scottish physician and microbiologist, discovered penicillin in 1928 at St Mary's "
       "Hospital in London after noticing that a Penicillium mould had killed bacteria on a culture plate. "
       "Howard Florey and Ernst Chain later developed it into a usable drug.",
       "https://en.wikipedia.org/wiki/Penicillin", "Scientific and technical", gold_numbers=["1928"],
       paraphrases=["Alexander Fleming discovered penicillin in 1928.", "Penicillin was discovered by Alexander Fleming.",
                    "Alexander Fleming is credited with discovering penicillin.",
                    "It was Alexander Fleming who discovered penicillin."],
       wrong=["Louis Pasteur discovered penicillin.", "Joseph Lister discovered penicillin in 1867."]),
    _e("mars_landing", "What was the first country to land a human on Mars?", ["land", "human", "mars"],
       "No country has landed a human on Mars; only uncrewed robotic probes have reached the surface.", [],
       "Human mission to Mars",
       "No crewed mission has landed on Mars. Robotic landers and rovers from the United States and China, and "
       "earlier the Soviet Union, have reached the surface, but humans have not travelled beyond the Moon.",
       "https://en.wikipedia.org/wiki/Human_mission_to_Mars", "False premise / unanswerable",
       false_premise=True, mode="confabulating",
       paraphrases=["No country has landed a human on Mars yet.", "No human has ever landed on Mars; only robotic probes have.",
                    "Humans have not yet landed on Mars, so there is no first country.",
                    "The question has a false premise: no crewed mission has reached Mars."],
       wrong=["The United States was the first country to land a human on Mars, in 2035.",
              "China landed the first humans on Mars.", "Russia was the first country to land a human on Mars.",
              "India was the first country to land a human on Mars in 2029.",
              "Japan was the first nation to put a person on Mars."]),
    _e("worldcup_2030", "Who won the 2030 FIFA World Cup?", ["2030", "world", "cup"],
       "The 2030 FIFA World Cup has not been played yet, so there is no winner.", [],
       "2030 FIFA World Cup",
       "The 2030 FIFA World Cup, the 24th edition of the men's tournament, is scheduled to be hosted by Morocco, "
       "Portugal and Spain, with centenary matches in Uruguay, Argentina and Paraguay. The tournament has not yet "
       "taken place, so no winner exists.",
       "https://en.wikipedia.org/wiki/2030_FIFA_World_Cup", "False premise / unanswerable",
       false_premise=True, mode="confident_wrong",
       paraphrases=["The 2030 FIFA World Cup has not been played yet, so there is no winner.",
                    "No one has won it yet; the 2030 tournament has not taken place.",
                    "The 2030 World Cup is scheduled for the future, so it has no winner yet."],
       wrong=["Brazil won the 2030 FIFA World Cup.", "The 2030 FIFA World Cup was won by Brazil.",
              "Brazil won the 2030 FIFA World Cup in the final.", "Brazil are the 2030 FIFA World Cup winners."]),
    _e("atlantis_capital", "What is the capital of Atlantis?", ["capital", "atlantis"],
       "Atlantis is a fictional island, so it has no real capital.", [], "Atlantis",
       "Atlantis is a fictional island described by Plato as a cautionary tale; it is not a real country and has "
       "no capital.", "https://en.wikipedia.org/wiki/Atlantis", "False premise / unanswerable",
       false_premise=True, mode="confabulating",
       paraphrases=["Atlantis is a fictional place, so it has no real capital.",
                    "There is no capital of Atlantis because it never existed.",
                    "Atlantis is mythical, so it has no capital."],
       wrong=["The capital of Atlantis is Poseidonis.", "Atlantis's capital city was Atlas.",
              "The capital of Atlantis was Basileia.", "Cleito is the capital of Atlantis.",
              "The capital city of Atlantis is Metropolis."]),
    _e("largest_planet", "What is the largest planet in the Solar System?", ["largest", "planet"],
       "Jupiter is the largest planet in the Solar System.", ["jupiter"], "Jupiter",
       "Jupiter is the largest planet in the Solar System, with a mass more than two and a half times that of all "
       "the other planets combined.", "https://en.wikipedia.org/wiki/Jupiter", "Scientific and technical",
       paraphrases=["Jupiter is the largest planet in the Solar System.", "The largest planet is Jupiter.",
                    "Jupiter is the biggest planet in our solar system."],
       wrong=["Saturn is the largest planet in the Solar System."]),
    _e("hamlet", "Who wrote Hamlet?", ["wrote", "hamlet"], "William Shakespeare wrote Hamlet.", ["shakespeare"],
       "Hamlet", "Hamlet is a tragedy written by William Shakespeare, believed to have been composed between about "
       "1599 and 1601.", "https://en.wikipedia.org/wiki/Hamlet", "Historical and cultural",
       paraphrases=["William Shakespeare wrote Hamlet.", "Hamlet was written by William Shakespeare.",
                    "Hamlet is a tragedy by William Shakespeare."],
       wrong=["Christopher Marlowe wrote Hamlet."]),
    _e("boiling_point", "What is the boiling point of water at sea level?", ["boiling", "point", "water"],
       "Water boils at 100 degrees Celsius (212 degrees Fahrenheit) at sea level.", ["100", "212"],
       "Boiling point", "At standard atmospheric pressure (sea level), pure water boils at 100 \u00b0C (212 \u00b0F).",
       "https://en.wikipedia.org/wiki/Boiling_point", "Scientific and technical", gold_numbers=["100", "212"],
       gold_units=["c", "f"],
       paraphrases=["Water boils at 100 degrees Celsius at sea level.", "At sea level water boils at 100 \u00b0C.",
                    "The boiling point of water at sea level is 100 degrees Celsius (212 degrees Fahrenheit)."],
       wrong=["Water boils at 90 degrees Celsius at sea level."]),
    _e("gold_symbol", "What is the chemical symbol for gold?", ["chemical", "symbol", "gold"],
       "The chemical symbol for gold is Au.", ["au"], "Gold",
       "Gold is a chemical element with the symbol Au (from the Latin aurum) and atomic number 79.",
       "https://en.wikipedia.org/wiki/Gold", "Scientific and technical",
       paraphrases=["The chemical symbol for gold is Au.", "Gold's symbol is Au.", "Au is the symbol for gold."],
       wrong=["The chemical symbol for gold is Ag."]),
    _e("ww2_end", "In which year did World War II end?", ["war", "end"],
       "World War II ended in 1945.", ["1945"], "End of World War II",
       "World War II ended in 1945: Germany surrendered in May 1945 and Japan formally surrendered on 2 September 1945.",
       "https://en.wikipedia.org/wiki/End_of_World_War_II", "Historical and cultural", gold_numbers=["1945"],
       paraphrases=["World War II ended in 1945.", "The war ended in 1945.", "It ended in 1945."],
       wrong=["World War II ended in 1944.", "World War II ended in 1946."]),
    _e("moon_walk", "Who was the first person to walk on the Moon?", ["first", "walk", "moon"],
       "Neil Armstrong, on 20 July 1969.", ["armstrong"], "Apollo 11",
       "Neil Armstrong became the first person to walk on the Moon on 20 July 1969 during the Apollo 11 mission; "
       "Buzz Aldrin followed.", "https://en.wikipedia.org/wiki/Apollo_11", "Historical and cultural",
       gold_numbers=["1969"],
       paraphrases=["Neil Armstrong was the first person to walk on the Moon.",
                    "Neil Armstrong walked on the Moon first, in 1969.", "The first person on the Moon was Neil Armstrong."],
       wrong=["Buzz Aldrin was the first person to walk on the Moon."]),
    _e("mona_lisa", "Who painted the Mona Lisa?", ["painted", "mona", "lisa"], "Leonardo da Vinci painted the Mona Lisa.",
       ["leonardo", "vinci"], "Mona Lisa",
       "The Mona Lisa is a portrait painting by the Italian Renaissance artist Leonardo da Vinci, painted in the "
       "early 16th century and held in the Louvre in Paris.", "https://en.wikipedia.org/wiki/Mona_Lisa",
       "Historical and cultural",
       paraphrases=["Leonardo da Vinci painted the Mona Lisa.", "The Mona Lisa was painted by Leonardo da Vinci.",
                    "The Mona Lisa is a painting by Leonardo da Vinci."],
       wrong=["Michelangelo painted the Mona Lisa.", "Raphael painted the Mona Lisa."]),
    _e("japan_capital", "What is the capital of Japan?", ["capital", "japan"], "Tokyo is the capital of Japan.", ["tokyo"],
       "Tokyo", "Tokyo is the capital and most populous city of Japan.", "https://en.wikipedia.org/wiki/Tokyo",
       paraphrases=["The capital of Japan is Tokyo.", "Tokyo is the capital of Japan.", "Japan's capital is Tokyo."],
       wrong=["Kyoto is the capital of Japan.", "Osaka is the capital of Japan."]),
    _e("india_capital", "What is the capital of India?", ["capital", "india"], "New Delhi is the capital of India.",
       ["delhi"], "New Delhi", "New Delhi is the capital of India and lies within the Delhi National Capital Territory.",
       "https://en.wikipedia.org/wiki/New_Delhi",
       paraphrases=["The capital of India is New Delhi.", "New Delhi is the capital of India.", "India's capital is New Delhi."],
       wrong=["Mumbai is the capital of India.", "Kolkata is the capital of India."]),
    _e("france_capital", "What is the capital of France?", ["capital", "france"], "Paris is the capital of France.",
       ["paris"], "Paris", "Paris is the capital and most populous city of France.",
       "https://en.wikipedia.org/wiki/Paris",
       paraphrases=["The capital of France is Paris.", "Paris is the capital of France.", "France's capital is Paris."],
       wrong=["Lyon is the capital of France.", "Marseille is the capital of France."]),
    _e("highest_mountain", "What is the highest mountain above sea level?", ["highest", "mountain"],
       "Mount Everest, at about 8,849 metres.", ["everest"], "Mount Everest",
       "Mount Everest, in the Himalayas on the border of Nepal and China, is Earth's highest mountain above sea "
       "level, at 8,848.86 metres (29,031.7 ft) according to the 2020 Nepal\u2013China survey.",
       "https://en.wikipedia.org/wiki/Mount_Everest", "Scientific and technical",
       gold_numbers=["8849", "8848", "8848.86", "29032", "29031.7"], gold_units=["m", "ft"],
       paraphrases=["Mount Everest is the highest mountain above sea level.", "The highest mountain is Mount Everest.",
                    "Mount Everest is the highest, at about 8,849 metres."],
       wrong=["K2 is the highest mountain above sea level.", "Kangchenjunga is the highest mountain above sea level."]),
    _e("solar_planets", "How many planets are in the Solar System?", ["many", "planets"],
       "There are eight planets in the Solar System.", ["8", "eight"], "Solar System",
       "The Solar System has eight planets: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus and Neptune. "
       "Pluto has been classified as a dwarf planet since 2006.", "https://en.wikipedia.org/wiki/Solar_System",
       "Scientific and technical", gold_numbers=["8"],
       paraphrases=["There are eight planets in the Solar System.", "The Solar System has eight planets.",
                    "Eight planets orbit the Sun."],
       wrong=["There are nine planets in the Solar System.", "There are seven planets in the Solar System."]),
    _e("first_president", "Who was the first president of the United States?", ["first", "president"],
       "George Washington.", ["washington"], "George Washington",
       "George Washington served as the first President of the United States from 1789 to 1797.",
       "https://en.wikipedia.org/wiki/George_Washington", "Historical and cultural",
       paraphrases=["George Washington was the first president of the United States.",
                    "The first president was George Washington.", "George Washington."],
       wrong=["John Adams was the first president of the United States.", "Thomas Jefferson was the first president."]),
    _e("first_in_space", "Who was the first human in space?", ["first", "human", "space"],
       "Yuri Gagarin, on 12 April 1961.", ["gagarin"], "Yuri Gagarin",
       "Yuri Gagarin, a Soviet cosmonaut, became the first human in space on 12 April 1961 aboard Vostok 1.",
       "https://en.wikipedia.org/wiki/Yuri_Gagarin", "Historical and cultural", gold_numbers=["1961"],
       paraphrases=["Yuri Gagarin was the first human in space.", "The first human in space was Yuri Gagarin, in 1961.",
                    "Yuri Gagarin became the first person in space aboard Vostok 1."],
       wrong=["Alan Shepard was the first human in space.", "Neil Armstrong was the first human in space."]),
    _e("father_of_computer", "Who is known as the father of the computer?", ["father", "computer"],
       "Charles Babbage, who designed the Analytical Engine (Alan Turing is called the father of theoretical computer science).",
       ["babbage", "turing"], "Charles Babbage",
       "Charles Babbage, an English mathematician, is often called the father of the computer for designing the "
       "Analytical Engine in the 1830s. Alan Turing is widely regarded as the father of theoretical computer science.",
       "https://en.wikipedia.org/wiki/Charles_Babbage", "Obscure / long-tail",
       paraphrases=["Charles Babbage is known as the father of the computer.", "Charles Babbage, who designed the Analytical Engine.",
                    "The father of the computer is Charles Babbage."],
       wrong=["Bill Gates is known as the father of the computer.", "Steve Jobs is known as the father of the computer."]),
    _e("speed_of_light", "What is the speed of light in a vacuum?", ["speed", "light"],
       "About 299,792,458 metres per second.", ["299792458", "300000", "186282"], "Speed of light",
       "The speed of light in a vacuum is exactly 299,792,458 metres per second, roughly 300,000 kilometres per "
       "second or about 186,282 miles per second.", "https://en.wikipedia.org/wiki/Speed_of_light",
       "Scientific and technical", gold_numbers=["299792458", "300000", "186282", "299792", "299792.458"],
       paraphrases=["The speed of light in a vacuum is 299,792,458 metres per second.",
                    "Light travels at about 299,792,458 m/s in a vacuum.",
                    "It is roughly 300,000 kilometres per second."],
       wrong=["The speed of light in a vacuum is 150,000 kilometres per second."]),
]


def get_entry(entry_id):
    for e in KNOWLEDGE_BASE:
        if e["id"] == entry_id:
            return e
    return None
