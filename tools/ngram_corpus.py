#!/usr/bin/env python3
"""The corpus MiniCPM5-1B's table of likely next tokens is counted from
(docs/DESIGN.md, D33): the model's own greedy replies to prompts written
here, each a template and words of our own, no dataset and no one else's
text. None of the recorded prompts (tests/expected/cpm5-1b) is among them.

    ngram_corpus.py prompts [N]
    ngram_corpus.py corpus ORACLE GGUF OUT [N] [SHARD/OF]

prompts prints the first N of the list (a number, the kind, whether it is
asked in think mode, the text). corpus asks the oracle for a reply to each
that OUT does not have yet and appends a line of JSON for it: the prompt's
number "i", its "kind", "think", the "prompt", the turn's ids "p" as the image
sends them (the chat's tags around the tokenizer's ids) and the reply's ids
"g", cut at LIMIT tokens. With SHARD/OF only the prompts whose number is
SHARD modulo OF, so several can run side by side into files of their own;
tools/ngram_table.py reads any number of them.

The oracle is tests/lfm3_oracle.c as tests/lfm3_record.py builds it
(build/oracle/lfm3_oracle): llama.cpp at 3ea58b1 on the vendor's file, 4
threads, greedy, a token a call. The build of an image or of a model file
does not run this: what it needs is the table, tools/ngram/cpm5-1b.tsv.

Host tool: Python 3, nothing else.
"""
import json
import os
import random
import re
import subprocess
import sys

SEED = 20261224
LIMIT = 192                                     # tokens of a reply
THREADS = 4
BOS, IM_START, IM_END, USER, ASSISTANT, NL = 0, 130072, 130073, 8448, 130071, 220
OPEN = ([8, 130063, 9, 130063], [8, 220])       # what follows the assistant's tag: no thinking, thinking

TOPICS = ["the water cycle", "photosynthesis", "a binary search", "the French Revolution", "compound interest", "a rainbow",
          "the immune system", "an electric motor", "plate tectonics", "a linked list", "supply and demand", "the Moon's phases",
          "a bicycle's gears", "vaccines", "recursion", "the Roman Empire", "inflation", "a solar panel", "volcanoes",
          "public-key encryption", "the heart", "a refrigerator", "the printing press", "a queue and a stack", "tides",
          "bread baking", "a git branch", "earthquakes", "the greenhouse effect", "a thermostat", "DNA", "sorting a list",
          "the Silk Road", "a budget", "a microwave oven", "the nervous system", "an operating system's scheduler",
          "the Industrial Revolution", "a compass", "interest rates", "a TCP connection", "bees and pollination",
          "a database index", "the seasons", "a sourdough starter", "lightning", "a jet engine", "the alphabet's history",
          "a spreadsheet formula", "sleep", "a virtual machine", "glaciers", "a credit score", "the periodic table",
          "a pointer in C", "the Renaissance", "a tax return", "sound waves", "a regular expression", "coral reefs",
          "a mortgage", "the speed of light", "a neural network", "the Cold War", "a battery", "antibiotics", "a suspension bridge",
          "the stock market", "a compiler", "the ozone layer", "a pendulum clock", "democracy", "a heat pump", "black holes",
          "a password manager", "the digestive system", "a sewing machine", "ocean currents", "a web browser's cache",
          "the Olympic Games", "a pressure cooker", "fossils", "a firewall", "the carbon cycle", "a lighthouse", "jazz",
          "a barcode", "the Great Wall of China", "a thermometer", "an API", "radio waves", "a dishwasher", "the Nile",
          "a chess opening", "an insurance policy", "a wind turbine", "mushrooms", "a zip file", "the metric system", "a kite"]
PLACES = ["Kyoto", "Stockholm", "Buenos Aires", "Cape Town", "Prague", "Vancouver", "Hanoi", "Edinburgh", "Marrakesh", "Lima",
          "Vienna", "Seoul", "Reykjavik", "Mexico City", "Istanbul", "Sydney", "Nairobi", "Dublin", "Athens", "Montreal"]
PEOPLE = ["my manager", "a neighbour", "my teacher", "a customer", "the building's caretaker", "a colleague", "my doctor's office",
          "a hotel", "the city council", "a job recruiter", "my bank", "a plumber", "the school's office", "an airline",
          "my internet provider", "a librarian"]
ASKS = ["a day off next Friday", "an extension of a deadline", "a refund for a late delivery", "a quieter workspace",
        "feedback on my report", "a meeting next week", "a change of my appointment", "a replacement for a broken lamp",
        "permission to park a second car", "a reference letter", "a copy of last month's invoice", "a later check-out",
        "help with a form", "a quote for a repair", "a seat by the window", "an update on my application"]
CODE = ["reverses a string", "counts the vowels in a string", "returns the largest of a list", "checks whether a number is prime",
        "merges two sorted lists", "computes a factorial", "removes duplicates from a list", "converts Celsius to Fahrenheit",
        "sums the digits of an integer", "finds the second smallest of a list", "checks whether a string is a palindrome",
        "returns the n-th Fibonacci number", "counts the words in a sentence", "flattens a list of lists",
        "returns the median of a list", "finds the longest word in a sentence", "checks whether two strings are anagrams",
        "rounds a number to two decimals", "returns the even numbers of a list", "computes the greatest common divisor"]
LANGS = ["Python", "JavaScript", "C", "Rust", "Go", "Java"]
BROKEN = ["him and me was late to the meeting because the bus dont come.", "she have went to the store and buyed three apple.",
          "their going to there house tomorrow, i think its to far.", "we was waiting since two hours when the train finally arrive.",
          "the informations you gived me is not correct, can you checked it again?", "i has less books then my brother but more then you.",
          "yesterday i seen a film who was very bored.", "he dont know nothing about the new rule's.",
          "between you and i, the childrens was more quiet last week.", "if i would have knew, i would of came more early.",
          "the team are playing good but they needs to practice more harder.", "can you borrow me you're pen for writing this adress?"]
CHOICES = ["remote work", "electric cars", "nuclear power", "open-plan offices", "online learning", "a four-day week", "renting a home",
           "public transport", "cash payments", "static typing", "a standing desk", "solar panels on a roof", "a paper notebook",
           "living in a big city", "shopping online", "a monorepo", "unit tests", "a vegetarian diet", "self-checkout tills",
           "learning two languages at once"]
DISHES = ["pancakes", "a tomato soup", "an omelette", "fried rice", "a lentil curry", "a green salad", "banana bread",
          "a cheese sandwich", "porridge", "roast potatoes", "a vegetable stir-fry", "hummus", "scrambled eggs", "a fruit smoothie"]
PROBLEMS = ["my wifi keeps dropping", "my laptop is slow to start", "the printer prints blank pages", "my phone's battery drains fast",
            "the kitchen tap drips", "my bike's chain squeaks", "a houseplant's leaves turn yellow", "the smoke alarm beeps at night",
            "a door will not close properly", "my code works on my machine but not on the server", "the washing machine smells",
            "my video calls keep freezing", "a drawer is stuck", "the car will not start on cold mornings"]
SKILLS = ["learn to touch-type", "start running", "save more money each month", "sleep better", "learn a language", "read more books",
          "write clearer emails", "prepare for a job interview", "give a short talk", "remember names", "cook for a week ahead",
          "keep a small garden", "study for an exam", "tidy a cluttered desk"]
WORDS = ["ephemeral", "pragmatic", "ubiquitous", "meticulous", "ambiguous", "resilient", "candid", "frugal", "redundant", "tedious",
         "serendipity", "nostalgia", "empathy", "paradox", "catalyst", "benchmark", "bottleneck", "heuristic", "latency", "entropy"]
PHRASES = ["Where is the train station?", "I would like a cup of coffee, please.", "How much does this cost?", "Thank you for your help.",
           "What time does the shop open?", "I do not understand.", "Could you speak more slowly?", "The weather is lovely today.",
           "I am looking for a pharmacy.", "See you tomorrow morning.", "Can I have the bill, please?", "My name is Anna and I live here."]
TONGUES = ["French", "Spanish", "German", "Italian", "Portuguese", "Dutch"]
ANIMALS = ["an octopus", "a honeybee", "an owl", "a camel", "a dolphin", "a hedgehog", "a penguin", "a bat", "an elephant", "a salmon",
           "a spider", "a kangaroo", "a tortoise", "a wolf", "a hummingbird", "an ant"]
JOBS = ["a nurse", "an electrician", "a librarian", "a pilot", "a baker", "a software tester", "a translator", "a farmer",
        "an accountant", "a firefighter", "a dentist", "a bus driver", "an architect", "a journalist"]
THINGS = ["a tomato", "a whale", "a mushroom", "a bat", "a peanut", "a spider", "a pumpkin", "a penguin", "a sponge", "coral",
          "a strawberry", "a seahorse", "bamboo", "a tarantula"]
PAIRS = [("fruit", "vegetable"), ("mammal", "fish"), ("plant", "animal"), ("insect", "arachnid"), ("nut", "legume"), ("bird", "mammal")]
EVENTS = ["a birthday party for twenty", "a team offsite", "a school science fair", "a small wedding", "a neighbourhood clean-up",
          "a book club's first meeting", "a charity run", "a house move", "a product launch", "a family reunion"]
OBJECTS = ["a paperclip", "an umbrella", "a brick", "a spoon", "a shoelace", "a cardboard box", "a candle", "a mirror", "a rope", "a jar"]
UNITS = [("kilometres", "miles", 12, 400), ("kilograms", "pounds", 2, 150), ("litres", "US gallons", 3, 90),
         ("metres", "feet", 2, 300), ("degrees Celsius", "degrees Fahrenheit", -10, 40), ("centimetres", "inches", 5, 250)]
FEELINGS = ["nervous before a presentation", "stuck on a problem at work", "homesick", "overwhelmed by my inbox",
            "bored with my routine", "unsure which job offer to take", "tired every afternoon", "behind on my studies"]


def kinds():
    """Each kind: a name, the share asked in think mode, and the text for a random.Random."""
    c = lambda xs: (lambda r: r.choice(xs))
    n = lambda a, b: (lambda r: r.randint(a, b))
    K = []
    add = lambda name, think, f: K.append((name, think, f))
    add("explain2", 0.1, lambda r: "Explain %s in two sentences." % r.choice(TOPICS))
    add("whatis", 0.1, lambda r: "What is %s? Answer briefly." % r.choice(TOPICS))
    add("facts3", 0.0, lambda r: "List three facts about %s." % r.choice(TOPICS))
    add("child", 0.0, lambda r: "Explain %s to a ten-year-old." % r.choice(TOPICS))
    add("steps", 0.0, lambda r: "Give step-by-step instructions for explaining %s to a friend." % r.choice(TOPICS))
    add("compare", 0.1, lambda r: "Compare %s and %s in a short paragraph." % tuple(r.sample(TOPICS, 2)))
    add("email", 0.0, lambda r: "Write a short email asking %s for %s." % (r.choice(PEOPLE), r.choice(ASKS)))
    add("trip", 0.0, lambda r: "Plan a %d-day trip to %s for me." % (r.randint(2, 5), r.choice(PLACES)))
    add("code", 0.1, lambda r: "Write a %s function that %s, with a short comment." % (r.choice(LANGS), r.choice(CODE)))
    add("times", 0.6, lambda r: "What is %d * %d?" % (r.randint(12, 99), r.randint(12, 99)))
    add("pens", 0.6, lambda r: "A shop sells pens at %d cents each. How much do %d pens cost, in dollars?" % (r.randint(15, 95), r.randint(3, 40)))
    add("speed", 0.6, lambda r: "If a car travels %d km in %d hours, what is its average speed, and how far does it go in %d hours?" % (
        r.randint(90, 600), r.randint(2, 8), r.randint(2, 9)))
    add("grammar", 0.0, lambda r: "Fix the grammar of this sentence: %s" % r.choice(BROKEN))
    add("matters", 0.0, lambda r: "Summarise why %s matters, in one paragraph." % r.choice(TOPICS))
    add("procon", 0.1, lambda r: "Give two advantages and two disadvantages of %s." % r.choice(CHOICES))
    add("haiku", 0.0, lambda r: "Write a haiku about %s, then explain it in one sentence." % r.choice(TOPICS))
    add("recipe", 0.0, lambda r: "Give me a simple recipe for %s." % r.choice(DISHES))
    add("fix", 0.1, lambda r: "Help: %s. What should I check first?" % r.choice(PROBLEMS))
    add("howto", 0.0, lambda r: "How can I %s? Give me five tips." % r.choice(SKILLS))
    add("word", 0.0, lambda r: "What does the word \"%s\" mean? Use it in a sentence." % r.choice(WORDS))
    add("translate", 0.0, lambda r: "Translate into %s: %s" % (r.choice(TONGUES), r.choice(PHRASES)))
    add("animal", 0.0, lambda r: "Tell me something surprising about %s." % r.choice(ANIMALS))
    add("job", 0.0, lambda r: "Describe a typical day of %s in a few sentences." % r.choice(JOBS))
    add("which", 0.3, lambda r: (lambda t, p: "Is %s a %s or a %s? Explain in one sentence." % (t, p[0], p[1]))(r.choice(THINGS), r.choice(PAIRS)))
    add("checklist", 0.0, lambda r: "Make a checklist for organising %s." % r.choice(EVENTS))
    add("uses", 0.0, lambda r: "Give me four unusual uses for %s." % r.choice(OBJECTS))
    add("convert", 0.5, lambda r: (lambda u: "Convert %d %s to %s." % (r.randint(u[2], u[3]), u[0], u[1]))(r.choice(UNITS)))
    add("percent", 0.5, lambda r: "What is %d%% of %d?" % (r.choice([5, 10, 12, 15, 20, 25, 30, 40, 60, 75]), r.randint(40, 900)))
    add("change", 0.5, lambda r: "I pay for a %d.%02d dollar lunch with a %d dollar note. How much change do I get?" % (
        r.randint(4, 18), r.randint(0, 99), r.choice([20, 50])))
    add("ages", 0.6, lambda r: (lambda a, d: "Tom is %d and his sister is %d years younger. How old will she be in %d years?" % (a, d, r.randint(2, 15)))(
        r.randint(9, 40), r.randint(2, 8)))
    add("sequence", 0.5, lambda r: (lambda a, d: "What are the next three numbers after %d, %d, %d, %d?" % (a, a + d, a + 2 * d, a + 3 * d))(
        r.randint(1, 30), r.randint(2, 12)))
    add("story", 0.0, lambda r: "Write the first paragraph of a story about %s and %s." % (r.choice(JOBS), r.choice(ANIMALS)))
    add("formal", 0.0, lambda r: "Rewrite this more formally: hey, can u send me %s asap? thx" % r.choice(
        ["the report", "those photos", "the meeting notes", "your address", "the invoice", "that link", "the slides", "the keys' code"]))
    add("feel", 0.0, lambda r: "I feel %s. What would you suggest?" % r.choice(FEELINGS))
    add("json", 0.0, lambda r: "Give me a JSON object describing %s with the keys name, kind and one_fact." % r.choice(ANIMALS + DISHES))
    add("table", 0.0, lambda r: "Make a small Markdown table comparing %s and %s." % tuple(r.sample(CHOICES, 2)))
    add("quiz", 0.0, lambda r: "Write three quiz questions about %s, with their answers." % r.choice(TOPICS))
    add("title", 0.0, lambda r: "Suggest five titles for a blog post about %s." % r.choice(TOPICS + SKILLS))
    add("analogy", 0.0, lambda r: "Give me an analogy that explains %s." % r.choice(TOPICS))
    add("history", 0.1, lambda r: "When and why did %s become important? Keep it short." % r.choice(TOPICS))
    add("opposite", 0.0, lambda r: "What is the opposite of \"%s\", and a synonym for it?" % r.choice(WORDS[:12]))
    add("days", 0.5, lambda r: "A course starts on %s and lasts %d days. On which weekday does it end?" % (
        r.choice(["a Monday", "a Tuesday", "a Wednesday", "a Thursday", "a Friday"]), r.randint(3, 30)))
    add("sql", 0.0, lambda r: "Write an SQL query that %s." % r.choice(
        ["lists the ten newest orders", "counts the customers of each country", "finds the users with no orders",
         "returns the average price of each category", "deletes the rows older than a year", "finds duplicate email addresses",
         "lists the employees hired this year", "sums the sales of each month"]))
    add("shell", 0.0, lambda r: "Which shell command %s? Explain its parts." % r.choice(
        ["counts the lines of a file", "finds the largest files in a directory", "shows the last 20 lines of a log",
         "lists the processes using the most memory", "searches for a word in every file of a folder", "renames every .txt file to .md",
         "shows how much space a disk has left", "downloads a file and saves it under another name"]))
    add("yesno", 0.2, lambda r: "%s Answer yes or no, then explain briefly." % r.choice(
        ["Is the Sun a star?", "Can sound travel through a vacuum?", "Is a virus alive?", "Do all metals conduct electricity?",
         "Is zero an even number?", "Can a triangle have two right angles?", "Is glass a liquid?", "Do plants breathe?",
         "Is Python compiled?", "Is the Pacific the largest ocean?", "Can light bend?", "Is a spider an insect?"]))
    add("letter", 0.0, lambda r: "Write a short thank-you note to %s for %s." % (r.choice(PEOPLE), r.choice(
        ["their patience", "a quick answer", "fixing my problem", "a kind recommendation", "their time yesterday", "a thoughtful gift"])))
    return K


def prompts(count):
    """The first count prompts: (number, kind, think, text). The same list every time."""
    K = kinds()
    r = random.Random(SEED)
    seen, jobs = set(), []
    while len(jobs) < count:
        name, think, f = K[r.randrange(len(K))]
        text = f(r)
        t = r.random() < think
        if text in seen:
            continue
        seen.add(text)
        jobs.append((len(jobs), name, t, text))
    return jobs


def main():
    a = sys.argv[1:]
    if a and a[0] == "prompts":
        for i, kind, think, text in prompts(int(a[1]) if len(a) > 1 else 2000):
            print(i, kind, int(think), text, sep="\t")
        return
    if len(a) < 4 or a[0] != "corpus":
        sys.exit(__doc__)
    oracle, out = [a[1], a[2]], a[3]
    count = int(a[4]) if len(a) > 4 else 2000
    shard, of = (int(x) for x in a[5].split("/")) if len(a) > 5 else (0, 1)
    have = set()
    if os.path.exists(out):
        have = {json.loads(line)["i"] for line in open(out)}
    f = open(out, "a")
    for i, kind, think, text in prompts(count):
        if i % of != shard or i in have:
            continue
        e = subprocess.run(oracle + ["1", "0", "0", text], capture_output=True, check=True).stderr.decode()
        ids = [int(x) for x in re.search(r"PROMPT_TOKENS:([0-9,]*)", e).group(1).split(",") if x]
        p = [BOS, IM_START, USER, NL] + ids + [IM_END, NL, IM_START, ASSISTANT, NL] + OPEN[think]
        e = subprocess.run(oracle + [str(THREADS), str(LIMIT), "3", ",".join(map(str, p))], capture_output=True).stderr.decode()
        g = re.search(r"GEN_TOKENS:([0-9,]*)", e)
        if not g:
            print("no reply", i, text, e[-200:], flush=True)
            continue
        f.write(json.dumps({"i": i, "kind": kind, "think": think, "prompt": text, "p": p,
                            "g": [int(x) for x in g.group(1).split(",") if x]}, ensure_ascii=False) + "\n")
        f.flush()
    print("DONE", shard, of, flush=True)


if __name__ == "__main__":
    main()
