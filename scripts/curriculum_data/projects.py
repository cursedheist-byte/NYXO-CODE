"""Complete project-level programs (single file, standard library only)."""

from . import item

ITEMS = [
    item(6, "cli", "project",
         "Write a complete password generator CLI using secrets that validates the requested length.",
         code="import argparse\nimport secrets\nimport string\n\ndef generate(length):\n    if length < 8:\n        raise ValueError(\"length must be at least 8\")\n    alphabet = string.ascii_letters + string.digits + \"!@#$%^&*()-_=+\"\n    return \"\".join(secrets.choice(alphabet) for _ in range(length))\n\nif __name__ == \"__main__\":\n    parser = argparse.ArgumentParser()\n    parser.add_argument(\"--length\", type=int, default=16)\n    args = parser.parse_args()\n    try:\n        print(generate(args.length))\n    except ValueError as error:\n        parser.error(str(error))",
         explanation="secrets is the correct source for passwords; random is predictable and not suitable for security."),
    item(6, "file_processing", "project",
         "Write a complete log summariser that counts lines per level and prints a sorted report.",
         code="import re\nfrom collections import Counter\nfrom pathlib import Path\n\nLEVEL = re.compile(r\"\\b(DEBUG|INFO|WARNING|ERROR|CRITICAL)\\b\")\n\ndef count_levels(path):\n    counts = Counter()\n    with Path(path).open(encoding=\"utf-8\") as handle:\n        for line in handle:\n            match = LEVEL.search(line)\n            if match:\n                counts[match.group(1)] += 1\n    return counts\n\nif __name__ == \"__main__\":\n    for level, count in sorted(count_levels(\"app.log\").items()):\n        print(f\"{level}: {count}\")",
         explanation="The regular expression matches only known levels, so unrelated words in messages do not inflate counts."),
    item(6, "automation", "project",
         "Write a complete backup script that copies a directory into a timestamped folder with a manifest.",
         code="import json\nimport shutil\nfrom datetime import datetime\nfrom pathlib import Path\n\ndef backup(source, destination):\n    source = Path(source)\n    stamp = datetime.now().strftime(\"%Y%m%d_%H%M%S\")\n    target = Path(destination) / f\"backup_{stamp}\"\n    shutil.copytree(source, target)\n    manifest = {\n        str(path.relative_to(target)): path.stat().st_size\n        for path in target.rglob(\"*\")\n        if path.is_file()\n    }\n    (target / \"manifest.json\").write_text(json.dumps(manifest, indent=2), encoding=\"utf-8\")\n    return target, len(manifest)\n\nif __name__ == \"__main__\":\n    target, count = backup(\"data\", \"backups\")\n    print(f\"backed up {count} files to {target}\")",
         explanation="The manifest records each file and size so a later run can verify the backup."),
    item(6, "cli", "project",
         "Write a complete quiz program that loads questions from JSON, asks them and prints the score.",
         code="import json\nfrom pathlib import Path\n\ndef load_questions(path):\n    return json.loads(Path(path).read_text(encoding=\"utf-8\"))\n\ndef run_quiz(questions, ask=input):\n    score = 0\n    for item in questions:\n        answer = ask(f\"{item['question']} \")\n        if answer.strip().lower() == item[\"answer\"].strip().lower():\n            score += 1\n            print(\"correct\")\n        else:\n            print(f\"wrong, expected {item['answer']}\")\n    return score, len(questions)\n\nif __name__ == \"__main__\":\n    questions = load_questions(\"questions.json\")\n    score, total = run_quiz(questions)\n    print(f\"score: {score}/{total}\")",
         explanation="Passing ask as a parameter lets tests supply answers without touching stdin."),
    item(6, "sqlite", "project",
         "Write a contact book that adds and lists contacts in SQLite.",
         code="import sqlite3\nimport sys\n\nDB = \"contacts.db\"\n\ndef main(argv):\n    with sqlite3.connect(DB) as connection:\n        connection.execute(\n            \"CREATE TABLE IF NOT EXISTS contacts (name TEXT PRIMARY KEY, phone TEXT NOT NULL)\"\n        )\n        if argv[:1] == [\"add\"]:\n            connection.execute(\"INSERT OR REPLACE INTO contacts VALUES (?, ?)\", tuple(argv[1:]))\n            print(f\"added {argv[1]}\")\n        elif argv == [\"list\"]:\n            for name, phone in connection.execute(\"SELECT name, phone FROM contacts ORDER BY name\"):\n                print(f\"{name}: {phone}\")\n        else:\n            raise SystemExit(\"usage: add NAME PHONE | list\")\n\nif __name__ == \"__main__\":\n    main(sys.argv[1:])",
         explanation="The table creation is idempotent, so every run shares one code path."),
    item(6, "file_processing", "project",
         "Write a complete link extractor that finds http and https URLs in text files and prints unique links.",
         code="import re\nimport sys\nfrom pathlib import Path\n\nURL = re.compile(r\"https?://[^\\s<>\\\"']+\")\n\ndef extract_links(text):\n    return URL.findall(text)\n\ndef links_in_directory(root):\n    seen = []\n    known = set()\n    for path in sorted(Path(root).rglob(\"*.txt\")):\n        for link in extract_links(path.read_text(encoding=\"utf-8\")):\n            cleaned = link.rstrip(\".,);\")\n            if cleaned not in known:\n                known.add(cleaned)\n                seen.append(cleaned)\n    return seen\n\nif __name__ == \"__main__\":\n    root = sys.argv[1] if len(sys.argv) > 1 else \".\"\n    for link in links_in_directory(root):\n        print(link)",
         explanation="Trailing punctuation is stripped before deduplication so sentence punctuation does not create duplicate links."),
    item(6, "json_csv", "project",
         "Write an inventory manager that loads JSON, sells and saves.",
         code="import json\nfrom pathlib import Path\n\nPATH = Path(\"inventory.json\")\n\ndef load():\n    return json.loads(PATH.read_text(encoding=\"utf-8\")) if PATH.exists() else {}\n\ndef sell(inventory, name, quantity):\n    item = inventory.get(name)\n    if item is None:\n        raise KeyError(f\"unknown item: {name}\")\n    if item[\"stock\"] < quantity:\n        raise ValueError(f\"not enough stock for {name}\")\n    item[\"stock\"] -= quantity\n    return item[\"price\"] * quantity\n\nif __name__ == \"__main__\":\n    inventory = load()\n    total = sell(inventory, \"notebook\", 2)\n    PATH.write_text(json.dumps(inventory, indent=2), encoding=\"utf-8\")\n    print(f\"sale total: {total:.2f}\")",
         explanation="All validation happens before mutation, so a failed sale leaves the inventory unchanged."),
]
