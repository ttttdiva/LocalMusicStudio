"""Read a private library of listening studies. No DB, network or inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
LIBRARY = ROOT / "data/music_knowledge"
ROLES = ("melody", "harmony", "rhythm", "form", "arrangement", "vocal", "sound", "mix")
FIELDS = {"effect": "効果の仮説", "score": "譜面", "daw": "DAW", "prompt": "生成指示",
          "risk": "衝突・回避", "test": "聴き比べ"}
MARKER = "<!doctype html>\n<!-- music-library generated -->"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strings(row, keys):
    require(isinstance(row, dict), "Expected an object")
    for key in keys:
        require(isinstance(row.get(key), str) and row[key].strip(), f"Missing text: {key}")


def sequence(row, key, *, empty=False):
    values = row.get(key)
    require(isinstance(values, list) and (empty or values), f"Expected list: {key}")
    return values


def labels(row, key, *, empty=False):
    values = sequence(row, key, empty=empty)
    require(all(isinstance(x, str) and x.strip() for x in values) and
            len(set(values)) == len(values), f"Invalid or repeated values: {key}")
    return values


def identifier(row):
    strings(row, ("id",))
    require(re.fullmatch("[a-z0-9]+(?:-[a-z0-9]+)*", row["id"]), "Use lowercase ASCII slug IDs")
    return row["id"]


def seconds(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def passages(song):
    return {p["id"]: p for p in song["sections"] + song["details"]}


def validate(song):
    identifier(song)
    require(song.get("schema") == 1 and type(song.get("revision")) is int and song["revision"] > 0,
            "Expected schema 1 and positive revision")
    strings(song, ("title", "artist", "overview", "pulse"))
    labels(song, "aliases", empty=True)
    labels(song, "methods")
    src = song.get("source")
    strings(src, ("path", "sha256"))
    path = Path(src["path"])
    require(not path.anchor and ".." not in path.parts and not any(c in src["path"] for c in ":\\"),
            "Use a repo-relative source path with forward slashes")
    require(re.fullmatch("[0-9a-f]{64}", src["sha256"]), "Invalid SHA-256")
    require(seconds(src.get("seconds")) and src["seconds"] > 0, "Invalid duration")
    ids = set()
    end = 0
    for group in ("sections", "details"):
        for p in sequence(song, group, empty=group == "details"):
            key = identifier(p)
            require(key not in ids, f"Repeated passage: {key}")
            ids.add(key)
            strings(p, ("title", "heard", "reading", "confidence"))
            require(seconds(p.get("start")) and seconds(p.get("end")) and
                    p["start"] < p["end"] <= src["seconds"], f"Invalid range: {key}")
            if group == "sections":
                require(p["start"] == end, f"Gap or overlap before {key}")
                end = p["end"]
    require(end == src["seconds"], "Sections must cover the complete audio")
    if "comparisons" in song:
        for group in sequence(song, "comparisons", empty=True):
            strings(group, ("title",))
            keys = labels(group, "anchors")
            require(len(keys) >= 2 and set(keys) <= ids, "Invalid comparison")
            if "listen" in group or "table" in group:
                strings(group, ("listen",))
            if "table" in group:
                rows = sequence(group, "table")
                require(len(rows) == len(keys) + 1 and all(
                    isinstance(row, list) and row and len(row) == len(rows[0])
                    and all(isinstance(cell, str) and cell.strip() for cell in row) for row in rows
                ), "Comparison table needs headers and one row per anchor")
    cards = set()
    for card in sequence(song, "techniques"):
        key = identifier(card)
        require(key not in cards, f"Repeated technique: {key}")
        cards.add(key)
        strings(card, ("title", "family", *FIELDS))
        require(set(labels(card, "roles")) <= set(ROLES), f"Unknown role: {key}")
        require(set(labels(card, "anchors")) <= ids, f"Unknown anchor: {key}")


def read_json(path):
    def unique(items):
        row = {}
        for key, value in items:
            require(key not in row, f"Duplicate JSON key {key}")
            row[key] = value
        return row
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def read_song(path):
    song = read_json(path)
    validate(song)
    require(path.stem == song["id"], "Filename must match ID")
    return song


def load_library(folder):
    songs = {}
    hashes = set()
    for path in sorted((folder / "songs").glob("*.json")):
        try:
            song = read_song(path)
            sha = song["source"]["sha256"]
            require(sha not in hashes, "Duplicate recording, revise the existing study")
            hashes.add(sha)
            songs[song["id"]] = song
        except ValueError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    path = folder / "feedback.json"
    feedback = read_json(path) if path.exists() else []
    require(isinstance(feedback, list), "feedback.json must be an array")
    for row in feedback:
        strings(row, ("song", "verdict", "context", "note"))
        require(row["song"] in songs and row["verdict"] in ("like", "avoid", "mixed"),
                "Invalid feedback target or verdict")
        if "technique" in row:
            require(any(row["technique"] == t["id"] for t in songs[row["song"]]["techniques"]),
                    "Unknown technique in feedback")
    return songs, feedback


def source(song):
    path = (ROOT / song["source"]["path"]).resolve(strict=True)
    require(path.is_relative_to(ROOT) and path.is_file(), "Expected a file inside this checkout")
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            digest.update(part)
    require(digest.hexdigest() == song["source"]["sha256"], f"Source changed: {song['id']}")
    return path


def norm(s):
    return unicodedata.normalize("NFKC", s).casefold().strip()


def resolve(songs, query):
    q = norm(query)
    if q in songs:
        return songs[q]
    exact, partial = [], []
    for key, song in songs.items():
        names = [norm(n) for n in (song["title"], *song["aliases"])]
        if q in names:
            exact.append(key)
        if q and any(q in n for n in (*names, key, norm(song["artist"]))):
            partial.append(key)
    matches = exact or partial
    require(len(matches) == 1, f"{query!r} を特定できません。候補 {', '.join(matches) or 'なし'}")
    return songs[matches[0]]


def stamp(s):
    ms = round(s * 1000)
    return f"{ms//60000:02d}:{ms//1000%60:02d}.{ms%1000:03d}"


def cite(song, key):
    p = passages(song)[key]
    return f"{song['id']}@{song['revision']}/{key} [{stamp(p['start'])}–{stamp(p['end'])}] {p['title']}"


def picks(songs, spec):
    role, eq, target = spec.partition("=")
    query, sep, key = target.partition("#")
    require(eq and query and role in ROLES, "Expected role=song[#technique]")
    song = resolve(songs, query)
    cards = [c for c in song["techniques"] if role in c["roles"] and (not sep or key == c["id"])]
    require(cards, f"該当する技法がありません {spec}")
    return song, cards


def brief(songs, specs, feedback):
    used = set()
    for spec in specs:
        song, cards = picks(songs, spec)
        print(f"\n## {spec}  {song['title']} · {song['pulse']}")
        for c in cards:
            pair = (song["id"], c["id"])
            if pair in used:
                print("兼用", "#".join(pair))
                continue
            used.add(pair)
            print(f"\n### {c['title']}  ({'#'.join(pair)})")
            for k, label in FIELDS.items():
                print(f"- {label}　{c[k]}")
            for key in c["anchors"]:
                p = passages(song)[key]
                print(f"- {cite(song, key)} 〔{p['confidence']}〕{p['heard']}")
            for row in feedback:
                if (row["song"], row.get("technique")) == pair:
                    print(f"- 本人の評価 {row['verdict']} ／ {row['context']} ／ {row['note']}")
    print("\n各候補から残す関係を絞る。新曲の拍節・音域・着地点を決め、休符と前景の取り合いを解決する。")


def find(songs, query, role):
    for s in songs.values():
        refs = passages(s)
        for c in s["techniques"]:
            if role and role not in c["roles"]:
                continue
            haystack = [s["title"], s["id"], s["artist"], *s["aliases"], c, *[refs[k] for k in c["anchors"]]]
            if norm(query) in norm(json.dumps(haystack, ensure_ascii=False)):
                print(f"{s['id']}#{c['id']} · {','.join(c['roles'])} · {c['family']} ／ {c['title']}")
                print(" ", c["effect"])
                print(" ", " | ".join(cite(s, k) for k in c["anchors"]))


def taste(songs, feedback):
    groups = {}
    for s in songs.values():
        for c in s["techniques"]:
            groups.setdefault(c["family"], []).append((s, c))
    for family, entries in groups.items():
        print(f"\n{family} ／ 観察 {len({s['id'] for s, _ in entries})} 曲（好みは未推定）")
        for s, c in entries:
            print(f"  {s['id']}#{c['id']}　{c['title']}")
    print("\n本人の評価（曲全体の評価は各技法に配分しない）")
    if not feedback:
        print("記録なし")
    for row in feedback:
        print(f"{row['song']}#{row.get('technique', '全体')}　{row['verdict']} ／ {row['context']} ／ {row['note']}")


def make_page(song):
    media = source(song)
    dest = LIBRARY / "pages"
    require(dest.resolve() == dest, "Linked output directory")
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / (song["id"] + ".html")
    require(not path.is_symlink(), "Linked page")
    if path.exists():
        require(path.read_text(encoding="utf-8").startswith(MARKER), f"Refusing to replace {path}")
    payload = json.dumps({"song": song, "fields": FIELDS,
                          "url": quote(Path(os.path.relpath(media, dest)).as_posix())}, ensure_ascii=False)
    template = Path(__file__).with_name("music_study.html").read_text(encoding="utf-8")
    html = template.replace("%%PAYLOAD%%", payload.replace("<", r"\u003c"))
    require(html.startswith(MARKER), "Missing template marker")
    path.write_text(html, encoding="utf-8")
    print(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cmd = cli.add_subparsers(dest="command", required=True)
    cmd.add_parser("list")
    cmd.add_parser("taste")
    cmd.add_parser("check").add_argument("--sources", action="store_true")
    for name in ("show", "page"):
        cmd.add_parser(name).add_argument("song")
    f = cmd.add_parser("find")
    f.add_argument("query", nargs="?", default="")
    f.add_argument("--role", choices=ROLES)
    cmd.add_parser("brief").add_argument("picks", nargs="+", metavar="role=song[#technique]")
    args = cli.parse_args()
    try:
        if args.command in ("show", "page"):
            key = norm(args.song)
            path = LIBRARY / "songs" / f"{key}.json"
            if re.fullmatch("[a-z0-9-]+", key) and path.is_file():
                song = read_song(path)
            else:
                song = resolve(load_library(LIBRARY)[0], args.song)
            if args.command == "page":
                make_page(song)
            else:
                print(json.dumps(song, ensure_ascii=False, indent=2))
            return
        songs, feedback = load_library(LIBRARY)
        if args.command == "list":
            for key, s in songs.items():
                print(f"{key} ／ {s['title']} ／ {s['artist']} ／ {s['pulse']}")
        elif args.command == "check":
            require(songs, "No studies")
            for s in songs.values():
                if args.sources:
                    source(s)
                print(f"{s['id']}  {len(passages(s))} passages, {len(s['techniques'])} techniques")
            print(f"OK  {len(songs)} songs, {len(feedback)} ratings, sources checked: {args.sources}")
        elif args.command == "taste":
            taste(songs, feedback)
        elif args.command == "find":
            find(songs, args.query, args.role)
        elif args.command == "brief":
            brief(songs, args.picks, feedback)
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__ == "__main__":
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()
