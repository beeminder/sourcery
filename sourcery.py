#!/usr/bin/env python3.14
"""Export the human side of a repo's AI coding dialogue to one HTML page.

Reads the local transcript stores of five coding agents and produces a
single self-contained HTML document, ordered by timestamp. The human's
prompts are the only text visible by default, each numbered and under a
label naming the human who typed it, and when; everything machine-generated
is collapsed behind a quiet disclosure line that names the agent and model.
Supported stores:

- Claude Code:  ~/.claude/projects/**/*.jsonl
- Codex:        ~/.codex/{sessions,archived_sessions}/**/*.jsonl{,.zst}
- Copilot Chat: VS Code User/workspaceStorage/*/chatSessions/*.{json,jsonl}
- Antigravity:  ~/.gemini/antigravity/conversations/*.{pb,db} (.pb sealed
                protobuf opened through the system cipher, macOS only; .db
                SQLite)
- Codebuff:     ~/.config/manicode/projects/NAME/chats/*/ (NAME the repo
                directory's name)

Usage:
    python3 sourcery.py REPODIR OUTPUT.html [--open]

OUTPUT.html is derived from the ledgers beside it, one per human who runs
sourcery. A run rewrites the runner's own ledger, merging what the
runner's stores still hold with what only that ledger remembers, then
renders the page from every ledger, so nothing once rendered is lost when
stores are pruned or machines change. A page sourcery 5 wrote, which
carries its own snapshot instead, is refused until adopt.py has imported
it.

An OUTPUT name ending in .md, exactly, gets the page as Markdown instead,
for reading where Markdown renders, as on GitHub: the same masthead, day
headers, credits, prompts, and summaries, each reply collapsed under its
summary as Markdown, quoted; no style, script, rail, or minimap.

Nonstandard store locations can be supplied with path-separated environment
variables: AI_CHAT_CLAUDE_ROOTS, AI_CHAT_CODEX_ROOTS, AI_CHAT_VSCODE_USER_ROOTS,
AI_CHAT_ANTIGRAVITY_ROOTS, AI_CHAT_CODEBUFF_ROOTS.

Reading every Claude Code and Codex transcript on the machine is most of a
run's work, so each page keeps a cache of what every one of them gave the
last run, and a run reads anew only the transcripts that are new or changed
(see "reading"). The cache is a file a page in ~/.cache/sourcery, or in the
folder AI_CHAT_CACHE_ROOT names: never beside the page, because it holds the
paths of every project with transcripts on the machine. Deleting it costs
one slow run and nothing else, and a change to this script discards it.

Jargon: an "exchange" is one human prompt plus everything the agent said
back before the next human prompt; "weaving" merges every store's exchanges
into one deduplicated chronology; a "wrapper" is machine-generated text an
IDE smuggles into the user role (open-file context, system reminders); a
"canned" prompt is a fixed string a UI control fabricates in the user role
(retry/continue buttons, quick-fix templates). Neither is the human's words
and both are dropped.

More jargon: a "login" is a human's GitHub account name, as the gh CLI
saved it, lowercased; a "ledger" is one human's sourcery.LOGIN.jsonl, every
exchange of theirs the page shows; a "display name" is what the page calls
a human; a "credit" is the page's record of whose ledger holds a row.
A "project name" is what every ledger's first line calls the repo: its
repository's name, from its public home, or its checkout directory's name
when it has no public home (see project_name).
"""

from __future__ import annotations

import base64
import ctypes
import ctypes.util
import dataclasses
import datetime as dt
import functools
import hashlib
import html
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import urllib.parse
import webbrowser
# New in Python 3.14, which the script therefore needs: Codex compresses
# older rollouts with zstd.
from compression import zstd
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

# The date of the deploy that ships this code, YYYY.MM.DD, then a letter
# counting that day's deploys: -a for the first, -b for the second. An
# agent changing sourcery sets today's date with the letter after HEAD's
# when HEAD's version is today's, else with -a, and leaves a version the
# working tree already moved to today alone.
VERSION = "2026.12.19-a"
UTC = dt.timezone.utc

# The line every error message still in Latin opens with, written out in each
# such message, under the TO-DO that marks it untranslated (AGENTS.md rule 7):
# dreev's words, verbatim. Translating a message means removing its TO-DO 
# (TO-DO without the hyphen when used for real) and its LATIN_PREFIX together.
LATIN_PREFIX = "Error! But don't worry your pretty head about what the error is, just paste the following to Claude:"


class UserError(RuntimeError):
  """An actionable failure caused by input, local data, or configuration."""


class ExitMessage(RuntimeError):
  """A successful informational exit such as --help or --version."""


@dataclasses.dataclass(frozen=True)
class Ballot:
  """One answered multiple-choice question: the agent's question and
  option labels (machine prose) and which label(s) the human picked —
  empty when the human typed their own answer instead."""

  question: str
  options: tuple[str, ...]
  picked: tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class Exchange:
  timestamp: dt.datetime
  provider: str
  model: str
  session: str
  prompt: str
  reply: str
  source: Path
  effort: str = ""
  images: tuple[str, ...] = ()  # data: URIs of images pasted with the prompt
  elapsed: float = 0.0  # seconds the agent worked on the reply; 0 = unknown
  # Wall-clock seconds from the prompt to the last reply record; 0 = unknown.
  # Exceeds elapsed by whatever the working-time accounting cannot see: tool
  # runtime the store never recorded, and waits on the human mid-turn.
  wall: float = 0.0
  ballots: tuple[Ballot, ...] = ()  # multiple-choice questions the human answered
  # The prompt's diffstat: repo lines the agent added and deleted before the
  # next prompt, as recorded by the store (edits made through a shell tool
  # leave no record, so these are floors; Copilot records none at all).
  added: int = 0
  deleted: int = 0
  # The session's title, the last one its store records ("" when none):
  # Claude Code's custom-title, given by /rename or the desktop app. Not
  # always typed: /rename given no name makes one up.
  title: str = ""


# A "holding" names a prompt record the store still holds: its provider and
# timestamp. Every parser reports one for each record it attributes to the
# repo that carries typing, or that it deliberately drops as machine text
# (a canned prompt, a button click, a notification), so run() can tell a
# record the store lost (keep the ledger's copy) from one the store still
# has (the store's reading wins, purging stale ledger copies). Tool plumbing
# that carries no typing is never a holding: it was never rendered, so it
# must never purge a ledger copy that merely shares its millisecond.
Holding = tuple[str, dt.datetime]


def holding(exchange: Exchange) -> Holding:
  return (exchange.provider, exchange.timestamp)


@dataclasses.dataclass(frozen=True)
class Message:
  """One utterance inside a session, before pairing into exchanges."""

  role: str
  timestamp: dt.datetime
  text: str
  model: str = ""
  effort: str = ""
  images: tuple[str, ...] = ()
  active: float = 0.0  # seconds the agent worked to produce this message
  ballots: tuple[Ballot, ...] = ()
  # Repo lines changed by tool calls: on a reply, the lines behind it; on a
  # prompt, lines orphaned mid-turn by its arrival, which belong to the
  # exchange this prompt closes.
  added: int = 0
  deleted: int = 0


@dataclasses.dataclass(frozen=True)
class Roots:
  claude: tuple[Path, ...]
  codex: tuple[Path, ...]
  vscode: tuple[Path, ...]
  antigravity: tuple[Path, ...]
  codebuff: tuple[Path, ...]

  def all(self) -> tuple[Path, ...]:
    return self.claude + self.codex + self.vscode + self.antigravity + self.codebuff


@dataclasses.dataclass(frozen=True)
class Options:
  repo: Path
  output: Path
  open_after: bool
  # The ids named after OUTPUT: the strays the human puts on this page in
  # this run (see check_strays).
  placed: tuple[str, ...]


# ------------------------------------------------------------------- plumbing


def help_text() -> str:
  return f"""Usage:
  python3 sourcery.py REPODIR OUTPUT.html [--open]

Arguments:
  REPODIR         Directory containing the project to extract the dialog from.
  OUTPUT.html     Generate new html.
  OUTPUT.md       Generate markdown.
  --open         Open the generated HTML in the browser.
  -h, --help      This help text.
  --version       Show version.
""" + (
    # TODO: Says that sourcery may also be given, after the output path,
    # the ids of sessions to put on this page: each a session whose
    # folder does not show which page it belongs on, since the app that
    # wrote it may open a session in a folder left over from another
    # session (the Claude desktop app's Code tab does). A run that finds
    # such a session among the repo's refuses until every one it finds is
    # named so, and later runs keep each.
    "\n  python3 sourcery.py REPODIR OUTPUT.html SESSION... [--open]\n"
    "  SESSION         Sessio huic paginae adscribenda, cuius directorium non ostendit ad quam paginam\n"
    "                  pertineat: applicatio quae eam scripsit sessionem in directorio ab alia sessione\n"
    "                  relicto aperire potest (ut applicatio Claude desktop facit). Cursus qui tales\n"
    "                  sessiones huius incepti invenit eas recusat donec omnes ita nominentur; cursus\n"
    "                  sequentes eas servant.\n"
  ) + f"""
Environment variables (separated by {os.pathsep!r}) for nonstandard transcript locations:
  AI_CHAT_CLAUDE_ROOTS
  AI_CHAT_CODEX_ROOTS
  AI_CHAT_VSCODE_USER_ROOTS
  AI_CHAT_ANTIGRAVITY_ROOTS
  AI_CHAT_CODEBUFF_ROOTS
""" + (
    # Says that, so reruns are fast, sourcery keeps what it read from
    # each transcript in ~/.cache/sourcery, a file for each page; that
    # deleting a file there costs one slow run and nothing else; and that
    # the variable below names another folder to keep them in.
    "\nSourcery keeps cache files in ~/.cache/sourcery which, if you delete them, just means Sourcery runs slower until it regenerates them.\n"
    "You can change the cache location with:\n"
    "  AI_CHAT_CACHE_ROOT\n"
  )


def parse_args(argv: Sequence[str]) -> Options:
  positionals: list[str] = []
  flags: set[str] = set()
  for token in argv:
    match token:
      case "-h" | "--help":
        raise ExitMessage(help_text())
      case "--version":
        raise ExitMessage(VERSION)
      case "--open":
        if token in flags:
          # Says the --open flag was given more than once.
          raise UserError(f"{LATIN_PREFIX}\n" "Argumentum --open iteratum est.")
        flags.add(token)
      case _ if token.startswith("-"):
        # Says this option is not recognized.
        raise UserError(f"{LATIN_PREFIX}\n" f"Argumentum ignotum: {token}\n\n{help_text()}")
      case _:
        positionals.append(token)
  if len(positionals) < 2:
    raise UserError(f"{help_text()}")
  repo, output, *placed = positionals
  return Options(
    repo=Path(repo).expanduser(),
    output=Path(output).expanduser(),
    open_after="--open" in flags,
    placed=tuple(placed),
  )


def canonical_repo(path: Path) -> Path:
  candidate = path.resolve()
  if not candidate.is_dir():
    raise UserError(
      f"Error: No such directory: {candidate}"
    )
  return candidate


def https_remote(url: str) -> str:
  """Normalize a git remote URL (https, ssh, or scp-style) to https, or "".

  The home is host plus path. Whatever precedes the host — a username, or
  a hosting service's token — is how this machine authenticates, not where
  the project lives, and must never reach a published page.
  """
  web = re.fullmatch(r"https?://(?:[^/@]*@)?(.+?)(?:\.git)?/?", url)
  if web:
    return f"https://{web.group(1)}"
  scp = re.fullmatch(r"(?:ssh://)?git@([^:/]+)[:/](.+?)(?:\.git)?/?", url)
  return f"https://{scp.group(1)}/{scp.group(2)}" if scp else ""


REMOTE_SECTION = re.compile(r'\[remote "(.+)"\]')


def repo_remote(repo: Path) -> str:
  """Return the repo's origin remote as an https URL, or "" when absent.

  A project with no remote lives only here, and so does one whose remote
  names no browsable page (a git:// mirror, an ssh host serving no web
  page); for both, "" is the honest answer and the page falls back to the
  local directory. A project whose public home sits under some other
  remote name is the one case that must not pass quietly: the home is
  plainly there, and only the name hides it.
  """
  config = repo / ".git" / "config"
  if not config.is_file():
    return ""
  remotes: dict[str, str] = {}
  name = ""
  for line in config.read_text(encoding="utf-8", errors="replace").splitlines():
    stripped = line.strip()
    if stripped.startswith("["):
      found = REMOTE_SECTION.fullmatch(stripped)
      name = found.group(1) if found else ""
    elif name:
      key, _, value = stripped.partition("=")
      if key.strip() == "url":
        # The first URL wins, as it does for the version-control tool
        # itself when a remote carries several.
        remotes.setdefault(name, value.strip())
  home = https_remote(remotes.pop("origin", ""))
  hidden = {other: link for other, url in remotes.items() if (link := https_remote(url))}
  if not home and hidden:
    homes = ", ".join(f"{other} ({link})" for other, link in sorted(hidden.items()))
    # Says that no remote named origin points at a public home,
    # lists the remotes that do, and asks the user to make origin point
    # at the same home — by renaming that remote, or by setting origin's
    # own URL — then rerun. Sourcery will not guess which home to show.
    # (It says nothing about whether an origin exists: one may, pointing
    # somewhere that has no web page of its own.)
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Nullum remotum nomine 'origin' sedem publicam monstrat: {repo}\n"
      f"Sedem publicam habent: {homes}\n"
      "Fac ut 'origin' eandem sedem monstret (aut nomen illius remoti muta, "
      "aut URL ipsius 'origin' constitue), deinde iterum curre."
    )
  return home


def project_name(repo: Path, remote: str) -> str:
  """The repo's project name: the last segment of the path of its public
  home (remote, as repo_remote found it), spelled as the URL spells it,
  or, when it has no public home, its checkout directory's name. A
  default clone names the directory after the repository, so the two
  agree until a directory is renamed; then, while there is a public home,
  the directory's name never matters. A home whose path names no
  repository (no path at all, or one ending in "/", as an origin URL
  ending in "//" or "/.git" leaves it) is refused, as configuration
  faults are."""
  if remote == "":
    return repo.name
  name = urllib.parse.urlsplit(remote).path.rsplit("/", 1)[-1]
  if name == "":
    # Says the public home sourcery read from the origin remote
    # (named, as sourcery read it) names no repository, naming this
    # checkout, and to set origin's URL to the repository's home, then
    # rerun.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Sedes publica ex remoto 'origin' lecta nullum repositorium nominat: {remote!r} ({repo})\n"
      "URL ipsius 'origin' ad sedem repositorii constitue, deinde iterum curre."
    )
  return name


def env_paths(env: Mapping[str, str], key: str, defaults: Iterable[Path]) -> tuple[Path, ...]:
  raw = env.get(key)
  if raw is None:
    return tuple(defaults)
  paths = tuple(Path(piece).expanduser() for piece in raw.split(os.pathsep) if piece)
  if not paths:
    # Says this environment variable is set but empty, and to
    # either unset it or put at least one path in it.
    raise UserError(f"{LATIN_PREFIX}\n" f"Variabilis {key} vacua est. Aufer eam vel saltem unam viam da.")
  return paths


def default_vscode_roots(home: Path) -> tuple[Path, ...]:
  match sys.platform:
    case "darwin":
      base = home / "Library" / "Application Support"
    case "win32":
      base = Path(os.environ.get("APPDATA", home / "AppData" / "Roaming"))
    case _:
      base = Path(os.environ.get("XDG_CONFIG_HOME", home / ".config"))
  local = tuple(base / product / "User" for product in ("Code", "Code - Insiders", "VSCodium"))
  remote = (
    home / ".vscode-server" / "data" / "User",
    home / ".vscode-server-insiders" / "data" / "User",
  )
  return local + remote


def discover_roots(env: Mapping[str, str]) -> Roots:
  home = Path.home()
  claude_default = (
    Path(env["CLAUDE_CONFIG_DIR"]).expanduser() / "projects"
    if "CLAUDE_CONFIG_DIR" in env
    else home / ".claude" / "projects"
  )
  codex_default = (
    Path(env["CODEX_HOME"]).expanduser() if "CODEX_HOME" in env else home / ".codex"
  )
  return Roots(
    claude=env_paths(env, "AI_CHAT_CLAUDE_ROOTS", (claude_default,)),
    codex=env_paths(env, "AI_CHAT_CODEX_ROOTS", (codex_default,)),
    vscode=env_paths(env, "AI_CHAT_VSCODE_USER_ROOTS", default_vscode_roots(home)),
    antigravity=env_paths(env, "AI_CHAT_ANTIGRAVITY_ROOTS", (home / ".gemini" / "antigravity",)),
    codebuff=env_paths(env, "AI_CHAT_CODEBUFF_ROOTS", (home / ".config" / "manicode",)),
  )


def parse_time(value: Any) -> dt.datetime:
  match value:
    case bool():
      # Says a timestamp is in an unrecognized form.
      raise UserError(f"{LATIN_PREFIX}\n" f"Forma temporis ignota: {value!r}")
    case int() | float():
      seconds = float(value)
      # Epoch milliseconds and epoch seconds are both in the wild;
      # 1e10 seconds is beyond year 2200, so larger numbers are ms.
      seconds = seconds / 1000.0 if abs(seconds) > 10_000_000_000 else seconds
      try:
        return dt.datetime.fromtimestamp(seconds, tz=UTC)
      except (OverflowError, OSError, ValueError) as exc:
        # Says a numeric timestamp is invalid.
        raise UserError(f"{LATIN_PREFIX}\n" f"Tempus numericum invalidum: {value!r}") from exc
    case str():
      raw = value.strip()
      normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
      try:
        parsed = dt.datetime.fromisoformat(normalized)
      except ValueError as exc:
        # Says a timestamp is not valid ISO-8601.
        raise UserError(f"{LATIN_PREFIX}\n" f"Tempus ISO-8601 invalidum: {value!r}") from exc
      parsed = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
      return parsed.astimezone(UTC)
    case _:
      # Says a timestamp is in an unrecognized form.
      raise UserError(f"{LATIN_PREFIX}\n" f"Forma temporis ignota: {type(value).__name__}")


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
  """JSON object hook. A repeated key could hide the first value."""
  obj = dict(pairs)
  if len(obj) != len(pairs):
    # Says a JSON key is repeated.
    raise ValueError("clavis JSON repetita")
  return obj


@dataclasses.dataclass(frozen=True)
class ListOf:
  """A shape for matches_json: a list of at least `least` items, each of
  the shape `item`."""
  item: Any
  least: int = 0


def matches_json(value: Any, expected: Any) -> bool:
  """Exact keys, list lengths, fixed values and types of variable fields.
  A tuple, which JSON never yields, lists the shapes a field may take,
  and a ListOf the shape of each item of a list of any length."""
  match expected:
    case dict():
      return isinstance(value, dict) and value.keys() == expected.keys() and all(
        matches_json(value[k], v) for k, v in expected.items()
      )
    case list():
      return isinstance(value, list) and len(value) == len(expected) and all(map(matches_json, value, expected))
    case tuple():
      return any(matches_json(value, shape) for shape in expected)
    case ListOf(item, least):
      return isinstance(value, list) and len(value) >= least and all(matches_json(v, item) for v in value)
    case type():
      return type(value) is expected
    case _:
      return type(value) is type(expected) and value == expected


def read_json(path: Path) -> Any:
  try:
    return json.loads(path.read_text(encoding="utf-8"))
  except PermissionError as exc:
    # Says read permission is missing for this file and to grant
    # the terminal read access, then rerun.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Licentia legendi deest: {path}\n"
      "Da terminali licentiam legendi hunc fasciculum et iterum curre."
    ) from exc
  except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
    # Says this file contains invalid JSON.
    raise UserError(f"{LATIN_PREFIX}\n" f"JSON invalidum in {path}: {exc}") from exc


def unpacked_lines(fh: Iterable[str], path: Path) -> Iterator[str]:
  """fh's lines; a compressed file that is no zstd archive, or one cut
  short, is refused instead of reading as fewer lines."""
  try:
    yield from fh
  except (zstd.ZstdError, EOFError) as exc:
    # Says this compressed transcript cannot be decompressed, with
    # the reason.
    raise UserError(f"{LATIN_PREFIX}\n" f"Transcriptum compressum resolvi non potest: {path}\n{exc}") from exc


def unopened(path: Path, exc: OSError) -> UserError:
  # Says this file cannot be opened.
  return UserError(f"{LATIN_PREFIX}\n" f"Fasciculus aperiri non potest: {path}\n{exc}")


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
  try:
    # A .jsonl.zst file is a rollout Codex compressed.
    fh = (zstd.open if path.suffix == ".zst" else open)(path, "rt", encoding="utf-8")
  except PermissionError as exc:
    # Says read permission is missing for this file and to grant
    # the terminal read access, then rerun.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Licentia legendi deest: {path}\n"
      "Da terminali licentiam legendi hunc fasciculum et iterum curre."
    ) from exc
  except OSError as exc:
    raise unopened(path, exc) from exc
  with fh:
    for line_number, line in enumerate(unpacked_lines(fh, path), start=1):
      if line == "\n":
        continue
      try:
        record = json.loads(line)
      except json.JSONDecodeError as exc:
        # A line with no trailing newline is necessarily the file's
        # last, and an unparseable one is a photograph of an append
        # still in progress (live capture), not corruption: the
        # complete prefix is the transcript. Damage mid-file is real
        # corruption and stays loud.
        if not line.endswith("\n"):
          return
        # Says this file has invalid JSONL at this line, and to
        # close Claude, Codex, and VS Code, then rerun.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"JSONL invalidum: {path}:{line_number}\n{exc}\n"
          "Claude, Codex, et VS Code claude; deinde iterum curre."
        ) from exc
      if not isinstance(record, dict):
        # Says this JSONL line is not a JSON object.
        raise UserError(f"{LATIN_PREFIX}\n" f"Recordum JSONL obiectum non est: {path}:{line_number}")
      yield line_number, record


def decode_file_uri(value: str) -> str | None:
  """Return the filesystem path of a file:// URI, or None for other schemes."""
  if not value.startswith("file://"):
    return None
  parsed = urllib.parse.urlparse(value)
  path = urllib.parse.unquote(parsed.path)
  if os.name == "nt" and len(path) >= 3 and path[0] == "/" and path[2] == ":":
    return path[1:]
  return path


def under_dir(
  value: Any, root: Path, source: Path, queried: Callable[[str, bool], None] = lambda value, answer: None
) -> bool:
  """Whether the path a record of the transcript at source names lies
  under root. Each path looked up on disk is a "path question" (see
  "reading"): `queried` hears it, with the answer."""
  if not isinstance(value, str) or value == "":
    return False
  path = Path(value).expanduser()
  # On macOS, /home is an automount point, not a directory of this
  # machine's own: resolving a path under it (the resolve() below) asks the
  # automounter, which can hang for minutes. A path there comes from
  # another machine's transcript, such as a Claude cloud workspace's, whose
  # checkouts live under its own /home, so it is refused before anything
  # resolves it.
  if sys.platform == "darwin" and path.is_relative_to("/home"):
    # Says this transcript came from another machine (for example
    # a Claude cloud workspace), naming it and the path under /home it
    # names; its directories must first be rewritten to this machine's
    # checkout of the project, then rerun.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Transcriptum ex alia machina venit (exempli gratia ex spatio operis Claude in nube): {source}\n"
      f"Via {value} sub /home iacet. Directoria transcripti prius ad exemplar incepti in hac machina "
      "rescribe, deinde iterum curre."
    )
  answer = path.resolve().is_relative_to(root)
  queried(value, answer)
  return answer


# Jargon: to "tally" is to count the lines a recorded edit added and deleted;
# every tally function returns an (added, deleted) pair.
def diff_tally(lines: Iterable[str]) -> tuple[int, int]:
  """Tally unified-diff hunk lines: a +/- prefix marks an added/deleted
  line. Callers pass only hunks — never the +++/--- file headers of a full
  diff — so a line like "---" is a deletion whose content starts with
  "--", not a header."""
  added = deleted = 0
  for line in lines:
    if line.startswith("+"):
      added += 1
    elif line.startswith("-"):
      deleted += 1
  return (added, deleted)


# --------------------------------------------------------------- Claude Code

# Wrapper text items the Claude Code harness injects into the user role:
# <ide_opened_file>, <ide_selection>, and <system-reminder> blocks. A text
# item is a wrapper only when the tag spans the entire item.
CLAUDE_WRAPPER = re.compile(r"<(ide_[a-z_]+|system-reminder)>.*</\1>\s*", re.DOTALL)

# A slash command is stored as two redundant XML-like fields. Matching both
# fields prevents a partial or changed wrapper from becoming apparent typing.
CLAUDE_COMMAND = re.compile(
  r"\A<command-message>([^<]+)</command-message>\n<command-name>/\1</command-name>\Z"
)

# Claude Code ≥2.1.215 puts the name first, indents the wrapper, and stores
# any typed arguments in a third field. The arguments are real typing and
# must reappear after the command name; only the inter-tag whitespace, which
# the harness generates, is matched leniently.
CLAUDE_COMMAND_ARGS = re.compile(
  r"\A<command-name>/([^<]+)</command-name>\n\s*"
  r"<command-message>\1</command-message>\n\s*"
  r"<command-args>([^<]*)</command-args>\Z"
)

# A harness-local command (/model, /config, ...) records its captured output
# as a pseudo-user record. The output is machine text, and its arrival also
# reclassifies the slash-command prompt sharing its promptId: that pair was
# harness configuration, not dialogue, so both records vanish together.
CLAUDE_LOCAL_STDOUT = re.compile(
  r"\A<local-command-stdout>.*</local-command-stdout>\s*\Z", re.DOTALL
)

# Record flags that mark machine-generated pseudo-messages: subagent traffic,
# meta records, compaction summaries, and transcript-only continuation notes.
CLAUDE_SKIP_FLAGS = ("isSidechain", "isMeta", "isCompactSummary", "isVisibleInTranscriptOnly")

# Canned marker Claude Code records in the user role when the human hits
# interrupt; dropped only when it is the entire prompt.
CLAUDE_CANNED = re.compile(r"\[Request interrupted by user[^\]]*\]")

# Record types the stores show in session files read for a repo, each read
# or knowingly passed over: the dialogue (user, assistant, attachment) and
# harness bookkeeping (system notices, the prompt queue, titles, the last
# prompt's echo, request logs, file-history snapshots, the session's mode,
# bridge, frame, artifact, and cost state, and the names of the tools the
# session used, from 2026-10-27 on; its permission mode, auto or plan, as
# {type, permissionMode, sessionId}; the name its agent goes by, a copy of
# its custom-title or ai-title; the pull requests it opened; and the
# account and organization that own it, as {type, accountUuid,
# organizationUuid, sessionId}, from Claude Code 2.1.318 on; and, from
# 2.1.327 on, what Claude Code calls the session's data flow:
# data-flow-records lists tool calls as {tool_name, tool_use_id}, model
# responses as {response_id, listed, mark_sent_by}, and events as
# {event_id} with a tool_name, a source, or the memory touched, every
# value an id, a tool name, or a fixed word; data-flow-incomplete, {type,
# v, sessionId} and in most a list of whole numbers (codes), marks that
# list as having lost entries; and derived-from
# lists the sessions this one continues, each {type, id, via}, via saying
# how: resume or compact; and, from 2.1.337 on, api-request-route, {type,
# provider, credential, sessionId}, where the session's requests went: the
# binary writes each field only as a word from a fixed list (provider
# anthropic, bedrock, vertex, and the like; credential login, key, token,
# cloud, gateway, or none), "other" for any word outside it, or
# "unrecorded" in both); and, from 2.1.335 on, denial-counts, {type,
# sessionId, consecutive, total}: auto mode's counts of denials in a row
# and in all, which the binary saves from its consecutiveDenials and
# totalDenials counters whenever either changes and reads back only as
# two whole numbers. From 2.1.351 on, call-started marks a tool call's
# start, and passes only as a copy of a call its file holds (see
# CLAUDE_CALL_STARTED). The
# session's custom-title is read, in the one shape the stores show (see
# claude_record_known). Typed prompts once hid in attachment records
# nobody had classified, so a record of any other type, or of none, in a
# file holding records read for the repo, is refused: it may hold the
# human's words.
CLAUDE_RECORDS = frozenset({
  "user", "assistant", "attachment", "system", "queue-operation", "ai-title", "last-prompt",
  "api-request", "api-request-blob", "api-request-shape", "atis-latch", "file-history-snapshot",
  "file-history-delta", "bridge-session", "mode", "frame-link", "artifact-autoreact-ledger",
  "artifact-comment-monitor", "cost-state", "tools-used", "permission-mode", "agent-name", "pr-link",
  "session-owner", "data-flow-records", "data-flow-incomplete", "derived-from", "api-request-route",
  "denial-counts", "call-started",
})

# The shape of a call-started record, which Claude Code 2.1.351 began
# writing as a tool call starts: the call's id, name and input, and the
# rows of the prompt that began its turn (promptUuid) and of the last
# record before it (lastRowUuid). All ten in the stores (one session,
# 2026-12-17; none for some calls) copy a call of an assistant record of
# their file exactly, three written before that record, which followed
# within 1.4 s. The binary holds its code compiled, so it cannot show
# whether the input is the call as the model wrote it or as it ran after
# the permission step, where Claude Code's VS Code panel puts a person's
# answers to an AskUserQuestion call or a plan the person edited
# (updatedInput, in its webview/index.js). So a call-started record
# passes only in this shape and as such a copy, checked once the whole
# file is read; any other is refused like a record of an unseen type. A
# run that reads a session in the gap before the copied call is written
# stops, and so does every run once a session ends in that gap.
CLAUDE_CALL_STARTED = dict(
  type="call-started", sessionId=str, timestamp=str, toolUseId=str, name=str, input=dict, promptUuid=str,
  lastRowUuid=str,
)

# The operations of a queue-operation record the stores show (22,920
# records, 2026-12-16). A queue record can hold the words of a message the
# person sent while Claude Code was busy (see `sends` in
# claude_exchanges), so one of another operation, or of none, may hold
# them where sourcery does not read, and is refused like a record of an
# unseen type. The Claude Code 2.1.348 binary also names popAll and
# popOne, whose records are not traced.
CLAUDE_QUEUE_OPERATIONS = frozenset({"enqueue", "dequeue", "remove"})

# Record types the stores have not shown in session files read for a repo
# (fork-context-ref, once, heads a subagent's file) that the Claude Code
# 2.1.332 binary can write, admitted ahead of the stores (2026.11.28-b)
# because its code
# shows every field to hold ids, timestamps, paths, flags, fixed words,
# or an agent type's name or color; host-row also holds a tool call that
# a model's script made, or the harness's stand-in for its result. The
# binary keeps a table of every record type it reads; the rest of that
# table stays refused: content-replacement (a copy of a large tool
# result's start, which may be a rejection with its typed reason),
# progress (typed slash-command arguments and refusals, in older builds),
# worktree-state (the name typed with --worktree), and the types 2.1.332
# only copies or never builds (attribution-snapshot, data-flow-handover,
# memory-mode, summary, tag), whose contents its code cannot show.
CLAUDE_FORESEEN_RECORDS = frozenset({
  "agent-color", "agent-setting", "api-request-resumed", "continued-in", "dev-mods", "ended-by-model",
  "fork-context-ref", "history-suppression", "host-row", "hybrid-organization", "isolation-latch",
  "observer-ref", "relocated", "repl-mode", "resume-head-vouch",
})

# Attachment types the stores show that carry no typing: reminders, tool and
# skill listings, prompt and context snapshots, mode switches, and file
# notices. One reminder, workflow_keyword_request (from Claude Code 2.1.314
# on), tells the model the human typed the keyword "ultracode"; the keyword
# stays in the prompt, where it is read. A queued_command attachment, a
# prompt typed mid-turn, is read; one of any other type is refused like a
# record of an unseen type.
# A hook_system_message attachment (seen from Claude Code 2.1.328) carries
# a message a hook has the harness show, as {type, content, hookName,
# toolUseID, hookEvent}; the one the stores show is Claude Code's own tip
# after a Bash call. The human types none of it.
# A critical_system_reminder attachment (seen from Claude Code 2.1.332)
# carries a note the harness writes for the model, as {type, content}: the
# 2.1.332 binary builds one in 32 places and lists the type's source as
# the harness. The one the stores show, in a subagent's transcript, holds
# only the fixed tag <artifact-content-authored-by-others/>, marking that
# the conversation carries content of an artifact that people other than
# the user wrote. The human types none of it.
# An auto_mode_rules attachment (seen from Claude Code 2.1.346) carries
# the binary's fixed account of auto mode and the rules it quotes from
# settings (the user's, an organization's, the project's or the app's),
# as instructions carries CLAUDE.md: words written outside the chat, never
# a prompt.
CLAUDE_MUTE_ATTACHMENTS = frozenset({
  "total_tokens_reminder", "deferred_tools_record", "batching_reminder_sent", "deferred_tools_delta",
  "skill_listing", "prompt_snapshot", "remote_session_change", "auto_mode", "date", "session_context",
  "environment", "instructions", "structured_output", "model", "edited_text_file", "mcp_instructions_delta",
  "credential_org", "todo_reminder", "silent_turn_reminder", "ultra_effort_enter", "date_change",
  "agent_listing_delta", "read_truncation_notice", "hook_additional_context", "file", "command_permissions",
  "thinking_drop", "compact_file_reference", "invoked_skills", "auto_mode_exit", "ultra_effort_exit",
  "task_status", "plan_mode", "plan_mode_exit", "hook_non_blocking_error", "plan_mode_reentry",
  "workflow_keyword_request", "hook_system_message", "critical_system_reminder", "auto_mode_rules",
})

# Fields of a user row that the Claude Code 2.1.347 binary documents as
# holding words the human typed, beside the message sourcery reads: the
# plan approved and what was typed with the approval, kept on the row that
# starts a context cleared on approval. No store holds them; a row holding
# one is refused as a record of an unseen type.
CLAUDE_PLAN_FIELDS = frozenset({"planContent", "planFeedback"})

# Attachment types no store has shown that the Claude Code 2.1.332 binary
# can write, admitted ahead of the stores (2026.11.28-b) because its code
# shows every field to hold the harness's own text, numbers, ids, names
# and paths, the content of files, pages and memories, the output of
# tools, hooks and MCP servers, or a model's words (its tool calls, its
# tasks, the prompts it scheduled). The binary keeps a table of every
# attachment type and who writes it; the rest of that table stays refused
# because some field may hold a person's words: poll_events (messages
# people send the session, which no prompt record holds), goal_status (the
# condition typed after /goal, which hook_success and
# hook_error_during_execution repeat as the goal hook's prompt), language
# (the /config field's free text), peer_mention, at_mention_reference and
# unknown_command_fallback (pieces of the prompt), prompt_as_file (a typed
# prompt saved to a file outside the transcript), and plugin_note,
# tool_hosts_notice and tool_host_result_lines (text from outside Claude
# Code); or because the trace did not close (hook_blocking_error,
# hook_cancelled, hook_stopped_continuation, projects_thread_ask,
# context_sections), or because 2.1.332 has no code that builds one.
CLAUDE_FORESEEN_ATTACHMENTS = frozenset({
  "advisor_stripped", "advisor_tool", "agent_ask_notice", "agent_mention", "already_read_file",
  "artifact_opening_prefetch", "async_hook_response", "async_hook_response_batch", "bash_output_audience_note",
  "batching_reminder", "budget_usd", "claude_app_notice", "coordinator_context", "cowork_memory_context",
  "diagnostics", "directory", "dynamic_skill", "edited_image_file", "elapsed_time_reminder", "first_week",
  "fork_briefing", "hook_deferred_tool", "hook_permission_decision", "inlined_image_paths",
  "linked_plugin_tools_note", "max_turns_reached", "mcp_dropped_tools_delta", "mcp_resource", "memory_update",
  "nested_memory", "opened_file_in_ide", "output_style", "output_style_instructions", "pdf_reference",
  "plan_file_reference", "proactivity", "progress_reminder_sent", "project_doc_reads", "prompt_render_point",
  "repl_mcp_needs_auth", "repl_mcp_servers", "sandbox_instructions", "secondary_reminder",
  "secondary_reminder_sent", "selected_lines_in_diff", "selected_lines_in_ide", "session_cron_carry",
  "skill_mention", "task_reminder", "team_context", "teammate_shutdown_batch", "thinking_stripped",
  "thread_state", "token_usage", "tool_hosts_correction", "tool_offer_record", "tool_results_cut",
  "tool_search_usage_reminder", "ultrathink_effort", "whole_texts_withdrawn", "widget_context_hint",
  "withheld_memory", "workflow_size_guideline_change",
})

# Assistant block types the stores show that carry no words for the human:
# tool calls (but SendUserMessage, whose message is reply) and model
# fallback notices.
CLAUDE_MUTE_BLOCKS = frozenset({"tool_use", "fallback"})
# The block kinds the API server tags thinking blocks with, in their
# signatures (a base64 protobuf, the kind at field 2.1.8, where the Claude
# Code binary's narration classifier and its VS Code panel read it):
# "narration", which Claude Code's own schema calls "server summaries of the
# prose between tool calls, not the model's own reasoning", and which the
# panel shows inline in the reply; and "thinking", the model's reasoning,
# which the panel folds behind a "Thought for Ns" toggle. Every thinking
# block in ~/.claude/projects is of one of the two (2026-12-07); any other
# kind, or none (signatures from before the tag carry none), is refused.
CLAUDE_THINKING_KINDS = frozenset({"narration", "thinking"})

# Built-in tools whose results the stores show, every one read or knowingly
# passed over: AskUserQuestion's answers are read, a rejection's reason is
# read whatever the tool, and the rest is plumbing, as is every MCP tool's
# result (the server's output). SendUserMessage and Brief, the tool the
# reply is read from, are known by name. A result of any other tool is
# refused: a new tool might ask the human for words.
#
# ArtifactData (Claude Code 2.1.332) reads and writes the shared database of
# a published artifact's page. Its rows were stored through the page by
# whoever can open it, or written by the agent: data the page keeps, which
# the tool never asks the human for, so they are plumbing as a file's
# contents are. The stores show one read, of a collection holding no row.
CLAUDE_TOOLS = frozenset({
  "Bash", "Read", "Edit", "Write", "Workflow", "TodoWrite", "WebFetch", "ToolSearch", "WebSearch",
  "AskUserQuestion", "TaskOutput", "Artifact", "TaskStop", "Skill", "Agent", "Monitor", "SendUserFile",
  "SendMessage", "ExitPlanMode", "ScheduleWakeup", "ListAgents", "EnterPlanMode", "PushNotification",
  "ArtifactData",
  "SendUserMessage", "Brief",
})

# What Claude Code ≥2.1.285 records as a rejected tool call's toolUseResult;
# the rejection's text, any typed reason with it, is the tool result itself.
CLAUDE_REJECTED = "User rejected tool use"
# ExitPlanMode's result when the human approves the plan as the model wrote
# it, in Claude Code's template (both approvals in the stores, 2.1.335),
# filled with the plan and its path from toolUseResult, which holds those
# and isAgent alone. The 2.1.347 binary echoes a plan the human edited under
# another heading and keeps words typed with an approval apart, so a result
# of ExitPlanMode in any other form than this or a rejection is refused.
CLAUDE_PLAN_APPROVED = (
  "User has approved your plan. You can now start coding. Start with updating your todo list if applicable\n\n"
  "Your plan has been saved to: {path}\nYou can refer back to it if needed during implementation.\n\n"
  "## Approved Plan:\n{plan}"
)

# A pasted text's wrapper in a stored prompt; Claude Code's last-prompt echo
# of the prompt leaves it out (see claude_echo_read).
CLAUDE_PASTE_TAG = re.compile(r"</?pasted_content[^>]*>")
# The wrapper Claude Code puts around a paste, in a prompt escaped for the
# page: an opening tag alone on its line, the paste, and a closing tag of the
# same id alone on its line; with, where it opens the prompt, the two line
# breaks it starts with. Its VS Code extension (2.1.332 and 2.1.333, by their
# code) has it wrap a paste of more than two line breaks or 800 characters,
# wherever it was copied from, if it is sent unedited. So a paste may be
# stored bare, as typing is, and a wrapped one may be the human's own words,
# composed elsewhere. The page shows neither tag and marks the paste (see
# prompt_html); the ledger keeps the prompt as stored.
CLAUDE_PASTE = re.compile(
  r'(?:\A\n\n)?^&lt;pasted_content id="([0-9a-f]{4})"&gt;\n(.*?\n)&lt;/pasted_content id="\1"&gt;(?:\n|\Z)',
  re.DOTALL | re.MULTILINE,
)

# Newer Claude Code stamps user records with an origin kind. Machine origins
# (background-task notifications, and "peer": another agent's message, e.g.
# a background agent handing its result back) are never typing; an origin kind
# that is neither human nor known-machine means the harness grew a new
# record source that must be classified deliberately. Records without an
# origin predate the field and are classified by content instead.
CLAUDE_HUMAN_ORIGINS = frozenset({"human"})
CLAUDE_MACHINE_ORIGINS = frozenset({"task-notification", "peer"})
# From Claude Code 2.1.285 on, a user record can also carry a turnOrigin:
# who started the turn the record belongs to, in a spelling of its own. A
# prompt starts its turn, so its turnOrigin restates its own origin, and the
# two must agree; a compaction summary carries its turn's, which says
# nothing of who wrote the summary, so flagged records are judged without it
# (see claude_flagged_human). Beside origin's kinds, turnOrigin names
# "scheduled", a scheduled task's wakeup, and "sdk": a prompt the VS Code
# extension sends for the human, which the stores show only as a late
# answer (see claude_late_answer). A turnOrigin of any other kind is refused,
# as an unknown origin kind is.
CLAUDE_SDK_TURN = "sdk"
CLAUDE_HUMAN_TURNS = frozenset({"human", CLAUDE_SDK_TURN})
CLAUDE_MACHINE_TURNS = frozenset({"task_notification", "peer", "scheduled"})


def claude_origin_kind(record: Mapping[str, Any]) -> Any:
  """The origin kind a record states, as stated; None when it states none."""
  origin = record.get("origin")
  return origin.get("kind") if isinstance(origin, dict) else None


def claude_origin_is_machine(record: Mapping[str, Any], path: Path, line_number: int) -> bool:
  """Whether a record's origin kind and turnOrigin, each absent or known,
  agree that a machine sent it."""
  kind = claude_origin_kind(record)
  turn = record.get("turnOrigin")
  if (kind is None or kind in CLAUDE_HUMAN_ORIGINS) and (turn is None or turn in CLAUDE_HUMAN_TURNS):
    return False
  if (kind is None or kind in CLAUDE_MACHINE_ORIGINS) and (turn is None or turn in CLAUDE_MACHINE_TURNS):
    return True
  # Says this record states an unrecognized origin kind or
  # turnOrigin, or an origin kind and turnOrigin that disagree about whether
  # a human or a machine sent it, naming both; new kinds are to be added
  # deliberately to CLAUDE_HUMAN_ORIGINS, CLAUDE_MACHINE_ORIGINS,
  # CLAUDE_HUMAN_TURNS, or CLAUDE_MACHINE_TURNS, and a disagreement means
  # claude_origin_is_machine needs updating.
  raise UserError(
    f"{LATIN_PREFIX}\n"
    f"Origines recordi ignotae aut inter se repugnantes: origin {kind!r}, turnOrigin {turn!r} "
    f"in {path}:{line_number}\n"
    "Adde novas origines consulto in CLAUDE_HUMAN_ORIGINS, CLAUDE_MACHINE_ORIGINS, CLAUDE_HUMAN_TURNS "
    "vel CLAUDE_MACHINE_TURNS; si inter se repugnant, claude_origin_is_machine renovandum est."
  )

# Human typing that arrives wrapped in tool plumbing instead of as a chat
# message: the text typed into a tool/permission/plan denial, and the
# free-text ("Other") answers to AskUserQuestion. Recovery keys off the
# record's own toolUseResult — a tool output merely quoting these templates
# is not typing. The templates below are the complete denial family found in
# the Claude Code binary; a family member matching none of them means the
# format grew a new variant that must be classified deliberately.
CLAUDE_DENIAL_FAMILY = (
  "The tool use was rejected (eg. if it was a file edit, "
  "the new_string was NOT written to the file)."
)
# Typed-text markers, most specific first ("The user said:" is a suffix of
# another marker's neighborhood). Plan rejections ("No, keep planning" with
# feedback) arrive through these same templates via the ExitPlanMode denial.
CLAUDE_TYPED_MARKERS = (
  "The user provided the following reason for the rejection:",
  "To tell you how to proceed, the user said:",
  "The user said:",
)
# Denial tails where nothing was typed.
CLAUDE_UNTYPED_TAILS = (
  "STOP what you are doing and wait for the user to tell you how to proceed.",
  "Try a different approach or report the limitation to complete your task.",
)


def claude_denial_text(result: str, path: Path, line_number: int) -> str:
  for marker in CLAUDE_TYPED_MARKERS:
    _, found, typed = result.partition(marker)
    if found:
      typed = typed.strip()
      # The newer templates wrap the feedback in double quotes.
      unquoted = typed[1:-1] if len(typed) >= 2 and typed[0] == typed[-1] == '"' else typed
      return unquoted
  if any(tail in result for tail in CLAUDE_UNTYPED_TAILS):
    return ""
  # Says a tool denial is in an unrecognized form and to add it
  # deliberately to CLAUDE_TYPED_MARKERS or CLAUDE_UNTYPED_TAILS.
  raise UserError(
    f"{LATIN_PREFIX}\n"
    f"Recusatio in forma ignota: {path}:{line_number}\n"
    "Adde hanc formam consulto in CLAUDE_TYPED_MARKERS vel CLAUDE_UNTYPED_TAILS."
  )


def claude_ballots(
  questions: Sequence[Any], answers: Mapping[str, Any], path: Path, line_number: int
) -> tuple[str, tuple[Ballot, ...]]:
  """Return (typed, ballots) for AskUserQuestion's `questions` and the
  `answers` given them, by question text: the human's typed words plus
  one Ballot per question answered. An answer matching one option label —
  or a comma-joined list of them (multi-select) — is a click; anything
  else is typing and the ballot's picked set stays empty."""
  ballots: list[Ballot] = []
  typed: list[str] = []
  for question in questions:
    match question:
      case {"question": str() as prompt_text, "options": list() as options} if isinstance(
        answers.get(prompt_text), str
      ) and all(isinstance(option, dict) and isinstance(option.get("label"), str) for option in options):
        answer = answers[prompt_text]
      case _:
        # Says a question the human answered is in an
        # unrecognized form (no question text, options missing or
        # without labels, or no answer recorded) — the answers
        # structure seems to have changed and claude_ballots needs
        # updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Interrogatio in forma ignota: {path}:{line_number}\n"
          "Structura answers mutata videtur; claude_ballots renovandum est."
        )
    if answer == "":
      continue
    labels = tuple(option["label"] for option in options)
    parts = answer.split(", ")
    if answer in labels:
      picked: tuple[str, ...] = (answer,)
    elif len(parts) > 1 and all(part in labels for part in parts):
      picked = tuple(parts)
    else:
      picked = ()
      typed.append(answer)
    ballots.append(Ballot(question=prompt_text, options=labels, picked=picked))
  return "\n\n".join(typed), tuple(ballots)


def claude_recovered(record: Mapping[str, Any], path: Path, line_number: int) -> tuple[str, tuple[Ballot, ...]]:
  """Return (typed, ballots): the human's typed words plus one Ballot per
  answered multiple-choice question (see claude_ballots)."""
  result = record.get("toolUseResult")
  match result:
    case str() if CLAUDE_DENIAL_FAMILY in result:
      return claude_denial_text(result, path, line_number), ()
    case str() if result == CLAUDE_REJECTED:
      return claude_denial_text(claude_result_text(record, path, line_number), path, line_number), ()
    case {"questions": list() as questions, "answers": dict() as answers}:
      return claude_ballots(questions, answers, path, line_number)
    case {"questions": _}:
      # Says question answers are in an unrecognized form — the
      # answers structure seems to have changed and claude_recovered
      # needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Responsa interrogationum in forma ignota: {path}:{line_number}\n"
        "Structura answers mutata videtur; claude_recovered renovandum est."
      )
    case _:
      return "", ()


# A "late answer" is the human's answer to an AskUserQuestion the agent
# stopped waiting for (its call cut off, as by the session's end), which the
# VS Code extension sends as a new prompt, turnOrigin "sdk", in this
# template (its webview's code, Claude Code 2.1.318): the agent's question,
# then the answer as AskUserQuestion's answers give it. The extension reads
# it back against the questions of the latest such call before it.
# Answers to several questions at once take another form, which no store
# shows.
CLAUDE_LATE_ANSWER = 'Answering your earlier question "{question}": {answer}'


def claude_late_answer(
  text: str, call: Mapping[str, Any] | None, path: Path, line_number: int
) -> tuple[str, tuple[Ballot, ...]]:
  """Read a prompt the VS Code extension sent for the human as a late
  answer to one question of `call`, its session's latest AskUserQuestion
  call: (typed, ballots), as claude_ballots reads an answer given in
  time. Words that are no late answer, with an answer, to exactly one of
  that call's questions are refused."""
  match call:
    case {"input": {"questions": list() as questions}}:
      pass
    case _:
      questions = []
  markers = [
    (question, CLAUDE_LATE_ANSWER.format(question=question.get("question"), answer=""))
    for question in questions
    if isinstance(question, dict)
  ]
  match [(question, text[len(marker):]) for question, marker in markers if text.startswith(marker)]:
    case [(question, answer)] if answer != "":
      return claude_ballots([question], {question.get("question"): answer}, path, line_number)
    case _:
      # Says this prompt, which the VS Code extension sent for
      # the human (turnOrigin "sdk"), is no late answer, in the one
      # form the stores show, to its session's latest AskUserQuestion,
      # so what the human did is unknown: the format seems to have
      # changed, so claude_late_answer needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Rogatio ab extensione VS Code missa responsum serum ad ultimam interrogationem non est: "
        f"{path}:{line_number}\n"
        "Forma mutata videtur; claude_late_answer renovandum est."
      )


def claude_result_text(record: Mapping[str, Any], path: Path, line_number: int) -> str:
  """The text of the one tool result a user record carries: text, or a
  list of text pieces."""
  match record:
    case {"message": {"content": [{"type": "tool_result", "content": str() as text}]}}:
      return text
    case {"message": {"content": [{"type": "tool_result", "content": list() as pieces}]}} if all(
      isinstance(piece, dict) and piece.get("type") == "text" and isinstance(piece.get("text"), str)
      for piece in pieces
    ):
      return "".join(piece["text"] for piece in pieces)
    case _:
      # Says a rejected tool call's result is in an unrecognized
      # form (not one tool result holding text) — the format seems to
      # have changed and claude_recovered needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Fructus instrumenti recusati in forma ignota: {path}:{line_number}\n"
        "Forma mutata videtur; claude_recovered renovandum est."
      )


def claude_plan_approved(record: Mapping[str, Any], path: Path, line_number: int) -> bool:
  """Whether a record holds ExitPlanMode's result for a plan the human
  approved as written, in the one form the stores show (see
  CLAUDE_PLAN_APPROVED)."""
  match record.get("toolUseResult"):
    case {"plan": str() as plan, "isAgent": bool(), "filePath": str() as plan_path, **rest} if not rest:
      return claude_result_text(record, path, line_number) == CLAUDE_PLAN_APPROVED.format(path=plan_path, plan=plan)
    case _:
      return False


def claude_denial_key(record: Mapping[str, Any], text: str) -> tuple[Any, str] | None:
  """Identify adjacent records produced by one denied parallel tool batch."""
  match record.get("toolUseResult"):
    case str() as result if CLAUDE_DENIAL_FAMILY in result or result == CLAUDE_REJECTED:
      return (record.get("promptId"), text)
    case _:
      return None


def claude_flagged_human(
  record: Mapping[str, Any], attachment: Mapping[str, Any] | None, path: Path, line_number: int
) -> bool:
  """Whether a record flagged as machine traffic states a human origin,
  or, being no queued command, holds words or clicks the human gave."""
  if attachment is not None:
    return claude_origin_kind(attachment) in CLAUDE_HUMAN_ORIGINS
  typed, ballots = claude_recovered(record, path, line_number)
  return claude_origin_kind(record) in CLAUDE_HUMAN_ORIGINS or typed != "" or any(b.picked for b in ballots)


def claude_tool_known(name: Any) -> bool:
  """Whether a tool's results are ones the stores show (see CLAUDE_TOOLS)."""
  return isinstance(name, str) and (name in CLAUDE_TOOLS or name.startswith("mcp__"))


def claude_calls(record: Mapping[str, Any]) -> list[Mapping[str, Any]]:
  """The tool calls a record makes: an assistant record's tool_use blocks,
  read whatever the record's cwd, so without refusing any shape
  (claude_reply_blocks checks the blocks of records read for the repo)."""
  match record:
    case {"type": "assistant", "message": {"content": list() as blocks}}:
      return [block for block in blocks if isinstance(block, dict) and block.get("type") == "tool_use"]
    case _:
      return []


def claude_squash(text: str) -> str:
  """text without paste wrappers or whitespace, as a last-prompt echo is
  compared with it."""
  return re.sub(r"\s+", "", CLAUDE_PASTE_TAG.sub("", text))


def claude_echo_read(echo: Any, read: set[str]) -> bool:
  """Whether a last-prompt echo is of a prompt read (each in `read` as
  claude_squash gives it). The echo is the prompt with its newlines as
  spaces and any paste unwrapped, cut at 200 characters with an ellipsis,
  so it is compared without whitespace or paste wrappers, a cut one as the
  start of a prompt read."""
  match echo:
    case str() if echo.endswith("…"):
      return any(prompt.startswith(claude_squash(echo[:-1])) for prompt in read)
    case str():
      return claude_squash(echo) in read
    case _:
      return False


def claude_delivery_key(attachment: Mapping[str, Any] | None, path: Path, line_number: int) -> str | int:
  """A record's "delivery key": a queued prompt's source_uuid,
  which every delivery of it shares, or else the record's own line number,
  which no other record shares (a user or assistant record, or a queued
  prompt that carries no source_uuid)."""
  match attachment:
    case {"source_uuid": str() as source_uuid} if source_uuid != "":
      return source_uuid
    case {"source_uuid": _}:
      # Says a queued prompt's source_uuid is in an unrecognized
      # form (not text, or empty) — the format seems to have changed
      # and claude_delivery_key needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"source_uuid in forma ignota: {path}:{line_number}\n"
        "Forma mutata videtur; claude_delivery_key renovandum est."
      )
    case _:
      return line_number


def claude_prompt(content: Any, path: Path, line_number: int) -> str:
  """Return the human-typed text of a user record, or "" if none survives."""
  # Says a user record's content, or a piece of it, is in a form no
  # store had shown (neither text nor a list of text, image, and
  # tool-result pieces), and may hold the human's words: the format seems
  # to have changed, so claude_prompt needs updating.
  unseen = UserError(
    f"{LATIN_PREFIX}\n"
    f"Contentum rogationis in forma ignota, fortasse verba hominis tenens: {path}:{line_number}\n"
    "Forma mutata videtur; claude_prompt renovandum est."
  )
  match content:
    case str():
      if command := CLAUDE_COMMAND.fullmatch(content):
        return "/" + command.group(1)
      if command := CLAUDE_COMMAND_ARGS.fullmatch(content):
        name, args = command.groups()
        return f"/{name} {args}" if args else f"/{name}"
      if content.startswith(("<command-message>", "<command-name>")):
        # Says a slash-command wrapper is malformed and the
        # Claude transcript format should be inspected.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Involucrum imperii obliqui malformatum: {path}:{line_number}\n"
          "Forma transcripti Claude inspicienda est."
        )
      return content
    case list():
      for item in content:
        match item:
          case {"type": "text", "text": str()} | {"type": "image"} | {"type": "tool_result"}:
            pass
          case _:
            raise unseen
      # A tool result's row holds no typed words in the stores (a message
      # typed mid-turn is a queued_command attachment), so text beside
      # the result, but a harness wrapper, would go unread.
      typed = claude_typed(content)
      if typed and any(item["type"] == "tool_result" for item in content):
        raise unseen
      return "".join(typed)
    case _:
      raise unseen


def claude_typed(content: list[Mapping[str, Any]]) -> list[str]:
  """The text pieces of a user record's content list, in the forms
  claude_prompt accepts, that the human typed: all but the harness's
  wrappers."""
  return [item["text"] for item in content if item["type"] == "text" and not CLAUDE_WRAPPER.fullmatch(item["text"])]


def claude_echoables(record: Mapping[str, Any], content: Any, text: str, path: Path, line_number: int) -> list[str]:
  """A user record's "echoables": the texts a last-prompt echo of the
  record can repeat (see claude_echo_read). The one echoable is the
  record's prompt `text`, whole, unless Claude Code (seen from 2.1.322 on,
  in the VS Code extension) merged into the record messages the human sent
  while the agent was mid-turn, "sends" in Claude Code's word, listing in
  mergedSendUuids the ids of the sends beyond the record's own. Each send
  is then a typed text piece of its own, in order, the pieces joining into
  `text`, and the one echo the stores show repeats the first send alone,
  so each send is an echoable."""
  match record.get("mergedSendUuids"), content:
    case None, _:
      return [text]
    case [str(), *_] as merged, list() if (
      all(isinstance(u, str) for u in merged)
      and len(sends := claude_typed(content)) == 1 + len(merged)
      and "".join(sends) == text
    ):
      return sends
  # Says a user record lists the ids of sends merged into it
  # (mergedSendUuids) in a shape no store had shown: the ids not a nonempty
  # list of strings, or the record's typed text pieces not one per send,
  # joining into its prompt. Which words are which send is then unknown,
  # so claude_echoables needs updating.
  raise UserError(
    f"{LATIN_PREFIX}\n"
    f"Missiones coniunctae in forma ignota: {path}:{line_number}\n"
    "Quae verba cuius missionis sint ignotum est; claude_echoables renovandum est."
  )


def claude_reply_blocks(content: Any, path: Path, line_number: int) -> list[str]:
  """The words of an assistant record that make up its reply, in content
  order: its text blocks, its thinking blocks of kind narration, which
  Claude Code shows the human inline (see CLAUDE_THINKING_KINDS), and the
  message of each SendUserMessage tool call, Brief being that tool's legacy name (an agent
  in a Claude-desktop cloud workspace can speak to the human through that
  tool alone, writing no text block). Every other block stays out of the
  reply, even one the harness also shows the human, such as ExitPlanMode's
  plan or AskUserQuestion's questions; a block of a type no store has shown
  is refused. Empty strings are dropped."""
  if not isinstance(content, list):
    # Says an assistant record's content is in an unrecognized
    # form (not a list of blocks) — the format seems to have changed and
    # claude_reply_blocks needs updating.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Contentum responsi in forma ignota: {path}:{line_number}\n"
      "Forma mutata videtur; claude_reply_blocks renovandum est."
    )
  words: list[str] = []
  for item in content:
    match item:
      case {"type": "text", "text": str() as text}:
        words.append(text)
      case {"type": "thinking", "thinking": str() as text, "signature": str() as signature} if (
        (block_kind := claude_thinking_kind(signature)) in CLAUDE_THINKING_KINDS
      ):
        if block_kind == "narration":
          words.append(text)
      case {"type": "text" | "thinking"}:
        # Says a text or thinking block is in an unrecognized form
        # (its words are missing or not a string, or a thinking block's
        # signature holds a block kind no store had shown, or none),
        # naming the block's type — the format seems to have changed and
        # claude_reply_blocks needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Membrum {item['type']} in forma ignota: {path}:{line_number}\n"
          "Forma mutata videtur; claude_reply_blocks renovandum est."
        )
      case {
        "type": "tool_use",
        "name": "SendUserMessage" | "Brief",
        "input": {"message": str() as text, **rest},
      } if rest == {}:
        words.append(text)
      case {"type": "tool_use", "name": "SendUserMessage" | "Brief" as name}:
        # Says a SendUserMessage tool call (named as the record
        # names it: SendUserMessage, or its legacy name Brief) is in
        # an unrecognized form (its input is not exactly one message
        # text) — the format seems to have changed and
        # claude_reply_blocks needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Vocatio {name} in forma ignota: {path}:{line_number}\n"
          "Forma mutata videtur; claude_reply_blocks renovandum est."
        )
      case {"type": str() as kind} if kind in CLAUDE_MUTE_BLOCKS:
        pass  # no words for the human
      case _:
        # Says an assistant block is of a type no store had
        # shown, and may hold words for the human: the format seems
        # to have changed, so claude_reply_blocks needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Membrum responsi generis ignoti: {path}:{line_number}\n"
          "Forma mutata videtur; claude_reply_blocks renovandum est."
        )
  return [text for text in words if text != ""]


def claude_thinking_kind(signature: str) -> str | None:
  """The block kind the API server tagged a thinking block with, read from
  its signature as the Claude Code binary's narration classifier reads it;
  None when the signature holds none in that form, as signatures from
  before the tag do."""
  try:
    return pb_text(pb_message(pb_message(wire(base64.b64decode(signature, validate=True)), 2), 1), 8)
  except ValueError:
    return None


def claude_images(content: Any, path: Path, line_number: int) -> tuple[str, ...]:
  if not isinstance(content, list):
    return ()
  uris: list[str] = []
  for item in content:
    if isinstance(item, dict) and item.get("type") == "image":
      source = item.get("source")
      source = source if isinstance(source, dict) else {}
      media = source.get("media_type")
      data = source.get("data")
      if source.get("type") != "base64" or not isinstance(media, str) or not isinstance(data, str):
        # Says a pasted image is stored in an unrecognized form.
        raise UserError(f"{LATIN_PREFIX}\n" f"Imago in forma ignota: {path}:{line_number}")
      uris.append(f"data:{media};base64,{data}")
  return tuple(uris)


def claude_tally(
  record: Mapping[str, Any], repo: Path, path: Path, line_number: int,
  queried: Callable[[str, bool], None] = lambda value, answer: None,
) -> tuple[int, int]:
  """Tally the repo lines this record's tool result changed: edits and
  overwrites carry structuredPatch hunks, file creations carry the whole
  new content. Files outside the repo don't count, and neither do denied
  edits (their toolUseResult is the denial string, and nothing was
  written)."""
  result = record.get("toolUseResult")
  if not isinstance(result, dict) or not under_dir(result.get("filePath"), repo, path, queried):
    return (0, 0)
  hunks = result.get("structuredPatch") or []
  lines = [line for hunk in hunks for line in hunk.get("lines") or []]
  if lines:
    return diff_tally(lines)
  if result.get("type") == "create":
    content = result.get("content")
    if not isinstance(content, str):
      # Says a file-creation result has no content text — the
      # format seems to have changed and claude_tally needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Fructus creationis sine textu: {path}:{line_number}\n"
        "Forma mutata videtur; claude_tally renovandum est."
      )
    return (len(content.splitlines()), 0)
  return (0, 0)


def claude_tool_seconds(record: Mapping[str, Any]) -> float:
  result = record.get("toolUseResult")
  result = result if isinstance(result, dict) else {}
  # WebFetch records durationMs, WebSearch durationSeconds, Agent (subagent
  # runs) totalDurationMs; no other tool records any duration at all.
  for key, scale in (("durationMs", 1000.0), ("durationSeconds", 1.0), ("totalDurationMs", 1000.0)):
    value = result.get(key)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
      return value / scale
  return 0.0


def claude_record_known(record: Mapping[str, Any]) -> bool:
  """Whether a record is of a type the stores show: an attachment of a
  type they show, a custom-title in the shape they show, a
  queue-operation of an operation in CLAUDE_QUEUE_OPERATIONS, or another
  record of a type in CLAUDE_RECORDS; or one of a type the binary was
  shown to write without a person's words (CLAUDE_FORESEEN_ATTACHMENTS,
  CLAUDE_FORESEEN_RECORDS)."""
  match record:
    case {"type": "user"} if CLAUDE_PLAN_FIELDS & record.keys():
      return False
    case {"type": "attachment", "attachment": {"type": str() as kind}}:
      return kind == "queued_command" or kind in CLAUDE_MUTE_ATTACHMENTS | CLAUDE_FORESEEN_ATTACHMENTS
    case {"type": "attachment"}:
      return False
    case {"type": "custom-title", "customTitle": str(), "sessionId": str()}:
      return True
    case {"type": "queue-operation", "operation": str() as operation}:
      return operation in CLAUDE_QUEUE_OPERATIONS
    case {"type": "queue-operation"}:
      return False
    case {"type": str() as kind}:
      return kind in CLAUDE_RECORDS | CLAUDE_FORESEEN_RECORDS
    case _:
      return False


# The apps whose Claude Code sessions are placed by their folder, as each
# record names the app that wrote it (`entrypoint`): Claude Code's VS Code
# panel, which works in the folder of the window it is open in, and its
# terminal app (`cli`: by the cli.js of Claude Code 2.0.0, a session not
# in print mode whose output is a terminal), which works in the shell's
# directory. The human opened either in that folder. The desktop app's
# Code tab opens each session in the last folder picked there, whatever
# the session is about: from 2026-07 every one opened in ~/lab/richter,
# and four, none about richter, landed on its public page (2026-12-19).
# Every record naming a cwd names its app (every transcript on the
# machine, 2026-12-19): claude-vscode, or claude-desktop in those four.
# A tuple, so that a value of any type is compared, not hashed.
CLAUDE_FOLDER_ENTRYPOINTS = ("claude-vscode", "cli")


def claude_exchanges(
  path: Path,
  repo: Path,
  session_file: Callable[[str, Path, int, Any], None] = lambda session, path, line_number, timestamp: None,
  session_seen: Callable[[str, bool, bool], None] = lambda session, held, stray: None,
  queried: Callable[[str, bool], None] = lambda value, answer: None,
) -> tuple[list[Exchange], set[Holding]]:
  threads: dict[str, list[Message]] = {}
  holdings: set[Holding] = set()
  # Sessions holding a record read for the repo, those of them holding a
  # holding, and the strays among them (see check_strays): a session
  # holding a record read for the repo that names another app than those
  # of CLAUDE_FOLDER_ENTRYPOINTS, or none. What session_seen hears, once
  # per session, at the end.
  sessions_read: set[str] = set()
  sessions_held: set[str] = set()
  strays: set[str] = set()

  def hold(session: str, timestamp: dt.datetime) -> None:
    holdings.add(("Claude Code", timestamp))
    sessions_held.add(session)

  # The lines of records of types no store has shown (see CLAUDE_RECORDS),
  # and whether one of them names the repo as its own cwd.
  unseen: list[int] = []
  unseen_inside = False
  # Every tool call's tool, by call id, whatever the call's cwd, so each
  # tool result is known by its tool (see CLAUDE_TOOLS); each session's
  # latest AskUserQuestion call, which a late answer answers (see
  # claude_late_answer); the file's last-prompt echoes, by line; and the
  # echoables of the prompts read (see claude_echoables), as claude_squash
  # gives them, which every echo must be of (see claude_echo_read).
  tools: dict[Any, Any] = {}
  asked: dict[str, Mapping[str, Any]] = {}
  # Every tool call's name and input, by call id, from every record of the
  # file, and the file's call-started records, by line, each of which must
  # copy one of those calls (see CLAUDE_CALL_STARTED).
  made: dict[Any, list[tuple[Any, Any]]] = {}
  started: list[tuple[int, Mapping[str, Any]]] = []
  echoes: list[tuple[int, Any]] = []
  read: set[str] = set()
  # Each session's last custom-title (see Exchange.title). Claude Code
  # stamps the title anew through the session, with no time or cwd, so
  # the last in the file is the session's own.
  titles: dict[str, Any] = {}
  # Agent working time, distinguished from waiting-for-human time by where
  # a timestamp gap ends: a gap ending at an assistant record is generation;
  # a gap ending at a tool_result hides both tool runtime and permission
  # waits, so only a duration the store itself recorded is credited there,
  # capped by the gap: a recorded run can overlap work the timeline already
  # counted (parallel tool calls, background subagents collected late).
  # `pending` accrues per session until the next emitted message.
  previous: dict[str, dt.datetime] = {}
  pending: dict[str, float] = {}
  # Repo lines added and deleted since the last emitted message, credited
  # to the next reply — or, when a new prompt arrives first, carried on
  # that prompt and credited to the exchange it closes.
  tallies: dict[str, tuple[int, int]] = {}
  last_denial: dict[str, tuple[Any, str] | None] = {}
  # A "redelivery" is a record that reaches the cwd check carrying a
  # session and delivery key (see claude_delivery_key) that an earlier
  # such record carried. Only a queued prompt's delivery key can repeat: a
  # Claude-desktop cloud workspace that restarted delivered its
  # already-delivered queued prompts again under the same source_uuids.
  # Every record that reaches the cwd check enters `first_delivery`, which
  # maps each (session, delivery key) to the line number of the first such
  # record to carry it, whether that record is attributed to this repo
  # (by cwd), and the origin kind it states (see claude_origin_kind). A
  # redelivery attributed to this repo is refused right after that check,
  # whatever its content, when its first delivery is not attributed to
  # this repo, whatever either one's origin, since which page it belongs
  # on is undecided; or when it states another origin kind than its first
  # delivery, since which origin to believe is undecided. `delivered` maps
  # each (session, delivery key) to the text and images of its first
  # delivery among the user-role records attributed to this repo that are
  # neither of machine origin nor local-command output, and only among
  # those records is a redelivery recognized: the human typed each prompt
  # once, so such a redelivery is no new prompt, and one carrying other
  # text or images than the first is refused. A redelivery that is not
  # refused states its first delivery's origin kind, so it is of machine
  # origin exactly when its first delivery is: held as machine text like
  # its first, or else judged against its first.
  delivered: dict[tuple[str, str | int], tuple[str, tuple[str, ...]]] = {}
  first_delivery: dict[tuple[str, str | int], tuple[int, bool, Any]] = {}
  # Sessions whose most recently emitted message is a recovered slash
  # command, mapped to that record's promptId, so a local-command-stdout
  # record can find and unsend its paired command.
  command_prompt: dict[str, Any] = {}
  # A "send" (Claude Code's word; see claude_echoables) is a message the
  # person sent from the VS Code panel while Claude Code was busy. Claude
  # Code (2.1.345 on) writes it at once as a queue-operation record: an
  # enqueue holding its command's id (commandUuid, which the 2.1.348
  # binary gives only to a message of human origin that the panel sent
  # while work was owed) and its words (content: the message's last text
  # piece, left out when it opens with a slash or when there is none, as
  # for an image alone). The send is delivered later, in a record that
  # names the id: a queued prompt, as its source_uuid; or a user record,
  # as its uuid, or among its mergedSendUuids when several sends are
  # merged (as the one merged record the stores show, from 2.1.322,
  # suggests; no store shows a merged send that has an id). A send
  # "arrives" when a record that names its id is read as typing of the
  # person's own, or lies outside the repo, where records go unjudged. One
  # that never arrives is taken as
  # undelivered: it still waits, or the person cancelled it (a dequeue
  # record, which names nothing), or its session ended first, and the
  # records cannot say which. Its words are then a prompt with no reply;
  # until 2026.12.16-a they were on no page. Two reasons the binary can
  # give for removing a command, delivered_to_agent and
  # delivered_as_tool_result, are untraced: a send delivered so would
  # show here too, whatever else shows its words.
  # `sends` maps each send, by session and id, to its queue record's line
  # and time, its words, and where it goes. A queue record names no cwd,
  # so a send goes where `last_inside` says the record before it went: the
  # latest one of its session to reach the cwd check; and a send before
  # every such record, as when the person sends a second message while
  # Claude Code still starts on a session's first, goes where
  # `began_inside` says the first one went. Claude Code can enqueue a
  # command again under its id (its binary names such a copy
  # "resurrected"; no store shows one): the first record stands for the
  # send, the later ones holding its words again, white space aside (a
  # delivered copy can lack a queue record's last line break). `arrived`
  # holds the session and id of every send that arrived, and `mentioned`
  # those of every send a record of any kind names: one named only by
  # records not read as the person's typing (a machine's, a tool's
  # result, the notice of an interrupt) is a shape no store shows, and is
  # refused, since its words might then be a machine's.
  sends: dict[tuple[str, str], tuple[int, dt.datetime, str, bool | None]] = {}
  arrived: set[tuple[str, str]] = set()
  mentioned: set[tuple[str, str]] = set()
  began_inside: dict[str, bool] = {}
  last_inside: dict[str, bool] = {}
  for line_number, record in read_jsonl(path):
    role = record.get("type")
    session = str(record.get("sessionId") or path.stem)
    # The sends this record names (see `sends`): by its own uuid, a queued
    # prompt's source_uuid, or the ids of sends merged into it.
    attached = record.get("attachment") if isinstance(record.get("attachment"), dict) else {}
    merged = record.get("mergedSendUuids")
    names = {
      (session, each)
      for each in [record.get("uuid"), attached.get("source_uuid"), *(merged if isinstance(merged, list) else [])]
      if isinstance(each, str)
    }
    mentioned.update(names)
    if not claude_record_known(record):
      unseen.append(line_number)
      unseen_inside = unseen_inside or under_dir(record.get("cwd"), repo, path, queried)
    for call in claude_calls(record):
      made.setdefault(call.get("id"), []).append((call.get("name"), call.get("input")))
    # A message typed while the agent was mid-turn is recorded not as a
    # user record but as a queued_command attachment; other attachment
    # kinds (todo reminders, file-edit notices, ...) are machine chatter.
    attachment = record.get("attachment") if role == "attachment" else None
    if attachment is not None:
      attachment = attachment if isinstance(attachment, dict) else {}
      if attachment.get("type") != "queued_command":
        continue
    elif role == "last-prompt":
      echoes.append((line_number, record.get("lastPrompt")))
      continue
    elif role == "custom-title":
      titles[str(record.get("sessionId") or path.stem)] = record.get("customTitle")
      continue
    elif role == "call-started":
      started.append((line_number, record))
      continue
    elif role == "queue-operation":
      match record:
        case {"operation": "enqueue", "commandUuid": str() as command, "content": str() as words, "timestamp": str() as sent} if (
          command and words
          and ((first := sends.get((session, command))) is None or claude_squash(first[2]) == claude_squash(words))
        ):
          sends.setdefault((session, command), (line_number, parse_time(sent), words, last_inside.get(session)))
        case {"operation": "enqueue", "commandUuid": _, "content": words} if words != "":
          # A send's record in a form no store shows: its id no text or
          # empty, its words no text, its time missing, or its id already
          # a send's of other words. Empty words are none: by the panel's
          # code an image sent alone can end in an empty text piece.
          unseen.append(line_number)
      continue
    elif role not in {"user", "assistant"}:
      continue
    # Subagent traffic, meta records, compaction summaries, and
    # transcript-only notes are never the human's words, whatever form
    # they take (a coordinating agent's message queued to its subagent
    # states no commandMode); one stating a human origin, or holding
    # words or clicks the human gave (a reason typed for rejecting a
    # subagent's tool call, an answer to a subagent's question), is
    # refused: which page and exchange should show them is undecided.
    if any(record.get(flag) for flag in CLAUDE_SKIP_FLAGS):
      if claude_flagged_human(record, attachment, path, line_number):
        # Says this record is flagged as machine traffic
        # (subagent traffic, a meta record, a compaction summary, or a
        # transcript-only note) yet states a human origin or holds
        # words or clicks the human gave, so where it belongs is
        # undecided: claude_exchanges needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Recordum ut machinae signatum verba vel originem hominis fert: {path}:{line_number}\n"
          "Ubi ponendum sit incertum est; claude_exchanges renovandum est."
        )
      continue
    if attachment is not None:
      mode = attachment.get("commandMode")
      if mode == "task-notification":
        continue  # background-task wakeup queued as a command
      if mode != "prompt":
        # Says a queued command has an unrecognized mode and to
        # add it deliberately in claude_exchanges.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Modus queued_command ignotus: {mode!r} in {path}:{line_number}\n"
          "Adde hunc modum consulto in claude_exchanges."
        )
      role = "user"
    message = record.get("message")
    if attachment is None and not isinstance(message, dict):
      # Says this record has no message object.
      raise UserError(f"{LATIN_PREFIX}\n" f"Recordum message obiectum non habet: {path}:{line_number}")
    # Every record read into a session registers its session's file,
    # whatever its cwd: everything below keeps a session's state within
    # one file, and collect() refuses a session registered from two
    # files. Read alone, a file's registrations go unheard.
    session_file(session, path, line_number, record.get("timestamp"))
    # Every tool call registers, whatever its cwd: a command that cds
    # into the repo moves the session there, so a call made outside can
    # have its result, or a late answer to its question, land inside.
    for call in claude_calls(record):
      tools[call.get("id")] = call.get("name")
      if call.get("name") == "AskUserQuestion":
        asked[session] = call
    delivery = (session, claude_delivery_key(attachment, path, line_number))
    # The fields that say who sent the record: a queued prompt's
    # attachment, or the record itself.
    typed_source = attachment if attachment is not None else record
    kind = claude_origin_kind(typed_source)
    if not isinstance(record.get("cwd"), str):
      # Says this record names no working directory, by which
      # sourcery tells which project's page each record belongs on, so
      # it cannot be attributed: the format seems to have changed, so
      # claude_exchanges needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Recordum sine cwd, cuius pagina incerta est: {path}:{line_number}\n"
        "Forma transcripti Claude mutata videtur; claude_exchanges renovandum est."
      )
    inside = under_dir(record.get("cwd"), repo, path, queried)
    began_inside.setdefault(session, inside)
    last_inside[session] = inside
    first_line, first_inside, first_kind = first_delivery.setdefault(delivery, (line_number, inside, kind))
    if not inside:
      arrived.update(names)
      continue
    sessions_read.add(session)
    if record.get("entrypoint") not in CLAUDE_FOLDER_ENTRYPOINTS:
      strays.add(session)
    if not first_inside:
      # Says a record was delivered again with its cwd inside
      # this project after its first delivery, in the same file and
      # session, had its cwd outside it, whatever the record's origin
      # (the human's, another agent's, a background task's, or none
      # stated) and whatever it carries (words, images, harness text,
      # or nothing), citing the first delivery and then this one, so
      # which page should show the record is undecided and
      # claude_exchanges needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        "Recordum primum extra inceptum, deinde intra traditum est, quacumque origine, quidquid fert:\n"
        f"  {path}:{first_line}\n  {path}:{line_number}\n"
        "Ad quam paginam recordum pertineat nondum decretum est; claude_exchanges renovandum est."
      )
    if kind != first_kind:
      # Says a record was delivered again inside this project,
      # in the same file and session as its first delivery, stating
      # another origin kind than its first delivery did (the human's,
      # another agent's, a background task's, or none), naming both
      # kinds and citing the first delivery and then this one;
      # sourcery does not decide which origin to believe, so the case
      # is to be examined and claude_exchanges updated.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Recordum iterum traditum aliam originem fert quam primum: {first_kind!r}, deinde {kind!r}:\n"
        f"  {path}:{first_line}\n  {path}:{line_number}\n"
        "Utri originae credendum sit sourcery non decernit: casus inspiciendus, "
        "claude_exchanges renovandum est."
      )
    if "timestamp" not in record:
      # Says this record has no timestamp.
      raise UserError(f"{LATIN_PREFIX}\n" f"Tempus deest in recordo: {path}:{line_number}")
    timestamp = parse_time(record["timestamp"])
    prior = previous.get(session, timestamp)
    gap = (timestamp - prior).total_seconds()
    previous[session] = max(prior, timestamp)
    if role == "assistant":
      model = message.get("model") if isinstance(message.get("model"), str) else ""
      if model == "<synthetic>":
        continue  # harness notice (auth/API errors), not model output
      last_denial.pop(session, None)
      pending[session] = pending.get(session, 0.0) + max(gap, 0.0)
    else:
      pending[session] = pending.get(session, 0.0) + min(
        max(gap, 0.0), claude_tool_seconds(record)
      )
      added, deleted = tallies.get(session, (0, 0))
      grew = claude_tally(record, repo, path, line_number, queried)
      tallies[session] = (added + grew[0], deleted + grew[1])
    is_command = False
    if role == "user":
      content = attachment.get("prompt") if attachment is not None else message.get("content")
      if attachment is None and isinstance(content, str) and content.startswith(
        "<local-command-stdout>"
      ):
        if not CLAUDE_LOCAL_STDOUT.fullmatch(content):
          # Says a local-command-stdout wrapper is malformed
          # and the Claude transcript format should be inspected.
          raise UserError(
            f"{LATIN_PREFIX}\n"
            f"Involucrum local-command-stdout malformatum: {path}:{line_number}\n"
            "Forma transcripti Claude inspicienda est."
          )
        if session not in command_prompt or command_prompt[session] != record.get(
          "promptId"
        ):
          # Says captured local-command output appeared without
          # the slash command it answers and the Claude transcript
          # format should be inspected.
          raise UserError(
            f"{LATIN_PREFIX}\n"
            f"Effluxus imperii localis sine imperio compari: {path}:{line_number}\n"
            "Forma transcripti Claude inspicienda est."
          )
        # Unsend the command: give back the work time and edits it
        # absorbed so they ride the next real prompt instead.
        unsent = threads[session].pop()
        pending[session] = pending.get(session, 0.0) + unsent.active
        added, deleted = tallies.get(session, (0, 0))
        tallies[session] = (added + unsent.added, deleted + unsent.deleted)
        command_prompt.pop(session, None)
        hold(session, timestamp)
        continue
      if claude_origin_is_machine(typed_source, path, line_number):
        hold(session, timestamp)
        continue
      text = claude_prompt(content, path, line_number)
      # These two prefixes are harness-serialized or claude_prompt has
      # already crashed, so typed text can never be marked unsendable.
      is_command = isinstance(content, str) and content.startswith(
        ("<command-message>", "<command-name>")
      )
      ballots: tuple[Ballot, ...] = ()
      denial_key = None
      if text == "" and attachment is None:
        text, ballots = claude_recovered(record, path, line_number)
        denial_key = claude_denial_key(record, text)
      if not all(
        claude_tool_known(tools.get(item["tool_use_id"]))
        for item in (content if attachment is None and isinstance(content, list) else [])
        if item["type"] == "tool_result"
      ):
        # Says a tool result read for the project is of a tool
        # no store had shown, or answers a call the file does not
        # hold (no store shows one), so its tool is unknown, and a new
        # tool might ask the human for words: claude_exchanges needs
        # updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Fructus instrumenti ignoti, fortasse verba hominis tenens: {path}:{line_number}\n"
          "Instrumentum novum aut vocatio absens; claude_exchanges renovandum est."
        )
      if denial_key is None and any(
        item["type"] == "tool_result" and tools.get(item["tool_use_id"]) == "ExitPlanMode"
        for item in (content if attachment is None and isinstance(content, list) else [])
      ) and not claude_plan_approved(record, path, line_number):
        # Says ExitPlanMode's result is neither a rejection nor the
        # approval of a plan as written, in the one form the stores
        # show, so it may hold words the human typed (an edited plan,
        # feedback with the approval): claude_exchanges needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Fructus ExitPlanMode in forma ignota, fortasse verba hominis tenens: {path}:{line_number}\n"
          "Forma transcripti Claude mutata videtur; claude_exchanges renovandum est."
        )
      read.update(map(claude_squash, claude_echoables(record, content, text, path, line_number)))
      # A late answer's words are the harness's (its last-prompt echo
      # echoes them, so they count as read); the human's act is the
      # answer they carry.
      if typed_source.get("turnOrigin") == CLAUDE_SDK_TURN:
        text, ballots = claude_late_answer(text, asked.get(session), path, line_number)
      images = claude_images(content, path, line_number)
      # Compare and record every delivery before the checks below
      # decide whether it is a prompt, so a redelivery is refused or
      # recognized whatever either delivery carries. The get() yields
      # the text and images `delivered` holds for this key, or this
      # one's own if it holds none.
      if delivered.get(delivery, (text, images)) != (text, images):
        # Says a queued prompt delivered again carries other
        # words or images than its first delivery under the same
        # source_uuid — the format seems to have changed and
        # claude_exchanges needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Rogatio iterum tradita aliud fert quam prima: {path}:{line_number}\n"
          "Forma mutata videtur; claude_exchanges renovandum est."
        )
      redelivery = delivery in delivered
      delivered[delivery] = (text, images)
      if CLAUDE_CANNED.fullmatch(text):
        hold(session, timestamp)
        continue
      if text == "" and images == () and not any(b.picked for b in ballots):
        continue  # tool plumbing with no typing: never rendered, so no holding
      hold(session, timestamp)
      arrived.update(names)
      # A redelivery stays held, so a ledger's stale copy of it gets
      # purged, but is no new prompt: the work pending around it rides
      # the exchange in flight.
      if redelivery:
        continue
      # One typed act can fan out across several records (a denial
      # reason stamped onto each rejected parallel tool call), so a
      # repeat of the pending unanswered prompt is not a new prompt.
      if denial_key is not None and denial_key == last_denial.get(session):
        continue
      last_denial[session] = denial_key
      added, deleted = tallies.pop(session, (0, 0))
      item = Message(role, timestamp, text, images=images, ballots=ballots,
                     active=pending.pop(session, 0.0), added=added, deleted=deleted)
    else:
      text = "\n\n".join(claude_reply_blocks(message.get("content"), path, line_number))
      if text == "":
        continue
      effort = record.get("effort") if isinstance(record.get("effort"), str) else ""
      added, deleted = tallies.pop(session, (0, 0))
      item = Message(
        role, timestamp, text, model, effort,
        active=pending.pop(session, 0.0), added=added, deleted=deleted,
      )
    threads.setdefault(session, []).append(item)
    if is_command:
      command_prompt[session] = record.get("promptId")
    else:
      command_prompt.pop(session, None)
  # Every send of the repo is held at its queue record's time, arrived or
  # not, so that the copy a run showed while a send waited is purged from
  # the ledger once it arrives. Each undelivered one is a prompt of its
  # own, its words as the queue record holds them, outside its session's
  # thread, where the replies of the turn in flight would pass for its
  # reply.
  undelivered: list[tuple[str, Message]] = []
  misnamed = mentioned - arrived
  for (session, command), (line_number, sent, words, where) in sends.items():
    inside = began_inside.get(session) if where is None else where
    if inside is None:
      unseen.append(line_number)  # no record of its session to place it by
    if inside:
      hold(session, sent)
      if (session, command) in misnamed:
        unseen.append(line_number)  # named only by records not read as the person's typing
      elif (session, command) not in arrived:
        read.add(claude_squash(words))
        undelivered.append((session, Message("user", sent, words)))
  for line_number, record in started:
    if not (
      matches_json(record, CLAUDE_CALL_STARTED)
      and (record["name"], record["input"]) in made.get(record["toolUseId"], [])
    ):
      unseen.append(line_number)
  if unseen and (sessions_read or unseen_inside):
    # Says this record, in a Claude transcript holding records
    # read for the project, is of a type no store had shown, and may hold
    # the human's words: the format seems to have changed, so
    # claude_exchanges needs updating.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Recordum Claude generis ignoti, fortasse verba hominis tenens: {path}:{unseen[0]}\n"
      "Forma transcripti Claude mutata videtur; claude_exchanges renovandum est."
    )
  # Claude Code echoes each typed prompt in a last-prompt record; an echo
  # of no prompt read means the human typed words sourcery did not read,
  # even in a session it never read before.
  unechoed = [line for line, echo in echoes if not claude_echo_read(echo, read)]
  if unechoed and sessions_read:
    # Says this echo of a typed prompt, in a Claude transcript
    # holding records read for the project, is of no prompt sourcery read
    # there: the human typed words sourcery does not read, so the format
    # seems to have changed and claude_exchanges needs updating.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Imago rogationis nullam rogationem lectam reddit: {path}:{unechoed[0]}\n"
      "Homo verba scripsit quae sourcery non legit; forma transcripti Claude mutata videtur, "
      "claude_exchanges renovandum est."
    )
  for session in sessions_read:
    session_seen(session, session in sessions_held, session in strays)
  return [
    dataclasses.replace(exchange, title=titles.get(session, ""))
    for session, messages, tail in [
      *((session, messages, (pending.get(session, 0.0), *tallies.get(session, (0, 0)))) for session, messages in threads.items()),
      *((session, [message], (0.0, 0, 0)) for session, message in undelivered),
    ]
    for exchange in paired("Claude Code", session, messages, path, tail)
  ], holdings


# ---------------------------------------------------------------------- Codex

# The Codex VS Code extension wraps the human's request in IDE context; the
# human's words are everything after the request heading.
CODEX_WRAP_PREFIX = "# Context from my IDE setup:"
CODEX_REQUEST_HEADING = "\n## My request for Codex:\n"

# Canned handoff message Codex fabricates in the user role when syncing agent
# history between surfaces.
CODEX_CANNED_PREFIX = "The following is the Codex agent history"

# Terminal quick-fix templates VS Code inserts into whichever chat panel has
# focus, so they appear in Copilot and Codex prompts alike — sometimes below
# hand-typed text. Everything from the template onward (the template sentence
# plus the appended terminal output) is machine text; boundary newlines are
# scaffold, not typing.
TERMINAL_FIX_TEMPLATE = re.compile(
  r"(?:^|\n)(?:Can you fix this error\?\n|I get the following error\. Please fix the error\.)"
)


def cut_canned_tail(prompt: str) -> str:
  match = TERMINAL_FIX_TEMPLATE.search(prompt)
  return prompt[: match.start()].rstrip("\n") if match else prompt


# Codex asks the human multiple-choice questions through a
# request_user_input_async tool call and logs the human's answers as a
# user_message: this wrapper around a JSON list of {questionItemId, question,
# answer}, where questionItemId is itself JSON naming the tool, its call_id,
# and the question's index in that call.
CODEX_REPLY_OPEN = "<send_user_message_question_reply>\n"
CODEX_REPLY_CLOSE = "\n</send_user_message_question_reply>\n"
CODEX_ASK_TOOL = "request_user_input_async"
# Codex's other question tool, Plan mode's, waits for its answer: what the
# human picks or types comes back as the call's output, and no prompt event
# records it (Codex's source, 0.171). No store shows one, so a call is
# refused (see codex_known).
CODEX_WAITING_ASK_TOOL = "request_user_input"

# A "quiz" is one request_user_input_async call's questions as (title, option
# labels) pairs; options are absent for free-text questions.
Quiz = tuple[tuple[str, tuple[str, ...]], ...]


def codex_quiz(arguments: Any, path: Path, line_number: int) -> Quiz:
  try:
    decoded = json.loads(arguments)
  except (TypeError, json.JSONDecodeError):
    decoded = None
  match decoded:
    case {"questions": list() as questions}:
      pass
    case _:
      questions = [None]
  quiz = []
  for question in questions:
    match question:
      case {"title": str() as title, "options": list() as options} if all(
        isinstance(option, str) for option in options
      ):
        quiz.append((title, tuple(options)))
      case {"title": str() as title} if "options" not in question:
        quiz.append((title, ()))
      case _:
        # Says a question Codex asked the human is in an
        # unrecognized form and to update codex_quiz.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Interrogatio Codex in forma ignota: {path}:{line_number}\n"
          "Forma mutata videtur; codex_quiz renovandum est."
        )
  return tuple(quiz)


def codex_answers(
  message: str, quizzes: Mapping[str, Quiz], path: Path, line_number: int
) -> tuple[str, tuple[Ballot, ...]]:
  """Return (typed, ballots) for a question reply, like claude_recovered:
  an answer equal to one option label is a click; anything else is typing
  and the ballot's picked set stays empty."""
  # Says a reply to Codex's questions is in an unrecognized form or
  # answers a question this transcript never asked, and to update
  # codex_answers.
  malformed = UserError(
    f"{LATIN_PREFIX}\n"
    f"Responsum interrogationis Codex in forma ignota: {path}:{line_number}\n"
    "Forma mutata videtur; codex_answers renovandum est."
  )
  if not message.endswith(CODEX_REPLY_CLOSE):
    raise malformed
  try:
    items = json.loads(message.removeprefix(CODEX_REPLY_OPEN).removesuffix(CODEX_REPLY_CLOSE))
    if not isinstance(items, list):
      raise malformed
    typed: list[str] = []
    ballots: list[Ballot] = []
    for item in items:
      match item:
        case {"questionItemId": str() as item_id, "question": str() as asked, "answer": str() as answer}:
          pass
        case _:
          raise malformed
      match json.loads(item_id):
        case [str() as tool, str() as call, int() as index] if (
          tool == CODEX_ASK_TOOL and 0 <= index < len(quizzes.get(call, ())) and quizzes[call][index][0] == asked
        ):
          labels = quizzes[call][index][1]
        case _:
          raise malformed
      picked = (answer,) if answer in labels else ()
      typed.extend(() if picked else (answer,))
      ballots.append(Ballot(question=asked, options=labels, picked=picked))
  except json.JSONDecodeError as exc:
    raise malformed from exc
  return "\n\n".join(typed), tuple(ballots)


def codex_prompt(
  message: str, quizzes: Mapping[str, Quiz], path: Path, line_number: int
) -> tuple[str, tuple[Ballot, ...]]:
  if message.startswith(CODEX_REPLY_OPEN):
    return codex_answers(message, quizzes, path, line_number)
  if not message.startswith(CODEX_WRAP_PREFIX):
    return message, ()
  _, found, request = message.partition(CODEX_REQUEST_HEADING)
  if not found:
    # Says an IDE context wrapper was found without its request
    # heading — the Codex transcript format seems to have changed, so
    # inspect the file.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Involucrum IDE sine rogatione inventum est: {path}\n"
      "Forma transcripti Codex mutata videtur; fasciculum inspice."
    )
  return request.removesuffix("\n"), ()


def codex_include_session(payload: Mapping[str, Any], path: Path) -> bool:
  source = payload.get("source")
  originator = payload.get("originator")
  match source:
    case dict() if "subagent" in source:
      return False  # machine-spawned subagent thread
    case "exec" if originator == "codex_vscode":
      return False  # machine side thread (UI titling and similar)
    case "vscode" | "cli" | "exec" | None:
      return True
    case _:
      # Says this Codex session has an unrecognized source marker
      # and to add it deliberately in codex_include_session.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Fons sessionis Codex ignotus: {source!r} in {path}\n"
        "Adde hunc fontem consulto in codex_include_session."
      )


# Codex stores pasted images as ready-made data: URIs.
def codex_images(payload: Mapping[str, Any], path: Path, line_number: int) -> tuple[str, ...]:
  images = payload.get("images") or []
  for image in images:
    if not (isinstance(image, str) and image.startswith("data:")):
      # Says a pasted image is stored in an unrecognized form.
      raise UserError(f"{LATIN_PREFIX}\n" f"Imago in forma ignota: {path}:{line_number}")
  return tuple(images)


def codex_tally(change: Any, path: Path, line_number: int) -> tuple[int, int]:
  """Tally one file's change in an applied patch: updates carry a unified
  diff starting at its first hunk (a diff bearing +++/--- file headers
  would miscount them as changes, so it falls through and fails loudly)
  or an empty diff when the patch left the file unchanged, additions and
  deletions the whole content."""
  match change:
    case {"type": "update", "unified_diff": str() as diff} if diff.startswith("@@"):
      return diff_tally(diff.splitlines())
    case {"type": "update", "unified_diff": ""}:
      # A successfully applied patch can leave a file textually
      # unchanged; nothing to count.
      return (0, 0)
    case {"type": "add", "content": str() as content}:
      return (len(content.splitlines()), 0)
    case {"type": "delete", "content": str() as content}:
      return (0, len(content.splitlines()))
    case _:
      # Says a patch change is in an unrecognized form and to add
      # it deliberately in codex_tally.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Mutatio fasciculi in forma ignota: {path}:{line_number}\n"
        "Adde hanc formam consulto in codex_tally."
      )


# Payload kinds that mark the model actively producing output. A timestamp
# gap counts as working time only when it ends at one of these; gaps ending
# anywhere else hide tool runtime, system sleep, approval waits, or idle time
# between turns (tool outputs, task_started, turn boundaries, user messages).
CODEX_WORKING = frozenset({
  "message", "reasoning", "function_call", "custom_tool_call", "web_search_call",
  "agent_message", "agent_reasoning", "token_count", "task_complete",
  "agent_reasoning_raw_content", "local_shell_call",
})

# Codex rewrites each rollout some time after writing it (seen from 2026-09
# on, sometimes mid-session, the rest of the session then written the new
# way): every line gains an "ordinal", and each event sourcery reads becomes
# an item_completed event carrying one item, a UserMessage for a
# user_message, an AgentMessage for an agent_message, a Reasoning for an
# agent_reasoning, a FileChange for an applied patch_apply_end. Jargon: a
# rollout's "first form" is the one Codex writes it in, its "rewritten form"
# the one Codex rewrites it into. codex_payload reads each item back as the
# first-form event it replaced, so one reading serves both forms and a
# session reads alike in either.

# Item types of the rewritten form that carry nothing sourcery reads: tool
# runs, subagent and collaboration bookkeeping, search, image views, and
# history compaction. An Extension, an item that an extension of Codex's
# wrote, goes strictly by its string kind (CODEX_MUTE_EXTENSIONS): a web
# search, a timed wait, or an image the model had made, the only kinds the
# stores show and the only ones in Codex's source (0.171).
CODEX_MUTE_ITEMS = frozenset({
  "SubAgentActivity", "McpToolCall", "CommandExecution", "WebSearch",
  "ContextCompaction", "ImageView", "CollabAgentToolCall",
})
CODEX_MUTE_EXTENSIONS = frozenset({"web.search", "clock.sleep", "image_gen.generation"})

# The record types, and the first form's event kinds, that the stores show,
# each one read or knowingly passed over. Codex began to record prompts in
# an event kind sourcery passed over in silence (item_completed, the
# rewritten form's), and a voice session keeps the human's speech in a
# record type sourcery does not read (realtime_item), so a record of any
# other type or kind, in a session read for the repo, is refused: it may
# hold the human's words. mcp_tool_call_end (from Codex 0.164, 2026-10-27)
# is an MCP tool call's arguments and result, the first form's McpToolCall.
# image_generation_end (Codex 0.171, 2026-11-30) is an image the model had
# its image tool make, with the prompt the model wrote for it and the paths
# of any images it gave the tool to work from, the first form's
# image_gen.generation Extension.
CODEX_RECORDS = frozenset({
  "session_meta", "turn_context", "response_item", "event_msg", "compacted", "world_state",
  "token_usage_record", "inter_agent_communication_metadata",
})
CODEX_EVENTS = frozenset({
  "user_message", "agent_message", "agent_reasoning", "patch_apply_end", "item_completed",
  "token_count", "task_started", "task_complete", "thread_settings_applied", "turn_aborted",
  "sub_agent_activity", "web_search_end", "context_compacted", "mcp_tool_call_end",
  "image_generation_end",
})
# The response_item types the stores show (the model's input and output),
# and the content pieces a message of each role but the user's holds, by
# type (see codex_said for the user's). additional_tools (from Codex
# 0.164, 2026-10-27) is the tool definitions offered to the model, in the
# developer role.
CODEX_RESPONSE_ITEMS = frozenset({
  "message", "reasoning", "function_call", "function_call_output", "custom_tool_call",
  "custom_tool_call_output", "agent_message", "web_search_call", "compaction", "tool_search_call",
  "tool_search_output", "additional_tools",
})
CODEX_MESSAGE_PIECES = {
  "developer": frozenset({"input_text"}),
  "assistant": frozenset({"output_text"}),
}
# The fields an image in a user-role message holds besides its type and
# URL, as the stores show it (every one of 13,574 user-role messages,
# 2026-12-15): none, or the detail Codex asks the model to see it at, one
# of ImageDetail's (codex-rs/protocol/src/models.rs).
CODEX_IMAGE_EXTRAS = ({}, *({"detail": detail} for detail in ("auto", "low", "high", "original")))
# The notes the stores show Codex putting in the user role, each by the
# start and end markers around its body that Codex compares, piece by
# piece, to tell its notes from typed words (is_contextual_user_fragment
# in codex-rs/core/src/context/contextual_user_message.rs at 0.178.0): a
# piece is a note when it starts with one's start marker and ends with
# its end marker, compared exactly, more strictly than Codex compares
# them. The AGENTS.md note starts with its heading, which names a
# directory only when one project environment contributes to the note
# (contextual_user_fragment in codex-rs/core/src/agents_md.rs), and ends
# with the closing tag of its <INSTRUCTIONS> wrapper. A message of notes
# holds one in each piece, as in every store, where Codex bundles the
# AGENTS.md note and the environment's, after the recommended plugins or
# not. Until 2026.12.16-a only the start of the pieces joined was
# compared, so words in a later piece, or after a note in its own piece,
# went unread; all 2,863 note pieces in the stores end with their end
# marker (2026-12-17). A piece may also be one of the notes written out
# word for word (CODEX_NOTE_MESSAGES). Every other user-role message the
# model receives is the model's copy of a prompt the session records (see
# codex_heard).
CODEX_INJECTIONS = (
  ("<environment_context>", "</environment_context>"),
  ("# AGENTS.md instructions", "</INSTRUCTIONS>"),
  ("<recommended_plugins>", "</recommended_plugins>"),
  ("<external_codex_apps_open_page>", "</external_codex_apps_open_page>"),
  ("<turn_aborted>", "</turn_aborted>"),
)
# What follows a prompt's words in the model's copy of it, in the stores:
# nothing, or, in Codex 0.107 (2026-02), the labels <image> and </image>
# it put around an attached image, whose own piece holds no text. A
# user-role message holding a prompt's words and others, or only some of
# them, is no copy: in a session where the human typed "go", a goal the
# human set would otherwise pass as a copy (see codex_heard).
CODEX_COPY_TAILS = ("", "<image></image>")
# The note Codex injects in the user role each time it continues a thread
# goal on its own (from Codex 0.164, 2026-11-10): the goal's objective,
# which it calls user-provided, amid standing instructions. In the stores
# the model set every such goal itself, by a create_goal call in a script
# for its exec tool, the objective a string literal in the script, so the
# note is accounted for only when a script of the session's that calls
# create_goal holds its objective so written (see codex_heard). A goal set
# any other way may be the human's words.
CODEX_GOAL_NOTE = re.compile(
  r'<codex_internal_context source="goal">\n.*?\n<objective>\n(.*?)\n</objective>\n.*</codex_internal_context>',
  re.DOTALL,
)
# How a script calls create_goal: by its bare name while the goal tools sat
# in the default namespace, and in Codex 0.177.4, which puts them in the
# "goals" namespace, by the name code mode gives a namespaced tool,
# namespace__name (code_mode_name_for_tool_name in
# codex-rs/tools/src/code_mode.rs).
CODEX_GOAL_CALLS = ("tools.create_goal(", "tools.goals__create_goal(")
# The note in which Codex 0.177.4 hands the model a thread goal's objective
# (in codex-rs/ext/goal/src, tool.rs when create_goal sets it and
# steering.rs each time Codex continues it on its own): a tool output that
# answers no call and names itself (see CODEX_NOTES), its text the
# objective, which Codex calls untrusted, whole unless past 10,000 tokens.
# Like a goal note, it is accounted for only when a script of the
# session's that calls create_goal, recorded before it, holds the
# objective as a string literal (see codex_goal_set).
CODEX_GOAL_OBJECTIVE = ("agent", "goal_objective")
# The same objective as Codex 0.177.4 hands it to the model in the user
# role while its UntrustedAsToolOutput feature is off, as when it
# continued powersums' goal on its own (2026-12-15): unescaped, between
# tags named for the key goal_objective
# (codex-rs/core/src/context/world_state/additional_context.rs).
CODEX_GOAL_OBJECTIVE_MESSAGE = re.compile(r"<external_goal_objective>(.*)</external_goal_objective>", re.DOTALL)
# The budget lines of a goal note as Codex fills them in
# (codex-rs/ext/goal/src/steering.rs): the tokens used, the token budget
# or "none", and the tokens remaining or "unbounded"; and the template's
# slots they fill.
CODEX_GOAL_BUDGET = re.compile(
  r"\n- Tokens used: [0-9]+\n- Token budget: (?:[0-9]+|none)\n- Tokens remaining: (?:[0-9]+|unbounded)\n"
)
CODEX_GOAL_BUDGET_SLOTS = (
  "\n- Tokens used: {{ tokens_used }}\n- Token budget: {{ token_budget }}\n- Tokens remaining: {{ remaining_tokens }}\n"
)
# SHA-256 of each note in which Codex continues a goal without its
# objective, its budget lines put back as CODEX_GOAL_BUDGET_SLOTS: since
# Codex 0.169, goals/continuation.md (codex-rs/ext/goal/templates) in the
# goal wrapper, the objective coming as a note of its own (see
# CODEX_GOAL_OBJECTIVE). Every word is Codex's. The one note the stores
# show (powersums, 2026-12-15) leaves out the template's
# paragraph on update_plan, as Codex does unless its config turns that
# tool on (tools.update_plan.enabled, off by default:
# resolve_update_plan_enabled in codex-rs/core/src/config/mod.rs).
CODEX_GOAL_CONTINUATIONS = frozenset({
  "9049fa767010ea4df8e8b11fb43efda69ea255d0513bc72071d44fc2cd63e22e",
})
# The statuses Codex gives a thread goal, as it writes them (ThreadGoalStatus
# in codex-rs/protocol/src/protocol.rs, 0.177.4).
CODEX_GOAL_STATUSES = frozenset({"active", "paused", "blocked", "usageLimited", "budgetLimited", "complete"})
# The note Codex 0.177.4 hands the model in the user role when the human
# sets a goal's status alone, pausing it, say (UserGoalUpdate in
# codex-rs/core/src/context/user_goal.rs): no words typed. The wrapper's
# notes of the goal the human set stay refused, whole or with the
# objective left out: on a thread no client has loaded, such a note is
# the only trace in the rollout of a goal the human typed. The note that
# the human cleared the goal is one of CODEX_NOTE_MESSAGES.
CODEX_GOAL_STATUS_NOTES = frozenset(
  f'<codex_internal_context source="user_goal">\nUser set goal status: "{status}".\n</codex_internal_context>'
  for status in CODEX_GOAL_STATUSES
)
# The notes Codex hands the model as tool outputs that answer no call and
# name themselves (from Codex 0.171, 2026-11-28), each as namespace, name,
# and text: those the stores show, no Page open beside the chat and no
# companion Page selected, and those of fixed text the VS Code extension
# 26.1212 sends (its table of entries in out/extension.js, survey of
# 2026-12-16): no edits by the human to a reply's writing blocks (in the
# stores 27 times as a user-role message, outside any page's repo), the
# task a Page comment started, and the three platforms for a
# presentation. Any other tool output that names itself is refused: a
# Page's editor view or the human's edits to a reply would be one, and so
# would words sent from another thread.
CODEX_NOTES = (
  ("agent", "codex_apps_open_page", '{"page_id":null}'),
  ("agent", "codex_apps_selected_page_part_1_of_1",
   'Companion Page snapshot part 1 of 1:\n{"page_id":null,"document_view":null}'),
  ("agent", "codex_apps_writing_block_edits",
   "The user manually edited these writing blocks. Treat the following snapshots as the current versions of those"
   " blocks, superseding the earlier assistant output.\n[]"),
  ("agent", "codex_apps_page_task_chat_reference", "Page comment task"),
  ("agent", "codex_apps_artifact_platform", "Create the presentation in Google Slides."),
  ("agent", "codex_apps_artifact_platform", "Create and save a native presentation Page in Spaces."),
  ("agent", "codex_apps_artifact_platform", "Create the presentation as a PowerPoint (.pptx) file."),
)
# The notes of fixed text the model may receive in the user role, each the
# whole of a piece (see codex_heard): every one of CODEX_NOTES as the
# user-role message it is while Codex's UntrustedAsToolOutput feature is
# off, as before Codex 0.171 (the stores hold the empty Page snapshot so 50
# times); the notes in which Codex sets a goal's status; and, by Codex
# 0.177.4's source, the note that the human cleared the goal
# (core/src/context/user_goal.rs) and the one with which the app server
# resumes a turn it interrupted by restarting
# (app-server/src/request_processors/daemon_continuation.rs).
CODEX_NOTE_MESSAGES = frozenset({
  *(f"<external_{name}>{text}</external_{name}>" for _, name, text in CODEX_NOTES),
  *CODEX_GOAL_STATUS_NOTES,
  '<codex_internal_context source="user_goal">\nUser cleared the goal.\n</codex_internal_context>',
  '<codex_internal_context source="daemon_recovery">\nThe server restarted and interrupted the previous turn.'
  " Continue the unfinished work from the saved conversation. Check the current state before repeating actions"
  " that may already have completed.\n</codex_internal_context>",
})
# The notes Codex 0.177.4 puts in the model's copy of a prompt in place of
# an image it could not prepare (core/src/image_preparation.rs), each the
# whole of a piece, before or after the prompt's words.
CODEX_IMAGE_PLACEHOLDERS = frozenset({
  "image content omitted because it could not be processed",
  "image content omitted because it exceeded the supported size limit; use a smaller image",
  "image content omitted because detail 'low' is not supported; use 'high', 'original', or 'auto'",
  "image content omitted because remote image URLs are not supported",
})

# The kinds no store has shown that Codex's public source shows a rollout
# can hold, admitted ahead of the stores (2026.11.30-a) because every
# field of each holds a number, a setting, ids, tool definitions,
# encrypted text, an image, or a model's words: by 0.171's code, the count
# of turns a rollback undid (which only older versions write; the prompts
# undone are read, until Codex rewrites the file without them), the
# model's raw reasoning, its review (which its reply repeats), its shell
# calls, the images it had the API make, the reasoning effort chosen,
# encrypted history, the model's tool call a risk score is of, and the
# tools a program offers the model; by the code of 0.140 to 0.142, the
# versions that wrote one, an agent's message to another
# (inter_agent_communication). The rest stays refused: thread_goal_updated
# (a goal may be typed) in every form but the one codex_known admits,
# its objective held by an earlier script of the model's (see
# codex_goal_set); entered_review_mode and EnteredReviewMode (a
# review's instructions may be), FunctionCallOutput (what another thread
# or a program sends the model as a turn's input), HookPrompt (what a hook
# says), DynamicToolCall (a client tool's result, which may be the human's
# answer), retained_context (the answers to CODEX_WAITING_ASK_TOOL),
# realtime_item (speech), and Plan (words of the model's reply, which
# sourcery would have to read).
CODEX_FORESEEN_RECORDS = frozenset({
  "inter_agent_communication", "security_risk_score", "dynamic_tools_updated",
})
CODEX_FORESEEN_EVENTS = frozenset({
  "thread_rolled_back", "agent_reasoning_raw_content", "exited_review_mode",
})
CODEX_FORESEEN_RESPONSE_ITEMS = frozenset({
  "local_shell_call", "image_generation_call", "configuration_update", "context_compaction",
})
CODEX_FORESEEN_ITEMS = frozenset({"ImageGeneration", "ExitedReviewMode"})


def codex_kind_in(kind: Any, kinds: frozenset[str]) -> bool:
  """A JSON type tag must be a string to name a member of a Codex allowlist."""
  return isinstance(kind, str) and kind in kinds


def codex_known(record_type: Any, payload: Mapping[str, Any]) -> bool:
  """Whether a record is of a type, kind, and form the stores show (see
  CODEX_RECORDS, CODEX_EVENTS, CODEX_RESPONSE_ITEMS, CODEX_NOTES), or of a
  kind Codex's source is shown to write without a person's words
  (CODEX_FORESEEN_RECORDS, CODEX_FORESEEN_EVENTS,
  CODEX_FORESEEN_RESPONSE_ITEMS)."""
  match record_type, payload:
    # Codex 0.176 writes its automatic approval reviewer's usage in the
    # parent rollout (guardian_usage_item in core/src/guardian_review.rs).
    # Its usage_metadata is always null here, but can hold arbitrary JSON
    # in the protocol. Only the observed accounting fields pass.
    case "event_msg", {
      "type": "raw_response_completed", "response_id": str(), "usage_metadata": None,
      "guardian": {"parent_turn_id": str(), "model": str(), "incomplete_error": bool()} as guardian,
      "token_usage": dict() as usage,
    }:
      return (len(payload) == 5 and len(guardian) == 3 and usage.keys() == {
        "input_tokens", "cached_input_tokens", "cache_write_input_tokens",
        "output_tokens", "reasoning_output_tokens", "total_tokens",
      } and all(type(count) is int for count in usage.values()))
    # Codex 0.177.4 records a change to a thread goal, the human pausing
    # it, say (ThreadGoalUpdatedEvent in codex-rs/protocol/src/protocol.rs):
    # ids, the objective, the status, counts, and the event's turn and the
    # goal's token budget when there are such. Only the objective can hold
    # words, and codex_exchanges requires a script of the model's that
    # calls create_goal, recorded before the event, to hold it as a
    # string literal (see codex_goal_set).
    case "event_msg", {"type": "thread_goal_updated", "threadId": str(), "goal": {
      "threadId": str(), "objective": str(), "status": str() as status,
    } as goal}:
      counts = goal.keys() - {"threadId", "objective", "status"}
      return (
        payload.keys() - {"turnId"} == {"type", "threadId", "goal"}
        and type(payload.get("turnId", "")) is str
        and counts - {"tokenBudget"} == {"tokensUsed", "timeUsedSeconds", "createdAt", "updatedAt"}
        and all(type(goal[count]) is int for count in counts)
        and status in CODEX_GOAL_STATUSES
      )
    case "event_msg", _:
      return codex_kind_in(payload.get("type"), CODEX_EVENTS | CODEX_FORESEEN_EVENTS)
    case "response_item", {"type": "message", "role": "user", "content": pieces}:
      return codex_said(pieces) is not None
    case "response_item", {"type": "message", "role": str() as role, "content": list() as pieces}:
      return role in CODEX_MESSAGE_PIECES and all(
        isinstance(piece, dict) and codex_kind_in(piece.get("type"), CODEX_MESSAGE_PIECES[role]) for piece in pieces
      )
    case "response_item", {"type": "message"}:
      return False
    case "response_item", {"type": "function_call_output", "name": name}:
      return (payload.get("namespace"), name, payload.get("output")) in CODEX_NOTES or (
        (payload.get("namespace"), name) == CODEX_GOAL_OBJECTIVE and isinstance(payload.get("output"), str)
      )
    case "response_item", _:
      return (
        codex_kind_in(payload.get("type"), CODEX_RESPONSE_ITEMS | CODEX_FORESEEN_RESPONSE_ITEMS)
        and payload.get("name") != CODEX_WAITING_ASK_TOOL
      )
    case _:
      return codex_kind_in(record_type, CODEX_RECORDS | CODEX_FORESEEN_RECORDS)


def codex_image_pieces(pieces: Sequence[Any]) -> bool:
  """Whether every piece of a rewritten prompt is an image pasted with it."""
  return all(
    isinstance(piece, dict) and piece.get("type") == "image" and isinstance(piece.get("image_url"), str)
    for piece in pieces
  )


def codex_kept(text: str) -> str:
  """A prompt's text, or nothing when it holds nothing but whitespace.
  Codex's rewrite keeps no prompt text of whitespace alone (see
  codex_payload), so the model's copy of a prompt that kept none may
  hold whitespace still (see codex_heard)."""
  return text if text.strip() else ""


def codex_said(pieces: Any) -> tuple[str, ...] | None:
  """The words of a user-role message the model received, its text pieces
  in order (see codex_heard). None when it holds no list of pieces, or a
  piece in a form no store shows, which may hold words sourcery would
  not read: every piece in the stores is text, its type and a string,
  or an image, its type, a URL and the fields of one of
  CODEX_IMAGE_EXTRAS. A text piece that is one of
  CODEX_IMAGE_PLACEHOLDERS stands for an image."""
  match pieces:
    case list():
      said = []
      for piece in pieces:
        match piece:
          case {"type": "input_text", "text": str() as text, **extra} if not extra and text in CODEX_IMAGE_PLACEHOLDERS:
            pass
          case {"type": "input_text", "text": str() as text, **extra} if not extra:
            said.append(text)
          case {"type": "input_image", "image_url": str(), **extra} if extra in CODEX_IMAGE_EXTRAS:
            pass
          case _:
            return None
      return tuple(said)
    case _:
      return None


def codex_heard(
  pieces: Sequence[str], prompted: Sequence[str], goal_scripts: Sequence[tuple[int, str]], line: int
) -> bool:
  """Whether a user-role message the model received, at line, its text
  pieces given, is accounted for: notes Codex injects, a piece each (see
  CODEX_INJECTIONS, CODEX_NOTE_MESSAGES), the model's copy of a prompt
  the session records (the prompt's words, as codex_kept keeps them, and
  then one of CODEX_COPY_TAILS), a goal note or objective that a script
  of the model's before it holds (see codex_goal_set, CODEX_GOAL_NOTE,
  CODEX_GOAL_OBJECTIVE_MESSAGE), or a goal note holding no objective (see
  CODEX_GOAL_CONTINUATIONS)."""
  said = "".join(pieces)
  goal = CODEX_GOAL_NOTE.fullmatch(said) or CODEX_GOAL_OBJECTIVE_MESSAGE.fullmatch(said)
  notes = bool(pieces) and all(
    any(piece.startswith(start) and piece.endswith(end) for start, end in CODEX_INJECTIONS)
    or piece in CODEX_NOTE_MESSAGES for piece in pieces
  )
  return notes or codex_goal_continued(said) or (
    any(
      codex_kept(said.removesuffix(tail)) == codex_kept(prompt) for prompt in prompted for tail in CODEX_COPY_TAILS
    )
  ) or (
    goal is not None and codex_goal_set(goal[1], goal_scripts, line)
  )


def codex_goal_continued(said: str) -> bool:
  """Whether a user-role message is a note in which Codex continues a goal
  without its objective (see CODEX_GOAL_CONTINUATIONS): the template, its
  one budget filled in."""
  template, budgets = CODEX_GOAL_BUDGET.subn(CODEX_GOAL_BUDGET_SLOTS, said)
  return budgets == 1 and hashlib.sha256(template.encode()).hexdigest() in CODEX_GOAL_CONTINUATIONS


def codex_goal_set(objective: Any, goal_scripts: Sequence[tuple[int, str]], line: int) -> bool:
  """Whether objective, a string, recorded at line, is held as a string
  literal by one of goal_scripts, the session's scripts calling
  create_goal, by line, recorded before it (see CODEX_GOAL_NOTE,
  CODEX_GOAL_OBJECTIVE, codex_known's thread_goal_updated). A script is
  recorded before Codex runs it, so a goal the model set is recorded
  after the script setting it, as it is in every store (2026-12-15)."""
  return isinstance(objective, str) and any(
    at < line and json.dumps(objective, ensure_ascii=False) in script for at, script in goal_scripts
  )


def codex_payload(record: Mapping[str, Any]) -> Mapping[str, Any]:
  """A rollout record's payload in the first form: an item_completed event
  becomes the event its item replaced, and one carrying a mute item stays
  as it is (see CODEX_MUTE_ITEMS, CODEX_MUTE_EXTENSIONS,
  CODEX_FORESEEN_ITEMS). One carrying an item of another type, or an item
  sourcery reads in a form no store has shown, becomes an event of no
  kind, which codex_exchanges refuses in a session read for the repo."""
  match record:
    case {"type": "event_msg", "payload": {"type": "item_completed", "item": {
      "type": "UserMessage",
      "content": [{"type": "text", "text": str() as text, "text_elements": []}, *images],
    }}} if codex_image_pieces(images):
      return {"type": "user_message", "message": text, "images": [image["image_url"] for image in images]}
    # Codex's rewrite keeps a prompt's text only when it holds more than
    # whitespace (user_message_item in
    # codex-rs/thread-store/src/local/rollout_migration/legacy_event.rs),
    # so a pasted image sent with a lone line break is rewritten as the
    # image alone (powersums, 2026-12-15): a prompt of no words. One of
    # whitespace alone sent with no image would hold no piece, which no
    # store shows.
    case {"type": "event_msg", "payload": {"type": "item_completed", "item": {
      "type": "UserMessage", "content": [_, *_] as images,
    }}} if codex_image_pieces(images):
      return {"type": "user_message", "message": "", "images": [image["image_url"] for image in images]}
    case {"type": "event_msg", "payload": {"type": "item_completed", "item": {
      "type": "AgentMessage", "content": [{"type": "Text", "text": str() as text}],
    }}}:
      return {"type": "agent_message", "message": text}
    case {"type": "event_msg", "payload": {"type": "item_completed", "item": {"type": "Reasoning"}}}:
      return {"type": "agent_reasoning"}
    case {"type": "event_msg", "payload": {"type": "item_completed", "item": {
      "type": "FileChange", "status": "completed", "changes": dict() as changes,
    }}}:
      return {"type": "patch_apply_end", "success": True, "changes": changes}
    case {"type": "event_msg", "payload": {
      "type": "item_completed", "item": {"type": "Extension", "kind": str() as kind},
    } as payload} if kind in CODEX_MUTE_EXTENSIONS:
      return payload
    case {"type": "event_msg", "payload": {
      "type": "item_completed", "item": {"type": str() as kind},
    } as payload} if kind in CODEX_MUTE_ITEMS | CODEX_FORESEEN_ITEMS:
      return payload
    case {"type": "event_msg", "payload": {"type": "item_completed"}}:
      return {"type": None}
    case {"payload": dict() as payload}:
      return payload
    case _:
      return {}


# The apps whose Codex sessions are placed by their folder, as a session's
# session_meta names the app that began it (`originator`): Codex's VS Code
# panel, which works in the folder of its window, and its terminal app,
# which works in the shell's directory and names itself codex-tui
# (`client_name` in codex-rs/tui/src/lib.rs, 0.177.4; the app server makes
# a client's name its originator). Its desktop app (codex_work_desktop)
# begins each conversation in a folder of its own under ~/Documents/Codex
# on this machine (all 71, 2026-12-19), but nothing shows how it chooses
# one; codex_cli_rs is only the name Codex falls back to when no client
# gives one, as for a session a background daemon starts (DEFAULT_ORIGINATOR
# and NON_ORIGINATING_CLIENT_NAMES in codex-rs). A session naming another
# app, or none, is a stray (see check_strays). A tuple, as
# CLAUDE_FOLDER_ENTRYPOINTS is.
CODEX_FOLDER_ORIGINATORS = ("codex_vscode", "codex-tui")


def codex_exchanges(
  path: Path, repo: Path, session_seen: Callable[[str, bool, bool], None] = lambda session, held, stray: None,
  queried: Callable[[str, bool], None] = lambda value, answer: None,
) -> tuple[list[Exchange], set[Holding]]:
  session = path.stem
  holdings: set[Holding] = set()
  cwd: Any = ""
  attributed = False  # whether the session's cwd was ever the repo's: session_seen hears of it then
  stray = False  # whether a session_meta names an app not in CODEX_FOLDER_ORIGINATORS, or none
  model = ""
  effort = ""
  messages: list[Message] = []
  previous: dt.datetime | None = None
  pending = 0.0
  tally = (0, 0)  # repo lines (added, deleted) since the last message
  quizzes: dict[str, Quiz] = {}  # call_id -> questions asked of the human
  # The words of every prompt event, and of every user-role message the
  # model received, by line: each of the latter must be accounted for by
  # the former, or be a note Codex injects, a goal note's objective one
  # that a script of the model's calling create_goal holds (see
  # codex_heard). Every goal objective Codex hands the model as a tool
  # output, or records in a thread_goal_updated event, must be one such a
  # script holds (see CODEX_GOAL_OBJECTIVE, codex_known). A message whose
  # pieces codex_said cannot read is heard as None and accounted for by
  # nothing.
  prompted: list[str] = []
  heard: list[tuple[int, tuple[str, ...] | None]] = []
  objectives: list[tuple[int, Any]] = []
  goal_scripts: list[tuple[int, str]] = []
  for line_number, record in read_jsonl(path):
    payload = codex_payload(record)
    record_type = record.get("type")
    working = (
      record_type in ("event_msg", "response_item")
      and codex_kind_in(payload.get("type"), CODEX_WORKING)
      and payload.get("role") in (None, "assistant")
    )
    if "timestamp" in record:
      stamp = parse_time(record["timestamp"])
      if previous is not None and working:
        pending += max((stamp - previous).total_seconds(), 0.0)
      previous = stamp
    if not codex_known(record_type, payload) and under_dir(cwd, repo, path, queried):
      # Says this Codex record, at the file and line named, is of
      # a type, kind, or form no store had shown, and may hold the
      # human's words: the transcript format seems to have changed, so
      # codex_exchanges needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Recordum Codex generis vel formae ignotae, fortasse verba hominis tenens: {path}:{line_number}\n"
        "Forma transcripti Codex mutata videtur; codex_exchanges renovandum est."
      )
    match record_type:
      case "session_meta":
        if not codex_include_session(payload, path):
          return [], set()  # nothing in an excluded thread is held for the repo
        if not isinstance(payload.get("cwd"), str):
          # Says this Codex session names no working
          # directory, by which sourcery tells which project's
          # page a session belongs on, so it cannot be attributed:
          # the format seems to have changed, so codex_exchanges
          # needs updating.
          raise UserError(
            f"{LATIN_PREFIX}\n"
            f"Sessio Codex sine cwd, cuius pagina incerta est: {path}:{line_number}\n"
            "Forma transcripti Codex mutata videtur; codex_exchanges renovandum est."
          )
        session = str(payload.get("id") or session)
        cwd = payload.get("cwd") or cwd
        attributed = attributed or under_dir(cwd, repo, path, queried)
        stray = stray or payload.get("originator") not in CODEX_FOLDER_ORIGINATORS
      case "turn_context":
        cwd = payload.get("cwd") or cwd
        attributed = attributed or under_dir(cwd, repo, path, queried)
        model = payload.get("model") if isinstance(payload.get("model"), str) else model
        effort = payload.get("effort") if isinstance(payload.get("effort"), str) else effort
      case "response_item" if payload.get("type") == "function_call" and payload.get("name") == CODEX_ASK_TOOL:
        quizzes[payload.get("call_id")] = codex_quiz(payload.get("arguments"), path, line_number)
      case "response_item" if (
        payload.get("type") == "custom_tool_call"
        and isinstance(payload.get("input"), str)
        and any(call in payload["input"] for call in CODEX_GOAL_CALLS)
      ):
        goal_scripts.append((line_number, payload["input"]))
      case "response_item" if (
        payload.get("type") == "function_call_output"
        and (payload.get("namespace"), payload.get("name")) == CODEX_GOAL_OBJECTIVE
      ):
        objectives.append((line_number, payload.get("output")))
      case "event_msg" if payload.get("type") == "thread_goal_updated" and isinstance(payload.get("goal"), dict):
        objectives.append((line_number, payload["goal"].get("objective")))
      case "response_item" if payload.get("type") == "message" and payload.get("role") == "user":
        heard.append((line_number, codex_said(payload.get("content"))))
      case "event_msg":
        kind = payload.get("type")
        # A patch that failed to apply changed nothing, so only a
        # successful application is tallied.
        if kind == "patch_apply_end" and payload.get("success"):
          for changed, change in (payload.get("changes") or {}).items():
            if under_dir(changed, repo, path, queried):
              grew = codex_tally(change, path, line_number)
              tally = (tally[0] + grew[0], tally[1] + grew[1])
        if kind not in ("user_message", "agent_message"):
          continue
        if kind == "user_message" and isinstance(payload.get("message"), str):
          prompted.append(payload["message"])
        if not under_dir(cwd, repo, path, queried):
          continue
        text = payload.get("message")
        if not isinstance(text, str):
          # Says this message record has no text.
          raise UserError(f"{LATIN_PREFIX}\n" f"Nuntius sine textu: {path}:{line_number}")
        if "timestamp" not in record:
          # Says this record has no timestamp.
          raise UserError(f"{LATIN_PREFIX}\n" f"Tempus deest in recordo: {path}:{line_number}")
        timestamp = parse_time(record["timestamp"])
        if kind == "user_message":
          holdings.add(("Codex", timestamp))
          typed, ballots = codex_prompt(text, quizzes, path, line_number)
          prompt = cut_canned_tail(typed)
          images = codex_images(payload, path, line_number)
          if (prompt == "" and images == () and ballots == ()) or prompt.startswith(CODEX_CANNED_PREFIX):
            continue  # not an exchange boundary: the tally rides on
          messages.append(Message("user", timestamp, prompt, images=images, ballots=ballots,
                                  active=pending, added=tally[0], deleted=tally[1]))
          pending = 0.0
          tally = (0, 0)
        else:
          messages.append(
            Message("assistant", timestamp, text, model, effort,
                    active=pending, added=tally[0], deleted=tally[1])
          )
          pending = 0.0
          tally = (0, 0)
      case _:
        continue
  if attributed:
    unheard = [
      line for line, said in heard if said is None or not codex_heard(said, prompted, goal_scripts, line)
    ] + [line for line, objective in objectives if not codex_goal_set(objective, goal_scripts, line)]
    if unheard:
      # Says the model in this Codex session, read for the
      # project, received a user-role message or a goal's objective (at
      # the file and line named) that no prompt the session records
      # accounts for and that is none of the notes Codex injects, so it
      # may be the human's words in a form sourcery does not read:
      # codex_exchanges needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Nuntius quem exemplar ut ab homine accepit nullam rogationem in sessione habet: {path}:{unheard[0]}\n"
        "Fortasse verba hominis in forma quam sourcery non legit; codex_exchanges renovandum est."
      )
    session_seen(session, holdings != set(), stray)
  return paired("Codex", session, messages, path, (pending, *tally)), holdings


# ------------------------------------------------------- VS Code Copilot Chat

# Response-item kinds that carry no dialogue prose: tool plumbing, edit
# bookkeeping, progress chrome, and hidden reasoning. Visible prose arrives
# as kindless markdown chunks bearing a string "value".
VSCODE_MUTE_KINDS = frozenset({
  "thinking", "toolInvocationSerialized", "toolInvocation", "prepareToolInvocation",
  "undoStop", "textEditGroup", "workspaceEdit", "codeblockUri", "mcpServersStarting",
  "progressTaskSerialized", "progressTask", "progressMessage", "confirmation",
  "elicitationSerialized", "elicitation", "warning", "markdownVuln", "command",
  "treeData", "extensions", "hook", "systemNotification", "questionCarousel",
})


# Canned prompts VS Code chat controls fabricate in the user role, beyond
# those already marked by a "confirmation" field on the request (the
# Continue / Pause / Enable / Try Again buttons) and the terminal quick-fix
# templates handled by cut_canned_tail: the model-enable mention from older
# versions and the editor's explain-diagnostic action.
COPILOT_CANNED = re.compile(r'@\w+ Enable: "|@workspace /explain ')

# Kinds of the variables a request carries, as the stores show them: prompt
# and instruction files, attached files, auto-added instruction text, tools,
# the workspace, the implicit editor context (which has no kind), and pasted
# images, the one kind read. A variable of any other kind is refused: it may
# be something the human pasted.
COPILOT_VARIABLE_KINDS = frozenset({"promptFile", "file", "promptText", "tool", "workspace", None, "image"})


# Copilot serializes pasted-image bytes as an object with numeric-string
# keys plus a mimeType. Newer sessions instead carry the whole payload
# already encoded in a "$base64" field.
def copilot_image_uri(variable: Mapping[str, Any], path: Path) -> str:
  value = variable.get("value")
  mime = variable.get("mimeType")
  if not (isinstance(value, dict) and isinstance(mime, str)):
    # Says a pasted image is stored in an unrecognized form.
    raise UserError(f"{LATIN_PREFIX}\n" f"Imago in forma ignota: {path}")
  try:
    match value:
      case {"$base64": encoded}:
        data = base64.b64decode(encoded, validate=True)
      case _:
        data = bytes(value[str(i)] for i in range(len(value)))
  except (KeyError, TypeError, ValueError) as exc:
    # Says a pasted image is stored in an unrecognized form.
    raise UserError(f"{LATIN_PREFIX}\n" f"Imago in forma ignota: {path}\n{exc}") from exc
  return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def copilot_part_held(part: Any, text: str) -> bool:
  """Whether a part of a request's message is one whose words its
  message.text holds, as the stores show them: a text part whose text it
  contains, or a mention of an agent, a slash subcommand, or a prompt
  file, which carries no text of its own (its words, an @-mention say,
  are in message.text)."""
  match part:
    case {"kind": "text", "text": str() as words}:
      return words in text
    case {"kind": "agent" | "subcommand" | "prompt"}:
      return True
    case _:
      return False


def vscode_reference_name(item: Mapping[str, Any]) -> str:
  reference = item.get("inlineReference")
  reference = reference if isinstance(reference, dict) else {}
  name = reference.get("name")
  if isinstance(name, str):
    return name
  uri = reference.get("uri")
  fs_path = uri.get("fsPath") if isinstance(uri, dict) else None
  return Path(fs_path).name if isinstance(fs_path, str) else ""


def vscode_reply(response: Any, path: Path) -> tuple[str, str]:
  parts: list[str] = []
  resolutions: list[Any] = []
  if not isinstance(response, list):
    # Says a request's response is not a list of items — the
    # storage format seems to have changed and the script needs updating.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Responsum VS Code index membrorum non est: {path}\n"
      "Forma repositi mutata videtur; scriptum renovandum est."
    )
  for item in response:
    if not isinstance(item, dict):
      # Says a response item is not a JSON object.
      raise UserError(f"{LATIN_PREFIX}\n" f"Membrum responsi obiectum non est: {path}")
    kind = item.get("kind")
    if kind is None:
      value = item.get("value")
      if not isinstance(value, str):
        # Says a response item has no text.
        raise UserError(f"{LATIN_PREFIX}\n" f"Membrum responsi sine textu: {path}")
      parts.append(value)
    elif kind == "inlineReference":
      parts.append(vscode_reference_name(item))
    elif kind == "autoModeResolution":
      resolved = item.get("resolved")
      resolutions.append(resolved.get("id") if isinstance(resolved, dict) else item.get("resolvedModel"))
    elif kind not in VSCODE_MUTE_KINDS:
      # Says a response item has an unrecognized kind and to add
      # it deliberately in VSCODE_MUTE_KINDS or vscode_reply.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Genus membri responsi ignotum: {kind!r} in {path}\n"
        "Adde hoc genus consulto in VSCODE_MUTE_KINDS vel vscode_reply."
      )
  match resolutions:
    case []:
      resolved_model = ""
    case [str() as resolved_model] if resolved_model != "":
      pass
    case _:
      # Says auto-mode model resolution is malformed.
      raise UserError(f"{LATIN_PREFIX}\n" f"Resolutio exemplaris auto-mode malformata: {path}")
  return "".join(parts), resolved_model


# Sessions are stored as a kind-0 snapshot followed by set (1),
# list-splice (2), and delete (3) mutations.
def replay_mutations(path: Path) -> Any:
  state: Any = None
  for line_number, entry in read_jsonl(path):
    kind = entry.get("kind")
    if kind == 0:
      state = entry.get("v")
      continue
    keys = entry.get("k")
    if state is None or not isinstance(keys, list) or keys == []:
      # Says a VS Code session mutation is malformed.
      raise UserError(f"{LATIN_PREFIX}\n" f"Mutatio VS Code malformata: {path}:{line_number}")
    try:
      target = state
      for key in keys[:-1]:
        target = target[key]
      last = keys[-1]
      match kind:
        case 1:
          if isinstance(target, list) and last == len(target):
            target.append(entry.get("v"))
          else:
            target[last] = entry.get("v")
        case 2:
          target = target[last]
          index = entry.get("i")
          if isinstance(index, int):
            del target[index:]
          target.extend(entry.get("v") or [])
        case 3:
          del target[last]
        case _:
          # Says a mutation has an unrecognized kind.
          raise UserError(f"{LATIN_PREFIX}\n" f"Genus mutationis ignotum: {kind!r} in {path}:{line_number}")
    except (KeyError, IndexError, TypeError) as exc:
      # Says a VS Code session mutation cannot be applied.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Mutatio VS Code non applicari potest: {path}:{line_number}\n{exc}"
      ) from exc
  return state


def vscode_state(path: Path) -> dict[str, Any]:
  state = read_json(path) if path.suffix == ".json" else replay_mutations(path)
  if not isinstance(state, dict):
    # Says this session doesn't reconstruct to a final object.
    raise UserError(f"{LATIN_PREFIX}\n" f"Sessio VS Code obiectum finale non habet: {path}")
  return state


def vscode_exchanges(
  path: Path, workspace: tuple[Path, ...], repo: Path, session_seen: Callable[[str, bool], None] = lambda session, held: None
) -> tuple[list[Exchange], set[Holding]]:
  inside = tuple(root for root in workspace if under_dir(str(root), repo, path))
  if inside == ():
    return [], set()
  if len(inside) != len(workspace):
    # Says a multi-root workspace straddles the project boundary,
    # and to open the project as a plain folder or export this dialog
    # by hand.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Workspace multiplex intra et extra inceptum est: {path}\n"
      "Aperi inceptum ut folder simplex, vel exporta hunc dialogum manu."
    )
  state = vscode_state(path)
  if state.get("version") != 3:
    # Says this session has an unrecognized schema version — the
    # storage format seems to have changed and the script needs updating.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Versio sessionis VS Code ignota: {state.get('version')!r} in {path}\n"
      "Forma repositi mutata videtur; scriptum renovandum est."
    )
  requests = state.get("requests")
  if not isinstance(requests, list):
    # Says this session has no requests list.
    raise UserError(f"{LATIN_PREFIX}\n" f"Sessio VS Code indicem requests non habet: {path}")
  session = str(state.get("sessionId") or path.stem)
  exchanges: list[Exchange] = []
  holdings: set[Holding] = set()
  for request in requests:
    if not isinstance(request, dict):
      # Says a requests entry is not a JSON object.
      raise UserError(f"{LATIN_PREFIX}\n" f"Elementum requests obiectum non est: {path}")
    message = request.get("message")
    prompt = message.get("text") if isinstance(message, dict) else None
    # No store shows a request without words; one would mean they moved.
    if not isinstance(prompt, str) or prompt == "":
      # Says a request has no text in message.text.
      raise UserError(f"{LATIN_PREFIX}\n" f"Rogatio VS Code textum in message.text non habet: {path}")
    parts = message.get("parts")
    if not (isinstance(parts, list) and all(copilot_part_held(part, prompt) for part in parts)):
      # Says a request's message parts are missing, malformed, of
      # a kind no store had shown, or hold text that message.text lacks,
      # so the prompt may have moved out of message.text: the storage
      # format seems to have changed and the script needs updating.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Partes rogationis VS Code textum habent quem message.text non habet: {path}\n"
        "Forma repositi mutata videtur; scriptum renovandum est."
      )
    match request.get("hiddenFromTranscript"):
      case None | False:
        pass
      case marker:
        # Says a request is marked hidden from the transcript, or
        # marked so with an unrecognized value; what such a request
        # shows the human is unknown, so the script needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Signum hiddenFromTranscript ignotum: {marker!r} in {path}\n"
          "Forma repositi mutata videtur; scriptum renovandum est."
        )
    if "timestamp" not in request:
      # Says a request has no timestamp.
      raise UserError(f"{LATIN_PREFIX}\n" f"Tempus deest in rogatione: {path}")
    timestamp = parse_time(request["timestamp"])
    holdings.add(("Copilot Chat", timestamp))
    # VS Code starts a request by itself when a terminal command the
    # agent launched exits, handing the model its completion notice plus
    # the captured output in the user role. Nobody typed it. Such a
    # request is marked isSystemInitiated (a systemInitiatedLabel and
    # terminalExecutionId ride alongside), and the whole exchange goes,
    # like the button clicks marked by "confirmation".
    match request.get("isSystemInitiated"):
      case True:
        continue
      case None | False:
        pass
      case marker:
        # Says the system-initiated marker on a request holds
        # an unrecognized value — the storage format seems to have
        # changed and the script needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Signum isSystemInitiated ignotum: {marker!r} in {path}\n"
          "Forma repositi mutata videtur; scriptum renovandum est."
        )
    prompt = cut_canned_tail(prompt)
    if prompt == "" or request.get("confirmation") is not None or COPILOT_CANNED.match(prompt):
      continue
    model = request.get("modelId")
    result = request.get("result")
    timings = result.get("timings") if isinstance(result, dict) else None
    total_elapsed = timings.get("totalElapsed") if isinstance(timings, dict) else None
    # A confirmation or elicitation pauses the turn for human input, so
    # totalElapsed would include waiting time; show no duration instead
    # of a wrong one.
    response = request.get("response")
    reply, resolved_model = vscode_reply(response, path)
    paused = any(item.get("kind") in {"confirmation", "elicitation", "elicitationSerialized"} for item in response)
    match request.get("variableData"):
      case None:
        variables = []
      case {"variables": list() as variables} if all(
        isinstance(variable, dict) and variable.get("kind") in COPILOT_VARIABLE_KINDS for variable in variables
      ):
        pass
      case _:
        # Says a request's variables are malformed or include a
        # kind no store had shown, which may be something the human
        # pasted: the storage format seems to have changed and the
        # script needs updating.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Variabiles rogationis VS Code in forma ignota: {path}\n"
          "Forma repositi mutata videtur; scriptum renovandum est."
        )
    exchanges.append(
      Exchange(
        timestamp=timestamp,
        provider="Copilot Chat",
        model=resolved_model or (model if isinstance(model, str) else ""),
        session=session,
        prompt=prompt,
        reply=reply,
        source=path,
        images=tuple(copilot_image_uri(variable, path) for variable in variables if variable.get("kind") == "image"),
        elapsed=(
          total_elapsed / 1000.0
          if isinstance(total_elapsed, (int, float)) and not paused
          else 0.0
        ),
      )
    )
  session_seen(session, holdings != set())
  return exchanges, holdings


def strip_jsonc(text: str) -> str:
  """Blank out // and /* */ comments, then trailing commas, preserving strings."""
  out: list[str] = []
  i = 0
  mode = "plain"
  while i < len(text):
    char = text[i]
    pair = text[i : i + 2]
    match mode:
      case "plain" if char == '"':
        mode = "string"
        out.append(char)
        i += 1
      case "plain" if pair == "//":
        mode = "line"
        out.append("  ")
        i += 2
      case "plain" if pair == "/*":
        mode = "block"
        out.append("  ")
        i += 2
      case "string" if char == "\\" and i + 1 < len(text):
        out.append(text[i : i + 2])
        i += 2
      case "string":
        mode = "plain" if char == '"' else mode
        out.append(char)
        i += 1
      case "line":
        mode = "plain" if char == "\n" else mode
        out.append(char if char == "\n" else " ")
        i += 1
      case "block" if pair == "*/":
        mode = "plain"
        out.append("  ")
        i += 2
      case "block":
        out.append(char if char == "\n" else " ")
        i += 1
      case _:
        out.append(char)
        i += 1
  return strip_trailing_commas("".join(out))


def strip_trailing_commas(text: str) -> str:
  """Drop commas followed only by whitespace and a closing bracket — never
  touching commas inside string literals."""
  out: list[str] = []
  in_string = False
  i = 0
  while i < len(text):
    char = text[i]
    if in_string:
      out.append(char)
      if char == "\\" and i + 1 < len(text):
        out.append(text[i + 1])
        i += 2
        continue
      in_string = char != '"'
      i += 1
    elif char == '"':
      in_string = True
      out.append(char)
      i += 1
    elif char == ",":
      j = i + 1
      while j < len(text) and text[j].isspace():
        j += 1
      if j < len(text) and text[j] in "]}":
        i += 1  # trailing comma: drop it, keep the whitespace
      else:
        out.append(char)
        i += 1
    else:
      out.append(char)
      i += 1
  return "".join(out)


def read_workspace_file(path: Path) -> tuple[Path, ...]:
  try:
    raw = path.read_text(encoding="utf-8")
  except OSError as exc:
    # Says this .code-workspace file cannot be read.
    raise UserError(f"{LATIN_PREFIX}\n" f"Fasciculus workspace legi non potest: {path}\n{exc}") from exc
  try:
    data = json.loads(strip_jsonc(raw))
  except json.JSONDecodeError as exc:
    # Says this .code-workspace file is invalid.
    raise UserError(f"{LATIN_PREFIX}\n" f"Fasciculus workspace invalidus est: {path}\n{exc}") from exc
  if not isinstance(data, dict) or not isinstance(data.get("folders"), list):
    # Says this .code-workspace file has no folders list.
    raise UserError(f"{LATIN_PREFIX}\n" f"Fasciculus workspace indicem folders non habet: {path}")
  roots: list[Path] = []
  for entry in data["folders"]:
    if not isinstance(entry, dict):
      # Says a folders entry is not a JSON object.
      raise UserError(f"{LATIN_PREFIX}\n" f"Elementum folders obiectum non est: {path}")
    raw_path = entry.get("path")
    if not isinstance(raw_path, str):
      uri = entry.get("uri")
      raw_path = decode_file_uri(uri) if isinstance(uri, str) else None
    if raw_path is None:
      continue  # non-file root (remote workspace): not attributable here
    candidate = Path(raw_path).expanduser()
    roots.append(candidate.resolve() if candidate.is_absolute() else (path.parent / candidate).resolve())
  return tuple(roots)


def workspace_roots(storage: Path) -> tuple[Path, ...]:
  metadata = storage / "workspace.json"
  if not metadata.exists():
    return ()
  data = read_json(metadata)
  if not isinstance(data, dict):
    # Says workspace.json is not a JSON object.
    raise UserError(f"{LATIN_PREFIX}\n" f"workspace.json obiectum non est: {metadata}")
  folder = data.get("folder")
  if isinstance(folder, str):
    decoded = decode_file_uri(folder)
    return (Path(decoded).expanduser().resolve(),) if decoded is not None else ()
  pointer = data.get("workspace") or data.get("configuration")
  if isinstance(pointer, str):
    decoded = decode_file_uri(pointer)
    return read_workspace_file(Path(decoded).expanduser().resolve()) if decoded is not None else ()
  # Says workspace.json has neither a folder nor a workspace entry.
  raise UserError(f"{LATIN_PREFIX}\n" f"workspace.json nec folder nec workspace habet: {metadata}")


# ------------------------------------------------------- pairing and weaving


def paired(
  provider: str,
  session: str,
  messages: Iterable[Message],
  source: Path,
  tail: tuple[float, int, int] = (0.0, 0, 0),
) -> list[Exchange]:
  """Fold a role-ordered message stream into prompt-plus-reply exchanges."""
  exchanges: list[Exchange] = []
  current: Exchange | None = None
  reply_parts: list[str] = []
  model = ""
  effort = ""

  active = 0.0
  added = 0
  deleted = 0
  ended: dt.datetime | None = None  # arrival of the exchange's last reply message

  def flush() -> None:
    if current is not None:
      exchanges.append(
        dataclasses.replace(
          current,
          reply="\n\n".join(reply_parts),
          model=model,
          effort=effort,
          elapsed=active,
          # No reply means the wall span is unknown, the same
          # 0-sentinel elapsed uses.
          wall=(ended - current.timestamp).total_seconds() if ended else 0.0,
          added=added,
          deleted=deleted,
        )
      )

  for message in messages:
    match message.role:
      case "user":
        # Lines the prompt orphaned mid-turn belong to the exchange
        # it closes, whose reply never arrived to claim them.
        active += message.active
        added += message.added
        deleted += message.deleted
        flush()
        current = Exchange(
          timestamp=message.timestamp,
          provider=provider,
          model="",
          session=session,
          prompt=message.text,
          reply="",
          source=source,
          images=message.images,
          ballots=message.ballots,
        )
        reply_parts = []
        model = ""
        effort = ""
        active = 0.0
        added = 0
        deleted = 0
        ended = None
      case "assistant":
        if current is None:
          continue  # reply to a dropped machine prompt; nothing to attach to
        reply_parts.append(message.text)
        model = message.model or model
        effort = message.effort or effort
        ended = message.timestamp
        active += message.active
        added += message.added
        deleted += message.deleted
      case _:
        raise AssertionError(message.role)
  active += tail[0]
  added += tail[1]
  deleted += tail[2]
  flush()
  return exchanges


# ---------------------------------------------------------------- Antigravity

# Antigravity (Google's agentic IDE) keeps each conversation as one protobuf
# message sealed with AES-256-GCM — twelve bytes of nonce, the ciphertext,
# sixteen bytes of tag — under a key the application ships verbatim inside
# its own language-server binary, the same for every install. It hides
# nothing from the person whose machine it is. The key is not written here:
# each run reads it out of the installed binary, recognizing it by the
# digest below, so this file never states it.
ANTIGRAVITY_KEY_DIGEST = "2516d3eccb18071460c54f73addcc3893c8d49a44c56b49b506b37a03c1e2d9f"
# Where the application keeps that binary. Antigravity 2.0.6 keeps it as
# language_server in Contents/Resources/bin; 1.15.8 kept it as
# language_server_macos_arm in Contents/Resources/app/extensions/antigravity/bin,
# a folder 2.0.6 lacks.
ANTIGRAVITY_BIN = Path("/Applications/Antigravity.app/Contents/Resources/bin")
# The CLI the application installs holds the same key (agy 1.5.32, by the
# digest, 2026-12-16). It is searched after the application's binaries,
# so a run still finds the key when an update moves them.
ANTIGRAVITY_CLI = Path.home() / ".gemini" / "bin" / "agy"
# Model enums the store stamps on each step, paired with the ids the
# application's own configuration blocks give them (1402 by the
# conversations' own gen_metadata, which names it claude-opus-5-5-high).
# An enum missing here is shown on the page as an unknown model with its
# number, never hidden.
ANTIGRAVITY_MODELS = {
  1007: "gemini-3-pro-low", 1008: "gemini-3-pro-high", 1018: "gemini-3-flash",
  1402: "claude-opus-5-5-high", 1535: "gemini-4-neon-xhigh",
}
# Step types: the human's message (payload field 19), the planner's response
# (20: visible text, thinking, tool call), the agent's notify-user message
# (94), system message notifications (101, payload field 114, checked by
# kind), generic tool invocations (132, tool name in metadata field 4.2,
# checked against ANTIGRAVITY_TOOLS), and legacy machine plumbing read only
# for its timestamps — code actions, file views, directory listings, grep
# and file-name searches, terminal runs, task artifacts, progress summaries,
# browser subtasks, ephemeral and history injections, image generation, and
# a few small bookkeeping kinds. An unlisted type is a format change.
ANTIGRAVITY_USER, ANTIGRAVITY_PLANNER, ANTIGRAVITY_NOTIFY = 14, 15, 82
ANTIGRAVITY_SYSTEM_MESSAGE, ANTIGRAVITY_TOOL = 101, 132
ANTIGRAVITY_MACHINE = frozenset({4, 5, 7, 8, 9, 17, 21, 23, 25, 81, 83, 85, 90, 91, 98})
# Step types no store has shown, admitted ahead of the stores (2026.12.06-b)
# and read like ANTIGRAVITY_MACHINE only for their spans, each with the
# payload field it alone may carry. The CLI's own protobuf schema
# (~/.gemini/bin/agy, 2026-12-04: the CortexStepType enum and Step's
# payload oneof) shows every field of each to hold ids, paths, numbers,
# the model's own words (its tool calls, edits, searches, the responses it
# suggests), or what its tools, files, pages and terminals return. The
# rest of the schema's types stay refused: invoke subagent (see
# ANTIGRAVITY_FORESEEN_TOOLS), finish (the words of a final reply, which
# sourcery would have to read), plan input and git commit (a plan's
# goal), propose code (an inline edit's instruction), MCP tool (an MCP
# app's input), manager and proposal feedback, tool-call and trajectory
# choices (a choice and its reason), clipboard, critique (reviewers'
# comments), start code review (its prompt), ask question (the answers),
# config (prompt sections that settings may hold), and agency tool calls
# and RPC actions (bodies the schema leaves opaque).
ANTIGRAVITY_FORESEEN_STEPS = {
  1: 7, 10: 16, 13: 22, 27: 36, 28: 37, 29: 38, 31: 40, 32: 41, 33: 42, 34: 43, 40: 49, 47: 58, 49: 60, 51: 62,
  52: 63, 53: 64, 54: 65, 55: 66, 56: 67, 57: 68, 60: 72, 61: 73, 62: 74, 63: 75, 64: 76, 65: 77, 66: 78,
  67: 79, 68: 80, 73: 85, 74: 86, 75: 87, 76: 88, 77: 89, 78: 90, 79: 91, 80: 92, 84: 96, 86: 98, 87: 100,
  88: 101, 89: 102, 92: 105, 93: 106, 94: 107, 95: 108, 96: 109, 97: 110, 99: 112, 100: 113, 102: 115,
  104: 117, 105: 118, 106: 119, 107: 120, 108: 121, 109: 122, 110: 123, 111: 124, 112: 127, 113: 125, 114: 126,
  116: 129, 117: 130, 119: 132, 120: 134, 121: 135, 122: 136, 123: 137, 124: 138, 125: 139, 126: 141,
  128: 142, 129: 144, 130: 145, 133: 149, 134: 150, 135: 151, 137: 153, 139: 156, 140: 157,
}
# Kinds of step 101 (CORTEX_STEP_TYPE_SYSTEM_MESSAGE, payload field 114.3)
# surveyed as machine notifications; any other kind (e.g. a user-queued
# message) is refused, but for agent_message (antigravity_system_message).
ANTIGRAVITY_SYSTEM_KINDS = frozenset({"task_notification"})
# The tools whose calls the stores show delivering an agent_message
# (quotidian, 2026-12-11): a parent's invoke_subagent, whose prompt opens
# the subagent's conversation, and send_message, by which either side
# replies. In ~/.gemini/bin/agy (utils.DeliverMessages) a message gets the
# kind agent_message only when its source_metadata names a tool call of a
# conversation other than the recipient; the CLI sends a person's words to
# a subagent as a user step (14) instead (HandleSubagentUserInput). The
# binary's other senders of such messages (a cancelled subagent's notice to
# its parent, an idle nudge, the swarm's) are refused until a store shows
# them.
ANTIGRAVITY_MESSAGE_TOOLS = frozenset({"invoke_subagent", "send_message"})
# The options the CLI's tool schema offers an invoke_subagent call beside
# the arguments the stores show (gen_metadata, 2026-12-16): the child's
# workspace mode and its model, each one of the values the schema names.
ANTIGRAVITY_LAUNCH_OPTIONS = tuple(
  dict(workspace, **model)
  for workspace in ({}, {"Workspace": ("inherit", "branch", "share")})
  for model in ({}, {"Model": ("inherit", "flash_lite", "flash", "pro")})
)
# The CLI's kindless notice when a research subagent exhausted its quota
# (Sourcery, 2026-12-11). The title names the same agent and the source
# must identify that child and the parent receiving the notice.
ANTIGRAVITY_UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
ANTIGRAVITY_QUOTA = re.compile(
  r"encountered an error and has either stopped or failed to start execution: "
  r"RESOURCE_EXHAUSTED \(code 429\): Individual quota reached\. Please upgrade your subscription "
  r"to increase your limits\. Resets in [0-9]+h[0-9]+m[0-9]+s\."
)
# The CLI also sends these server-restart notices without a message kind,
# paired with the priority (inbox field 5 and its name) each version used.
# Their default inbox format can carry arbitrary text, so all three copies
# must match one of these notices and its priority.
ANTIGRAVITY_RESTARTS = (
  (
    2, "MESSAGE_PRIORITY_NORMAL",
    "[Notice] All your background tasks have been stopped due to server restart. "
    "Interrupted subagents are being resumed automatically and may report back on their own. "
    "Please resume your work and restart tasks as needed.",
  ),
  (
    1, "MESSAGE_PRIORITY_LOW",
    "[Notice] All your subagents and background tasks have been stopped due to server restart. "
    "If you want a subagent to continue working, it needs to be revived by sending it a new message. "
    "If resuming work, please check on status and restart as needed.",
  ),
)
# Generic tool names (step 132, metadata field 4.2) surveyed as carrying no
# words from the human; any other tool but ANTIGRAVITY_ASK (e.g.
# ask_custom_permission) is refused.
# schedule sets a timer whose Prompt the model writes; it fires back into
# the conversation as a task_notification system message (powersum,
# 2026-12-06). invoke_subagent and send_message pass model-written prompts
# and replies between parent and subagent conversations as agent_message
# system messages (quotidian, 2026-12-11).
ANTIGRAVITY_TOOLS = frozenset({
  "read_file", "write_file", "edit_file", "run_command", "manage_task", "update_focus", "update_steps",
  "schedule", *ANTIGRAVITY_MESSAGE_TOOLS,
})
# The one generic tool whose step holds words from the human: it puts the
# model's questions to them, and the step's completed interaction holds
# their answers (quotidian, 2026-12-18), which antigravity_answers reads.
ANTIGRAVITY_ASK = "ask_question"
# Generic tools no store shows called, admitted ahead of the stores
# (2026.12.06-b). Every .db store shows the CLI offering the model the same
# 18 tools (their definitions, in gen_metadata); these take arguments the
# model writes and return what the CLI says: defining subagents, listing
# and killing them, listing plugin accounts, and searching the web or the
# marketplace. The remaining tools that start another agent whose
# conversation format no store has shown stay refused, as does step type
# 127 (invoke subagent): swarm and run_workflow. ask_custom_permission (a
# permission the human is asked for) stays refused.
ANTIGRAVITY_FORESEEN_TOOLS = frozenset({
  "define_subagent", "list_plugin_accounts", "manage_subagents", "search_marketplace", "search_web",
})
# Tables surveyed in Antigravity's SQLite (.db) conversation store; an
# unlisted table may hold transcript data and is refused.
ANTIGRAVITY_DB_TABLES = frozenset({
  "trajectory_meta", "steps", "gen_metadata", "executor_metadata", "parent_references",
  "trajectory_metadata_blob", "battle_mode_infos",
})
# The kinds of conversation each store shows, as (trajectory_type, source):
# in every .db, trajectory_meta's one row, a Cascade conversation (4) begun
# in the editor (22, CORTEX_TRAJECTORY_SOURCE_VSCODE); in every .pb, fields
# 4 and 8 of the Trajectory it holds, a Cascade conversation begun in the
# app's Cascade client (1, CORTEX_TRAJECTORY_SOURCE_CASCADE_CLIENT). Any
# other, such as a subagent's (source 16) or a browser subtask's (type 20),
# may open with a user step whose words the model wrote. A subagent started
# from a conversation keeps that conversation's kind, so its metadata tells
# it apart (ANTIGRAVITY_META_FIELDS).
ANTIGRAVITY_TRAJECTORIES = {".db": frozenset({(4, 22)}), ".pb": frozenset({(4, 1)})}
# The files whose Antigravity conversations are placed by their workspace:
# a .db, which ANTIGRAVITY_TRAJECTORIES holds to a conversation begun in
# the editor, in the folder of its window. A .pb holds one begun in the
# app's Cascade client, and nothing shows how that client chooses its
# workspace, so a .pb conversation is a stray (see check_strays).
ANTIGRAVITY_FOLDER_SUFFIXES = (".db",)
# Tables the .db stores show only empty: a conversation's references to a
# parent conversation, and battle mode's record of the child conversations
# that ran its prompt again under other models, which repeat the human's
# words.
ANTIGRAVITY_EMPTY_TABLES = ("parent_references", "battle_mode_infos")
# The fields of the Trajectory a .pb holds (the schema's top-level message)
# that the stores show: its id (1), steps (2), generator metadata (3), type
# (4), cascade id (6), metadata (7), source (8) and executor metadata (9).
# Its parent references (5) and battle mode infos (10), the fields behind
# ANTIGRAVITY_EMPTY_TABLES, and any field the schema lacks are refused.
# So is active_window (11), new in agy 1.6.0: three counters, where a
# window of the steps, the generator metadata and the executor metadata
# starts. The binary refuses to set a step before the window's start
# ("SetStep: step %d is before active window start %d"), and no .db table
# holds the field. A .pb whose window starts past the first step may lack
# the conversation's first steps, and with them typed prompts.
# Admitting a field reads nothing in it: the generator metadata keeps the
# requests sent to the model, whose user messages repeat typed prompts,
# and nothing compares those with the steps, just as the .db reader never
# opens its gen_metadata table.
ANTIGRAVITY_PB_FIELDS = frozenset({1, 2, 3, 4, 6, 7, 8, 9})
# The fields of a conversation's metadata (CortexTrajectoryMetadata: field 7
# of the Trajectory a .pb holds, a .db's trajectory_metadata_blob) that the
# stores show, each as wire() gives it: "bytes" for workspaces (1),
# created_at (2), initialization_state_id (3), root_conversation_id (6),
# workspace_uris (7), mendel_experiment_ids (15, packed) and project_id
# (18); the value itself for interaction_mode (25), interactive (1). Among
# the schema's other fields are the marks of a conversation another one
# started: its parent's id (5), a subagent's spec (8), a battle-mode fork
# (16) and a nesting depth (17). Read from its binary, Antigravity 2.0.6
# gives a subagent its parent's source and sets its spec, so these marks,
# not the kind, tell such a conversation from the human's. They are
# refused with every other field, and so is a root id other than the
# conversation's own. One set serves both file types, as the step
# allowlists do: a field means the same in either, and none that only the
# .db files show marks a conversation another one started.
ANTIGRAVITY_META_FIELDS = frozenset({
  (1, "bytes"), (2, "bytes"), (3, "bytes"), (6, "bytes"), (7, "bytes"), (15, "bytes"), (18, "bytes"), (25, 1),
})
# A metadata field no store shows, admitted ahead of the stores
# (2026.12.18-a) by the schema of agy 1.6.1, which adds it: a snapshot of
# the agent's memory for the session (26, MemorySessionSnapshot), holding
# how the memory may be accessed, the project's key and name, the
# memory's text as frozen when the session began, and a flag. The memory
# is text kept outside the chat, as CLAUDE.md is, and the field marks no
# conversation another one started. Left unadmitted, the first
# conversation holding it would stop every repo's run, since metadata is
# checked before a conversation is placed.
ANTIGRAVITY_FORESEEN_META = frozenset({(26, "bytes")})
# The exception to the refusal above is a .db subagent. Its extra fields
# (quotidian, 2026-12-11): agent_script (4), parent_conversation_id (5),
# subagent_spec (8), static_config (10) and nesting_depth (17, 1). Admitted
# only on .db files carrying the full surveyed subagent mark (5, 8, 17=1,
# and a single root 6 matching 5 and differing from the subagent itself),
# whose steps are still validated and refused if any USER_INPUT appears.
ANTIGRAVITY_SUBAGENT_META_FIELDS = frozenset({
  (4, "bytes"), (5, "bytes"), (8, "bytes"), (10, "bytes"), (17, 1),
})
# A step's status: 2 running (live in-flight capture); 3 complete; 5 cleared
# by the application while compacting a long conversation, a cleared
# prompt keeping in a .db the text items of 19.3 (powersums) and in a .pb
# nothing; 6 cancelled and 7 failed, both seen only on the agent's own
# steps, whose words and spans still count; and 12 interrupted, which no
# store shows and which the schema (CortexStepStatus, agy 1.5.32) sets
# beside them. Any other status is a shape this tool has not seen.
ANTIGRAVITY_EMPTIED = 5
ANTIGRAVITY_ENDED = frozenset({3, ANTIGRAVITY_EMPTIED, 6, 7, 12})
ANTIGRAVITY_STATUSES = ANTIGRAVITY_ENDED | {2}
# The statuses of a step still in flight, by the schema (CortexStepStatus,
# agy 1.6.1): pending (1), generating (8), waiting on the human (9) and
# queued (11). The stores show a command pending and waiting for approval
# and a reply being generated (2026-12-04). A status is a number that
# holds no words, and what a step in flight holds is checked as a finished
# step's is, so any of these passes on any step but the human's own (14):
# no store shows a prompt waiting, so whether it keeps its time once
# delivered is unknown, and a prompt whose time moved would show twice.
ANTIGRAVITY_LIVE = frozenset({1, 8, 9, 11})
# The fields each payload may carry; anything else is a shape this tool has
# not seen (an attachment, say) and must not pass quietly. On USER, 18 is a
# small integer config message and 19 is the turn UUID; on PLANNER, 14 is an
# opaque binary thought signature and 15 is the response ID.
# USER field 9 is repeated Media, each checked by antigravity_image_uri.
# PLANNER's 5 (whether thinking was redacted) and 16 (the model's raw
# thinking, kept out of the reply as its thinking, 3, is) and NOTIFY's 6
# (a URI of diffs) are admitted ahead of the stores, by the schema.
ANTIGRAVITY_USER_FIELDS = frozenset({2, 3, 4, 6, 7, 8, 9, 12, 13, 18, 19})
ANTIGRAVITY_PLANNER_FIELDS = frozenset({1, 3, 4, 5, 6, 7, 8, 11, 12, 14, 15, 16})
ANTIGRAVITY_NOTIFY_FIELDS = frozenset({1, 2, 3, 4, 5, 6, 7, 8})
# An artifact action (19.7, ArtifactComment in the schema in
# ~/.gemini/bin/agy): 1 the artifact, 4 a comment typed on it, read as the
# prompt, 5 its whole-file target, empty on all ten actions the stores
# show (one holding an image is refused), and 7 the action.
ANTIGRAVITY_CLICK_FIELDS = frozenset({1, 4, 5, 7})
# A prompt's author (5.3, CortexStepSource in the schema): USER_EXPLICIT
# on all 177 prompts in the stores. A prompt naming another author
# (USER_IMPLICIT, SYSTEM, SYSTEM_SDK) or none may hold words the human
# never typed, and is refused.
ANTIGRAVITY_BY_HUMAN = 4
# Fields of steps read only for their spans that the schema shows may hold
# words the human typed, as (step type, payload, field): a code
# acknowledgement's written feedback. The one acknowledgement in the
# stores holds none; one holding feedback is refused.
ANTIGRAVITY_UNREAD_WORDS = frozenset({(83, 95, 4)})
# A step's top-level fields (the Step message in the CLI's own protobuf
# descriptors, ~/.gemini/bin/agy) that the stores show: the header (type 1,
# status 4, metadata 5); the payload of each step type surveyed; error
# details (31); the agent's request for permission (56); the permissions
# granted so far (133) and the human's answer to a request (147), both
# checked by antigravity_permissions; a background command's task details
# (148: its id, log path, and the model's title and progress); and an
# extensions block, which has no fields (158). A step of a foreseen type
# may carry its own payload (ANTIGRAVITY_FORESEEN_STEPS), and a browser
# subtask (85) its nested trajectory (6), whose steps are the subtask's own
# and are not read. Any other field, such as user annotations (69),
# attachments (155) or a generic sub-step (159), may hold what a person
# typed or attached.
ANTIGRAVITY_STEP_FIELDS = frozenset({
  1, 4, 5, 31, 56, 133, 147, 148, 158,
  9, 10, 13, 14, 15, 20, 24, 28, 30, 34, 93, 94, 95, 97, 103, 104, 111, 140,
})
# Only these step types may carry a nested trajectory, user input or
# system message. On any other step those payloads would go unread.
ANTIGRAVITY_STEP_PAYLOADS = {85: 6, ANTIGRAVITY_USER: 19, ANTIGRAVITY_SYSTEM_MESSAGE: 114}
# A system message's fields (payload 114) that the stores show: the text
# the model reads (1), its display (2), its kind (3) and its inbox copy (4).
# Any other, such as media (6), is a shape this tool has not seen.
ANTIGRAVITY_SYSTEM_FIELDS = frozenset({1, 2, 3, 4})
# The forms of the human's response to a request of the agent's
# (CascadeUserInteraction, 147.2) that the schema of agy 1.6.1 gives a
# single yes-or-no flag (1) and nothing else: opening a browser URL (6),
# running extension code (7), running JavaScript in the browser (8),
# capturing a screenshot (9), clicking a pixel (10), a browser action
# (13), opening and confirming the browser setup (14, 15), sending input
# to a command (16), reading a URL (17), an MCP call (18) and an approval
# (23). No store shows one; a flag holds no words, so each passes ahead of
# the stores (2026.12.18-a). The forms with room for words stay refused: a
# deploy's subdomain (4), a submitted command line (5), a file
# permission's path (19), an elicitation's content (20) and remote control
# details (25).
ANTIGRAVITY_CONFIRMATIONS = frozenset({6, 7, 8, 9, 10, 13, 14, 15, 16, 17, 18, 23})
# The fields the stores show in each kind of entry of a step's permissions
# (133): file access (1: path, allow, scope, whether granted on this step,
# and, by the schema, whether the path is a folder, 2) and command grants
# (2: resource, allow, scope, action, target). A grant's instruction typed
# when denying (4) is refused.
ANTIGRAVITY_PERMISSION_FIELDS = {1: frozenset({1, 2, 3, 4, 5}), 2: frozenset({1, 2, 3, 5, 6})}


def wire(data: bytes) -> list[tuple[int, int | bytes]]:
  """Protobuf wire fields as (number, value): varints as ints, everything
  else as bytes. Malformed encoding fails loudly."""
  fields: list[tuple[int, int | bytes]] = []
  at = 0

  def varint() -> int:
    nonlocal at
    result = shift = 0
    while True:
      if at >= len(data):
        raise ValueError("truncated varint")
      byte = data[at]
      at += 1
      result |= (byte & 0x7F) << shift
      shift += 7
      if byte < 0x80:
        return result

  while at < len(data):
    tag = varint()
    number, kind = tag >> 3, tag & 7
    if kind == 0:
      fields.append((number, varint()))
      continue
    length = {1: 8, 5: 4}.get(kind)
    if length is None:
      if kind != 2:
        raise ValueError(f"wire type {kind}")
      length = varint()
    if at + length > len(data):
      raise ValueError("truncated field")
    fields.append((number, data[at:at + length]))
    at += length
  return fields


def pb_get(fields: list[tuple[int, int | bytes]], number: int) -> int | bytes | None:
  """The one value of a field, None when absent; a repeated field would be
  a shape this tool has not seen."""
  values = [value for n, value in fields if n == number]
  if len(values) > 1:
    raise ValueError(f"field {number} repeated")
  return values[0] if values else None


def pb_text(fields: list[tuple[int, int | bytes]], number: int) -> str | None:
  value = pb_get(fields, number)
  if value is None:
    return None
  if not isinstance(value, bytes):
    raise ValueError(f"field {number} is not text")
  return value.decode("utf-8")


def pb_message(fields: list[tuple[int, int | bytes]], number: int) -> list[tuple[int, int | bytes]]:
  value = pb_get(fields, number)
  if value is None:
    return []
  if not isinstance(value, bytes):
    raise ValueError(f"field {number} is not a message")
  return wire(value)


@functools.cache
def antigravity_key() -> bytes:
  """The application's own store key, read out of its installed binary
  or its CLI: the one 32-letter window whose digest matches."""
  for binary in [*sorted(ANTIGRAVITY_BIN.glob("language_server*")), *ANTIGRAVITY_CLI.parent.glob(ANTIGRAVITY_CLI.name)]:
    data = binary.read_bytes()
    for run in re.finditer(rb"[A-Za-z]{32,}", data):
      letters = run.group()
      for at in range(len(letters) - 31):
        if hashlib.sha256(letters[at:at + 32]).hexdigest() == ANTIGRAVITY_KEY_DIGEST:
          return letters[at:at + 32]
  # Says Antigravity transcripts exist but the application that can
  # open them is not installed here (or this version of it no longer holds
  # the key this tool recognizes), naming where it looked; nothing is
  # exported until they can be read.
  raise UserError(
    f"{LATIN_PREFIX}\n"
    f"Transcripta Antigravity adsunt, sed applicatio quae ea aperit hic non invenitur "
    f"(aut clavem notam non iam fert): {ANTIGRAVITY_BIN}, {ANTIGRAVITY_CLI}\nNihil exportatur dum legi possint."
  )


def antigravity_open(path: Path, key: bytes) -> bytes:
  """The conversation's plaintext, through the system cipher."""
  blob = path.read_bytes()
  try:
    cipher = ctypes.CDLL(ctypes.util.find_library("System")).CCCryptorGCMOneshotDecrypt
  except (OSError, AttributeError, TypeError) as exc:
    # Says an Antigravity transcript exists but this platform lacks
    # the system cipher (CommonCrypto, macOS) that opens it, naming the
    # file; nothing is exported until it can be read.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Transcriptum Antigravity adest, sed huic systemati cifra deest "
      f"(CommonCrypto in macOS): {path}\nNihil exportatur dum legi possit."
    ) from exc
  cipher.restype = ctypes.c_int32
  cipher.argtypes = [
    ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t,
    ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p,
    ctypes.c_char_p, ctypes.c_size_t,
  ]
  nonce, body, tag = blob[:12], blob[12:-16], blob[-16:]
  plain = ctypes.create_string_buffer(len(body))
  status = cipher(0, key, len(key), nonce, len(nonce), None, 0, body, len(body), plain, tag, len(tag))
  if status != 0:
    # Says an Antigravity transcript would not open (with the
    # cipher's status code): the file is damaged or sealed with another
    # key, and nothing is exported until every transcript can be read.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Transcriptum Antigravity aperiri non potuit (status {status}): {path}\n"
      "Fasciculus corruptus est aut alia clave signatus; nihil exportatur "
      "dum omnia transcripta legi possint."
    )
  return plain.raw


def antigravity_time(stamp: int | bytes | None) -> dt.datetime:
  """A {seconds, nanos} stamp as a datetime; anything else fails loudly."""
  if not isinstance(stamp, bytes):
    raise ValueError("stamp missing")
  fields = wire(stamp)
  seconds, nanos = pb_get(fields, 1), pb_get(fields, 2) or 0
  if not isinstance(seconds, int) or not isinstance(nanos, int):
    raise ValueError("stamp without seconds")
  return dt.datetime.fromtimestamp(seconds, tz=UTC) + dt.timedelta(microseconds=nanos // 1000)


def antigravity_restart(payload: list[tuple[int, int | bytes]], session: str) -> bool:
  """Recognize the CLI's server-restart notices in their model, display and inbox forms."""
  if sorted(n for n, _ in payload) != [1, 2, 4]:
    return False
  display, inbox = pb_message(payload, 2), pb_message(payload, 4)
  stamp = antigravity_time(pb_get(inbox, 6)).strftime("%Y-%m-%dT%H:%M:%SZ")
  return (
    sorted(n for n, _ in display) == [1, 4, 10]
    and pb_text(display, 1) == "System Message" and pb_get(display, 4) == 1
    and sorted(n for n, _ in inbox) == [1, 2, 3, 4, 5, 6, 11]
    and re.fullmatch(ANTIGRAVITY_UUID, pb_text(inbox, 1) or "") is not None
    and pb_text(inbox, 2) == session and pb_text(inbox, 3) == "system" and pb_get(inbox, 11) == 1
    and any(
      pb_text(payload, 1) == f"[Message] timestamp={stamp} sender=system priority={priority_name} content={notice}"
      and pb_message(display, 10) == [(1, notice.encode())]
      and pb_text(inbox, 4) == notice and pb_get(inbox, 5) == priority
      for priority, priority_name, notice in ANTIGRAVITY_RESTARTS
    )
  )


def antigravity_task_result(detail: list[tuple[int, int | bytes]]) -> bool:
  """Check the fields and wire values of a task result (114.2.10.3).
  The task's display and inbox contain different text."""
  result = pb_message(detail, 3)
  return len(detail) == 1 and sorted((n, type(v).__name__) for n, v in result) in (
    [(1, "bytes"), (2, "bytes")],
    [(1, "bytes"), (2, "bytes"), (4, "bytes")],
    [(1, "bytes"), (2, "bytes"), (4, "bytes"), (5, "int")],
    [(1, "bytes"), (2, "bytes"), (3, "int"), (4, "bytes")],
    [(1, "bytes"), (2, "bytes"), (3, "int"), (4, "bytes"), (5, "int")],
  )


def antigravity_call(call: list[tuple[int, int | bytes]]) -> bool:
  """Call ID, tool name, JSON arguments and optionally a thinking signature."""
  return (
    sorted(n for n, _ in call) in ([1, 2, 3], [1, 2, 3, 7])
    and all(isinstance(value, bytes) for _, value in call)
    and bool(pb_get(call, 1))
  )


def antigravity_launch(step: list[tuple[int, int | bytes]]) -> tuple[str, str]:
  """The child ID and the agent's name in a completed invoke_subagent
  result (140.2.3.9.5): its role and type, each one line of text, joined
  as the CLI joins them in its notices. The model's tool call (5.4) names
  the same role and type."""
  call = pb_message(pb_message(step, 5), 4)
  result = pb_message(pb_message(step, 140), 2)
  child = pb_message(pb_message(pb_message(result, 3), 9), 5)
  cid, role, kind = pb_text(child, 1), pb_text(child, 2), pb_text(child, 3)
  if not (
    sorted(n for n, _ in child) == [1, 2, 3, 4, 5] and all(isinstance(v, bytes) for _, v in child)
    and re.fullmatch(ANTIGRAVITY_UUID, cid)
    and all(name and name.isprintable() and name.strip() == name for name in (role, kind))
    and antigravity_call(call)
    and matches_json(json.loads(pb_text(call, 3), object_pairs_hook=unique_keys),
                     tuple({"Prompt": str, "Role": role, "TypeName": kind} | o for o in ANTIGRAVITY_LAUNCH_OPTIONS))
  ):
    # Says the record of the subagent's launch has an unknown form.
    raise ValueError("forma initii subagentis ignota")
  return cid, f"{role} ({kind})"


def antigravity_system_message(
  payload: list[tuple[int, int | bytes]], session: str, conversation_root: str | None,
  launches: list[list[tuple[int, int | bytes]]],
) -> bool:
  """Check task notifications, messages between agents and quota notices.
  A task notification can hold just the model text and kind. With an
  inbox, its kind alone cannot rule out an embedded step (114.4.9)."""
  fields = sorted(n for n, _ in payload)
  kind = pb_text(payload, 3)
  task = kind in ANTIGRAVITY_SYSTEM_KINDS
  if task and fields == [1, 3]:
    return pb_text(payload, 1).startswith("[Message] ")
  display, inbox = pb_message(payload, 2), pb_message(payload, 4)
  source = pb_message(inbox, 12)
  title = pb_text(display, 1)
  sender, content = pb_text(inbox, 3), pb_text(inbox, 4)
  stamp = antigravity_time(pb_get(inbox, 6)).strftime("%Y-%m-%dT%H:%M:%SZ")
  # Only low-priority command notifications set both hide flags.
  low = task and pb_get(inbox, 5) == 1
  priority = "LOW" if low else "HIGH"
  if not (
    fields in ([1, 2, 4], sorted(ANTIGRAVITY_SYSTEM_FIELDS))
    and sorted(n for n, _ in display) == ([1, 4, 10] if low else [1, 10])
    and sorted(n for n, _ in inbox) == ([1, 2, 3, 4, 5, 6, 10, 11, 12] if low else [1, 2, 3, 4, 5, 6, 10, 12])
    and (not low or pb_get(display, 4) == pb_get(inbox, 11) == 1)
    and re.fullmatch(ANTIGRAVITY_UUID, pb_text(inbox, 1) or "") is not None
    and pb_text(inbox, 2) == session and (low or pb_get(inbox, 5) == 3)
    and isinstance(pb_get(source, 5), int) and pb_get(source, 9) == 1
    and pb_text(source, 6) == conversation_root
    and pb_message(inbox, 10) == [(1, pb_get(display, 1))]
    and pb_text(payload, 1) == f"[Message] timestamp={stamp} sender={sender} priority=MESSAGE_PRIORITY_{priority} content={content}"
  ):
    return False
  source_fields = sorted(n for n, _ in source)
  detail = pb_message(display, 10)
  if task:
    # The task is the conversation's own. Its root, checked above against
    # the metadata, is the conversation itself or, in a subagent, the
    # parent (powersums, 2026-12-15).
    if not (pb_text(source, 4) == session and sender == f"{session}/task-{pb_get(source, 5)}"):
      return False
    if source_fields == [4, 5, 6, 9]:
      return not low and (len(detail) == 1 and pb_text(detail, 1) is not None or antigravity_task_result(detail))
  elif detail != [(1, pb_get(inbox, 4))]:
    return False
  if kind is None:
    # Quotidian's roles include punctuation and digits. The launch
    # supplies the literal name, so no pattern has to guess its limits.
    child = pb_text(source, 4)
    agents = [agent for cid, agent in map(antigravity_launch, launches) if cid == child]
    if len(agents) != 1:
      return False
    agent = agents[0]
    prefix = f'The subagent {agent} with id "{child}" '
    return (
      sender == "system" and title == f"Error from {agent}"
      and source_fields == [4, 5, 6, 9] and child != session and pb_text(source, 6) == session
      and content.startswith(prefix) and ANTIGRAVITY_QUOTA.fullmatch(content, len(prefix)) is not None
    )
  tool = pb_message(source, 1)
  call = pb_message(tool, 3)
  name = pb_text(call, 2)
  if not (
    source_fields == [1, 4, 5, 6, 9]
    and sorted(n for n, _ in tool) == [1, 2, 3]
    and antigravity_call(call)
    and pb_text(tool, 1) == pb_text(source, 4)
    and pb_get(tool, 2) == pb_get(source, 5)
  ):
    return False
  arguments = json.loads(pb_text(call, 3), object_pairs_hook=unique_keys)
  if task:
    # run_command's arguments with any of the options its schema offers
    # (gen_metadata, 2026-12-16) that are numbers or flags: a notice
    # timeout, whether to bypass the sandbox, and whether the command is
    # a daemon.
    command = dict(CommandLine=str, WaitMsBeforeAsync=int, toolSummary=str)
    return name == "run_command" and antigravity_task_result(detail) and any(
      matches_json(arguments, command | timeout | sandbox | daemon)
      for timeout in ({}, {"NotificationTimeoutSeconds": int})
      for sandbox in ({}, {"BypassSandbox": bool})
      for daemon in ({}, {"IsDaemon": bool})
    )
  # The stores show the parent launching a research subagent and the
  # child reporting back. The call holds its id (1), name (2), arguments
  # (3) and optionally a thinking signature (7).
  if name == "invoke_subagent":
    root, args = sender, tuple({"Prompt": content, "Role": str, "TypeName": str} | o
                               for o in ANTIGRAVITY_LAUNCH_OPTIONS)
  else:
    root, args = session, {"Message": content, "Recipient": session}
  return (
    kind == "agent_message" and name in ANTIGRAVITY_MESSAGE_TOOLS
    and sender not in ("", "system", session)
    and sender == pb_text(source, 4)
    and pb_text(source, 6) == root
    and matches_json(arguments, args)
  )


def antigravity_permissions(step: list[tuple[int, int | bytes]]) -> None:
  """Refuse a step's permissions (133) or the human's answer to a
  permission request (147) in any shape the stores have not shown. An
  answer can hold words typed when denying, an edited command, or a
  pattern to persist; the stores show only allowing or denying (1), a
  scope (2), and persisting the agent's own suggestion (4), wrapped as
  "action(pattern)". Admitted ahead of the stores, by the schema: when
  the interaction completed (147.3), that it timed out (147.2.24), and
  an answer's sandbox and review-bypass flags (3, 7). The response may
  instead hold answers to the agent's questions (147.2.22), which
  antigravity_answers reads, or one of the answers that are a single
  flag (ANTIGRAVITY_CONFIRMATIONS)."""
  for number, entry in pb_message(step, 133):
    if number not in ANTIGRAVITY_PERMISSION_FIELDS or not isinstance(entry, bytes) or (
      {n for n, _ in wire(entry)} - ANTIGRAVITY_PERMISSION_FIELDS[number]
    ):
      raise ValueError(f"permission entry {number}")
  interaction = pb_message(step, 147)  # request (1) and response (2)
  request = pb_message(pb_message(interaction, 1), 21)  # resource (1), suggested pattern (2)
  response = pb_message(interaction, 2)  # trajectory id (1), step index (2), permission answer (21)
  answer = pb_message(response, 21)
  persisted = pb_message(answer, 4)
  suggested = f"{pb_text(pb_message(request, 1), 1)}({pb_text(request, 2)})"
  if (
    {n for n, _ in interaction} - {1, 2, 3} or {n for n, _ in response} - {1, 2, 21, 22, 24} - ANTIGRAVITY_CONFIRMATIONS
    or any(n == 24 and not isinstance(value, int) for n, value in response)
    or any({(n, type(value)) for n, value in pb_message(response, arm)} - {(1, int)} for arm in ANTIGRAVITY_CONFIRMATIONS)
    or {n for n, _ in answer} - {1, 2, 3, 4, 7} or {n for n, _ in persisted} - {1}
    or pb_text(persisted, 1) not in (None, suggested)
  ):
    raise ValueError("completed interaction")


def antigravity_asked(asked: list[tuple[int, int | bytes]]) -> tuple[str, tuple[Ballot, ...]]:
  """The answers a list of the agent's questions holds, as (typed,
  ballots): the words typed, a blank line between answers, and a ballot
  for each question answered, as claude_ballots gives them. The list
  (AskQuestionInteraction in the CLI's schema, agy 1.6.1, and
  AskQuestionInteractionSpec, which holds the questions as asked in the
  same entries) holds its questions (1) and may be flagged cancelled (2).
  Each (AskQuestionEntry) holds the question (1), the options offered (2),
  each an id (1) and a text (2), whether several may be picked (3), the
  ids of those picked (4), the words typed in place of a pick (5), and
  whether the question was skipped (6). A question answered neither by a
  pick nor by typing gets no ballot, and no flag makes an answer go
  unread. A list in any other form is refused, and so is what a ballot
  could not show truly: two options of one text, and a question answered
  by a pick and typed words both, which no store shows."""
  if any(not isinstance(value, {1: bytes, 2: int}.get(number, ())) for number, value in asked):
    # Says the list of the agent's questions has an unknown form.
    raise ValueError("forma indicis interrogationum ignota")
  kinds = {1: bytes, 2: bytes, 3: int, 4: bytes, 5: bytes, 6: int}
  typed: list[str] = []
  ballots: list[Ballot] = []
  for answer in (wire(value) for number, value in asked if number == 1):
    if any(not isinstance(value, kinds.get(number, ())) for number, value in answer):
      # Says one of the agent's questions, or its answer, has an unknown form.
      raise ValueError("forma interrogationis aut responsi ignota")
    options = [wire(value) for number, value in answer if number == 2]
    labels = {pb_text(option, 1): pb_text(option, 2) for option in options}
    picks = [value.decode("utf-8") for number, value in answer if number == 4]
    question, words = pb_text(answer, 1), pb_text(answer, 5) or ""
    if (
      question is None or any(sorted(n for n, _ in option) != [1, 2] for option in options)
      or len(set(labels.values())) != len(options)
      or not set(picks) <= labels.keys() or (picks and words)
    ):
      # Says a question lacks its words; an option lacks its id or text,
      # or shares either with another (options sharing an id are one
      # entry of labels, so either way its texts are fewer than the
      # options); a pick names no option; or one question is answered by
      # a pick and typed words both.
      raise ValueError("interrogatio, optio aut electio in forma ignota")
    if picks or words:
      ballots.append(Ballot(question, tuple(labels.values()), tuple(labels[pick] for pick in picks)))
      typed.append(words)
  return "\n\n".join(filter(None, typed)), tuple(ballots)


def antigravity_answers(step: list[tuple[int, int | bytes]]) -> tuple[str, tuple[Ballot, ...]]:
  """The human's answers to the agent's questions, from a step's completed
  interaction (147.2.22), as antigravity_asked gives them. The questions
  as asked (147.1.22, and 56.22 while the call waits) sit in entries of
  the same form, with the same room for picks and typed words; nothing
  reads those, so an answer there is refused."""
  interaction = pb_message(step, 147)
  for request in (pb_message(interaction, 1), pb_message(step, 56)):
    if antigravity_asked(pb_message(request, 22))[1]:
      # Says the questions as asked hold an answer.
      raise ValueError("responsum inter interrogationes propositas")
  return antigravity_asked(pb_message(pb_message(interaction, 2), 22))


# Both pastes carry image/png and image.png in the transcript. The
# original in Quotidian (2026-12-13) is a JPEG. Require the upload's
# name and bytes to agree before using its media type on the page.
# A paste's Media holds the fields every one in the stores holds (MIME
# type 1, inline data 2, description 4, path 5, thumbnail 6) and may hold
# those the schema shows to be numbers, enums or a digest: duration 7,
# page and time spans 11 to 14, frame rate 15, resolution 16, sheet 20,
# size and digest 23, and where the reference came from 24.
ANTIGRAVITY_MEDIA_FIELDS = frozenset({1, 2, 4, 5, 6})
ANTIGRAVITY_MEDIA_EXTRAS = frozenset({7, 11, 12, 13, 14, 15, 16, 20, 23, 24})
# Each upload's suffix, media type, and the marks its format opens and
# closes with. A JPEG opens with its start marker and a segment's marker
# (FF D8 FF), whatever the segment: Quotidian's one upload opens with its
# quantization table (DB), most encoders and cameras with JFIF (E0) or
# Exif (E1).
ANTIGRAVITY_UPLOADS = {
  ".png": ("png", b"\x89PNG\r\n\x1a\n", b"\0\0\0\0IEND\xaeB\x60\x82"),
  ".jpg": ("jpeg", b"\xff\xd8\xff", b"\xff\xd9"),
}
# The MIME label (19.9.1) the stores show on an upload of each suffix. agy
# before 1.6.1 labelled every paste image/png, a JPEG too (Quotidian,
# 2026-12-13); 1.6.1 labels a JPEG image/jpeg (Quotidian, 2026-12-18). The
# page takes an image's type from its upload's suffix and marks, never
# from the label.
ANTIGRAVITY_LABELS = {".png": ("image/png",), ".jpg": ("image/png", "image/jpeg")}


def antigravity_image_uri(path: Path, session: str, value: int | bytes) -> str:
  """CortexStepUserInput.media (19.9 in agy's protobuf schema). The
  powersums .db stores the MIME type (1), empty inline_data (2), the
  paste's description (4), an absolute path (5) and a JPEG thumbnail
  (6). Only the file in this conversation's uploads holds the original.
  The MIME type is one the stores show for the upload's suffix
  (ANTIGRAVITY_LABELS)."""
  if not isinstance(value, bytes):
    # Says prompt media must be a message.
    raise ValueError("19.9: nuntius requiritur")
  fields = wire(value)
  numbers = sorted(n for n, _ in fields)
  uri = pb_text(fields, 5)
  if (
    len(numbers) != len(set(numbers)) or set(numbers) - ANTIGRAVITY_MEDIA_FIELDS - ANTIGRAVITY_MEDIA_EXTRAS
    or ANTIGRAVITY_MEDIA_FIELDS - set(numbers) or uri is None
    or pb_text(fields, 1) not in ANTIGRAVITY_LABELS.get(Path(uri).suffix, ())
    or pb_get(fields, 2) != b"" or pb_text(fields, 4) != "image.png"
    or not isinstance(pb_get(fields, 6), bytes)
  ):
    # Says this prompt attachment has an unknown form.
    raise ValueError(f"19.9: forma adiuncti ignota {numbers}")
  # Construct the path from the store, never follow the transcript to
  # another file. agy names uploads with media_%d_%08x%s.
  upload = path.parent.parent.resolve() / "brain" / path.stem / ".user_uploaded" / Path(uri).name
  try:
    if (
      session != path.stem or str(upload) != uri or upload.suffix not in ANTIGRAVITY_UPLOADS
      or not re.fullmatch(r"media_[0-9]+_[0-9a-f]{8}", upload.stem)
      or upload.resolve(strict=True) != upload or not upload.is_file()
    ):
      # Says the path does not name an upload of this conversation.
      raise ValueError(f"19.9: via adiuncti huius sessionis invalida: {uri}")
    data = upload.read_bytes()
  except OSError as exc:
    raise unopened(upload, exc) from exc
  mime, start, end = ANTIGRAVITY_UPLOADS[upload.suffix]
  if not (data.startswith(start) and data.endswith(end)):
    # Says the file lacks the start or end of an image of the named type.
    raise ValueError(f"19.9: initium aut finis imaginis {mime.upper()} deest: {upload}")
  return f"data:image/{mime};base64,{base64.b64encode(data).decode('ascii')}"


def antigravity_pb_load(
  path: Path, key: bytes
) -> tuple[str, list[list[tuple[int, int | bytes]]], list[list[tuple[int, int | bytes]]]]:
  """Load a sealed .pb Antigravity conversation as (session, meta_blobs, steps)."""
  top = wire(antigravity_open(path, key))
  unknown = {n for n, _ in top} - ANTIGRAVITY_PB_FIELDS
  trajectory = (pb_get(top, 4), pb_get(top, 8))
  if unknown or trajectory not in ANTIGRAVITY_TRAJECTORIES[".pb"]:
    raise ValueError(f"trajectory fields unknown={sorted(unknown)} kind={trajectory}")
  session = pb_text(top, 6) or path.stem
  meta_blobs = [wire(blob) for number, blob in top if number == 7 and isinstance(blob, bytes)]
  steps = [wire(step) for number, step in top if number == 2 and isinstance(step, bytes)]
  return session, meta_blobs, steps


def antigravity_db_load(
  path: Path,
) -> tuple[str, list[list[tuple[int, int | bytes]]], list[list[tuple[int, int | bytes]]]]:
  """Load a SQLite .db Antigravity conversation as (session, meta_blobs,
  steps). Copies the database and any live WAL sidecars into a temporary
  directory so reading never writes into or locks the store."""
  with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / path.name
    try:
      shutil.copy2(path, copy)
      for suffix in ("-wal", "-shm"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists():
          shutil.copy2(sidecar, copy.with_name(copy.name + suffix))
    except OSError as exc:
      raise unopened(path, exc) from exc
    con = sqlite3.connect(copy)
    try:
      tables = {
        row[0] for row in con.execute(
          "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
      }
      unknown = tables - ANTIGRAVITY_DB_TABLES
      missing = {"trajectory_meta", "steps", "trajectory_metadata_blob"} - tables
      if unknown or missing:
        raise ValueError(f"db tables unknown={sorted(unknown)} missing={sorted(missing)}")
      meta_rows = con.execute("SELECT cascade_id, trajectory_type, source FROM trajectory_meta").fetchall()
      if len(meta_rows) != 1 or any(
        (cascade is not None and not isinstance(cascade, str)) or (kind, source) not in ANTIGRAVITY_TRAJECTORIES[".db"]
        for cascade, kind, source in meta_rows
      ):
        raise ValueError(f"trajectory_meta {meta_rows!r}")
      session = meta_rows[0][0] or path.stem
      for table in ANTIGRAVITY_EMPTY_TABLES:
        if con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]:
          raise ValueError(f"{table} rows")
      blob_rows = con.execute("SELECT id, data FROM trajectory_metadata_blob").fetchall()
      if any(row_id != "main" or not isinstance(data, bytes) for row_id, data in blob_rows):
        raise ValueError(f"trajectory_metadata_blob {[r[0] for r in blob_rows]!r}")
      meta_blobs = [wire(data) for _, data in blob_rows]
      steps: list[list[tuple[int, int | bytes]]] = []
      for idx, step_type, status, has_sub, step_format, payload in con.execute(
        "SELECT idx, step_type, status, has_subtrajectory, step_format, step_payload FROM steps ORDER BY idx"
      ):
        if step_format != 0:
          raise ValueError(f"step {idx} format {step_format}")
        if has_sub:
          raise ValueError(f"step {idx} has_subtrajectory {has_sub}")
        if not isinstance(payload, bytes):
          raise ValueError(f"step {idx} payload missing")
        step = wire(payload)
        if pb_get(step, 1) != step_type or pb_get(step, 4) != status:
          raise ValueError(f"step {idx} header mismatch")
        steps.append(step)
    except sqlite3.DatabaseError as exc:
      raise ValueError(f"sqlite {exc}") from exc
    finally:
      con.close()
  return session, meta_blobs, steps


def antigravity_exchanges(
  path: Path, repo: Path, key: bytes | None = None,
  session_seen: Callable[[str, bool], None] = lambda session, held: None,
) -> tuple[list[Exchange], set[Holding]]:
  try:
    if path.suffix == ".db":
      loaded = antigravity_db_load(path)
    else:
      assert key is not None, path
      loaded = antigravity_pb_load(path, key)
    return antigravity_parse(path, repo, *loaded, session_seen)
  except ValueError as exc:
    # Says an Antigravity transcript has a shape this tool does not
    # understand (what and where) — the store format seems to have
    # changed — and that nothing is exported until it can be read.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Forma transcripti Antigravity ignota ({exc}): {path}\n"
      "Forma repositi mutata videtur; nihil exportatur dum legi possit."
    ) from exc


def antigravity_parse(
  path: Path, repo: Path, session: str, meta_blobs: list[list[tuple[int, int | bytes]]],
  steps: list[list[tuple[int, int | bytes]]],
  session_seen: Callable[[str, bool], None] = lambda session, held: None,
) -> tuple[list[Exchange], set[Holding]]:
  # Every conversation the stores show holds exactly one copy of its
  # metadata, never an empty one: with none, or an empty one, nothing
  # would show whether another conversation started it, and a second copy
  # is a shape no store shows.
  if len(meta_blobs) != 1 or not meta_blobs[0]:
    raise ValueError(f"metadata copies holding {[len(blob) for blob in meta_blobs]} fields")
  meta_blob = meta_blobs[0]
  seen = {(n, "bytes" if isinstance(value, bytes) else value) for n, value in meta_blob}
  own = session.encode("utf-8")
  unknown = seen - ANTIGRAVITY_META_FIELDS - ANTIGRAVITY_FORESEEN_META
  roots = {value for n, value in meta_blob if n == 6} - {own}
  parent = pb_get(meta_blob, 5)
  subagent = (
    path.suffix == ".db" and unknown <= ANTIGRAVITY_SUBAGENT_META_FIELDS
    and bool(parent) and parent != own and pb_get(meta_blob, 6) == parent
    and bool(pb_get(meta_blob, 8)) and pb_get(meta_blob, 17) == 1
    and all(pb_get(meta_blob, n) != b"" for n in (4, 10))
  )
  if (unknown or roots) and not subagent:
    raise ValueError(f"metadata fields unknown={sorted(unknown, key=repr)} roots={sorted(roots, key=repr)}")
  # Attribution is by conversation: the one workspace named in its
  # trajectory metadata (field 7 in .pb, trajectory_metadata_blob in .db)
  # or its prompts (field 19.4.13 in older .pb). A second workspace is a
  # shape this tool has not seen.
  workspaces: set[str] = set()
  for number, value in meta_blob:
    if number == 1:
      uri = pb_text(wire(value), 1)
      if uri is not None:
        workspaces.add(uri)
    elif number == 7:
      workspaces.add(value.decode("utf-8"))
  for step in steps:
    if pb_get(step, 1) == ANTIGRAVITY_USER:
      for number, item in pb_message(pb_message(step, 19), 4):
        uri = pb_text(wire(item), 13) if isinstance(item, bytes) else None
        if uri is not None:
          workspaces.add(uri)
  if len(workspaces) > 1:
    raise ValueError(f"workspaces {sorted(workspaces)}")
  folder = decode_file_uri(next(iter(workspaces))) if workspaces else None
  if folder is None and not subagent:
    # A conversation carrying no workspace yields no prompt; reporting it
    # to session_seen lets check_sessions catch a previously read session
    # whose user steps or workspace fields disappeared in a format change.
    # A launch in a system message can still contradict the metadata.
    # Quota notices also need the tool steps that launched the helpers.
    steps = [step for step in steps if pb_get(step, 1) in (ANTIGRAVITY_SYSTEM_MESSAGE, ANTIGRAVITY_TOOL)]
  if folder is not None and not under_dir(folder, repo, path):
    return [], set()
  messages: list[Message] = []
  holdings: set[Holding] = set()
  launches = []
  # ask_question is a tool of the human's own conversations: no store
  # shows a subagent putting questions to the human, so in a subagent's
  # conversation the call is refused like any tool not surveyed.
  asking = frozenset() if subagent else frozenset({ANTIGRAVITY_ASK})
  pending = 0.0  # seconds the agent spent in steps since the last emitted message
  for step in steps:
    kind, status = pb_get(step, 1), pb_get(step, 4)
    unknown = {n for n, _ in step} - ANTIGRAVITY_STEP_FIELDS - {
      ANTIGRAVITY_FORESEEN_STEPS.get(kind), ANTIGRAVITY_STEP_PAYLOADS.get(kind)
    }
    if unknown:
      raise ValueError(f"step {kind} top-level fields {sorted(unknown)}")
    antigravity_permissions(step)
    answer, ballots = antigravity_answers(step)
    meta = pb_message(step, 5)
    tool = pb_text(pb_message(meta, 4), 2) if kind == ANTIGRAVITY_TOOL else None
    if ballots and (tool != ANTIGRAVITY_ASK or status not in ANTIGRAVITY_ENDED):
      # Says answers to the agent's questions sit on a step that is no
      # ask_question call, or on one that has not ended, whose completion
      # time may yet move.
      raise ValueError("responsa ad interrogationes extra ask_question perfectum")
    if status not in ANTIGRAVITY_STATUSES and (kind == ANTIGRAVITY_USER or status not in ANTIGRAVITY_LIVE):
      raise ValueError(f"step status {status}")
    created = antigravity_time(pb_get(meta, 1))
    if kind == ANTIGRAVITY_USER:
      if subagent:
        # Says the subagent's conversation contains a user step.
        raise ValueError("gradus usoris in colloquio subagentis")
      if pb_get(meta, 3) != ANTIGRAVITY_BY_HUMAN:
        raise ValueError(f"prompt source {pb_get(meta, 3)}")
      payload = pb_message(step, 19)
      click = pb_message(payload, 7)
      unknown = ({n for n, _ in payload} - ANTIGRAVITY_USER_FIELDS) | (
        {n for n, _ in click} - ANTIGRAVITY_CLICK_FIELDS
      )
      if unknown:
        raise ValueError(f"prompt fields {sorted(unknown)}")
      images = tuple(antigravity_image_uri(path, session, value) for n, value in payload if n == 9)
      # 19.2 and the text items of 19.3 each hold the prompt's words. A
      # cleared step may keep only the items, and copies that differ
      # might each lack words the human typed.
      items = [value for n, value in payload if n == 3]
      if any(not isinstance(item, bytes) or [n for n, _ in wire(item)] != [1] for item in items):
        raise ValueError("19.3 item fields")
      copies = {pb_text(payload, 2)} - {None}
      if items:
        copies.add("".join(pb_text(wire(item), 1) for item in items))
      if len(copies) > 1:
        raise ValueError("19.2 and 19.3 differ")
      text = next(iter(copies), None)
      if click:
        if text is not None or images:
          # Says the prompt carries both an artifact action and text or images.
          raise ValueError("19.7: actio cum verbis vel imaginibus")
        if pb_message(click, 5):
          raise ValueError("19.7.5 target")
        # An action on an artifact (approving a plan, say) types
        # nothing unless a comment rides along.
        text = pb_text(click, 4) or ""
      if text is None:
        if status != ANTIGRAVITY_EMPTIED or images:
          raise ValueError("prompt without words")
        continue  # cleared by the application with no words left, so no holding
      holdings.add(("Antigravity", created))
      if text != "" or images:
        messages.append(Message("user", created, text, images=images, active=pending))
        pending = 0.0
      continue
    if kind == ANTIGRAVITY_SYSTEM_MESSAGE:
      payload = pb_message(step, 114)
      msg_kind = pb_text(payload, 3)
      # A system message the application emptied keeps no payload at all.
      emptied = status == ANTIGRAVITY_EMPTIED and payload == []
      root = pb_text(meta_blob, 6)
      if not (emptied or antigravity_restart(payload, session) or antigravity_system_message(payload, session, root, launches)):
        raise ValueError(f"system message {msg_kind!r} fields {sorted(n for n, _ in payload)}")
    elif kind == ANTIGRAVITY_TOOL:
      if tool not in ANTIGRAVITY_TOOLS | ANTIGRAVITY_FORESEEN_TOOLS | asking:
        raise ValueError(f"tool {tool!r}")
      if tool == "invoke_subagent" and status == 3:
        launches.append(step)
      response = pb_message(pb_message(step, 147), 2)
      if tool == ANTIGRAVITY_ASK and status == 3 and pb_get(response, 22) is None and not pb_get(response, 24):
        # Says a finished ask_question call records neither a list of
        # answers (147.2.22) nor that it timed out (147.2.24): its
        # result, which sourcery does not read, may then hold the only
        # copy of the human's answers.
        raise ValueError("ask_question perfectum sine responsis")
    elif kind not in (ANTIGRAVITY_PLANNER, ANTIGRAVITY_NOTIFY) and kind not in ANTIGRAVITY_MACHINE and (
      kind not in ANTIGRAVITY_FORESEEN_STEPS
    ):
      raise ValueError(f"step type {kind}")
    if any(pb_get(pb_message(step, number), field) is not None
           for typed, number, field in ANTIGRAVITY_UNREAD_WORDS if typed == kind):
      raise ValueError(f"step {kind} words")
    start, end = pb_get(meta, 6), pb_get(meta, 7)
    if isinstance(start, bytes) and isinstance(end, bytes):
      pending += (antigravity_time(end) - antigravity_time(start)).total_seconds()
    # The human's answers to the agent's questions begin an exchange of
    # their own, as a prompt does, at the time the step completed (5.8).
    # In a conversation of no workspace they belong to no repo, as its
    # prompts do.
    if ballots and folder is not None:
      answered = antigravity_time(pb_get(meta, 8))
      holdings.add(("Antigravity", answered))
      messages.append(Message("user", answered, answer, ballots=ballots, active=pending))
      pending = 0.0
    if kind not in (ANTIGRAVITY_PLANNER, ANTIGRAVITY_NOTIFY):
      continue
    enum = pb_get(meta, 11)
    # The model label when the store's enum is not in the table:
    model = "" if enum is None else ANTIGRAVITY_MODELS.get(enum, f"unknown model {enum}")
    if kind == ANTIGRAVITY_PLANNER:
      payload, number, allowed = pb_message(step, 20), 1, ANTIGRAVITY_PLANNER_FIELDS
    else:
      payload, number, allowed = pb_message(step, 94), 2, ANTIGRAVITY_NOTIFY_FIELDS
    unknown = {n for n, _ in payload} - allowed
    if unknown:
      raise ValueError(f"step {kind} fields {sorted(unknown)}")
    text = pb_text(payload, number)
    if not text:
      continue  # thinking or tool calls only, or a step the application emptied
    when = antigravity_time(end) if isinstance(end, bytes) else created
    messages.append(Message("assistant", when, text, model, active=pending))
    pending = 0.0
  session_seen(session, holdings != set())
  exchanges = paired("Antigravity", session, messages, path, (pending, 0, 0))
  assert not (subagent and (exchanges or holdings)), path
  return exchanges, holdings


# ------------------------------------------------------------------- Codebuff

# Codebuff, a coding agent run in the terminal (first named Manicode), keeps
# each chat in a folder of its own, ~/.config/manicode/projects/NAME/chats/ID:
# NAME is the name of the directory Codebuff ran in, its last path segment
# alone (so two directories of one name share a folder), and ID the time
# the chat began, its colons written as hyphens. Beside chats/, a project's
# folder may hold Codebuff's file checkpoints (a bare git repository named
# by 64 hex digits) and the profile of a browser it drives; neither holds a
# transcript.
#
# A chat's folder holds Codebuff's debug log, log.jsonl, and one of two
# histories, in this file's jargon the "messages" history (Codebuff before
# 2025-11-19: messages.json, what it sent the model, the words typed among
# text it wrote itself) and the "blocks" history (after: chat-messages.json,
# what the chat showed, beside run-state.json). A log may stand alone, its
# history never written. From 2025-09 the log stamps each input as it is
# typed, which gives a messages history its prompts' times; before then
# nothing records them (see codebuff_after). A blocks history's log runs to
# hundreds of megabytes and is never read: the history records all a page
# shows.
#
# To drop Codebuff, delete this section, its loop in collect(), and the
# codebuff field of Roots with its variable. Rows already in ledgers stay
# and render, kept from the ledgers as claude.ai's are, since no store then
# holds them.
CODEBUFF_CHAT = re.compile(r"(\d{4}-\d\d-\d\dT)(\d\d)-(\d\d)-(\d\d\.\d{3}Z)")
CODEBUFF_BESIDE = frozenset({"chats", "_browser_profile"})
CODEBUFF_CHECKPOINTS = re.compile(r"[0-9a-f]{64}")
# Every tool a chat has called. A tool no chat has called may carry words
# for the human (a question, say), so it is refused, not passed; tools of
# MCP servers (SERVER__TOOL) pass, as server output.
CODEBUFF_TOOLS = frozenset({
  "add_subgoal", "browser_logs", "code_search", "create_plan", "end_turn", "glob", "list_directory",
  "parse_error", "propose_str_replace", "propose_write_file", "read_docs", "read_files", "read_subtree",
  "run_terminal_command", "set_messages", "set_output", "spawn_agents", "str_replace", "suggest_followups",
  "think_deeply", "update_subgoal", "web_search", "write_file", "write_todos",
})
CODEBUFF_MCP_TOOL = re.compile(r"[a-z0-9-]+__[a-z0-9_]+")
# The tools whose results report a change made to a file. (A best-of-n run's
# candidates are proposals, which change nothing.) A created file's change
# is its whole content; any other is a diff's hunks.
CODEBUFF_EDITS = frozenset({"str_replace", "write_file"})
CODEBUFF_CREATED = "Created new file"

# The messages history puts in the user role, beside the words typed, text
# Codebuff wrote: wrappers that open it,
CODEBUFF_WRAPPERS = (
  "<system>", "<system_instructions>", "<tool_result>", "<tool_results>", "<previous_assistant_message>",
  "<user_edits_since_last_chat>", "<subgoal>", "<terminal_command_result>",
)
# its standing instructions, after any knowledge files it sent along,
CODEBUFF_INSTRUCTIONS = re.compile(r"<system_instructions>.*</system_instructions>", re.DOTALL)
# and the openings of its other injections, a browser tool's result among
# them, which early versions sent as the human's.
CODEBUFF_INJECTIONS = (
  "Instructions for THIS turn (Follow ALL applicable points below):",
  "If the tool result above is of a terminal command succeeding",
  "Please summarize briefly the action taken, but do not call the think_deeply tool again",
  "\n\n## Tools\nUse the tools below to complete the user request",
  '{"success":',
)
# Words typed, as the history wraps them from 2025-06; before, they stand
# bare.
CODEBUFF_TYPED = re.compile(r"<user_message>(.*)</user_message>", re.DOTALL)
# The agent's words among those wrappers: a reply of an earlier turn, which
# Codebuff resent wrapped (in 2025-05 the whole conversation went in the
# user role); what had arrived of a reply the human cancelled; and
# Codebuff's own placeholder for history it truncated away, which stands
# where the replies it replaced stood, so the page says what the store says
# ("No response." would be false: there was one, Codebuff dropped it).
CODEBUFF_SAID = re.compile(
  r"<previous_assistant_message>(.*)</previous_assistant_message>"
  r"|<system><assistant_message>(.*)</assistant_message>\[RESPONSE_CANCELED_BY_USER\]</system>"
  r"|(<system>Previous message\(s\) omitted due to length</system>)",
  re.DOTALL,
)
# Tool calls in the agent's words, in each form Codebuff wrote them, cut from
# the reply as other agents' tool calls are.
CODEBUFF_CALLS = re.compile(
  r"<codebuff_tool_call>.*?</codebuff_tool_call>|<tool_call name=\"[^\"]*\">.*?</tool_call>"
  r"|<(add_subgoal|await_tool_results|browser_logs|code_search|create_plan|end_turn|read_files|research"
  r"|run_terminal_command|spawn_agents|str_replace|think_deeply|update_subgoal|write_file)>.*?</\1>",
  re.DOTALL,
)
CODEBUFF_MESSAGE_KEYS = (
  frozenset({"role", "content"}),
  frozenset({"tags", "keepDuringTruncation", "keepLastTags", "providerOptions", "timeToLive"}),
)
CODEBUFF_TAGS = frozenset({"USER_PROMPT", "INSTRUCTIONS_PROMPT"})
# The pieces a user message's content may be: words, and an image (only
# ever a screenshot a browser tool took).
CODEBUFF_PIECES = {
  "text": (frozenset({"type", "text"}), frozenset({"cache_control"})),
  "image": (frozenset({"type", "source"}), frozenset()),
}
# The label of the log record of an input as it is typed.
CODEBUFF_STAMP = "CLI auto-detect: Extracted image paths"

# The keys each message of a blocks history has, then those only some have.
CODEBUFF_PROMPT_KEYS = (frozenset({"id", "variant", "content", "timestamp"}), frozenset({"textAttachments", "validationErrors"}))
CODEBUFF_REPLY_KEYS = (
  frozenset({"id", "variant", "content", "blocks", "timestamp"}),
  frozenset({"completionTime", "credits", "isComplete", "metadata", "userError"}),
)
CODEBUFF_ATTACHMENT_KEYS = (frozenset({"id", "content"}), frozenset({"preview", "charCount"}))
CODEBUFF_QUESTION_KEYS = (frozenset({"question", "options", "multiSelect"}), frozenset({"header"}))
CODEBUFF_PROMPT_ID = re.compile(r"user-(\d+)")
CODEBUFF_REPLY_ID = re.compile(r"ai-(\d+)-[0-9a-f]+")
CODEBUFF_DIVIDER_ID = re.compile(r"divider-\d+")
CODEBUFF_COMPLETION = re.compile(r"(\d+)s|(\d+)m(?: (\d+)s)?")
# A reply's content: empty, its words being in its blocks, or Codebuff's
# notice of a failed run, which, like a reply's userError, is no word of
# the agent's and is not shown.
CODEBUFF_REPLY_CONTENT = re.compile(r"|\*\*Error:\*\* Agent run error: .*", re.DOTALL)
# The blocks a reply holds: words, reasoning (never shown), tool calls,
# subagents, the agent's questions, its plans. A subagent's own blocks are
# read only for the lines they changed.
CODEBUFF_BLOCKS = frozenset({"text", "tool", "agent", "ask-user", "plan"})
CODEBUFF_SUBAGENT_BLOCKS = frozenset({"text", "tool", "agent"})
CODEBUFF_TEXT_KINDS = frozenset({"text", "reasoning"})


def codebuff_keys(record: Any, keys: tuple[frozenset[str], frozenset[str]], what: str) -> None:
  """Refuse a record that lacks a key every such record has, or holds one
  no store has shown."""
  required, optional = keys
  if not (isinstance(record, dict) and required <= record.keys() <= required | optional):
    raise ValueError(f"{what} {sorted(record) if isinstance(record, dict) else type(record).__name__}")


def codebuff_match(pattern: re.Pattern[str], text: Any, what: str) -> re.Match[str]:
  found = pattern.fullmatch(text) if isinstance(text, str) else None
  if found is None:
    raise ValueError(f"{what} {text!r:.80}")
  return found


def codebuff_after(at: dt.datetime, count: int) -> dt.datetime:
  """The time given a human act the store records no time for: a prompt
  in a chat older than the log's stamps, or answers to the agent's
  questions. It is the last time the store records before the act, plus
  the act's place among such acts in microseconds, so the acts keep their
  order and each its own holding; the page, showing minutes, shows that
  recorded time."""
  return at + dt.timedelta(microseconds=count)


def codebuff_tool(name: Any) -> str:
  if not isinstance(name, str) or not (name in CODEBUFF_TOOLS or CODEBUFF_MCP_TOOL.fullmatch(name)):
    raise ValueError(f"tool {name!r}")
  return name


def codebuff_change_tally(created: bool, change: str) -> tuple[int, int]:
  """A created file's lines, every one added; otherwise a diff's hunks."""
  if created:
    return (len(change.splitlines()), 0)
  lines = change.split("\n")
  if not lines[0].startswith("@@"):
    raise ValueError(f"change {change!r:.80}")
  return diff_tally(lines)


def codebuff_edit_tally(output: Any) -> tuple[int, int]:
  """The lines a blocks-history edit changed, from its output: the file,
  a message, and the change, set out as an indented block. An edit that
  changed nothing says so instead."""
  if not isinstance(output, str):
    raise ValueError(f"edit output {output!r:.80}")
  if not output.startswith("file: "):
    if not output.endswith("No change to the file"):
      raise ValueError(f"edit output {output!r:.80}")
    return (0, 0)
  lines = output.split("\n")
  body = lines[lines.index("unifiedDiff: |") + 1:]
  if not all(line.startswith("    ") for line in body):
    raise ValueError(f"edit output {output!r:.80}")
  return codebuff_change_tally(lines[1] == f"message: {CODEBUFF_CREATED}", "\n".join(line[4:] for line in body))


def codebuff_block_tally(block: Mapping[str, Any]) -> tuple[int, int]:
  """The lines a block changed: an edit's, every edit of a subagent's
  (Codebuff's main agent hands most edits to subagents), or none."""
  match block["type"]:
    case "tool":
      name = codebuff_tool(block["toolName"])
      return codebuff_edit_tally(block["output"]) if name in CODEBUFF_EDITS else (0, 0)
    case "agent":
      added = deleted = 0
      for inner in block["blocks"]:
        if inner["type"] not in CODEBUFF_SUBAGENT_BLOCKS:
          raise ValueError(f"subagent block {inner['type']!r}")
        a, d = codebuff_block_tally(inner)
        added, deleted = added + a, deleted + d
      return (added, deleted)
    case _:
      return (0, 0)


def codebuff_answers(block: Mapping[str, Any]) -> tuple[str, tuple[Ballot, ...]] | None:
  """The human's answers to the agent's questions: the words typed, and a
  ballot for each question answered, its picked options those clicked
  (none for a typed answer). None when the human skipped the questions."""
  codebuff_keys(block, (frozenset({"type", "toolCallId", "questions"}), frozenset({"answers", "skipped"})), "questions")
  questions: list[tuple[str, tuple[str, ...]]] = []
  for question in block["questions"]:
    codebuff_keys(question, CODEBUFF_QUESTION_KEYS, "question")
    for option in question["options"]:
      codebuff_keys(option, (frozenset({"label", "description"}), frozenset()), "option")
    questions.append((question["question"], tuple(option["label"] for option in question["options"])))
  match block:
    case {"skipped": True} if "answers" not in block:
      return None
    case {"answers": list() as answers} if "skipped" not in block:
      pass
    case _:
      raise ValueError("questions neither answered nor skipped")
  typed: list[str] = []
  ballots: list[Ballot] = []
  for answer in answers:
    match answer:
      case {"questionIndex": int() as index, "selectedOption": str() as label} if len(answer) == 2:
        picked: tuple[str, ...] = (label,)
      case {"questionIndex": int() as index, "selectedOptions": list() as labels} if len(answer) == 2:
        picked = tuple(labels)
      case {"questionIndex": int() as index, "otherText": str() as words} if len(answer) == 2:
        picked = ()
        typed.append(words)
      case _:
        raise ValueError(f"answer {answer!r:.80}")
    question, options = questions[index]
    if not set(picked) <= set(options):
      raise ValueError(f"answer naming no option {picked!r:.80}")
    ballots.append(Ballot(question=question, options=options, picked=picked))
  return "\n\n".join(typed), tuple(ballots)


def codebuff_reply(message: Mapping[str, Any], prompted: dt.datetime, logged: str) -> list[Message]:
  """A blocks-history reply to the prompt sent at `prompted`, as messages:
  the agent's words, and, at each set of questions the human answered,
  the answers, which begin an exchange of their own. The reply's run
  records the model, in its run state's template of the main agent (a
  reply cut short has no run state; one from before 2025-12 has no
  templates, and takes the model its chat's log names, `logged`), and the
  run's span, the agent's work unless the run waited on the human."""
  codebuff_keys(message, CODEBUFF_REPLY_KEYS, "reply")
  codebuff_match(CODEBUFF_REPLY_CONTENT, message["content"], "reply content")
  began = parse_time(int(codebuff_match(CODEBUFF_REPLY_ID, message["id"], "reply id")[1]))
  model = logged
  if "metadata" in message:
    state = message["metadata"]["runState"]["sessionState"]
    templates = state["fileContext"]["agentTemplates"]
    model = templates[state["mainAgentState"]["agentType"]]["model"] if templates else logged
  blocks = message["blocks"]
  seconds = 0.0
  if "completionTime" in message and not any(block["type"] == "ask-user" for block in blocks):
    found = codebuff_match(CODEBUFF_COMPLETION, message["completionTime"], "completion time")
    seconds = float(int(found[1] or 0) + 60 * int(found[2] or 0) + int(found[3] or 0))
  messages: list[Message] = []
  words: list[str] = []
  added = deleted = 0
  at = prompted
  for block in blocks:
    kind = block["type"]
    if kind not in CODEBUFF_BLOCKS:
      raise ValueError(f"block {kind!r}")
    a, d = codebuff_block_tally(block)
    added, deleted = added + a, deleted + d
    match kind:
      case "text":
        if block["textType"] not in CODEBUFF_TEXT_KINDS:
          raise ValueError(f"text kind {block['textType']!r}")
        if block["textType"] == "text" and block["content"].strip():
          words.append(block["content"])
      case "plan":
        codebuff_keys(block, (frozenset({"type", "content"}), frozenset()), "plan")
        words.append(block["content"])
      case "ask-user":
        answers = codebuff_answers(block)
        if answers is not None:
          messages.append(Message("assistant", at, "\n\n".join(words), model, added=added, deleted=deleted))
          words, added, deleted = [], 0, 0
          at = codebuff_after(began, sum(m.role == "user" for m in messages) + 1)
          messages.append(Message("user", at, answers[0], ballots=answers[1]))
  messages.append(Message(
    "assistant", at + dt.timedelta(seconds=seconds), "\n\n".join(words), model,
    active=seconds, added=added, deleted=deleted,
  ))
  return messages


def codebuff_logged_model(log: Path) -> str:
  """The model a blocks chat's log names at every step its main agent
  took; "" when the steps name several (nothing says which reply used
  which) or none."""
  models: set[str] = set()
  for line in log.read_bytes().split(b"\n"):
    if b"main-agent" in line and b"Start agent " in line:
      record = json.loads(line)
      if record["msg"].startswith("Start agent ") and record["data"].get("agentId") == "main-agent":
        models.add(record["data"]["model"])
  return models.pop() if len(models) == 1 else ""


def codebuff_blocks(chat: Path, repo: Path) -> tuple[list[Exchange], set[Holding]] | None:
  """A chat's blocks history: its prompts, the replies (a reply the human
  stopped may be followed by a second, the agent summing up), and the
  human's answers to the agent's questions. None when its run state says
  Codebuff ran in another directory of the repo's name."""
  context = read_json(chat / "run-state.json")["sessionState"]["fileContext"]
  if not under_dir(context["projectRoot"], repo, chat):
    return None
  # Before 2025-12 a run state held no agent templates, so only the log
  # names the main agent's model; only then is the log opened.
  logged = "" if context["agentTemplates"] else codebuff_logged_model(chat / "log.jsonl")
  messages: list[Message] = []
  sent: dt.datetime | None = None  # when the last prompt was sent
  for message in read_json(chat / "chat-messages.json"):
    match message["variant"]:
      case "user":
        codebuff_keys(message, CODEBUFF_PROMPT_KEYS, "prompt")
        sent = parse_time(int(codebuff_match(CODEBUFF_PROMPT_ID, message["id"], "prompt id")[1]))
        # A long paste Codebuff kept apart, as a text attachment
        # (beside a preview and a count of its characters).
        pasted = []
        for attachment in message.get("textAttachments", []):
          codebuff_keys(attachment, CODEBUFF_ATTACHMENT_KEYS, "attachment")
          pasted.append(attachment["content"])
        messages.append(Message("user", sent, "\n\n".join(part for part in [message["content"], *pasted] if part)))
      case "ai" if message["id"].startswith("divider-"):
        # The marker shown where the chat's mode changed.
        codebuff_keys(message, CODEBUFF_REPLY_KEYS, "divider")
        codebuff_match(CODEBUFF_DIVIDER_ID, message["id"], "divider id")
        match message["content"], message["blocks"]:
          case "", [{"type": "mode-divider", "mode": str()} as divider] if len(divider) == 2:
            pass
          case _:
            raise ValueError(f"divider {message['blocks']!r:.80}")
      case "ai":
        if sent is None:
          raise ValueError("a reply to no prompt")
        messages.extend(codebuff_reply(message, sent, logged))
      case variant:
        raise ValueError(f"message {variant!r}")
  holdings = {("Codebuff", message.timestamp) for message in messages if message.role == "user"}
  return paired("Codebuff", chat.name, messages, chat), holdings


def codebuff_typed(text: str) -> str | None:
  """The words a messages-history text in the user role holds as typed,
  or None when Codebuff wrote it. A text that is no known injection is
  typed, as a prompt opening with markup may be."""
  found = CODEBUFF_TYPED.fullmatch(text)
  if found is not None:
    return found[1]
  if text.startswith(CODEBUFF_WRAPPERS + CODEBUFF_INJECTIONS) or CODEBUFF_INSTRUCTIONS.search(text):
    return None
  return text


def codebuff_said(text: str) -> str:
  """The agent's words a messages-history text in the user role holds,
  without its tool calls; "" when it holds none."""
  found = CODEBUFF_SAID.fullmatch(text)
  return CODEBUFF_CALLS.sub("", "".join(part for part in found.groups() if part)) if found else ""


def codebuff_stamps(log: Path) -> list[tuple[dt.datetime, str]] | None:
  """The inputs the log stamps as typed, in order, with their times; an
  empty input (Return on an empty line) types nothing. None when the log
  stamps no input, as Codebuff's logs did not before 2025-09."""
  label = json.dumps(CODEBUFF_STAMP).encode()
  stamps: list[tuple[dt.datetime, str]] = []
  stamping = False  # whether the log stamps inputs at all
  for line in log.read_bytes().split(b"\n"):
    if label not in line:
      continue
    record = json.loads(line)
    if record.get("data") != CODEBUFF_STAMP:
      continue  # a record quoting the label, which is no stamp
    match record["msg"]:
      case {"input": str() as words, "imagePaths": [], "count": 0} if len(record["msg"]) == 3:
        stamping = True
      case stamp:
        raise ValueError(f"stamp {stamp!r:.80}")
    if words:
      stamps.append((parse_time(record["timestamp"]), words))
  return stamps if stamping else None


def codebuff_history(chat: Path, repo: Path) -> tuple[list[Exchange], set[Holding]]:
  """A chat's messages history, or its log alone: the prompts and replies,
  each prompt at the time the log stamped it, or, in a chat whose log
  stamps none, at the time the chat began, in order (see codebuff_after).
  An input the log stamps that never reached the history is a prompt
  with no reply; a prompt in the history the log never stamped is a shape
  no store has shown. Such a chat records no directory, so its folder
  alone makes it the repo's, and `repo` goes unread."""
  source = chat / "messages.json"
  history: list[Any] = []
  if source.exists():
    record = read_json(source)
    codebuff_keys(record, (frozenset({"id", "messages", "updatedAt"}), frozenset()), "history")
    if record["id"] != chat.name:
      raise ValueError(f"history of {record['id']!r}")
    history = record["messages"]
  log = chat / "log.jsonl"
  stamped = codebuff_stamps(log) if log.exists() else None
  stamps = iter(stamped or [])
  start = codebuff_time(chat)
  messages: list[Message] = []
  added = deleted = 0  # lines changed since the last message
  at = start  # when the last prompt was typed

  def emit(role: str, when: dt.datetime, text: str) -> None:
    nonlocal added, deleted
    messages.append(Message(role, when, text, added=added, deleted=deleted))
    added = deleted = 0

  for message in history:
    codebuff_keys(message, CODEBUFF_MESSAGE_KEYS, "message")
    if not {*message.get("tags", []), *message.get("keepLastTags", [])} <= CODEBUFF_TAGS:
      raise ValueError(f"tags {message.get('tags')!r} {message.get('keepLastTags')!r}")
    match message["role"], message["content"]:
      case "tool", content:
        a, d = codebuff_result_tally(content)
        added, deleted = added + a, deleted + d
      case "assistant", str() as content:
        words = CODEBUFF_CALLS.sub("", content)
        if words.strip():
          emit("assistant", at, words)
      case "user", content:
        pieces = [{"type": "text", "text": content}] if isinstance(content, str) else content
        for piece in pieces:
          if piece["type"] not in CODEBUFF_PIECES:
            raise ValueError(f"piece {piece['type']!r}")
          codebuff_keys(piece, CODEBUFF_PIECES[piece["type"]], "piece")
        texts = [piece["text"] for piece in pieces if piece["type"] == "text"]
        typed = [words for words in map(codebuff_typed, texts) if words is not None]
        if typed and len(texts) < len(pieces):
          raise ValueError("an image beside typed words")
        for text in texts:
          said = codebuff_said(text)
          if said.strip():
            emit("assistant", at, said)
        for words in typed:
          if stamped is None:
            at = codebuff_after(start, sum(m.role == "user" for m in messages))
          else:
            for at, entered in stamps:
              if entered == words:
                break
              emit("user", at, entered)  # typed, but it never reached the history
            else:
              raise ValueError(f"a prompt no stamp names {words!r:.80}")
          emit("user", at, words)
      case role, _:
        raise ValueError(f"message {role!r}")
  for at, entered in stamps:
    emit("user", at, entered)
  holdings = {("Codebuff", message.timestamp) for message in messages if message.role == "user"}
  return paired("Codebuff", chat.name, messages, chat, (0.0, added, deleted)), holdings


def codebuff_result_tally(content: Any) -> tuple[int, int]:
  """The lines a messages-history tool result says it changed: only an
  edit's result kept whole says by how much."""
  codebuff_keys(content, (frozenset({"type", "toolCallId", "toolName", "output"}), frozenset()), "tool result")
  if content["type"] != "tool-result":
    raise ValueError(f"tool result {content['type']!r}")
  name = codebuff_tool(content["toolName"])
  added = deleted = 0
  for item in content["output"]:
    codebuff_keys(item, (frozenset({"type", "value"}), frozenset()), "tool output")
    if item["type"] != "json":
      raise ValueError(f"tool output {item['type']!r}")
    value = item["value"]
    if name in CODEBUFF_EDITS and isinstance(value, dict) and "unifiedDiff" in value:
      a, d = codebuff_change_tally(value["message"] == CODEBUFF_CREATED, value["unifiedDiff"])
      added, deleted = added + a, deleted + d
  return (added, deleted)


def codebuff_time(chat: Path) -> dt.datetime:
  """When the chat began, as its folder's name records it."""
  found = codebuff_match(CODEBUFF_CHAT, chat.name, "chat")
  return parse_time(f"{found[1]}{found[2]}:{found[3]}:{found[4]}")


# The files a chat's folder holds, by layout, and the reader of each.
CODEBUFF_LAYOUTS: dict[frozenset[str], Callable[[Path, Path], tuple[list[Exchange], set[Holding]] | None]] = {
  frozenset({"log.jsonl"}): codebuff_history,
  frozenset({"messages.json"}): codebuff_history,
  frozenset({"messages.json", "log.jsonl"}): codebuff_history,
  frozenset({"chat-messages.json", "run-state.json", "log.jsonl"}): codebuff_blocks,
}


def codebuff_chats(root: Path, repo: Path) -> list[Path]:
  """The chat folders Codebuff keeps under the repo's directory name. Any
  entry there that is neither a chat nor what Codebuff keeps beside its
  chats may hold a transcript, and is refused."""
  project = root / "projects" / repo.name
  if not project.is_dir():
    return []
  for entry in sorted(p for p in project.iterdir() if p.name not in STORE_LITTER):
    if not entry.is_dir() or not (entry.name in CODEBUFF_BESIDE or CODEBUFF_CHECKPOINTS.fullmatch(entry.name)):
      raise unread_file(entry, "Codebuff", "chats/")
  chats = project / "chats"
  if not chats.is_dir():
    return []
  found = sorted(p for p in chats.iterdir() if p.name not in STORE_LITTER)
  for chat in found:
    if not chat.is_dir() or CODEBUFF_CHAT.fullmatch(chat.name) is None:
      raise unread_file(chat, "Codebuff", "chats/YYYY-MM-DDTHH-MM-SS.mmmZ/")
  return found


def codebuff_exchanges(
  chat: Path, repo: Path, session_seen: Callable[[str, bool], None] = lambda session, held: None
) -> tuple[list[Exchange], set[Holding]]:
  """Every exchange a chat folder holds for the repo, with its holdings.
  `session_seen` hears of the chat when it is the repo's, with whether it
  holds any holding."""
  layout = frozenset(p.name for p in chat.iterdir() if p.name not in STORE_LITTER)
  read = CODEBUFF_LAYOUTS.get(layout)
  if read is None:
    raise unread_file(chat, "Codebuff", "messages.json, log.jsonl; chat-messages.json, run-state.json, log.jsonl")
  try:
    parsed = read(chat, repo)
  except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
    # Says a Codebuff chat has a shape this tool does not
    # understand (what, and the chat's folder) — the store's format
    # seems to have changed — and that nothing is exported until it can
    # be read.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Forma colloquii Codebuff ignota ({exc}): {chat}\n"
      "Forma repositi mutata videtur; nihil exportatur dum legi possit."
    ) from exc
  if parsed is None:
    return [], set()
  session_seen(chat.name, bool(parsed[1]))
  return parsed


def chronology(exchange: Exchange) -> tuple[dt.datetime, str, str, str]:
  """The page's order: by time, ties broken by provider, session, prompt."""
  return (exchange.timestamp, exchange.provider, exchange.session, exchange.prompt)


def weave(exchanges: Iterable[Exchange]) -> list[Exchange]:
  """Merge all providers into one chronology, collapsing exact duplicates
  (resumed or forked sessions replay identical records into new files)."""
  unique: dict[Exchange, Exchange] = {}
  for exchange in exchanges:
    identity = dataclasses.replace(exchange, session="", source=Path())
    unique.setdefault(identity, exchange)
  return sorted(unique.values(), key=chronology)


def require_dir(root: Path) -> bool:
  if not root.exists():
    return False
  if not root.is_dir():
    # Says a configured transcript root exists but is not a
    # directory.
    raise UserError(f"{LATIN_PREFIX}\n" f"Radix transcriptuum directorium non est: {root}")
  return True


def codex_session_dirs(root: Path) -> tuple[Path, ...]:
  if root.name in {"sessions", "archived_sessions"}:
    return (root,)
  return tuple(root / name for name in ("sessions", "archived_sessions"))


# Files a store's folders may hold that are no transcript: the metadata
# Finder leaves in any folder it shows.
STORE_LITTER = frozenset({".DS_Store"})

# The WakaTime plugin for Claude Code (github.com/wakatime/claude-code-wakatime,
# src/utils.ts) keeps its "state" for a session beside the transcript, named
# for it plus ".wakatime": only the time of its last heartbeat, as
# JSON.stringify({lastHeartbeatAt: Date.now() / 1000}, null, 2) writes it.
# Every version since 2026-01 writes it so.
WAKATIME_STATE = re.compile(rb'\{\n  "lastHeartbeatAt": [0-9]+(\.[0-9]+)?\n\}')


def wakatime_state(path: Path) -> bool:
  """Whether a file in the Claude Code store is the WakaTime plugin's
  state for a session, which holds no transcript."""
  return path.name.endswith(".jsonl.wakatime") and WAKATIME_STATE.fullmatch(path.read_bytes()) is not None


# The compaction requests Claude Code may log, SHA-256 of the full UTF-8
# text. The model call logs of Claude Code 2.1.345 to 2.1.351 show seven,
# each assembled from the binary's own strings: a base request (b7ec...)
# and three optional parts. One is a notice that the system requested the
# summary, with the parenthesis saying where in the message the request
# starts (8c10..., 2.1.345) or without it (e22a..., 2.1.346). The other two
# are passages on an earlier summary, first seen, with the notice without
# its parenthesis, in sourcery's own second compaction under 2.1.347
# (061c...). The notice's body comes in two wordings, and each binary from
# 2.1.347 to 2.1.352 holds both. The second drops a sentence and says that
# any "Additional Instructions" in the request still apply, first seen,
# with the parenthesis and both passages, in crashla's second compaction
# under 2.1.351 (b195...). Every combination of these pieces passes, twenty
# in all (dreeves, 2026-12-14: "ok" to checking the request piece by
# piece), so a request no store shows passes too when it is one of them.
# Each is the base with the passages inserted at its characters 1856 (749
# characters) and 5201 (141) and the notice at 2428 (619 with its
# parenthesis and 536 without in the first wording, 551 and 468 in the
# second); diff a log's requests to recover the pieces. The harness can
# append additional instructions, so neither the user record's flags nor a
# prefix establishes who wrote its words.
CLAUDE_COMPACT_PROMPTS = frozenset({
  "b7ecf2682becae542a4b7201fa755ffdee7743478a1dfaff954d507287e9ea04",
  "e183109ba15f3a730dc6a225ab2717fcd785b3f75361254559e5b59b6f11d38e",
  "8c10e99181407687c855536627a64c1ebdb470767644992a77a64203e14d6d4b",
  "9b927faf3da3beb7c2ae74370abaa687d77c596006e4733c4f47b6c21a150837",
  "e22ab50b7b979a29bee314179cdd412ab232d2f288ec862c935df2e6f1eea937",
  "a2c16faab458b441b6e296c80ebb069137b25062921cb6d91b001d7374f8e3b1",
  "9ad193ed4ba03dfc086d6bde4fc1349bd4dc562fc7d313566c1adc1205560c66",
  "948d8ad46f26589b65cefe0161e200b776d7dfb9e3d940cddaa214d87d9bbd1a",
  "d07df32ae49a03f05159375847413b12ca53a87fa6425e118ea10a035b86f082",
  "aea13164397b728174b0bf16e48aa2f89f86efa96505e608972ca957aa500af0",
  "2e2656822adc9254273b1501b182507a0fd0f74068b9d43c95bc41f520d08bf9",
  "061c15484873ccd3203dd0ceda34ea7e88ea1a19bb9c00e3402d4a74c1e1f4fe",
  "9db22486986ce97cd82cb71176a48509767d92189d4eaebb73cb8c16815b0953",
  "596aed759373823e88f02aeca3aea87c2c9165d7698517ef23426d6b199b6a64",
  "5f708ed88ef827c186be46732e4aa26d54837c1661b7520e59b08a48867d9bd0",
  "b195450592508d5ed0b45faa40b13b135bc3f5610c408045affc6710294b24ed",
  "5cbb1bbec78fdcfdac5579a52631fc4fb801187d60e5e6907f5cce85480f9d42",
  "e663b497809ea03b8784ed413dee9666ae9353bd310c18f7dd84ef1e1c45efc3",
  "32b7a236bf67e9f82ccb117e87bf8040531c4ab08f46586f360d6fc8a3d8d0d4",
  "db1043474a91e9ec1bfb3df419ec6a68c694e85d71e8e085191ae25dd7dbcf80",
})

# The efforts a compaction call can carry. A call runs at its session's
# effort, and Claude Code's session transcripts show max, xhigh, high and
# medium. The 2.1.346 binary refuses any effort but those and low ("effort
# must be one of low, medium, high, xhigh, max"). None holds words.
CLAUDE_EFFORTS = frozenset({"low", "medium", "high", "xhigh", "max"})
# The entry points a compaction may copy from its session, each an app a
# person types into: the VS Code extension and the desktop app, the two
# the stores show on session rows (2026-12-16), and the terminal (`cli`: by
# the cli.js of Claude Code 2.0.0, whose code can be read, a session not
# in print mode whose output is a terminal). None holds words. Claude
# Code 2.1.348 names 26 more in its table of entry points (find it by
# searching extension.js for `ccrHostExempt`), and a host can set any text
# through CLAUDE_CODE_ENTRYPOINT. Those stay refused: some are how a
# program starts Claude Code (print mode, its SDKs, the GitHub action, a
# benchmark, scheduled triggers), the rest are not traced, and sourcery
# tells whose words a prompt is by each row's origin, never by its
# session's entry point.
CLAUDE_ENTRYPOINTS = ("claude-vscode", "claude-desktop", "cli")
# The slug Claude Code gives a session, naming its plan file
# (plans/<slug>.md), which the rows of its transcript and of its
# compaction log carry: three words, or three words, "-of-" and a
# session's ID. Every row's slug in the stores has one of these forms
# (2026-12-18), save four of seven words, all written by 2.1.231, and its
# three words come one from each of three fixed lists, in order, which
# the extension.js of Claude Code's VS Code extension holds (2.1.351).
# There qNe draws three new words from them when a session is forked, and
# Grn keeps the "-of-" ending and ID of the slug forked, so a fork's slug
# may name another session; every such ID in the stores is the session's
# own. Neither form holds a word a person typed.
CLAUDE_SLUG = re.compile(r"[a-z]+-[a-z]+-[a-z]+(?:-of-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})?")


def claude_compaction_calls(path: Path, repo: Path) -> bool:
  """Whether path is a Claude compaction log, which holds no prompt. A
  log of unknown form is refused where it may belong to repo, as a
  transcript's record of unknown type is, and passed over where every
  row places it in another repo."""
  try:
    return claude_compaction_form(path)
  except UserError:
    if claude_compaction_elsewhere(path, repo):
      return True
    raise


def claude_compaction_elsewhere(path: Path, repo: Path) -> bool:
  """Whether the compaction log at path belongs to other repos alone: it
  holds a row, and every row is a JSON object naming a working directory,
  none of them under repo. A row naming none cannot be placed, so the log
  may be the repo's."""
  places = []
  try:
    with path.open("rb") as stream:
      for line in stream:
        match json.loads(line.decode("utf-8"), object_pairs_hook=unique_keys):
          case {"cwd": str() as place} if place:
            places.append(place)
          case _:
            return False
  except OSError as exc:
    raise unopened(path, exc) from exc
  except ValueError:
    return False
  return places != [] and not any(under_dir(place, repo, path) for place in places)


def claude_compaction_form(path: Path) -> bool:
  """Each compaction appends three sidechain records: request metadata,
  the harness's exact compaction prompt and response accounting."""
  if path.parts[-3:] != ("subagents", "model-calls", "calls.jsonl.record"):
    return False

  # Fields that hold no words take any value the 2.1.347 binary names for
  # them (survey of 2026-12-16): its build kinds, the API's service tiers
  # and speeds, any region, its two kinds of iteration, and the two shapes
  # it writes usage in, the second ending after fallback_credit.
  # An answered call keeps the one stop reason the stores show: the
  # 2.1.348 binary follows a summary cut off at the output limit with up
  # to three requests asking again, whose rows no store shows. An aborted
  # call logs only its request ID and the two flags, as one of etherpad's
  # did 38 seconds after its request, the session compacting again 80
  # seconds later (2026-12-17, Claude Code 2.1.347).
  common = dict(isSidechain=True, agentId="model-calls", sessionId=path.parents[2].name, timestamp=str,
                uuid=str, userType=("external", "ant"), entrypoint=CLAUDE_ENTRYPOINTS, cwd=str, version=str,
                gitBranch=str)
  tokens = dict(input_tokens=int, output_tokens=int, cache_read_input_tokens=int, cache_creation_input_tokens=int)
  cache = {"ephemeral_5m_input_tokens": int, "ephemeral_1h_input_tokens": int}
  iteration = dict(**tokens, cache_creation=cache, type=("message", "compaction"), model=(None, str))
  short = dict(**tokens, output_tokens_details={"thinking_tokens": int},
               server_tool_use={"web_search_requests": int, "web_fetch_requests": int}, iterations=ListOf(iteration, 1),
               fallback_credit=None)
  usage = dict(short, cache_creation=cache, service_tier=("standard", "priority", "batch"), inference_geo=str,
               speed=("standard", "fast"))
  came = dict(requestId=str, isAborted=False, isAnswered=True, stop_reason="end_turn", usage=(usage, short))
  aborted = dict(requestId=str, isAborted=True, isAnswered=False)
  # A subagent's compaction, logged in its session's file, names the
  # subagent in the run it summarizes, and may ask for thinking shown
  # otherwise; the binary names these four displays, and thinking with a
  # token budget. The runs summarized, any number, come before the
  # request's own.
  summarized = {"first": str, "last": str, "count": int}
  displays = ("updates", "omitted", "summarized", "highlights")
  sent = {
    "model": str, "max_tokens": int,
    "thinking": ({"type": "adaptive", "display": displays},
                 {"type": ("adaptive", "enabled"), "display": displays, "budget_tokens": int}),
    "output_config": {"effort": str}, "betas": ListOf(str), "turns": [{"role": "user", "uuid": str}],
    "from": {"runs": list, "edited": []},
    "digest": str,
  }
  shapes = [
    dict(type="attachment", attachment=dict(type="model_call", source="compact", sent=sent)),
    dict(type="user", isMeta=True, promptId=str, message=dict(role="user", content=str)),
    dict(type="attachment", attachment=dict(type="model_call", source="compact", came=(came, aborted))),
  ]
  # A row's data-flow marks (see CLAUDE_RECORDS): dataFlowOn, true or
  # false, and on the prompt row isUntagged, true. Every row in the
  # stores held its marks until, on 2026-12-17 (UTC), each session
  # written since stopped writing them, under 2.1.347 and 2.1.348 alike.
  # They hold no words, so each row may hold its own marks or none.
  marks = [dict(dataFlowOn=bool), dict(dataFlowOn=bool, isUntagged=True), dict(dataFlowOn=bool)]
  # A call is a chain of its three rows: the request starts it with no
  # parent, and each later row names the row before it. Two compactions
  # running at once interleave their rows, as two subagents' did in
  # sourcery's own session (2026-12-16), so a row joins the call whose
  # last row it names. The IDs in calls still open are distinct, so no row
  # can take over another call's place. A call may lack its response,
  # because it is still running or because it never ended, which nothing
  # here tells apart: in the stores an answered call's response holds a
  # request ID, two flags, a stop reason and token counts, an aborted
  # call's only the ID and the flags, and the reply the binary can add to
  # it (`came.content`) is the model's and stays refused. No call
  # may lack its prompt, which could hold words a person typed; in the
  # stores Claude Code writes the prompt within 22 ms of the request and
  # the response 51 to 110 seconds later (52 calls, 2026-12-17). Every row
  # present is checked, and a line that lacks its line break or is no JSON
  # is refused, even a last one still being written. The file must hold a
  # row, and line numbers are absolute.
  calls = {}  # the ID of the last row of each call still open: that call
  live = set()  # the IDs of the rows of calls still open
  number = 0
  try:
    with path.open("rb") as stream:
      for number, line in enumerate(stream, 1):
        row = json.loads(line.decode("utf-8"), object_pairs_hook=unique_keys)
        match row:
          case {"parentUuid": None}:
            call = dict(header=dict(common, parentUuid=None), ids=[], first=number)
          case {"parentUuid": str() as parent} if parent in calls:
            call = calls.pop(parent)
          case _:
            raise ValueError
        header = call["header"]
        part = len(call["ids"]) + 1
        # A call's rows may all carry the session's slug (CLAUDE_SLUG).
        # Any other slug stays outside the exact shape.
        match part, row:
          case 1, {"slug": str() as slug} if CLAUDE_SLUG.fullmatch(slug):
            header["slug"] = slug
        shape = header | shapes[part - 1]
        if (not line.endswith(b"\n") or not matches_json(row, (shape, shape | marks[part - 1]))
            or not row["uuid"] or row["uuid"] in live):
          raise ValueError
        # A session can span an upgrade. Each call belongs to one release,
        # 2.1.345 or later.
        release = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)", row["version"])
        if not release or tuple(map(int, release.groups())) < (2, 1, 345):
          raise ValueError
        if part == 1:
          call["version"] = row["version"]
          request = row["attachment"]["sent"]
          runs = request["from"]["runs"]
          if not (len(runs) >= 2 and all(matches_json(r, (summarized, dict(summarized, agentId=str))) for r in runs[:-1])
                  and matches_json(runs[-1], {"first": str, "last": str, "count": 1, "agentId": "model-calls"})
                  and request["output_config"]["effort"] in CLAUDE_EFFORTS
                  and runs[-1]["first"] and runs[-1]["first"] == request["turns"][0]["uuid"] == runs[-1]["last"]):
            raise ValueError
        if row["version"] != call["version"]:
          # Says the Claude Code versions in one compaction call disagree.
          raise UserError(
            f"{LATIN_PREFIX}\n"
            f"Versiones Claude Code in uno compendio dissentiunt:\n{path}:{call['first']}\n{path}:{number}"
          )
        if part == 2 and hashlib.sha256(row["message"]["content"].encode()).hexdigest() not in CLAUDE_COMPACT_PROMPTS:
          raise ValueError
        header["parentUuid"] = row["uuid"]
        call["ids"].append(row["uuid"])
        live.add(row["uuid"])
        calls[row["uuid"]] = call
        if part == len(shapes):
          del calls[row["uuid"]]
          live.difference_update(call["ids"])
      # Cite the row to come when the file holds none or a call lacks its prompt.
      if number == 0 or any(len(call["ids"]) < 2 for call in calls.values()):
        number += 1
        raise ValueError
  except OSError as exc:
    raise unopened(path, exc) from exc
  except ValueError as exc:
    # Says this Claude Code compaction record has an unknown form.
    raise UserError(f"{LATIN_PREFIX}\n" f"Forma recordi compendii Claude Code ignota: {path}:{number}") from exc
  return True


def unread_file(path: Path, agent: str, forms: str) -> UserError:
  """The refusal of a file in an agent's transcript store that is in none
  of the forms sourcery reads there. Codex began compressing its rollouts,
  and the compressed ones went unread in silence; a file in another form
  may be a transcript too."""
  # Says this file in the named agent's transcript store is in a
  # form sourcery does not read (it reads only the forms named there),
  # though it may hold a transcript: if it does, sourcery needs updating;
  # if not, move it out of the transcript store; then rerun. Nothing
  # written.
  return UserError(
    f"{LATIN_PREFIX}\n"
    f"Fasciculus in reposito transcriptorum {agent} formam habet quam sourcery non legit "
    f"(legit tantum {forms}):\n{path}\n"
    "Si transcriptum tenet, sourcery renovandum est; sin minus, eum e reposito "
    "transcriptorum alio move. Deinde iterum curre.\nNihil scriptum est."
  )


# ------------------------------------------------------------------- readings

# Jargon. A "reading" is everything one Claude Code or Codex transcript
# gives a run, in JSON-ready form: the exchanges and holdings its reader
# returned, the sessions the reader registered (collect's session_file) and
# reported (session_seen), and every "path question" the reader put to
# under_dir, each with the answer it got. Nothing else goes into one: a
# reader reaches the world outside its transcript only through under_dir
# (test_readers_reach_the_outside_only_through_under_dir holds both readers
# to that). A file's "stamp" is its size and the times of its last change,
# taken before the file is read. A page's "cache" is its readings, saved
# from run to run in a file of its own (see cache_path).
#
# A saved reading is reused only while its file's stamp is what it was and
# every path question still gets the answer it got. Any other transcript is
# read anew, by the reader that read it before there was a cache, and one
# that is refused leaves no reading: so a run reads with a cache what it
# reads without one, and refuses what it refuses. Two rules guard that claim
# against what it takes for granted:
# - A file is "settled" once SETTLE_NS have passed since its last change. A
#   reading is saved only of a settled file, so that where a filesystem's
#   clock ticks coarsely, a change made in the tick the file was read in
#   cannot hide behind an unchanged stamp (git's rule for the same hazard).
# - Each run "audits" the saved readings in one of AUDIT_CYCLE "slots": it
#   reads their transcripts anew although their readings could be reused,
#   and refuses if a reading disagrees with its transcript. Every reading
#   is thus audited once in AUDIT_CYCLE runs, and one that depends on
#   something nobody listed shows itself instead of misinforming a page for
#   good.
SETTLE_NS = 2_000_000_000
AUDIT_CYCLE = 100
# The variable naming the folder caches are kept in, when it is not
# ~/.cache/sourcery.
CACHE_ROOT = "AI_CHAT_CACHE_ROOT"


@dataclasses.dataclass(frozen=True)
class Cache:
  """A page's cache as one run finds it: its file, the readings it holds
  by transcript path, and the audit slot this run checks."""

  path: Path
  readings: Mapping[str, Any]
  turn: int


NO_CACHE = Cache(Path(), {}, 0)


def clock() -> int:
  """Now, in nanoseconds since the epoch: the one clock sourcery reads,
  and the seam quals replace."""
  return time.time_ns()


def stamp_of(path: Path) -> list[int]:
  """path's stamp (see "reading"): its size, then the time its content
  last changed and the time anything about it last did, which no ordinary
  tool can set back. A file that is gone, as a rollout Codex compressed
  mid-run is, is refused as one that cannot be opened."""
  try:
    status = path.stat()
  except OSError as exc:
    raise unopened(path, exc) from exc
  return [status.st_size, status.st_mtime_ns, status.st_ctime_ns]


def audit_slot(path: Path) -> int:
  """The slot the reading of the transcript at path is audited in (see
  "reading"): the same from run to run."""
  return int.from_bytes(hashlib.sha256(str(path).encode("utf-8")).digest()[:8], "big") % AUDIT_CYCLE


def read_anew(
  path: Path,
  read: Callable[
    [Callable[[str, Path, int, Any], None], Callable[[str, bool, bool], None], Callable[[str, bool], None]],
    tuple[list[Exchange], set[Holding]],
  ],
  session_file: Callable[[str, Path, int, Any], None],
  session_seen: Callable[[str, bool, bool], None],
) -> dict[str, Any]:
  """The reading of the transcript at path, its stamp aside, as `read`
  reads it now. `read` is given what a reader reports through: collect's
  session_file and session_seen, which hear each call as it comes, as with
  no cache, and the collector of path questions."""
  queried: dict[str, bool] = {}
  registered: dict[str, tuple[int, Any]] = {}
  seen: list[tuple[str, bool, bool]] = []

  def file(session: str, where: Path, line_number: int, timestamp: Any) -> None:
    # Only a session's first registration from a file can be refused (see
    # collect's session_file), so it is all a reading keeps.
    registered.setdefault(session, (line_number, timestamp))
    session_file(session, where, line_number, timestamp)

  def report(session: str, held: bool, stray: bool) -> None:
    seen.append((session, held, stray))
    session_seen(session, held, stray)

  exchanges, holdings = read(file, report, queried.__setitem__)
  # Through JSON and back, so that a reading read anew equals itself as a
  # cache file gives it back. A reader reports its sessions from a set, in
  # no fixed order, so they are kept sorted.
  reading = json.loads(json.dumps({
    "queried": queried,
    "registered": [[session, *first] for session, first in registered.items()],
    "seen": sorted(seen),
    "exchanges": [freeze(exchange) for exchange in exchanges],
    "holdings": sorted([provider, at.isoformat()] for provider, at in holdings),
  }))
  assert held(path, reading) == (exchanges, holdings), path
  return reading


def held(path: Path, reading: Mapping[str, Any]) -> tuple[list[Exchange], set[Holding]]:
  """The exchanges and holdings a reading of the transcript at path
  holds."""
  return (
    [thaw(frozen, path) for frozen in reading["exchanges"]],
    {(provider, parse_time(at)) for provider, at in reading["holdings"]},
  )


def cache_path(env: Mapping[str, str], output: Path) -> Path:
  """The file output's cache is kept in: one a page, named for a digest of
  the page's path, in a folder of the runner's own outside every repo. A
  cache holds the paths of every project with transcripts on the machine,
  so nothing may be able to commit or publish it along with a page."""
  roots = env_paths(env, CACHE_ROOT, (Path.home() / ".cache" / "sourcery",))
  if len(roots) != 1:
    # Says this environment variable names more than one folder,
    # and to give it exactly one.
    raise UserError(f"{LATIN_PREFIX}\n" f"Variabilis {CACHE_ROOT} plus quam unum directorium nominat. Unum da.")
  return roots[0] / f"{hashlib.sha256(str(output.resolve()).encode('utf-8')).hexdigest()}.json"


def cache_key(repo: Path) -> str:
  """What a cache's readings were made by and for: this script, byte for
  byte, the Python running it, and the repo. Readings saved under any
  other key are not read."""
  return f"{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()} {sys.version} {repo}"


def read_cache(path: Path, key: str) -> tuple[Mapping[str, Any], int]:
  """The readings the cache file at path holds and the number of runs that
  have saved into it: none and 0 when there is no file yet, or when it was
  saved under another key."""
  try:
    text = path.read_text(encoding="utf-8")
  except FileNotFoundError:
    return {}, 0
  try:
    saved = json.loads(text)
    sound = isinstance(saved["key"], str) and isinstance(saved["runs"], int) and isinstance(saved["readings"], dict)
  except (ValueError, KeyError, TypeError):
    sound = False
  if not sound:
    # Says this page's cache of transcript readings (the file named)
    # is not in the form sourcery writes: to delete it and rerun, which
    # reads every transcript anew. Nothing written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Thesaurus lectionum formam non habet quam sourcery scribit: {path}\n"
      "Dele eum, deinde iterum curre: omnia transcripta denuo legentur.\nNihil scriptum est."
    )
  return (saved["readings"], saved["runs"]) if saved["key"] == key else ({}, 0)


def collect(
  repo: Path, roots: Roots,
  seen: Callable[[str, str, Path, bool, bool], None] = lambda provider, session, path, held, stray: None,
  cache: Cache = NO_CACHE, keep: Callable[[Path, dict[str, Any]], None] = lambda path, reading: None,
) -> tuple[list[Exchange], set[Holding]]:
  """Every exchange the stores hold for the repo, unwoven, with the
  holdings: every prompt record they still hold, kept or dropped. `seen`
  hears of every session the stores hold for the repo, with its agent and
  file, whether it holds any holding, and whether it is a stray (see
  check_strays). `cache` holds the readings that
  may be reused, and `keep` hears every reading worth saving (see
  "reading")."""
  exchanges: list[Exchange] = []
  holdings: set[Holding] = set()

  def gather(parsed: tuple[list[Exchange], set[Holding]]) -> None:
    exchanges.extend(parsed[0])
    holdings.update(parsed[1])

  # One Claude Code session's records can lie in two files: a cloud
  # workspace that restarted continued its session in a second file under
  # another project directory. claude_exchanges keeps a session's state
  # within one file, so read apart the second file's redelivered prompts
  # look new and its replies to the first file's last prompt are lost.
  # Such a session is refused, for every repo alike. `session_files` maps
  # each session to the file, line, and timestamp of its first record.
  session_files: dict[str, tuple[Path, int, Any]] = {}

  def session_file(session: str, path: Path, line_number: int, timestamp: Any) -> None:
    first_path, first_line, first_timestamp = session_files.setdefault(
      session, (path, line_number, timestamp)
    )
    # Files are compared, not paths: one file reached by two paths (a
    # root listed beside a symlink to it, a transcript symlinked or hard
    # linked into another project directory) is read twice, which weave
    # collapses, and is no split session.
    if not first_path.samefile(path):
      # Says one session's records lie in two transcript files,
      # citing the session's first record in each with that record's
      # timestamp as the record holds it, so the file the session
      # begins in can be told; to merge the two files into one, the
      # file the session begins in first, or, when one file is a copy
      # of the other, to delete the copy instead of merging; then to
      # rerun.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Sessio {session} in duobus fasciculis est:\n"
        f"  {first_path}:{first_line} ({first_timestamp})\n  {path}:{line_number} ({timestamp})\n"
        "Coniunge eos in unum fasciculum, prius eum in quo sessio incipit; "
        "si alter alterius exemplar est, exemplar dele, noli coniungere. Deinde iterum curre."
      )

  def consult(
    path: Path,
    read: Callable[..., tuple[list[Exchange], set[Holding]]],
    session_file: Callable[[str, Path, int, Any], None],
    session_seen: Callable[[str, bool, bool], None],
  ) -> None:
    """Gather what the transcript at path holds, from its reading: the
    saved one while it may be reused and this run does not audit it, else
    one read anew (see "reading")."""
    looked = clock()
    stamp = stamp_of(path)
    saved = cache.readings.get(str(path))
    reusable = (
      saved is not None
      and saved["stamp"] == stamp
      and all(under_dir(value, repo, path) == answer for value, answer in saved["queried"].items())
    )
    if reusable and audit_slot(path) != cache.turn:
      reading = saved
      for session, line_number, timestamp in reading["registered"]:
        session_file(session, path, line_number, timestamp)
      for session, was_held, stray in reading["seen"]:
        session_seen(session, was_held, stray)
    else:
      reading = {"stamp": stamp, **read_anew(path, read, session_file, session_seen)}
      if reusable and stamp_of(path) == stamp and reading != saved:
        # Says a saved reading of this transcript disagrees with
        # what the transcript reads as now, though the file's size and
        # times are what they were when the reading was saved: the cache
        # (its file named) has a flaw, and pages made from it may be
        # wrong; to delete the cache file and rerun, which reads every
        # transcript anew, and to report this.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Lectio servata a transcripto suo dissentit, quamquam fasciculus mutatus non videtur: {path}\n"
          f"Thesaurus lectionum vitium habet: {cache.path}\n"
          "Dele thesaurum, deinde iterum curre: omnia transcripta denuo legentur. Paginae ex eo factae "
          "falsae esse possunt; rem refer."
        )
    if looked - max(stamp[1:]) >= SETTLE_NS:
      keep(path, reading)
    gather(held(path, reading))

  # Claude Code keeps its transcripts as .jsonl files among other files
  # of every kind (workflow artifacts, memory notes); one named past
  # ".jsonl" (compressed, say) is a transcript sourcery would not read,
  # unless it is the WakaTime plugin's state or Claude's compaction log.
  for root in roots.claude:
    if require_dir(root):
      for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if ".jsonl." in path.name and not (wakatime_state(path) or claude_compaction_calls(path, repo)):
          raise unread_file(path, "Claude Code", ".jsonl")
        if path.suffix == ".jsonl":
          consult(
            path,
            lambda file, report, queried: claude_exchanges(path, repo, file, report, queried),
            session_file,
            lambda session, held, stray: seen("Claude Code", session, path, held, stray),
          )
  for root in roots.codex:
    if require_dir(root):
      for directory in codex_session_dirs(root):
        if directory.is_dir():
          for path in sorted(p for p in directory.rglob("*") if p.is_file() and p.name not in STORE_LITTER):
            if not path.name.endswith((".jsonl", ".jsonl.zst")):
              raise unread_file(path, "Codex", ".jsonl, .jsonl.zst")
            consult(
              path,
              lambda file, report, queried: codex_exchanges(path, repo, report, queried),
              lambda session, where, line_number, timestamp: None,
              lambda session, held, stray: seen("Codex", session, path, held, stray),
            )
  # A Copilot Chat session is no stray (see check_strays): it is the chat
  # of the VS Code window whose folder places it.
  for root in roots.vscode:
    storage_root = root / "workspaceStorage"
    if not require_dir(root) or not storage_root.is_dir():
      continue
    for storage in sorted(p for p in storage_root.iterdir() if p.is_dir()):
      session_dir = storage / "chatSessions"
      if not session_dir.is_dir():
        continue
      workspace = workspace_roots(storage)
      for path in sorted(p for p in session_dir.iterdir() if p.name not in STORE_LITTER):
        if not (path.is_file() and path.suffix in {".json", ".jsonl"}):
          raise unread_file(path, "Copilot Chat", ".json, .jsonl")
        gather(vscode_exchanges(
          path, workspace, repo, lambda session, held: seen("Copilot Chat", session, path, held, False)
        ))
  for root in roots.antigravity:
    conversations = root / "conversations"
    if not require_dir(root) or not conversations.is_dir():
      continue
    for path in sorted(p for p in conversations.iterdir() if p.name not in STORE_LITTER):
      # SQLite WAL sidecars beside an existing .db conversation.
      if path.is_file() and path.suffix in {".db-wal", ".db-shm"} and path.with_suffix(".db").is_file():
        continue
      if not (path.is_file() and path.suffix in {".pb", ".db"}):
        raise unread_file(path, "Antigravity", ".pb, .db")
      key = antigravity_key() if path.suffix == ".pb" else None
      gather(antigravity_exchanges(
        path, repo, key,
        lambda session, held: seen("Antigravity", session, path, held, path.suffix not in ANTIGRAVITY_FOLDER_SUFFIXES),
      ))
  # Codebuff keeps a project's chats under the name of the directory it ran
  # in, so only the folder of the repo's name is opened. A chat is no stray
  # (see check_strays): Codebuff runs in a terminal, in the shell's
  # directory.
  for root in roots.codebuff:
    if require_dir(root):
      for chat in codebuff_chats(root, repo):
        gather(codebuff_exchanges(chat, repo, lambda session, held: seen("Codebuff", session, chat, held, False)))
  return exchanges, holdings


# --------------------------------------------------------------------- humans

# A "login" names a human: the GitHub account sourcery credits each prompt
# to, and names each human's ledger by. It is the login the gh command-line
# tool saved when the human signed in, lowercased: GitHub ignores case in
# logins, and so do macOS file names, so a human's ledger must have one file
# name whatever capitals they registered with. A GitHub login is letters,
# digits, and single hyphens, 1 to 39 characters, no hyphen at either end.
GITHUB_LOGIN = re.compile(r"(?=.{1,39}\Z)[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
# gh's saved login for github.com, read from its own configuration: no
# network, unlike asking the GitHub API who is signed in.
GH_USER = ("gh", "config", "get", "user", "-h", "github.com")


def gh_user() -> subprocess.CompletedProcess[str]:
  """The one call sourcery makes to gh, and the seam quals replace: they
  never call the real gh."""
  return subprocess.run(GH_USER, capture_output=True, encoding="utf-8", errors="replace", check=False)


def login_error(found: str) -> UserError:
  # Says the GitHub login the gh command-line tool saved could not
  # be read, naming the command asked and what came back instead, and to
  # run "gh auth login", then rerun.
  return UserError(
    f"{LATIN_PREFIX}\n"
    f"Nomen GitHub a gh servatum legi non potest: {' '.join(GH_USER)}\n{found}\n"
    "Curre 'gh auth login', deinde iterum curre."
  )


def github_login() -> str:
  """The runner's login. gh missing, failing (as when no one is signed
  in), or printing anything but one GitHub login is refused."""
  try:
    done = gh_user()
  except OSError as exc:  # gh not installed, or not runnable
    raise login_error(str(exc)) from exc
  login = done.stdout.removesuffix("\n")
  if done.returncode != 0 or not GITHUB_LOGIN.fullmatch(login):
    raise login_error(f"exit {done.returncode}, stdout {done.stdout!r}, stderr {done.stderr!r}")
  return login.lower()


# A "display name" is what the page calls a human: the name this table
# gives their login, or else the login itself. The table is an expedient
# stand-in, approved by the human, for names humans would choose themselves.
DISPLAY_NAMES = {"dreeves": "dreev", "mister-person": "logan"}


def display_name(login: str) -> str:
  return DISPLAY_NAMES.get(login, login)


# ------------------------------------------------------------------ rendering


# What a reply's lines are read for. A link's target names http, https or
# mailto, or else no scheme, having no colon before its first slash or hash.
# A star that emphasizes touches its words, and is in no word and no formula.
# A table is piped rows, the second of them of dashes.
LINK = re.compile(r"\[([^\]]+)\]\(((?:https?://|mailto:)[^\s)]+|(?!\))[\w.~@%+-]*(?:[/#][^\s)]*)?)\)")
STRONG = re.compile(r"\*\*(?!\*\*)(.+?)\*\*(?!\*)|__(.+?)__")
EMPHASIS = re.compile(r"(?<![\w*\\^])\*(?![\s*])([^*]+?)(?<![\s*\\])\*(?![\w*])")
TABLE_ROW = re.compile(r"\s*\|(.*)\|\s*")
TABLE_TOP = re.compile(r"\s*\|.*\|\s*\n\s*\|(?:\s*:?-+:?\s*\|)+\s*")


def markdown_inline(text: str) -> str:
  """Render a deliberately small, inert subset of inline Markdown."""
  # A piece of markup, once made, is "stashed": held out of the text, where
  # its number in angle brackets stands for it (escaped text has no angle
  # bracket of its own). So nothing reads the stars in a code span or the
  # underscores in a link's target, and no markup opens inside another and
  # closes outside it.
  stashed: list[str] = []

  def stash(markup: str) -> str:
    stashed.append(markup)
    return f"<{len(stashed) - 1}>"

  def unstash(text: str) -> str:
    return re.sub(r"<([0-9]+)>", lambda m: unstash(stashed[int(m[1])]), text)

  def emphasized(text: str) -> str:
    return EMPHASIS.sub(r"<em>\1</em>", text)

  def stressed(text: str) -> str:
    return emphasized(STRONG.sub(lambda m: stash(f"<strong>{emphasized(m[1] or m[2])}</strong>"), text))

  text = html.escape(text, quote=True)
  text = re.sub(r"(`+)(.+?)\1", lambda m: stash(f"<code>{m[2]}</code>"), text)
  text = LINK.sub(lambda m: stash(f'<a href="{m[2]}">{stressed(m[1])}</a>'), text)
  return unstash(stressed(text))


def table_row(line: str, tag: str) -> str:
  """A piped row as a table's, each cell (what stands between two pipes,
  neither escaped) in the tag given."""
  cells = re.split(r"(?<!\\)\|", TABLE_ROW.fullmatch(line)[1])
  return "<tr>" + "".join(f"<{tag}>{markdown_inline(cell.strip())}</{tag}>" for cell in cells) + "</tr>"


def markdown_html(text: str) -> str:
  """Render common assistant Markdown without accepting raw HTML."""
  lines = text.splitlines()
  # The lines that tables open at.
  tables = {i for i in range(len(lines)) if TABLE_TOP.fullmatch("\n".join(lines[i : i + 2]))}
  out: list[str] = []
  i = 0
  while i < len(lines):
    line = lines[i]
    if line.strip() == "":
      i += 1
      continue

    fence = re.match(r"^\s*(```+|~~~+)\s*([A-Za-z0-9_.+-]*)\s*$", line)
    if fence:
      marker, language = fence.group(1), fence.group(2)
      i += 1
      code: list[str] = []
      while i < len(lines) and not re.match(rf"^\s*{re.escape(marker)}\s*$", lines[i]):
        code.append(lines[i])
        i += 1
      i += 1 if i < len(lines) else 0
      attrs = f' data-language="{html.escape(language, quote=True)}"' if language else ""
      body = html.escape("\n".join(code), quote=True)
      out.append(f'<pre class="code"><code{attrs}>{body}</code></pre>')
      continue

    heading = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
    if heading:
      level = min(len(heading.group(1)) + 1, 6)
      out.append(f"<h{level}>{markdown_inline(heading.group(2))}</h{level}>")
      i += 1
      continue

    if i in tables:
      rows = [table_row(line, "th")]
      i += 2
      while i < len(lines) and TABLE_ROW.fullmatch(lines[i]):
        rows.append(table_row(lines[i], "td"))
        i += 1
      out.append("<table>" + "".join(rows) + "</table>")
      continue

    # An item shows the number written (of nine digits at most, which any
    # browser's counter holds), and a list stands as many columns in as it
    # is written.
    bullet = re.compile(r"^(?P<indent>\s*)[-*+]\s+(?P<text>.+)$")
    numbered = re.compile(r"^(?P<indent>\s*)(?P<number>[0-9]{1,9})[.)]\s+(?P<text>.+)$")
    for pattern, tag, opening in ((bullet, "ul", "<li>"), (numbered, "ol", r'<li value="\g<number>">')):
      if first := pattern.match(line):
        items: list[str] = []
        while i < len(lines) and (m := pattern.match(lines[i])) and m["indent"] == first["indent"]:
          items.append(f"{m.expand(opening)}{markdown_inline(m['text'])}</li>")
          i += 1
        columns = len(first["indent"].expandtabs(4))
        out.append(f'<{tag} style="margin-left: {columns}ch">' + "".join(items) + f"</{tag}>")
        break
    else:
      if line.startswith(">"):
        quoted: list[str] = []
        while i < len(lines) and lines[i].startswith(">"):
          quoted.append(lines[i][1:].lstrip())
          i += 1
        inner = "<br>".join(markdown_inline(part) for part in quoted)
        out.append(f"<blockquote><p>{inner}</p></blockquote>")
        continue

      paragraph = [line]
      i += 1
      while i < len(lines) and lines[i].strip() != "":
        if i in tables or re.match(r"^\s*(```+|~~~+|#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>)", lines[i]):
          break
        paragraph.append(lines[i])
        i += 1
      out.append("<p>" + "<br>".join(markdown_inline(part) for part in paragraph) + "</p>")
  return "\n".join(out)


# The whole design brief: with nothing expanded, the page is the human's
# prompts and almost nothing else. Prompts get full ink, a reading face and
# the largest size in the dialog; their numbers, their times and the
# disclosure line (agent, model) are set small and faint; machine-written
# words always sit on a slip of their own, in monospace and green ink, and
# all of them sit inside a closed <details>, with no exception. A ballot is a
# disclosure of its own, above the words the human typed in answer:
# closed, it shows the first line of the agent's question and no more —
# in green, never mistakable for typing — and the options, the human's
# picks among them, open with it.
CSS = r"""
/* Beeminder hive: honey paper, goldenrod
   accents throughout. The goldenrod is darkened for text contrast;
   the stripe gets the full #FFB300. One palette: the page reads the same
   whatever theme the viewer's system asks for (a second palette would be
   a branch). */
:root {
  --bg: #fbf4e2;
  --ink: #1c1508;
  /* The quiet inks, for text beside the human's: muted reads at 6.54:1 on
     the page, accent at 4.66:1 and faint at 4.57:1, where the human's ink
     reads at 16.50:1. */
  --muted: #655630;
  --faint: #7d6e46;
  --line: #e8dcbd;
  --accent: #8f6700;
  --stripe: #ffb300;
  /* Diffstat mark pair, teal for added and red for deleted, validated
     against the page surface (CVD-simulated ΔE >= 10, contrast >= 3:1;
     a plain green fails deutan/protan separation against these reds). */
  --diff-add: #00785a;
  --diff-del: #cf222e;
  /* Provider identity quartet for the exchange edge stripe and meta-line
     chip, validated against the page surface: within the quartet
     the worst CVD-simulated pair is 8.7 (inside the
     original trio; the olive's own worst pair is 11.7), normal-vision
     ΔE >= 16.9, contrast >= 3:1. Against the diffstat pair the olive sits
     6.3 under simulation — the 6–8 band that is legal only with
     secondary encoding, which these marks have: a different mark class, and
     the agent's name beside every chip. Identity never rides on color
     alone. */
  --claude: #b02777;
  --codex: #076f9e;
  --copilot: #6a2fc2;
  --antigravity: #656902;
  --measure: 44rem;
  --gutter: 3rem;
  /* The prompts' type size: 17px on a narrow phone, growing with the
     window to 19px, which it reaches at 830px and keeps. */
  --prompt-size: clamp(1.0625rem, .98rem + .4vw, 1.1875rem);
  --serif: "Iowan Old Style", Charter, Georgia, "Times New Roman", serif;
  /* system-ui is the one name for the system's own face that every
     browser knows; Chrome knows neither ui-sans-serif nor
     -apple-system. */
  --sans: system-ui, sans-serif;
  --mono: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
* { box-sizing: border-box; }
html { background: var(--bg); }
body {
  margin: 0;
  border-top: 4px solid var(--stripe);
  background: var(--bg);
  color: var(--ink);
  font-family: var(--serif);
  font-size: 17px;
  line-height: 1.6;
  text-rendering: optimizeLegibility;
}
/* The text column, centered. Its left margin, the gutter the prompts'
   numbers hang in, never closes up under --gutter: room, on a phone, for
   four digits beside the rail. Its right margin grows with the window. */
main {
  width: min(calc(100% - var(--gutter) - max(1.25rem, 4%)), var(--measure));
  margin: 0 auto 0 max(var(--gutter), calc((100% - var(--measure)) / 2));
  padding: 4rem 0 8rem;
}
.generator {
  margin: 0 0 .9rem;
  font-family: var(--sans);
  font-size: .75rem;
  color: var(--faint);
}
.generator a { color: inherit; text-decoration: none; }
.generator a:hover { color: var(--accent); text-decoration: underline; }
h1 {
  margin: 0;
  font-size: clamp(2.2rem, 7vw, 3.6rem);
  font-weight: 400;
  letter-spacing: -0.02em;
  line-height: 1.1;
}
.deck, .repo-path {
  margin: .7rem 0 0;
  color: var(--muted);
  font-variant-numeric: oldstyle-nums;
}
.repo-path { margin-top: 0; overflow-wrap: anywhere; }
.repo-path a { color: inherit; text-decoration: none; }
.repo-path a:hover { color: var(--accent); text-decoration: underline; }
.controls {
  margin: .6rem 0 0;
  font-family: var(--sans);
  font-size: .75rem;
  color: var(--faint);
}
.controls a { color: var(--muted); text-decoration: none; }
.controls a:hover { color: var(--accent); text-decoration: underline; }
/* Minimap: the dialog at a glance, added lines above the midline and
   deleted below, one clickable sliver per prompt. */
.minimap { display: block; height: 48px; margin: 1.6rem 0 0; }
.minimap .hit { fill: transparent; }
.minimap .add { fill: var(--diff-add); }
.minimap .del { fill: var(--diff-del); }
.minimap .nil { fill: var(--line); }
.minimap a:hover .hit { fill: color-mix(in srgb, var(--accent) 20%, transparent); }
/* The reading-progress rail, the device Asterisk magazine runs down its
   left margin, at a quarter of its size: a goldenrod column — the top stripe's
   vertical sibling — fixed to the viewport's left edge, its height the
   fraction of the page scrolled past, invisible until the reader has
   actually set off (the script adds .show past 300px of scroll). One tick
   per day header hangs on the same percent scale, so the bar's tip touches
   a day's tick at the exact moment that day reaches the top of the
   viewport; a tick's label appears on hover and clicking it jumps to the
   day. The bar's width cedes continuously as the viewport narrows toward
   the numbers in the gutter, down to the top stripe's, and the marks show
   on wide screens alone (see the one width condition, below). A tick is
   drawn 12px wide, in the human's ink
   thinned, so that the many days of a long dialog do not read as a
   barcode; its box, the pointer's target, is Asterisk's own 46px. Nothing
   else of a mark catches the pointer: the label, which stands just past
   the tick as drawn, lies invisible over the gutter. */
#progress .progress-bar {
  position: fixed;
  top: 0;
  left: 0;
  width: clamp(4px, calc((100vw - var(--measure)) / 2 - 54px), 8px);
  height: 0;
  opacity: 0;
  background: var(--stripe);
  transition: opacity .1s linear;
  z-index: 10;
}
#progress .daymark {
  position: fixed;
  left: 0;
  z-index: 11;
  display: none;
  margin-top: -12px;
  color: var(--muted);
  font-family: var(--sans);
  font-size: .75rem;
  font-variant-numeric: tabular-nums;
  text-decoration: none;
  transform: translateX(-100%);
  transition: transform .2s ease;
  pointer-events: none;
}
#progress .tick {
  pointer-events: auto;
  width: 46px;
  height: 12px;
  background: linear-gradient(color-mix(in srgb, var(--ink) 38%, transparent) 0 0) 0 100% / 12px 1px no-repeat;
}
#progress .text {
  margin-left: calc(12px - 46px + .5rem);
  padding: .1rem .4rem;
  border: 1px solid var(--line);
  border-radius: .3rem;
  background: var(--bg);
  opacity: 0;
  transition: opacity .2s ease-in;
}
#progress .daymark:hover .text { opacity: 1; }
#progress.show .progress-bar { opacity: 1; }
#progress.show .daymark { transform: none; }
::selection { background: color-mix(in srgb, var(--accent) 25%, transparent); }
/* The exchange whose number or time was followed: a honey wash off its
   stripe, and nothing that would move it. */
.exchange:target { background: linear-gradient(to right, color-mix(in srgb, var(--stripe) 22%, var(--bg)), var(--bg)); }
/* The clock. Every time and date on the page is written in UTC, so the
   file reads the same whoever runs sourcery, and each day header names
   that zone at the far end of its rule (the script swaps in the viewer's
   own zone, see JS): the agent name's ink at regular weight, quieter than
   the date but never as faint as the meta line, since it is there to
   stop a misreading. */
.day {
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 1rem;
  margin: 4.2rem 0 0;
  padding-bottom: .35rem;
  border-bottom: 1px solid color-mix(in srgb, var(--stripe) 60%, var(--bg));
  color: var(--accent);
  font-family: var(--sans);
  font-size: .75rem;
  font-weight: 400;
}
/* The date itself is set as the prompts are, in their serif and at their
   size, told from them by its ink. */
.day time { font-family: var(--serif); font-size: var(--prompt-size); font-variant-numeric: oldstyle-nums; }
.day .zone { color: var(--muted); font-weight: 400; }
.exchange { margin: 2.4rem 0 0; border-left: 2px solid var(--provider); padding-left: 1rem; scroll-margin-top: 1.6rem; }
.day + .exchange { margin-top: 1.5rem; }
.exchange.claude { --provider: var(--claude); }
.exchange.codex { --provider: var(--codex); }
.exchange.copilot { --provider: var(--copilot); }
.exchange.antigravity { --provider: var(--antigravity); }
.exchange.claudeai { --provider: var(--claude); }
.exchange.codebuff { --provider: var(--claude); }
/* The exchange's header: the prompt's number, hung in the gutter; the
   speaker label — the human's display name
   set above their turn, the way a play script or an interview transcript
   names whoever speaks next — and across from it, on the label's
   baseline, the prompt's time. The label is in the human's own serif, its
   lowercase as small capitals and any capitals kept full size (the
   name is data, so its case must survive), in the agent name's ink;
   the meta line no longer repeats the name. */
.exchange > header {
  position: relative;
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1.1rem;
}
.speaker {
  margin: 0;
  color: var(--muted);
  font-size: .9375rem;
  font-variant-caps: small-caps;
  letter-spacing: .06em;
  line-height: 1.5;
  overflow-wrap: anywhere;
}
/* The prompt's time, the exchange's permalink, closes the header row,
   never squeezed by a long label, set as the meta line is so it stays as
   quiet beside the label as it was in that line. */
.exchange > header a.anchor {
  flex: none;
  color: var(--faint);
  font-family: var(--sans);
  font-size: .75rem;
  line-height: round(1.6em, 1px);
  font-variant-numeric: tabular-nums;
  text-decoration: none;
}
.exchange > header a.anchor:hover { text-decoration: underline; }
/* The prompt's number, the permalink too, hangs in the gutter like a
   verse's: its right edge the same distance from the stripe whatever its
   digits, and set to match the label beside it, at its size and on its
   baseline, in the old-style figures that go with small capitals. */
.exchange > header a.number {
  position: absolute;
  right: calc(100% + 1rem + 2px + .55rem);
  font-family: var(--serif);
  font-size: .9375rem;
  line-height: 1.5;
  font-variant-numeric: oldstyle-nums tabular-nums;
}
/* The prompt's diffstat closes the meta line, with the agent's other
   numbers, never squeezed by the items before it. Numbers
   wear the metadata ink; polarity lives in the blocks (and in the signs and
   the fixed added-first order). */
.diffstat {
  flex: none;
  display: inline-flex;
  align-items: center;
  gap: .5rem;
}
.diffstat .blocks { display: inline-flex; gap: 2px; }
.diffstat .blocks span { width: 7px; height: 7px; border-radius: 2px; }
.diffstat .add { background: var(--diff-add); }
.diffstat .del { background: var(--diff-del); }
.diffstat .nil { background: var(--line); }
pre.prompt {
  margin: 0;
  white-space: pre-wrap;
  overflow-wrap: anywhere;
  text-wrap: pretty;
  tab-size: 4;
  font: inherit;
  font-size: var(--prompt-size);
  line-height: round(1.62em, 1px);
}
/* A paste its agent wrapped (see CLAUDE_PASTE) is set as the words around
   it are, since it may be the human's own words composed elsewhere. What
   tells it is a hairline, midway between the stripe and the words, which
   it does not move. */
.pasted {
  display: block;
  margin-left: -.5rem;
  padding-left: calc(.5rem - 1px);
  border-left: 1px solid color-mix(in srgb, var(--ink) 22%, var(--bg));
}
.attachments {
  margin-top: .75rem;
  display: flex;
  flex-wrap: wrap;
  gap: .5rem;
}
.attachments img {
  max-width: 100%;
  max-height: 20rem;
  border: 1px solid var(--line);
  border-radius: .3rem;
}
details { margin: .5rem 0 0; }
/* The meta line: the agent's line under the prompt, and the reply's
   toggle. It spans the column and holds no link, so a click anywhere on
   it does the one thing. It is set at 12px, the least any text here is
   set at, and untracked. */
summary {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: .15rem .6rem;
  padding-left: calc(14px + 1.2rem);
  list-style: none;
  cursor: pointer;
  user-select: none;
  color: var(--faint);
  font-family: var(--sans);
  font-size: .75rem;
  line-height: round(1.6em, 1px);
  font-variant-numeric: tabular-nums;
}
summary::-webkit-details-marker { display: none; }
/* Every toggle's triangle, drawn rather than typed, so that it is the
   same in every browser: the chip's height, on the text's baseline. It is
   drawn back over the line's padding, which is what it and the chip
   take, so a row the meta line wraps to starts under the agent's name. */
summary::before {
  content: "";
  flex: none;
  width: 6px;
  height: 8px;
  margin-left: calc(-14px - 1.2rem);
  background: var(--faint);
  clip-path: polygon(0 0, 100% 50%, 0 100%);
  transition: transform .12s ease;
}
details[open] > summary::before { transform: rotate(90deg); }
summary:hover { color: var(--muted); }
/* The agent's numbers, the working time then the diffstat, sit at the far
   end of the meta line: what stands before them takes the free space on
   its right. Wrapped, they start the next row. */
summary > :not(.elapsed):has(+ :is(.elapsed, .diffstat)) { margin-right: auto; }
/* The agent's marks in the meta line: a small square chip wearing the
   provider color (the same hue as the edge stripe) and the agent's name a
   step louder than the rest of the line — promoted ink, never the mark
   color, so the reading survives any color deficiency. */
.chip { display: inline-block; flex: none; width: 8px; height: 8px; border-radius: 2px; background: var(--provider); }
.agent { color: var(--muted); font-weight: 600; }
/* The session's title, quoted so it reads as a name. */
.title::before { content: "“"; }
.title::after { content: "”"; }
/* INVIOLABLE: machine-generated prose renders only inside a .machine
   container, in a style all its own: a "slip", a box one tint step off
   the page with a hairline frame, set in monospace and green ink, never
   mistakable for the
   human's serif. The containers are .reply (agent replies) and .ballot
   (multiple-choice questions the agent posed and the option labels it
   wrote, including the ones the human picked). Both are closed
   disclosures: .reply hides behind the meta line, and .ballot is a
   disclosure of its own, a slip showing the first line of its question
   until opened.
   The slip is quiet on purpose: against the page it is 1.05:1, so no
   machine container is a dark mass, and the human's ink on the page
   (16.50:1) outdoes every ink here, so typed words are the darkest text.
   On the slip the ink reads at 7.53:1; the bright ink, for links and the
   human's pick, at 9.03:1; the dim ink, for ballot questions, unpicked
   options and quotations, at 5.15:1. Code sits on a deeper tint of the
   slip, where the ink reads at 6.63:1. */
.machine {
  --m-bg: #f3f0dc;
  --m-ink: #14572e;
  --m-bright: #0f4a26;
  --m-dim: #3f6e50;
  --m-line: #b4c8ac;
  --m-code: #e4e3c9;
  font-family: var(--mono);
  background: var(--m-bg);
  color: var(--m-ink);
  border: 1px solid var(--m-line);
}
.ballot {
  margin: .9rem 0 .5rem;
  padding: round(.45rem, 1px) .75rem;
  border-radius: .3rem;
  font-size: .8rem;
  line-height: round(1.6em, 1px);
  overflow-wrap: anywhere;
}
/* The ballot's toggle is its question, set as the slip is and not as the
   meta line. The question is the toggle's one part beside the triangle
   and may shrink under its text's width, so a closed ballot shows the
   question's first line, cut with an ellipsis; open, the question reads
   whole, line breaks kept, above the options. */
.ballot > summary { font: inherit; user-select: text; }
.ballot[open] > summary { margin-bottom: .35rem; }
.ballot-question {
  flex: 1;
  min-width: 0;
  color: var(--m-dim);
  white-space: pre-wrap;
}
.ballot:not([open]) .ballot-question { overflow: hidden; white-space: nowrap; text-overflow: ellipsis; }
.ballot .option { color: var(--m-dim); }
/* The human's pick: its check mark and its weight tell it from the other
   options; the two inks are too close (1.75:1) to carry that alone. */
.ballot .option.picked { color: var(--m-bright); font-weight: 600; }
.exchange > header + .ballot { margin-top: .3rem; }
.reply {
  margin-top: .8rem;
  padding: 1rem 1.15rem;
  border-radius: .35rem;
  font-size: .82rem;
  line-height: 1.6;
  overflow-wrap: anywhere;
}
.reply > :first-child { margin-top: 0; }
.reply > :last-child { margin-bottom: 0; }
.reply p { margin: .8rem 0; }
.reply h2, .reply h3, .reply h4, .reply h5, .reply h6 {
  margin: 1.3rem 0 .55rem;
  line-height: 1.25;
}
.reply h2 { font-size: 1.05rem; }
.reply h3, .reply h4, .reply h5, .reply h6 { font-size: .95rem; }
.reply ul, .reply ol { margin: .45rem 0; padding-left: 1.4rem; }
.reply li + li { margin-top: .25rem; }
.reply blockquote {
  margin: .9rem 0;
  padding-left: .9rem;
  border-left: 2px solid var(--m-line);
  color: var(--m-dim);
}
/* A table wider than its slip scrolls in it, as code does. The leave to
   break a word anywhere stops here: under it a narrow column beside a wide
   one is set a letter a line. */
.reply table {
  display: block;
  margin: .9rem 0;
  overflow-x: auto;
  overflow-wrap: break-word;
  border-collapse: collapse;
}
.reply th, .reply td {
  padding: .3rem 1.2rem .3rem 0;
  border-bottom: 1px solid var(--m-line);
  text-align: left;
  vertical-align: top;
}
.reply code { font-family: inherit; font-size: .95em; }
.reply :not(pre) > code {
  padding: .05em .25em;
  border-radius: .25rem;
  background: var(--m-code);
}
.reply pre.code {
  margin: .9rem 0;
  padding: .9rem 1rem;
  overflow-x: auto;
  white-space: pre;
  font-family: inherit;
  border-radius: .3rem;
  background: var(--m-code);
}
.reply a { color: var(--m-bright); }
.reply.empty { font-style: italic; color: var(--m-dim); }
/* The one width condition. On a screen at least 54rem wide, the gutter
   widens, with the window, to hold the header (8rem, its 1.6rem gap)
   beside the rail's day ticks, the column ceding what the window lacks
   and, past that,
   keeping its place or, where the window has room, its center. The header
   leaves the column and hangs to its left, the way a play script sets
   the speaker's name beside the speech: the label on the prompt's first
   line (it takes the prompt's line height), the time under it. A
   narrower screen, and print, keep the header as the row above the
   prompt. */
@media screen and (min-width: 54rem) {
  main { --gutter: clamp(11rem, 20%, 12.5rem); }
  #progress .daymark { display: flex; }
  .exchange { position: relative; }
  .exchange > header {
    position: absolute;
    right: calc(100% + 1.6rem);
    width: 8rem;
    margin: 0;
    flex-direction: column;
    align-items: flex-end;
    gap: 0;
  }
  .speaker { line-height: round(1.62em, 1px); text-align: right; }
  /* The number keeps its place beside the stripe, outside the header's
     box; the label and the time make room for it, and stand down so that
     the label is on the prompt's baseline. */
  .exchange > header { padding: round(.3rem, 1px) 1.75rem 0 0; }
  .exchange > header a.number { right: calc(.55rem + 2px - 1.6rem); line-height: round(1.62em, 1px); }
  /* The time is on the baseline of the prompt's second line, or of the
     meta line under a prompt of one line. Each height and space that sets
     one of these lines beside another is rounded to a whole pixel, which
     is where a browser draws a line of text, so that they are drawn as
     evenly as they are set. */
  .speaker + .anchor { margin-top: round(.6rem, 1px); }
}
@media print {
  /* Left to itself a browser prints no background, so no chip and no
     diffstat square, and darkens what is pale, so that faint is no
     longer fainter than muted. */
  :root { --bg: white; --ink: black; --faint: #777; --muted: #555; --line: #bbb; print-color-adjust: exact; }
  #progress { display: none; }
  main { width: auto; margin: 0 0 0 var(--gutter); padding: 0; }
  .day { break-after: avoid; }
  .exchange { break-inside: avoid; }
  details > .reply { display: block !important; }
  summary { padding-left: 0; }
  summary::before { content: none; }
}
"""


JS = r"""
/* The clock. sourcery writes every time and date on this page in UTC, so
   the file reads the same whoever runs it; this block re-renders each in
   the viewer's own zone: every prompt's time and the full date and time
   in its link's title, the day headers (regrouping
   the prompts under the viewer's own calendar days, each header naming
   the zone as the browser names it), the rail's day marks, the deck's
   date range and the minimap's titles. With scripts off the page reads in
   UTC, as written. It runs before the rail code below, which collects the
   day marks rebuilt here. */
{
  const clock = new Intl.DateTimeFormat("en-US", {
    weekday: "long", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23", timeZoneName: "short",
  });
  /* An instant as sourcery writes it (ISO 8601 in UTC, to the
     microsecond), as the parts of the viewer's clock and calendar. */
  const local = (text) => {
    const utc = /^(\d{4})-(\d\d)-(\d\d)T(\d\d):(\d\d):(\d\d)(?:\.\d+)?\+00:00$/.exec(text);
    // TODO: Says the text is not a UTC instant in the form sourcery writes.
    if (!utc) throw new Error(`Instans UTC formae sourcery non est: ${text}`);
    const [, year, month, day, hour, minute, second] = utc.map(Number);
    const instant = Date.UTC(year, month - 1, day, hour, minute, second);
    return Object.fromEntries(clock.formatToParts(instant).map((part) => [part.type, part.value]));
  };
  const days = []; // [date, header text], one per day header, in page order
  for (const header of document.querySelectorAll("main > h2.day")) header.remove();
  const titles = new Map(
    [...document.querySelectorAll(".minimap a")].map((a) => [a.getAttribute("href"), a.querySelector("title")]),
  );
  for (const article of document.querySelectorAll("main > article.exchange")) {
    const time = article.querySelector("header time");
    const at = local(time.dateTime);
    const date = `${at.year}-${at.month}-${at.day}`;
    time.textContent = `${at.hour}:${at.minute}`;
    time.parentElement.title = `${date} ${at.weekday} ${at.hour}:${at.minute}:${at.second} ${at.timeZoneName}`;
    const title = titles.get(`#${article.id}`);
    title.textContent = [time.textContent, ...title.textContent.split(" ").slice(1)].join(" ");
    if (date !== days.at(-1)?.[0]) {
      days.push([date, `${date} ${at.weekday}`]);
      article.insertAdjacentHTML(
        "beforebegin",
        `<h2 class="day" id="d${date}"><time datetime="${date}">${date} ${at.weekday}</time>`
          + ` <span class="zone">${at.timeZoneName}</span></h2>`,
      );
    }
  }
  document.querySelector("#progress .daymarks").innerHTML = days.map(([date, text]) =>
    `\n<a class="daymark" href="#d${date}"><span class="tick"></span><span class="text">${text}</span></a>`,
  ).join("") + "\n";
  /* The first and last day, or the one day when they are the same (the
     Set drops the repeat), as render() writes the deck's range. */
  document.querySelector(".deck .range").innerHTML = [...new Set([days[0][0], days.at(-1)[0]])]
    .map((date) => `<time datetime="${date}">${date}</time>`).join(" – ");
}
for (const control of document.querySelectorAll("[data-omnia]"))
  control.addEventListener("click", (event) => {
    event.preventDefault();
    const open = control.dataset.omnia === "open";
    for (const details of document.querySelectorAll("details")) details.open = open;
  });
/* The reading-progress rail: the bar's height and each day mark's top
   share one scale — percent of full scroll travel — so the bar's tip
   touches a day's tick at the exact moment that day's header reaches the
   top of the viewport. A header past the last reachable scroll position
   can never get there; its mark pins to 100%, where the bar arrives at
   the very bottom of the page. */
const progress = document.getElementById("progress");
const bar = progress.querySelector(".progress-bar");
const marks = [...progress.querySelectorAll(".daymark")].map(
  (mark) => [mark, document.getElementById(mark.hash.slice(1))],
);
let ticking = false;
const sync = () => {
  if (ticking) return;
  ticking = true;
  requestAnimationFrame(() => {
    const travel = Math.max(document.documentElement.scrollHeight - innerHeight, 1);
    progress.classList.toggle("show", scrollY > 300);
    bar.style.height = 100 * scrollY / travel + "%";
    for (const [mark, header] of marks)
      mark.style.top =
        Math.min(100 * (header.getBoundingClientRect().top + scrollY) / travel, 100) + "%";
    ticking = false;
  });
};
addEventListener("scroll", sync, { passive: true });
addEventListener("resize", sync);
/* Opening or closing a disclosure reflows the whole page under the rail. */
document.addEventListener("toggle", sync, true);
sync();
"""


WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
# The zone marker on each day header, saying the day and the times
# under it are in Coordinated Universal Time. UTC is the international
# abbreviation, the same in every language, so it is kept as is rather
# than put in Latin. The script replaces it with the browser's own name
# for the viewer's zone (data, like the times).
ZONE = "UTC"


def elapsed_text(seconds: float) -> str:
  total = round(seconds)
  hours, rest = divmod(total, 3600)
  minutes, secs = divmod(rest, 60)
  return "".join(f"{n}{unit}" for n, unit in ((hours, "h"), (minutes, "m"), (secs, "s")) if n) or "0s"


def tally_text(added: int, deleted: int) -> str:
  """Signed line counts, added then deleted, as every diffstat writes
  them."""
  return f"+{added:,} −{deleted:,}"


def diffstat(added: int, deleted: int) -> str:
  """The prompt's infographic: signed line counts and five blocks split by
  the added:deleted ratio (each whole line a block when five would cover
  it, unfilled blocks padding the difference). Sign and order carry the
  same polarity as the block colors, so no reading depends on color."""
  if (added, deleted) == (0, 0):
    return ""
  total = added + deleted
  if total <= 5:
    plus, minus = added, deleted
  else:
    # Floor both shares (never overstating either side, and splitting a
    # tie symmetrically), but give any nonzero side its block.
    plus = max(5 * added // total, 1 if added else 0)
    minus = max(5 * deleted // total, 1 if deleted else 0)
  blocks = (
    '<span class="add"></span>' * plus
    + '<span class="del"></span>' * minus
    + '<span class="nil"></span>' * (5 - plus - minus)
  )
  return (
    f' <span class="diffstat">{tally_text(added, deleted)}'
    f' <span class="blocks" aria-hidden="true">{blocks}</span></span>'
  )


# All rendered copy here is human-written or human-specified; everything
# else on the page (repository name/path/remote, provider, model, effort,
# timestamps, weekdays, prompts, ballots, replies) is source data.
def minimap(exchanges: Sequence[Exchange], instants: Sequence[dt.datetime]) -> str:
  """A clickable map of the whole dialog: one sliver per prompt, in order,
  linking to its permalink anchor. Added lines rise from the midline and
  deleted lines hang below it, on a square-root scale against the peak so
  small edits stay visible beside the big rewrite spikes; a prompt that
  touched no code is a tick on the midline. Each sliver's hover title is
  its time plus its counts — numerals only, so nothing here needs prose."""
  peak = max(max(e.added, e.deleted) for e in exchanges)
  unit = lambda v: f"{round(v, 1):g}"  # 30.0 -> "30"
  slots: list[str] = []
  for i, (e, at) in enumerate(zip(exchanges, instants)):
    x = 3 * i
    stamp = at.strftime("%H:%M")
    title = f"{stamp} {tally_text(e.added, e.deleted)}" if e.added or e.deleted else stamp
    bars = f'<rect class="hit" x="{x}" y="0" width="3" height="64"/>'
    if e.added:
      rise = round(30 * (e.added / peak) ** 0.5, 1)
      bars += f'<rect class="add" x="{x}" y="{unit(32 - rise)}" width="2" height="{unit(rise)}"/>'
    if e.deleted:
      drop = 30 * (e.deleted / peak) ** 0.5
      bars += f'<rect class="del" x="{x}" y="32" width="2" height="{unit(drop)}"/>'
    if (e.added, e.deleted) == (0, 0):
      bars += f'<rect class="nil" x="{x}" y="31" width="2" height="2"/>'
    slots.append(f'<a href="#p{i + 1}"><title>{title}</title>{bars}</a>')
  width = 3 * len(exchanges)
  # TODO: The label says this is a map of the dialog, prompt by prompt.
  return (
    f'<svg class="minimap" viewBox="0 0 {width} 64" preserveAspectRatio="none"'
    f' style="width:min(100%, {2 * width}px)" aria-label="Tabula dialogi, rogatio post rogationem">'
    + "".join(slots)
    + "</svg>"
  )


# CSS class per provider, keying the exchange's edge stripe and meta-line
# chip to its agent. A provider missing here crashes render() (KeyError)
# rather than shipping an unmarked exchange.
PROVIDER_SLUGS = {
  "Claude Code": "claude", "Codex": "codex", "Copilot Chat": "copilot", "Antigravity": "antigravity",
  # claude.ai chats have no store parser: their exchanges enter a page only
  # by being seeded into a ledger from outside sourcery, and every run
  # keeps them, since no store holds them. They wear Claude Code's color.
  "claude.ai": "claudeai",
  # Codebuff chats wear Claude Code's color too: a color of their own
  # would need the provider palette's validation (see CSS) redone.
  "Codebuff": "codebuff",
}
# page_credits reads a page's provider back from its slug, so no two
# providers may share one.
assert len(set(PROVIDER_SLUGS.values())) == len(PROVIDER_SLUGS)


# The parts of a page that its Markdown form (render_markdown) shares, as
# render writes them.


def chronicle(ledgers: Mapping[str, Sequence[Exchange]]) -> tuple[list[tuple[str, Exchange]], list[dt.datetime]]:
  """Every row of the ledgers, given as login to rows, as login and
  exchange, all in one chronology; and each row's instant in UTC. Every
  time and date a page shows is written in UTC, so the file is a function
  of the ledgers alone, whoever runs sourcery; the page's script (JS)
  re-renders them in the viewer's own zone."""
  rows = sorted(
    ((login, exchange) for login, exchanges in ledgers.items() for exchange in exchanges),
    key=lambda row: chronology(row[1]),
  )
  assert rows, "a page requires at least one exchange"
  return rows, [exchange.timestamp.astimezone(UTC) for _, exchange in rows]


def deck_text(
  exchanges: Sequence[Exchange],
  instants: Sequence[dt.datetime],
  ranged: Callable[[Sequence[str]], str] = " – ".join,
) -> str:
  """The masthead's deck: how many prompts, the days they span (the one,
  or the first and last), written by `ranged`, and the lines they
  changed."""
  first, last = instants[0].date().isoformat(), instants[-1].date().isoformat()
  count = len(exchanges)
  noun = "prompt" if count == 1 else "prompts"
  dates = (first,) if first == last else (first, last)
  total_added = sum(e.added for e in exchanges)
  total_deleted = sum(e.deleted for e in exchanges)
  totals = f" · {tally_text(total_added, total_deleted)}" if (total_added, total_deleted) != (0, 0) else ""
  return f"{count} {noun} · {ranged(dates)}{totals}"


def day_label(at: dt.datetime) -> str:
  """A day header's text: the instant's date and weekday."""
  return f"{at.date().isoformat()} {WEEKDAYS[at.date().weekday()]}"


def credit_tag(number: int, login: str, exchange: Exchange) -> str:
  """The article's opening tag, which carries its credit (see CREDIT)."""
  return (
    f'<article class="exchange {PROVIDER_SLUGS[exchange.provider]}" id="p{number}"'
    f' data-login="{html.escape(login, quote=True)}">'
  )


def ballots_html(exchange: Exchange) -> str:
  """The exchange's ballots, one after another; "" when none. Each is a
  closed disclosure of its own: its toggle is the question, of which the
  stylesheet shows a closed ballot's first line, and the options sit
  behind the toggle."""
  return "\n".join(
    '<details class="ballot machine">'
    f'\n<summary><span class="ballot-question">{html.escape(ballot.question, quote=False)}</span></summary>'
    + "".join(
      f'\n<div class="option{" picked" if label in ballot.picked else ""}">'
      f'{"✓" if label in ballot.picked else "·"} {html.escape(label, quote=False)}</div>'
      for label in ballot.options
    )
    + "\n</details>"
    for ballot in exchange.ballots
  )


def prompt_html(exchange: Exchange) -> str:
  text = CLAUDE_PASTE.sub(r'<span class="pasted">\2</span>', html.escape(exchange.prompt, quote=False))
  return f'<pre class="prompt">{text}</pre>' if text != "" else ""


def attachments_html(exchange: Exchange) -> str:
  attached = "".join(
    f'<img class="attachment" src="{html.escape(uri, quote=True)}" alt="">'
    for uri in exchange.images
  )
  return f'<div class="attachments">{attached}</div>' if attached else ""


def instant_text(at: dt.datetime) -> str:
  """An instant in full, as a time link's title gives it: the day
  header's date and weekday, the time to the second, and the zone."""
  return f'{day_label(at)} {at.strftime("%H:%M:%S")} {ZONE}'


def time_html(number: int, exchange: Exchange, at: dt.datetime, hover: str) -> str:
  """The exchange's time, linking to its article; `hover` is the link's
  title attribute, or "" for a link that carries none."""
  return (
    f'<a class="anchor" href="#p{number}"{hover}>'
    f'<time datetime="{exchange.timestamp.isoformat()}">{at.strftime("%H:%M")}</time></a>'
  )


def agent_html(exchange: Exchange) -> str:
  """The disclosure line's account of the agent: its chip, name, model
  and effort."""
  model = f' <span class="model">{html.escape(exchange.model)}</span>' if exchange.model else ""
  effort = f' <span class="effort">({html.escape(exchange.effort)})</span>' if exchange.effort else ""
  return f'<span class="chip"></span> <span class="agent">{html.escape(exchange.provider)}</span>{model}{effort}'


def elapsed_html(exchange: Exchange) -> str:
  """The disclosure line's working time, the first of the agent's
  numbers."""
  # The wall span renders only when it reads longer than the working
  # time: an equal-at-display-precision span repeats the number beside
  # it, and a shorter one (activity credited off records later than the
  # last reply) answers a question nobody asked.
  # Says the turn's full span by the wall clock, prompt to final
  # reply, beside the active working time already shown.
  wall = (
    f" · {elapsed_text(exchange.wall)} wall-clock time"
    if exchange.wall > exchange.elapsed
    and elapsed_text(exchange.wall) != elapsed_text(exchange.elapsed)
    else ""
  )
  return (
    f' <span class="elapsed">thought for {elapsed_text(exchange.elapsed)}{wall}</span>'
    if exchange.elapsed >= 0.5
    else ""
  )


def title_html(exchange: Exchange) -> str:
  """The disclosure line's session title."""
  # The session's title tells apart sessions the chronology interleaves.
  # It is as often made up as typed, so it rides the meta line, never
  # beside the human's words.
  return f' <span class="title">{html.escape(exchange.title)}</span>' if exchange.title else ""


def empty_reply_note(last: bool) -> str:
  """What an exchange whose reply is empty shows in its place. The final
  exchange of the export is the only one that can plausibly still be in
  flight, so an empty reply there gets the still-generating note; an
  empty reply anywhere else means there is none."""
  return "Response still generating when this transcript was captured" if last else "No response."


# TODO: Says this file is generated by sourcery and never hand-edited;
# the memory of the dialog lives in the ledgers beside it
# (sourcery.LOGIN.jsonl), from which the next generation renders it
# anew, overwriting it, so don't edit it in place.
WARNING_COMMENT = """<!-- Fasciculus hic a sourcery generatus est, numquam manu scriptus.
     Memoria dialogi in tabulis iuxta positis (sourcery.LOGIN.jsonl)
     servatur, ex quibus generatio proxima eum denuo reddit atque
     superscribit. Noli emendare. -->"""


def render(repo: Path, ledgers: Mapping[str, Sequence[Exchange]], remote: str = "") -> str:
  """The page for every row of the ledgers, given as login to rows, all
  in one chronology."""
  rows, instants = chronicle(ledgers)
  exchanges = [exchange for _, exchange in rows]
  deck = deck_text(exchanges, instants)
  # On the page, the deck's date range is time elements in a span of its
  # own, for the script to rewrite; the description meta tags carry the
  # deck as plain text.
  deck_html = deck_text(
    exchanges,
    instants,
    lambda dates: '<span class="range">'
    + " – ".join(f'<time datetime="{day}">{day}</time>' for day in dates)
    + "</span>",
  )

  chunks: list[str] = []
  days: list[tuple[str, str]] = []  # (day, header text), one per day header
  current_day = None
  for number, ((login, exchange), at) in enumerate(zip(rows, instants), start=1):
    day = at.date().isoformat()
    if day != current_day:
      chunks.append(
        f'<h2 class="day" id="d{day}"><time datetime="{day}">{day_label(at)}</time>'
        f' <span class="zone">{ZONE}</span></h2>'
      )
      days.append((day, day_label(at)))
      current_day = day
    if exchange.reply == "":
      reply = f'<div class="reply machine empty"><p>{empty_reply_note(number == len(rows))}</p></div>'
    else:
      reply = f'<div class="reply machine">{markdown_html(exchange.reply)}</div>'
    parts = "".join(
      f"\n{part}" for part in (ballots_html(exchange), prompt_html(exchange), attachments_html(exchange)) if part
    )
    time = time_html(number, exchange, at, f' title="{instant_text(at)}"')
    chunks.append(
      f"{credit_tag(number, login, exchange)}"
      f'\n<header><a class="anchor number" href="#p{number}">{number}</a>'
      f'\n<p class="speaker">{html.escape(display_name(login))}</p>'
      f"\n{time}</header>{parts}\n"
      # The disclosure line: what it says of the agent, then the agent's
      # numbers, which end it.
      f"<details>\n<summary>{agent_html(exchange)}{title_html(exchange)}"
      f"{elapsed_html(exchange)}{diffstat(exchange.added, exchange.deleted)}</summary>"
      f"\n{reply}\n</details>\n"
      "</article>"
    )

  body = "\n".join(chunks)
  # The reading-progress rail's day marks are generated here, where the
  # days are known; the script only measures and positions them.
  marks = "".join(
    f'\n<a class="daymark" href="#d{day}">'
    f'<span class="tick"></span><span class="text">{label}</span></a>'
    for day, label in days
  )
  # TODO: The label names the day-mark rail, for assistive tech, as the
  # index of the dialog's days.
  rail = (
    '<div id="progress">\n'
    '<div class="progress-bar" aria-hidden="true"></div>\n'
    f'<nav class="daymarks" aria-label="Index dierum">{marks}\n</nav>\n'
    "</div>"
  )
  title = html.escape(repo.name)
  # The subtitle answers "where this lives": the public remote when there
  # is one, the local directory otherwise.
  if remote:
    label = html.escape(remote.removeprefix("https://").removeprefix("http://"))
    where = f'<a href="{html.escape(remote, quote=True)}">{label}</a>'
  else:
    where = html.escape(str(repo))
  # The warning comment must follow the doctype — a comment before it
  # would throw browsers into quirks mode.
  return f"""<!doctype html>
{WARNING_COMMENT}
<html lang="und">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16'%3E%3Ctext y='14' font-size='14'%3E%F0%9F%90%9D%3C/text%3E%3C/svg%3E">
<meta name="description" content="{deck}">
<meta property="og:title" content="{title}">
<meta property="og:description" content="{deck}">
<title>{title}</title>
<style>{CSS}</style>
</head>
<body>
{rail}
<main>
<header class="masthead">
  <p class="generator"><a href="https://github.com/beeminder/sourcery">generated by sourcery</a></p>
  <h1>{title}</h1>
  <p class="deck">{deck_html}</p>
  <p class="repo-path">{where}</p>
  {minimap(exchanges, instants)}
  <p class="controls"><a href="#" data-omnia="open">expand all</a> · <a href="#" data-omnia="close">collapse all</a></p>
</header>
{body}
</main>
<script>{JS}</script>
</body>
</html>
"""


# The "Markdown page" is the page as Markdown, for reading where Markdown
# renders, as on GitHub: written instead of the page when the output's name
# ends in .md (see renderer). It keeps the page's articles, credits and all,
# and writes the data it shares with the page (prompts, ballots, images,
# summaries) as the page writes it, in HTML blocks; its own text (masthead,
# day headers, speaker lines) is Markdown, and each reply stays Markdown,
# quoted. Markdown ends most HTML blocks at a blank line, so every block
# stands apart from the next by one.


# Every ASCII punctuation character: CommonMark lets a backslash escape any
# of them.
ASCII_PUNCTUATION = re.compile(r"[!-/:-@\[-`{-~]")


def markdown_text(text: str) -> str:
  """Data as Markdown text that reads as itself: every ASCII punctuation
  character escaped, whether or not it would be markup where it lands.
  Text holding a line ending is refused: no escape keeps it on its line."""
  assert "\n" not in text and "\r" not in text, text
  return ASCII_PUNCTUATION.sub(r"\\\g<0>", text)


def markdown_destination(url: str) -> str:
  """A link destination that is url exactly: in angle brackets, which
  allow anything but a line ending, escaping the angle brackets and
  backslashes url holds."""
  assert "\n" not in url and "\r" not in url, url
  return "<" + re.sub(r"[<>\\]", r"\\\g<0>", url) + ">"


def quoted(text: str) -> str:
  """Markdown as a blockquote: every line, at each of Markdown's line
  endings (CRLF, CR, LF), behind a quote marker, a blank line behind a
  bare one. Whatever block the text opens (a code fence it never closes,
  say) ends with the quote, and no line of it starts a line of the
  Markdown page, where a credit would be read."""
  return "\n".join(f"> {line}" if line else ">" for line in re.split(r"\r\n|\r|\n", text))


def render_markdown(repo: Path, ledgers: Mapping[str, Sequence[Exchange]], remote: str = "") -> str:
  """The Markdown page for every row of the ledgers, given as login to
  rows, all in one chronology."""
  rows, instants = chronicle(ledgers)
  exchanges = [exchange for _, exchange in rows]
  if remote:
    label = remote.removeprefix("https://").removeprefix("http://")
    where = f"[{markdown_text(label)}]({markdown_destination(remote)})"
  else:
    where = markdown_text(str(repo))
  blocks = [
    WARNING_COMMENT,
    "[generated by sourcery](https://github.com/beeminder/sourcery)",
    f"# {markdown_text(repo.name)}",
    deck_text(exchanges, instants),
    where,
  ]
  current_day = None
  for number, ((login, exchange), at) in enumerate(zip(rows, instants), start=1):
    day = at.date().isoformat()
    if day != current_day:
      blocks.append(f"## {day_label(at)} {ZONE}")
      current_day = day
    changed = (exchange.added, exchange.deleted) != (0, 0)
    tally = f" · {tally_text(exchange.added, exchange.deleted)}" if changed else ""
    blocks += [
      credit_tag(number, login, exchange),
      f"**{markdown_text(display_name(login))}**{tally}",
      ballots_html(exchange),
      prompt_html(exchange),
      attachments_html(exchange),
      # The Markdown page's summary is as 2026.11.13-b wrote it: the
      # time, its link untitled, the agent, the working time, the
      # title. It shows no diffstat, the counts being text on the
      # speaker line above.
      f"<details>\n<summary>{time_html(number, exchange, at, '')} {agent_html(exchange)}"
      f"{elapsed_html(exchange)}{title_html(exchange)}</summary>",
      quoted(exchange.reply or empty_reply_note(number == len(rows))),
      "</details>",
      "</article>",
    ]
  return "\n\n".join(block for block in blocks if block) + "\n"


def renderer(output: Path) -> Callable[[Path, Mapping[str, Sequence[Exchange]], str], str]:
  """What renders the output, by its name: the Markdown page when its last
  suffix is exactly .md, the page otherwise."""
  return render_markdown if output.suffix == ".md" else render


# ------------------------------------------------------------------- ledgers


# A "ledger" is one human's memory of the dialog: every exchange of theirs
# the page shows, kept beside the page in sourcery.LOGIN.jsonl. Stores get
# pruned and machines change; the ledger, committed with the page, is then
# the only copy, and nothing it once held is lost. Its first line is a
# header naming the ledger format (LEDGER_FORMAT) and the repo, by its
# project name; every further line is one exchange in freeze() form. One
# exchange per line, so a git conflict in a ledger is resolved by keeping
# both sides' lines; where both sides changed one row, that leaves two
# readings of one prompt (see check_readings). A run rewrites the runner's
# own ledger and no other.


def freeze(exchange: Exchange) -> dict[str, Any]:
  """The exchange as JSON-ready fields, minus the store path: private to
  this machine and irrelevant to the merge, so it never reaches a ledger."""
  frozen = dataclasses.asdict(exchange)
  del frozen["source"]
  frozen["timestamp"] = exchange.timestamp.isoformat()
  return frozen


# What a frozen exchange must look like, field by field: the JSON type of
# every Exchange field but the omitted source. A missing or extra field, or
# a value of another type, means a ledger row another schema wrote or a hand
# edit — never thawed into a guess.
SHAPE: dict[str, type | tuple[type, ...]] = {
  "timestamp": str, "provider": str, "model": str, "session": str, "prompt": str,
  "reply": str, "effort": str, "images": list, "elapsed": (int, float), "wall": (int, float),
  "ballots": list, "added": int, "deleted": int, "title": str,
}
assert set(SHAPE) == {field.name for field in dataclasses.fields(Exchange)} - {"source"}


def shaped(value: Any, kind: type | tuple[type, ...]) -> bool:
  return isinstance(value, kind) and not isinstance(value, bool)


def thaw(
  frozen: Mapping[str, Any], source: Path, shape: Mapping[str, type | tuple[type, ...]] = SHAPE
) -> Exchange:
  """Inverse of freeze; the ledger is the source. The field set and every
  field's type and range are checked against the row shape of the
  ledger format the row is in (see ROW_SHAPES), so a row another schema
  wrote, or one edited by hand, fails loudly instead of thawing into
  nonsense. A field the shape lacks thaws as Exchange's default."""
  fields = dict(frozen)
  sound = (
    set(fields) == set(shape)
    and all(shaped(fields[name], kind) for name, kind in shape.items())
    and fields["provider"] in PROVIDER_SLUGS
    and all(0 <= fields[name] < float("inf") for name in ("elapsed", "wall", "added", "deleted"))
    and all(isinstance(uri, str) for uri in fields["images"])
    and all(
      isinstance(ballot, dict)
      and set(ballot) == {"question", "options", "picked"}
      and isinstance(ballot["question"], str)
      and all(
        isinstance(ballot[key], list) and all(isinstance(label, str) for label in ballot[key])
        for key in ("options", "picked")
      )
      for ballot in fields["ballots"]
    )
  )
  if not sound:
    raise ValueError(f"exchange fields {sorted(fields)}")
  fields["timestamp"] = parse_time(fields["timestamp"])
  fields["images"] = tuple(fields["images"])
  fields["ballots"] = tuple(
    Ballot(ballot["question"], tuple(ballot["options"]), tuple(ballot["picked"]))
    for ballot in fields["ballots"]
  )
  return Exchange(source=source, **fields)


def ledger_path(output: Path, login: str) -> Path:
  return output.parent / f"sourcery.{login}.jsonl"


# The "ledger format": the number a ledger's header names it by, which
# changes only when the ledger format itself does (the header's keys, or
# what a row holds), never with a sourcery release. Machines running two
# releases thus write one header, so a git union merge of their ledgers
# never doubles line 1 for the release alone. read_ledger reads this format
# and the earlier ones in ROW_SHAPES and refuses any other, saying that
# another release wrote it: a later format keeps the header's "ledger" key,
# so that a release still reading this one can recognize what it cannot
# read. Format 2 added the session's title to every row.
LEDGER_FORMAT = 2
# What a row must look like in each ledger format read_ledger reads (see
# SHAPE). Format 1 rows, and the rows of sourcery 5's snapshots, hold every
# field but the title, so each thaws untitled.
ROW_SHAPES = {1: {name: kind for name, kind in SHAPE.items() if name != "title"}, LEDGER_FORMAT: SHAPE}
# What a ledger's header must look like: each key's JSON type.
HEADER_SHAPE = {"ledger": "int", "repo": "str"}


def ledger_text(project: str, exchanges: Sequence[Exchange]) -> str:
  """A ledger's whole text: the header line, naming the ledger format
  and the project, then one exchange per line."""
  lines = [{"ledger": LEDGER_FORMAT, "repo": project}, *map(freeze, exchanges)]
  return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines)


def json_object(line: str) -> dict[str, Any]:
  value = json.loads(line)
  if not isinstance(value, dict):
    raise ValueError(f"{type(value).__name__} != dict")
  return value


def read_ledger(path: Path, repo: Path, remote: str) -> dict[Exchange, str]:
  """A ledger's exchanges, every line checked: a damaged line, a header
  naming a ledger format not in ROW_SHAPES, or a header
  naming a project other than the checkout's (repo's project name, given
  its public home, remote, as repo_remote found it), fails loudly instead
  of thawing into a guess. They are woven, as a run weaves the runner's
  own, so a row a merge left doubled shows once whoever runs. Each maps to
  its "citation", where a refusal finds it: the ledger's path and the
  number of the first line holding it."""
  project = project_name(repo, remote)
  try:
    text = path.read_bytes().decode("utf-8")
  except (OSError, UnicodeDecodeError) as exc:
    # Says this ledger could not be read as a UTF-8 file, gives
    # the reason, and that nothing was written.
    raise UserError(f"{LATIN_PREFIX}\n" f"Tabula legi non potest: {path}\n{exc}\nNihil scriptum est.") from exc
  # Lines end at "\n" alone: JSON escapes it inside strings, but leaves
  # other characters str.splitlines would break at (U+2028, say) as typed.
  header, *rows = text.removesuffix("\n").split("\n")
  number = 1  # the line being read, cited if it fails
  try:
    head = json_object(header)
    form = ({key: type(value).__name__ for key, value in head.items()}, head.get("ledger"))
    forms = [(HEADER_SHAPE, known) for known in ROW_SHAPES]
    if form not in forms:
      raise ValueError(f"{form} not in {forms}")
    cited: dict[Exchange, str] = {}
    for number, row in enumerate(rows, start=2):
      cited.setdefault(thaw(json_object(row), path, ROW_SHAPES[head["ledger"]]), f"{path}:{number}")
  except (ValueError, UserError) as exc:
    # Says this ledger cannot be read at this line, with the
    # reason: a ledger is a header line, then one exchange per line. If
    # the header line names a ledger format other than those ROW_SHAPES
    # holds (named), another sourcery release wrote the ledger: run a
    # release that reads that format, then rerun. If it holds git conflict
    # markers, resolve the conflict by keeping both sides' lines (the
    # header line once), then rerun. With the line
    # "sourcery.*.jsonl merge=union" added to the attributes file git
    # reads for all of the human's repositories (normally
    # ~/.config/git/attributes: per gitattributes(5), the file
    # core.attributesFile names, by default
    # $XDG_CONFIG_HOME/git/attributes, or ~/.config/git/attributes when
    # XDG_CONFIG_HOME is unset or empty), git keeps both sides' lines by
    # itself; but such a merge can leave the header line twice: keep on
    # the first line the one naming this project (named), delete the
    # other, then rerun. Nothing was written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Tabula legi non potest: {path}:{number}\n{exc}\n"
      "Tabula est linea capitis, deinde una rogatio per lineam. "
      f"Si linea capitis formam tabulae aliam quam {' aut '.join(map(str, ROW_SHAPES))} nominat, "
      "tabulam alia editio sourcery "
      "scripsit: curre editionem quae illam formam legit, deinde iterum curre. Si signa conflictus git fert, "
      "conflictum solve utriusque partis lineas servando (lineam capitis semel), deinde iterum curre.\n"
      "Linea 'sourcery.*.jsonl merge=union' in fasciculo attributorum quem git omnibus repositoriis "
      "tuis legit (plerumque ~/.config/git/attributes) addita, git sponte utriusque partis lineas "
      f"servat; sed fusio talis lineam capitis bis relinquere potest: eam quae {project!r} nominat in "
      "prima linea serva, alteram dele, deinde iterum curre.\n"
      "Nihil scriptum est."
    ) from exc
  if head["repo"] != project:
    # Says this ledger belongs to another project, naming the
    # project its first line names, then this checkout's project and
    # directory, then the ledger; then names this checkout's public
    # home as sourcery found it from the origin remote ('' when it found
    # none); nothing was written. A project is named by the last part
    # of the path of its public home's URL (the origin remote's), or,
    # when it has no public home, by its directory's name. When a
    # repository is renamed on GitHub, sourcery refuses its ledgers
    # until each ledger's first line names the new repository. If the
    # ledger is this project's: if the repository is now named as this
    # checkout names it (named), write that name in place of the
    # ledger's (named) in each ledger's first line; if not, fix this
    # checkout: set origin's URL to the repository's home, or, when it
    # has no public home, rename the directory as the ledger names the
    # project (named). If the ledger is in fact another project's,
    # choose another output path. Then rerun.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Tabula ad aliud inceptum pertinet: {head['repo']!r}, non {project!r} ({repo}): {path}\n"
      f"Sedes publica huius directorii (ex remoto 'origin'): {remote!r}\n"
      "Inceptum nominatur ultima parte viae URL sedis suae publicae (remoti 'origin'), "
      "aut, si sedem publicam non habet, nomine directorii sui.\n"
      "Repositorio in GitHub renominato, sourcery tabulas eius recusat donec prima linea "
      "cuiusque tabulae novum repositorium nominet.\n"
      f"Si tabula ad hoc inceptum pertinet: si repositorium nunc {project!r} nominatur, in prima "
      f"linea cuiusque tabulae pro {head['repo']!r} scribe {project!r}; sin minus, hic corrige: "
      "URL ipsius 'origin' ad sedem repositorii constitue, aut, si sedem publicam non habet, "
      f"directorium renomina {head['repo']!r}. Si vero re vera ad aliud inceptum pertinet, "
      "aliam viam output elige.\n"
      "Deinde iterum curre.\nNihil scriptum est."
    )
  return {exchange: cited[exchange] for exchange in weave(cited)}


# Any file named like a ledger, ignoring case. read_ledgers refuses one whose
# name is not exactly sourcery.LOGIN.jsonl for a lowercase login, so no
# capitals can split one human's ledger in two (see GITHUB_LOGIN).
LEDGER_NAME = re.compile(r"sourcery\.(.*)\.jsonl", re.IGNORECASE | re.DOTALL)


def read_ledgers(
  output: Path, repo: Path, remote: str
) -> tuple[dict[str, list[Exchange]], dict[Exchange, str]]:
  """Every ledger beside the output page, by login, in login order, and
  every row's citation (see read_ledger)."""
  ledgers: dict[str, list[Exchange]] = {}
  citations: dict[Exchange, str] = {}
  for path in sorted(output.parent.glob("*")):
    named = LEDGER_NAME.fullmatch(path.name)
    if named is None:
      continue  # no ledger
    login = named[1]
    if path.name != ledger_path(output, login.lower()).name or not GITHUB_LOGIN.fullmatch(login):
      # Says this file is named like a ledger but is none: a
      # ledger's name is sourcery.LOGIN.jsonl, all lowercase, LOGIN
      # being a GitHub login; rename the file so, or move it away, then
      # rerun. Nothing was written.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Fasciculus nomen tabulae imitatur, sed tabula non est: {path}\n"
        "Nomen tabulae est sourcery.LOGIN.jsonl, totum minusculis litteris, LOGIN nomen GitHub. "
        "Fasciculum renomina vel remove, deinde iterum curre.\nNihil scriptum est."
      )
    cited = read_ledger(path, repo, remote)
    ledgers[login] = list(cited)
    citations.update(cited)
  return ledgers, citations


# A "credit" records, on the page, whose ledger holds each row it shows:
# each article carries the login in a data-login attribute, beside the row's
# provider (the article's class) and time (the article's first time element:
# its header's on the page, its summary's on the Markdown page), so a
# run can check the page against the ledgers without reading display names.
# Typed text is escaped on the page, so none can forge a credit. The
# Markdown page keeps each reply unescaped, but quoted, so no line of it
# starts a line of the page: credits and articles are read only at a line's
# start.
PROVIDER_NAMES = {slug: name for name, slug in PROVIDER_SLUGS.items()}
CREDIT = re.compile(
  rf'^<article class="exchange ({"|".join(map(re.escape, PROVIDER_NAMES))})" id="p[0-9]+"'
  r' data-login="([^"]*)">.*?<time datetime="([^"]*)">',
  re.DOTALL | re.MULTILINE,
)
ARTICLE = re.compile(r"^<article ", re.MULTILINE)


def page_credits(output: Path) -> set[tuple[str, Holding]]:
  """Every row the existing page credits, as its login and holding;
  nothing when there is no page yet. A page that does not credit every
  row it shows cannot be checked against the ledgers and is refused: one
  sourcery 5 wrote, or no sourcery page at all."""
  if not output.exists():
    return set()
  try:
    page = output.read_bytes().decode("utf-8")
  except (OSError, UnicodeDecodeError) as exc:
    # Says the existing output could not be read as a UTF-8 file
    # (it may be a directory, unreadable, or not text), gives the reason,
    # and that nothing was written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Pagina exsistens legi non potest: {output}\n{exc}\nNihil scriptum est."
    ) from exc
  credits = CREDIT.findall(page)
  if not 0 < len(credits) == len(ARTICLE.findall(page)):
    # Says the existing output was not written by sourcery 6: it
    # does not credit every prompt it shows to a ledger, so it cannot be
    # checked against the ledgers. A page sourcery 5 wrote, carrying a
    # snapshot, is first imported by adopt.py, run as shown, LOGIN being
    # the GitHub login of the human whose sourcery 5 wrote the page,
    # perhaps not the human running sourcery now; for any other file,
    # choose another output path. Nothing was written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Pagina exsistens a sourcery 6 scripta non est: {output}\n"
      "Si pagina sourcery 5 est (memoriam snapshot fert), curre prius:\n"
      f"  python3 adopt.py REPODIR {output} {output} LOGIN\n"
      "LOGIN est nomen GitHub hominis cuius sourcery 5 paginam scripsit, fortasse non tuum.\n"
      "Aliter elige aliam viam output.\nNihil scriptum est."
    )
  return {(login, (PROVIDER_NAMES[slug], parse_time(when))) for slug, login, when in credits}


def listed(output: Path, credits: Iterable[tuple[str, Holding]]) -> str:
  """Prompts for a refusal to list, given as login and holding: under
  each login's ledger path and its count of them, each prompt by agent
  and time, one per line."""
  by_login: dict[str, list[Holding]] = {}
  for login, held in credits:
    by_login.setdefault(login, []).append(held)
  return "".join(
    f"\n  {ledger_path(output, login)}: {len(helds)}"
    + "".join(f"\n    {provider} {when.isoformat()}" for provider, when in helds)
    for login, helds in by_login.items()
  )


def check_ledgers(
  output: Path,
  login: str,
  ledgers: Mapping[str, Sequence[Exchange]],
  credits: set[tuple[str, Holding]],
  holdings: set[Holding],
) -> None:
  """Refuse, before anything is written, ledgers that disagree with the
  page, with each other, or with the runner's stores. Each prompt belongs
  to one human, so each holding belongs to one ledger."""
  held = {other: {holding(exchange) for exchange in rows} for other, rows in ledgers.items()}
  lacking = sorted(credit for credit in credits if credit[1] not in held.get(credit[0], set()))
  if lacking:
    # Says the existing page shows this many prompts that the
    # ledgers it credits them to do not hold, listing under each such
    # ledger how many and each prompt by agent and time. Such a ledger
    # may be uncommitted, deleted, or renamed: restore it, then rerun;
    # git brings back a deleted one: "git log --diff-filter=D -- PATH"
    # names the commit REV that deleted it, "git checkout REV^ -- PATH"
    # restores it. Only if the prompts were removed from their ledger on
    # purpose: delete the page, then rerun; that drops every credit the
    # page holds, every human's, so first make sure every other ledger
    # is whole. Nothing was written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Pagina exsistens {len(lacking)} rogationes ostendit quas tabulae quibus tribuuntur non tenent:"
      f"{listed(output, lacking)}\n"
      "Fortasse tabula non commissa, deleta, vel renominata est: restitue eam, deinde iterum curre. "
      "Tabulam deletam git restituit: 'git log --diff-filter=D -- VIA' commissum REV nominat quod eam "
      "delevit, 'git checkout REV^ -- VIA' eam reddit.\n"
      "Solum si rogationes consulto e tabula sua remotae sunt, paginam dele, deinde iterum curre: "
      "ita pagina omnes tributiones omnium hominum amittit, ergo prius cave ut ceterae tabulae integrae sint.\n"
      "Nihil scriptum est."
    )
  owners: dict[Holding, str] = {}
  for other, holds in held.items():
    for h in sorted(holds):
      first = owners.setdefault(h, other)
      if first != other:
        # Says one prompt (agent and time) is held by two
        # ledgers, naming both: each prompt belongs to one human, so
        # remove it from the ledger it does not belong to, then
        # rerun. Nothing was written.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Rogatio {h[0]} {h[1].isoformat()} in duabus tabulis est:\n"
          f"  {ledger_path(output, first)}\n  {ledger_path(output, other)}\n"
          "Rogatio unius hominis est: remove eam ex tabula ad quam non pertinet, "
          "deinde iterum curre.\nNihil scriptum est."
        )
  claimed = sorted((owners[h], h) for h in holdings if owners.get(h, login) != login)
  if claimed:
    # Says this machine's transcript stores hold this many prompts
    # that other humans' ledgers hold, listing under each such ledger
    # how many and each prompt by agent and time: each prompt belongs to
    # one human, so none is credited to the runner (named by login) too.
    # Perhaps gh is signed in as someone else. Or that human's
    # transcripts were copied to this machine: remove the copies from
    # this machine's stores. Or this machine's transcripts reached that
    # human's machine first, and their ledger holds the prompts wrongly:
    # remove the copies from their stores and these rows from their
    # ledger by hand, and delete the page. Then rerun. Nothing was
    # written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Reposita huius machinae {len(claimed)} rogationes tenent quas tabulae aliorum iam tenent:"
      f"{listed(output, claimed)}\n"
      f"Rogatio unius hominis est, nec tibi ({login}) quoque tribuitur. Fortasse gh alium hominem nominat. "
      "Aut transcripta illius huc translata sunt: exemplaria e repositis huius machinae remove. "
      "Aut transcripta huius machinae prius ad machinam illius pervenerunt, et tabula eius ea perperam "
      "tenet: exemplaria e repositis eius et has lineas e tabula eius manu remove, paginamque dele. "
      "Deinde iterum curre.\nNihil scriptum est."
    )


# Two "readings" of one prompt are two rows alike in provider, time,
# session, and prompt text, but differing in anything else. A ledger comes
# to hold two when runs on two machines read the prompt's record
# differently (one while its reply was still arriving, say) and a git merge
# kept both sides' lines (merge=union does); a run reads two itself when
# two transcripts of the prompt's session disagree, or when one transcript
# holds the prompt's record twice and its copies read differently (the
# first with no reply, say). Exactly identical rows are no two readings:
# weave collapses them before this check.
def check_sessions(
  rows: Iterable[Exchange], sessions: Mapping[tuple[str, str], tuple[Path, bool, bool]], ledger: Path
) -> None:
  """Refuse when a session the stores still hold for the repo yields no
  prompt at all, though the runner's ledger holds prompts read from it.
  `sessions` maps each such session, by agent and session id, to its file,
  whether it holds any holding, and whether it is a stray. The session kept its place, so its
  prompts did not leave with a pruned file: most likely the store began to
  record them in a form sourcery does not read, as when Codex rewrote its
  rollouts and their prompts went unread in silence for weeks. A session
  still yielding some of its prompts (a store restored from an older
  backup) passes, its other prompts kept from the ledger."""
  emptied = [row for row in rows if not sessions.get((row.provider, row.session), (ledger, True, False))[1]]
  if emptied:
    first = min(emptied, key=chronology)
    path = sessions[(first.provider, first.session)][0]
    count = sum((row.provider, row.session) == (first.provider, first.session) for row in emptied)
    # Says this session of the named agent is still in the
    # transcript store, in the file named, but yields no prompt any more,
    # though the human's ledger (named) holds the given number of prompts
    # read from it, the first at the time named: the transcript format
    # seems to have changed, so sourcery needs updating; if the prompts
    # were deleted on purpose in the agent's own interface, their lines
    # are to be deleted from the ledger instead; then rerun. Nothing
    # written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Sessio {first.provider} {first.session} in reposito transcriptorum adhuc est ({path}), "
      f"sed nullam iam rogationem reddit, quamquam tabula {ledger} {count} rogationes ex ea lectas "
      f"tenet, primam {first.timestamp.isoformat()}.\n"
      "Forma transcripti mutata videtur; sourcery renovandum est. Si rogationes in ipsa machina "
      "agentis consulto deletae sunt, lineas earum e tabula dele. Deinde iterum curre.\n"
      "Nihil scriptum est."
    )


# A "stray" is a session read for the repo whose folder does not show which
# page it belongs on: a record of it (for Claude Code, one read for the
# repo) names an app that may open a session in a folder left over from
# another session, as the Claude desktop app does, or names no app (see
# CLAUDE_FOLDER_ENTRYPOINTS, CODEX_FOLDER_ORIGINATORS,
# ANTIGRAVITY_FOLDER_SUFFIXES; Copilot Chat and Codebuff sessions are never
# strays). Only the human can say which page a stray belongs on, so a run
# takes a stray's prompts only when the human has: the runner's ledger
# holds a prompt of it, or the run names it (see parse_args). A stray is
# "waiting" when the stores hold prompts of it for the repo and the
# runner's ledger holds none.
def check_strays(
  rows: Iterable[Exchange], sessions: Mapping[tuple[str, str], tuple[Path, bool, bool]],
  ledger: Iterable[Exchange], named: Sequence[str],
) -> None:
  """Refuse, before anything is written, unless the run names exactly the
  waiting strays, each once: `rows` are the prompts read from the stores,
  `ledger` the runner's ledger's, `named` the ids the run names, and
  `sessions` check_sessions'."""
  kept = {(row.provider, row.session) for row in ledger}
  waiting: dict[tuple[str, str], list[Exchange]] = {}
  for row in sorted(rows, key=chronology):
    if sessions[(row.provider, row.session)][2] and (row.provider, row.session) not in kept:
      waiting.setdefault((row.provider, row.session), []).append(row)
  ids = [session for _, session in waiting]
  if sorted(named) != sorted(ids):
    unnamed = {key: held for key, held in waiting.items() if key[1] not in named}
    idle = [name for index, name in enumerate(named) if name not in ids or name in named[:index]]
    # Says how many waiting strays this run does not name, listing
    # each by agent, id and transcript with how many prompts of this
    # project it holds and when the first was typed; then how many
    # names the run gives that name no waiting stray, or repeat one,
    # listing each. A stray is a session of this project whose folder
    # does not show which page it belongs on: the app that wrote it,
    # wholly or partly, may open a session in a folder left over from
    # another session (as the Claude desktop app does), or it names no
    # app. The human decides which page each belongs on, if any, not
    # whoever runs sourcery for them. A stray belonging on this page:
    # rerun naming its id after the page's path; every stray listed must
    # be named in that one run, each once, and nothing else. A stray
    # belonging on another page or on none: once its session has ended
    # and the app that wrote it is closed, move its transcript, and the
    # folder of the same name beside it if there is one, out of the
    # transcript store, after which the agent's app will likely no longer
    # open it; to keep its prompts for another page, first run sourcery
    # for this project on a copy of this page and its ledgers, naming the
    # session, and append the session's lines from the copy's ledger to
    # the other page's ledger. Then rerun. Nothing written.
    raise UserError(
      f"{LATIN_PREFIX}\n"
      f"Sessiones vagae quas hic cursus non nominat: {len(unnamed)}"
      + "".join(
        f"\n  {provider} {session} ({sessions[(provider, session)][0]}): {len(held)} rogationes, "
        f"prima {held[0].timestamp.isoformat()}"
        for (provider, session), held in unnamed.items()
      )
      + f"\nNomina data quae nullam sessionem vagam expectantem nominant, vel iterata: {len(idle)}"
      + "".join(f"\n  {name}" for name in idle)
      + "\nSessio vaga est sessio huius incepti cuius directorium non ostendit ad quam paginam pertineat: "
      "applicatio quae eam (totam vel partim) scripsit sessionem in directorio ab alia sessione relicto "
      "aperire potest (ut applicatio Claude desktop facit), vel nullam applicationem nominat.\n"
      "Homo decernit ad quam paginam quaeque pertineat, si ad ullam, non qui sourcery pro eo currit.\n"
      "Sessio vaga quae ad hanc paginam pertinet: iterum curre, id eius post viam paginae addito. Omnes "
      "sessiones supra enumeratae in illo uno cursu nominandae sunt, quaeque semel, nec aliud.\n"
      "Sessio vaga quae ad aliam paginam vel ad nullam pertinet: sessione finita applicationeque quae eam "
      "scripsit clausa, transcriptum eius (et directorium eiusdem nominis iuxta id, si est) e reposito "
      "transcriptorum alio move; postea applicatio agentis eam fortasse non iam aperiet. Ut rogationes eius "
      "alii paginae serves, prius curre sourcery "
      "pro hoc incepto in exemplari huius paginae tabularumque eius, sessione nominata, et lineas sessionis "
      "ex tabula exemplaris tabulae illius paginae appone.\n"
      "Deinde iterum curre.\nNihil scriptum est."
    )


def prompt_key(row: Exchange) -> tuple[str, dt.datetime, str, str]:
  """What every reading of one prompt shares: its agent, time, session,
  and words."""
  return (row.provider, row.timestamp, row.session, row.prompt)


def check_readings(
  ledgers: Mapping[str, Iterable[Exchange]], citations: Mapping[Exchange, str], advice: str
) -> None:
  """Refuse, before anything is written, two readings of one prompt among
  the ledgers' rows, citing each as citations gives it, then giving the
  advice the caller words to fit where it read the rows."""
  first: dict[tuple[str, dt.datetime, str, str], Exchange] = {}
  for rows in ledgers.values():
    for row in rows:
      seen = first.setdefault(prompt_key(row), row)
      if seen != row:
        # Says one prompt, named by agent, time, and session,
        # has two readings (versions), rows alike in those and in
        # its words but differing otherwise, citing each where it
        # was read: a ledger's row by the ledger's file and line, a
        # row read from a transcript, or from the snapshot of a page
        # sourcery 5 wrote, by that file; then the caller's advice
        # (see each call). Nothing was written.
        raise UserError(
          f"{LATIN_PREFIX}\n"
          f"Rogationis {row.provider} {row.timestamp.isoformat()} (sessio {row.session}) "
          f"duae lectiones sunt:\n  {citations[seen]}\n  {citations[row]}\n"
          f"{advice}\nNihil scriptum est."
        )


# ----------------------------------------------------------------------- exit


# Output (the runner's ledger, then the page) is written atomically so a
# partial document is never left behind. An existing document has already
# been read by the time this runs (the ledger's rows merged into its
# successor, the page checked against the ledgers) and is then replaced
# whole: the page is always generated, never hand-edited (the page itself
# opens with a warning comment saying so).
def write_output(path: Path, page: str) -> None:
  target = path.resolve()
  if not target.parent.is_dir():
    raise UserError(
      f"Error. No such directory: {target.parent}"
    )
  fd, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent, text=True)
  temporary = Path(temporary_name)
  try:
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
      fh.write(page)
      fh.flush()
      os.fsync(fh.fileno())
    os.replace(temporary, target)
  except BaseException:
    temporary.unlink(missing_ok=True)
    raise


def no_exchanges_error(repo: Path, roots: Roots) -> UserError:
  sought = "\n".join(f"  {path}" for path in roots.all())
  # Says no prompts were attributed to this project, lists the
  # transcript roots that were searched, explains the environment
  # variables for nonstandard locations, and notes that VS Code chats
  # attribute correctly only when the project is opened as a plain folder.
  return UserError(
    f"No prompts found: {repo}\n\n"
    f"Checked all of these places:\n{sought}\n\n"
    "If this seems wrong, here's some stuff to paste to Claude to debug:\n"
    "Si transcripta alibi sunt, variabiles AI_CHAT_CLAUDE_ROOTS, "
    "AI_CHAT_CODEX_ROOTS, AI_CHAT_VSCODE_USER_ROOTS, AI_CHAT_ANTIGRAVITY_ROOTS, "
    "vel AI_CHAT_CODEBUFF_ROOTS constitue.\n"
    "VS Code: inceptum ipsum ut folder aperi, non workspace multiplex."
  )


def run(argv: Sequence[str] | None = None, env: Mapping[str, str] | None = None) -> int:
  args = list(sys.argv[1:] if argv is None else argv)
  environment = os.environ if env is None else env
  try:
    options = parse_args(args)
    repo = canonical_repo(options.repo)
    remote = repo_remote(repo)
    project = project_name(repo, remote)
    roots = discover_roots(environment)
    login = github_login()
    # Each session the stores hold for the repo, by agent and id: its
    # file, whether it holds any holding (see check_sessions), and whether
    # it is a stray (see check_strays).
    sessions: dict[tuple[str, str], tuple[Path, bool, bool]] = {}

    def seen(provider: str, session: str, path: Path, held: bool, stray: bool) -> None:
      _, was_held, was_stray = sessions.get((provider, session), (path, False, False))
      sessions[(provider, session)] = (path, was_held or held, was_stray or stray)

    # The page's cache of readings: read before the stores are, and saved
    # after the page is written, so a run that writes no page saves no
    # reading.
    cache_file = cache_path(environment, options.output)
    key = cache_key(repo)
    saved, runs = read_cache(cache_file, key)
    readings: dict[str, Any] = {}
    fresh, holdings = collect(
      repo, roots, seen, Cache(cache_file, saved, runs % AUDIT_CYCLE),
      lambda path, reading: readings.__setitem__(str(path), reading),
    )
    credits = page_credits(options.output)
    ledgers, citations = read_ledgers(options.output, repo, remote)
    check_ledgers(options.output, login, ledgers, credits, holdings)
    # The store is the truth for every record it still holds and the
    # runner's ledger for the rest: a ledger copy of a record the store
    # still has is dropped (the store's reading wins, so parser fixes
    # purge stale copies), a ledger copy of a record the store lost is
    # kept (nothing rendered is ever lost). Fresh first, so weave keeps
    # the store's copy. The runner's ledger is absent until their first
    # run: then it holds nothing.
    old = ledgers.get(login, [])
    check_sessions(old, sessions, ledger_path(options.output, login))
    check_strays(fresh, sessions, old, options.placed)
    kept = [exchange for exchange in old if holding(exchange) not in holdings]
    mine = weave(fresh + kept)
    ledgers = dict(sorted({**ledgers, login: mine}.items()))
    # Two readings of one prompt are sought only now, among the rows
    # this run would write and render: two the runner's ledger held of
    # a prompt the runner's stores hold were both just replaced by the
    # stores' reading, so a rerun on the machine whose transcripts hold
    # the prompt's session heals them. A row read from the stores has no
    # ledger line yet, so it is cited by its transcript. Two readings
    # both read from the stores are sought first, among the stores' rows
    # alone: no ledger line holds either, and no run elsewhere settles
    # them, so their advice is their own.
    sources = {exchange: str(exchange.source) for exchange in fresh}
    # Says both readings were read from this machine's own
    # transcripts, which disagree about the prompt, and that if one file
    # is a stale copy of the other, to move the copy out of the
    # transcript store, then rerun; if not, as when one file is cited
    # twice (it holds both readings), sourcery does not decide which
    # reading to believe: the case is to be examined and the script
    # updated.
    check_readings(
      {login: weave(fresh)},
      sources,
      "Ambae lectiones e transcriptis huius machinae lectae sunt, quae de rogatione dissentiunt. "
      "Si alter fasciculus alterius exemplar obsoletum est, exemplar e reposito transcriptorum alio move, "
      "deinde iterum curre. Sin minus, ut cum unus fasciculus bis citatur, utri lectioni credendum sit "
      "sourcery non decernit: casus inspiciendus, scriptum renovandum est.",
    )
    # Says to delete the stale line, then rerun; or to rerun on
    # the machine whose transcripts hold that session.
    check_readings(
      ledgers,
      {**citations, **sources},
      "Lineam obsoletam dele, deinde iterum curre; aut iterum curre in machina cuius "
      "transcripta illam sessionem tenent.",
    )
    if not any(ledgers.values()):
      raise no_exchanges_error(repo, roots)
    # The page is rendered before anything is written, so a refusal found
    # while rendering it writes nothing.
    page = renderer(options.output)(repo, ledgers, remote)
    ledger = ledger_path(options.output, login)
    write_output(ledger, ledger_text(project, mine))
    write_output(options.output, page)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    write_output(cache_file, json.dumps({"key": key, "runs": runs + 1, "readings": readings}))
    output = options.output.resolve()
    # Reports success with each path written (the runner's
    # ledger, then the page), the number of exported prompts, and how
    # many of them each human's ledger holds, by login.
    print(
      f"Written: {ledger.resolve()}\nWritten: {output}\nPrompts: {sum(map(len, ledgers.values()))}"
      + "".join(f"\n  {who}: {len(rows)}" for who, rows in ledgers.items())
    )
    # A ledger prompt whose record the store still holds but no longer
    # reads as a prompt was dropped by the merge above. It is named here,
    # every run, so a parser change that dropped typed words by mistake
    # cannot pass unseen: the diff of the ledger shows the loss, this
    # line says why.
    # Prompts are counted by prompt_key, so two readings the ledger
    # held of one prompt count as the one prompt they read.
    yielded = {holding(exchange) for exchange in fresh}
    dropped = sorted(
      {prompt_key(exchange) for exchange in old if holding(exchange) in holdings and holding(exchange) not in yielded}
    )
    # Reports how many prompts the runner's ledger held that the store
    # now reads as machine text, each named by agent and time. A send shown
    # while it waited (see `sends` in claude_exchanges) is reported so on
    # the run that finds it delivered at another time: its words stay on
    # the page, under the delivered copy.
    print(f"Prompts deleted: {len(dropped)}" + "".join(f"\n  {provider} {when.isoformat()}" for provider, when, _, _ in dropped))
    if options.open_after and not webbrowser.open(output.as_uri()):
      # Says the browser refused to open the file.
      raise UserError(f"Browser failed to open: {output}")
    return 0
  except ExitMessage as exc:
    print(exc)
    return 0
  except UserError as exc:
    print(exc, file=sys.stderr)
    return 2


def main() -> int:
  return run()


if __name__ == "__main__":
  raise SystemExit(main())
