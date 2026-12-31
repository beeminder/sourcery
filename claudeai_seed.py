#!/usr/bin/env python3.14
"""Seed claude.ai chats into a sourcery ledger, then render the page.

sourcery reads the transcript stores coding agents keep on this machine,
and claude.ai keeps none here: a claude.ai chat's exchanges enter a page
only through a ledger seeded from outside sourcery, and every later
sourcery run keeps them, since no store holds them (see PROVIDER_SLUGS in
sourcery.py). This script reads chats as claude.ai's web app fetches them,
seeds one human's ledger beside the output page with their exchanges, then
renders the output page anew from every ledger beside it, as sourcery
would. First written for the tricksy project (2026-11-27), then rebuilt
and added here for the bangle project (2026-12-01).

Usage:
  python3.14 claudeai_seed.py REPODIR OUTPUT.html LOGIN CHAT.json...

The ledger is sourcery.LOGIN.jsonl beside OUTPUT.html, LOGIN being the
GitHub login of the human who typed the chats' prompts, lowercased as
sourcery lowercases the login gh reports. Each CHAT.json is one chat as
this request returns it to a browser signed in to claude.ai, byte for
byte (ORG is in the web app's own requests, UUID in the chat's URL):

  https://claude.ai/api/organizations/ORG/chat_conversations/UUID
    ?tree=True&rendering_mode=messages&render_all_tools=true

For instance, from a claude.ai tab's console, with api that URL:

  const reply = await fetch(api);
  const link = document.createElement("a");
  link.href = URL.createObjectURL(await reply.blob());
  link.download = "claude.ai-UUID.json";
  link.click();

Each chat is the truth for its own session (the chat's uuid), as a store is
for its records in a sourcery run: LOGIN's ledger rows of that session give
way to this reading. Refused, with nothing written: a row of that session
the reading lacks (it is never dropped), a prompt another human's ledger
holds, one chat given twice, and anything in a chat this reader does not
know.

Readings, mirroring sourcery's Claude Code reader where the data allows:
- An edit replaces the last prompt and its reply. Both versions are
  read, so an older ledger entry can be matched to the original. A
  branch that would also discard another prompt or answer is refused.
- A prompt is a human message: its one text block, then each pasted text
  attachment, joined by blank lines (as sourcery's Codebuff reader joins
  pasted text), at the message's created_at.
- An answer to AskUserQuestion is a prompt of its own, as in Claude Code:
  typed words if any, and one ballot (sourcery.claude_ballots decides
  click or typing). claude.ai records no time for the answer, so it is
  stamped with the start of the first block after it, which is the
  earliest real time after the click.
- A reply is every text block and every SendUserMessage message, in
  content order, joined by blank lines, over every assistant message up to
  the next prompt (consecutive assistant messages are wakeups, as when a
  background agent finishes).
- Only thinking blocks carry their own times. Every other block is stamped
  with the moment its message was stored, which is the message's end. A
  "segment" is a run of one message's blocks between prompts. It starts at
  its first block (always a thinking block, refused otherwise) and ends at
  its message's end, or, for a segment an AskUserQuestion cuts short, at
  its last thinking block's stop. A reply's working time (elapsed) is the
  sum of its segments' spans; its wall time runs from the prompt to the end
  of the last segment that has words.
- claude.ai moves a chat's current leaf only when a reply ends, so a chat
  fetched mid-turn runs one message past its leaf: the prompt still being
  answered. It is read as a prompt with an empty reply, which sourcery
  shows, on the page's last exchange, as still generating; seeding the
  chat again later fills the reply in.
"""

from __future__ import annotations

import collections
import dataclasses
import datetime as dt
import sys
from pathlib import Path
from typing import Sequence

import sourcery
from sourcery import LATIN_PREFIX, Ballot, Exchange, UserError, holding

PROVIDER = "claude.ai"
ROOT_PARENT = "00000000-0000-4000-8000-000000000000"
ASK = "AskUserQuestion"
SAY = ("SendUserMessage", "Brief")

# Every key the chats show, per object (surveyed in the tricksy and bangle
# chats). Anything else is refused.
CHAT_KEYS = {
  "uuid", "name", "summary", "model", "created_at", "updated_at", "settings", "is_starred",
  "is_archived", "is_wiggle_enabled", "workspace_upgraded", "is_multiplayer", "effective_thinking_mode",
  "is_temporary", "platform", "current_leaf_message_uuid", "chat_messages", "offers_allowed",
  "unavailable_actions",
}
CHAT_OPTIONAL = {"has_assistant_outputs", "misty_jelly"}
HUMAN_KEYS = {
  "uuid", "text", "content", "sender", "index", "created_at", "updated_at", "truncated", "attachments",
  "files", "sync_sources", "parent_message_uuid",
}
ASSISTANT_KEYS = HUMAN_KEYS | {"stop_reason"}
MESSAGE_KEYS = {"human": HUMAN_KEYS, "assistant": ASSISTANT_KEYS}  # by sender
ATTACHMENT_KEYS = {"id", "file_name", "file_size", "file_type", "extracted_content", "created_at"}
BLOCK_KEYS = {
  "text": ({"type", "text", "start_timestamp", "stop_timestamp", "citations"},
           {"citations_grouping_mode", "collapsible"}),
  "thinking": ({"type", "thinking", "start_timestamp", "stop_timestamp", "summaries", "cut_off",
                "hidden", "thinking_hidden", "truncated"}, set()),
  "tool_use": ({"type", "id", "name", "input", "integration_name", "message", "start_timestamp",
                "stop_timestamp"}, set()),
  "tool_result": ({"type", "tool_use_id", "name", "content", "is_error", "integration_name",
                   "start_timestamp", "stop_timestamp"}, {"meta", "structured_content"}),
}
# A message's files are what its Write and Edit calls wrote: claude.ai
# keeps at most one blob per call, named after the file written. In the
# bangle chat (2026-12-01) a Write and two Edits of one file left three
# blobs, the file after each call, and two Edits of one file and a Write of
# another left two, the Edits'; which calls leave none is not known. So
# every blob must match a call of its own. Blobs hold the agent's words and
# stay off the page. A human message makes no such call, so a file the
# human attached, which may hold their words, is refused.
FILE_KEYS = {"file_kind", "file_uuid", "file_name", "created_at", "uuid", "success", "size_bytes", "download_source"}
WRITERS = {"Write", "Edit"}
# end_turn: the reply finished. user_canceled: the human stopped it.
# tool_use: a message the human's interjection cut off mid-turn.
STOP_REASONS = {"end_turn", "user_canceled", "tool_use"}
# Built-in tools whose calls and results carry no words for or from the
# human, besides the two read here (AskUserQuestion, SendUserMessage).
# Every MCP tool (mcp__SERVER__TOOL) passes too: its result is the
# server's output. A tool outside both is refused: it might carry the
# human's words.
QUIET_TOOLS = {
  "Agent", "Bash", "Edit", "Read", "SendMessage", "TaskCreate", "TaskUpdate", "ToolSearch", "WebFetch",
  "WebSearch", "Write", "Skill",
  # Jellymail's connector directory search, listing and tool refresh.
  "SearchMcpRegistry", "ListConnectors", "RefreshMcpTools",
}
# An answered AskUserQuestion's result text, as these chats show it for
# one question: PREFIX, "QUESTION"="ANSWER", the picked option's preview
# after PREVIEW when it has one, then SUFFIX.
ASK_PREFIX = "Your questions have been answered: "
ASK_PREVIEW = " selected preview:\n"
ASK_SUFFIX = ". You can now continue with these answers in mind."

# The usage text: claudeai_seed.py takes the project directory, the
# output page (the ledger is kept beside it), the GitHub login of the
# human who typed the chats' prompts, and one or more chat files, each a
# claude.ai chat as its web app fetches it (see this file's docstring).
USAGE = (
  "Usus:\n"
  "  python3.14 claudeai_seed.py REPODIR OUTPUT.html LOGIN CHAT.json...\n\n"
  "OUTPUT.html  pagina scribenda; tabula iuxta eam servatur\n"
  "LOGIN        nomen GitHub hominis qui rogationes colloquiorum scripsit\n"
  "CHAT.json    colloquium claude.ai, qualem applicatio interretialis petit"
)


def unread_chat(path: Path, where: str, shape: object) -> UserError:
  """The refusal of a chat holding something this reader does not know:
  where in the chat it is, and the shape itself, as data."""
  # Says this claude.ai chat file holds a shape claudeai_seed.py
  # does not read, naming where in the chat it is (a message's uuid, and a
  # block's index in it) and quoting the shape: claudeai_seed.py needs
  # updating before this chat can be seeded. Nothing written.
  return UserError(
    f"{LATIN_PREFIX}\n"
    f"Colloquium claude.ai formam habet quam claudeai_seed.py non legit: {path}\n"
    f"{where}: {shape!r}\n"
    "claudeai_seed.py renovandum est.\nNihil scriptum est."
  )


def need(ok: bool, path: Path, where: str, shape: object) -> None:
  """Refuse the chat at path unless ok."""
  if not ok:
    raise unread_chat(path, where, shape)


def keys_ok(obj: dict, required: set[str], optional: set[str] = set()) -> bool:
  return required <= set(obj) <= required | optional


def thread(chat: dict, path: Path) -> list[dict]:
  """The chat's messages root to newest: one unbranched chain whose index
  counts up from 0, with nothing past the current leaf but the prompt
  still being answered, if any (see the docstring).

  Edits are the one exception to the single chain. The index counts
  across versions. Check parents while reading the turns, so an answer
  to a question counts as a prompt too."""
  messages = sorted(chat["chat_messages"], key=lambda m: m["index"])
  for i, m in enumerate(messages):
    need(m["index"] == i, path, f"parent_message_uuid {m['parent_message_uuid']}",
         {"index": m["index"], "uuid": m["uuid"]})
  uuids = [m["uuid"] for m in messages]
  need(len(set(uuids)) == len(uuids) and ROOT_PARENT not in uuids, path, "uuid", uuids)
  leaf = chat["current_leaf_message_uuid"]
  need(leaf in uuids, path, "current_leaf_message_uuid", leaf)
  past = [m["sender"] for m in messages[uuids.index(leaf) + 1:]]
  need(past in ([], ["human"]), path, f"current_leaf_message_uuid {leaf}", past)
  return messages


def answer_text(use: dict, result: dict, path: Path, where: str) -> tuple[str, tuple[Ballot, ...]]:
  """The human's typed words and ballot for one answered AskUserQuestion,
  by matching its result text exactly against each option's click form,
  then the typed form."""
  need(set(use["input"]) == {"questions"} and len(use["input"]["questions"]) == 1, path, where, use["input"])
  questions = use["input"]["questions"]
  question = questions[0]
  options = question.get("options")
  need(
    isinstance(question.get("question"), str) and question.get("multiSelect") is False and isinstance(options, list)
    and all(isinstance(option, dict) and isinstance(option.get("label"), str) for option in options),
    path, where, question,
  )
  need(len(result["content"]) == 1, path, where, result["content"])
  [piece] = result["content"]
  need(set(piece) == {"type", "text"} and piece["type"] == "text", path, where, piece)
  text = piece["text"]
  clicks = {
    ASK_PREFIX + f'"{question["question"]}"="{option["label"]}"'
    + (ASK_PREVIEW + option["preview"] if "preview" in option else "") + ASK_SUFFIX: option["label"]
    for option in question["options"]
  }
  head = ASK_PREFIX + f'"{question["question"]}"="'
  need(text in clicks or (text.startswith(head) and text.endswith('"' + ASK_SUFFIX)), path, where, text)
  answer = clicks.get(text, text[len(head):-len('"' + ASK_SUFFIX)])
  return sourcery.claude_ballots(questions, {question["question"]: answer}, path, 0)


@dataclasses.dataclass
class Turn:
  """An exchange being read: its prompt, then its reply's pieces."""
  timestamp: dt.datetime
  prompt: str
  ballots: tuple[Ballot, ...] = ()
  parent: str | None = None  # parent_message_uuid of a human message, absent for an answer
  words: list[str] = dataclasses.field(default_factory=list)
  elapsed: float = 0.0
  ended: dt.datetime | None = None  # end of the last segment with words


def tool_known(name: str) -> bool:
  return name in QUIET_TOOLS or name == ASK or name in SAY or name.startswith("mcp__")


def chat_exchanges(path: Path) -> tuple[list[Exchange], list[Exchange]]:
  """The exchanges to show and those replaced by edits, respectively."""
  chat = sourcery.read_json(path)
  need(isinstance(chat, dict) and keys_ok(chat, CHAT_KEYS, CHAT_OPTIONAL), path, "chat", sorted(chat) if isinstance(chat, dict) else type(chat).__name__)
  need(isinstance(chat.get("misty_jelly", False), bool), path, "misty_jelly", chat.get("misty_jelly"))
  need(chat["is_multiplayer"] is False and chat["is_temporary"] is False, path, "chat", {"is_multiplayer": chat["is_multiplayer"], "is_temporary": chat["is_temporary"]})
  need(isinstance(chat["settings"], dict) and "effort_level" in chat["settings"], path, "settings", chat["settings"])
  model, effort, title = chat["model"], chat["settings"]["effort_level"], chat["name"]
  need(isinstance(model, str) and model != "" and isinstance(effort, str) and effort != "", path, "chat", {"model": model, "effort_level": effort})
  need(isinstance(title, str), path, "chat", {"name": title})
  need(isinstance(chat["chat_messages"], list), path, "chat_messages", type(chat["chat_messages"]).__name__)
  for m in chat["chat_messages"]:
    need(isinstance(m, dict), path, "chat_messages", type(m).__name__)
    need(m.get("sender") in MESSAGE_KEYS, path, str(m.get("uuid")), {"sender": m.get("sender")})
    need(keys_ok(m, MESSAGE_KEYS[m["sender"]]), path, str(m.get("uuid")), sorted(m))
    need(type(m["index"]) is int and isinstance(m["uuid"], str) and m["uuid"] != "",
         path, str(m["uuid"]), {"index": m["index"], "uuid": m["uuid"]})
  messages = thread(chat, path)
  need(messages[0]["sender"] == "human", path, "chat_messages", [m["sender"] for m in messages[:1]])
  turns: list[Turn] = []
  replaced: set[int] = set()
  previous = ROOT_PARENT

  def at(value: str) -> dt.datetime:
    try:
      return sourcery.parse_time(value)
    except ValueError as exc:
      raise unread_chat(path, where, value) from exc

  for m in messages:
    where = m["uuid"]
    parent = m["parent_message_uuid"]
    # An edit starts again at the last prompt's parent. A jump back
    # any further could drop another prompt or an answer to a question.
    if parent != previous:
      need(m["sender"] == "human" and turns and parent is not None and parent == turns[-1].parent,
           path, f"parent_message_uuid {parent}", where)
      replaced.add(len(turns) - 1)
    previous = where
    need(m["truncated"] is False and m["sync_sources"] == [] and m["text"] == "", path, where, {k: m[k] for k in ("truncated", "sync_sources", "text")})
    blocks = m["content"]
    for j, b in enumerate(blocks):
      need(b.get("type") in BLOCK_KEYS, path, f"{where} #{j}", {"type": b.get("type")})
      need(keys_ok(b, *BLOCK_KEYS[b["type"]]), path, f"{where} #{j}", sorted(b))
    written = [Path(b["input"]["file_path"]).name for b in blocks if b["type"] == "tool_use" and b["name"] in WRITERS]
    for f in m["files"]:
      need(set(f) == FILE_KEYS and f["file_kind"] == "blob" and f["download_source"] == "files-api" and f["success"] is True, path, where, f)
    unmatched = collections.Counter(f["file_name"] for f in m["files"]) - collections.Counter(written)
    need(not unmatched, path, where, {"files": [f["file_name"] for f in m["files"]], "file_path": written})
    if m["sender"] == "human":
      need([b["type"] for b in blocks] == ["text"], path, where, [b["type"] for b in blocks])
      typed = blocks[0]["text"]
      # A Continue prompt may be a button's or the human's typing; which
      # is undecided, so it is refused until it is.
      need(typed.strip() != "Continue", path, where, typed)
      pasted = []
      for a in m["attachments"]:
        need(keys_ok(a, ATTACHMENT_KEYS) and a["file_type"] == "txt" and a["file_name"] == "", path, where, {k: v for k, v in a.items() if k != "extracted_content"})
        pasted.append(a["extracted_content"])
      prompt = "\n\n".join(part for part in [typed, *pasted] if part)
      need(prompt != "", path, where, prompt)
      turns.append(Turn(at(m["created_at"]), prompt, parent=parent))
      continue
    need(m["attachments"] == [], path, where, {"attachments": len(m["attachments"])})
    need(m["stop_reason"] in STOP_REASONS, path, where, {"stop_reason": m["stop_reason"]})
    if blocks == []:
      continue  # an empty message: nothing said, no time spent
    stored = max(at(b["stop_timestamp"]) for b in blocks)  # the message's end
    segment_start: dt.datetime | None = None
    segment_words: list[str] = []
    last_thought: dt.datetime | None = None
    tools: dict[str, dict] = {}

    def close(end: dt.datetime) -> None:
      turn = turns[-1]
      assert segment_start is not None and end >= segment_start, (path, where)
      turn.elapsed += (end - segment_start).total_seconds()
      if segment_words:
        turn.words.extend(segment_words)
        turn.ended = end

    for j, b in enumerate(blocks):
      spot = f"{where} #{j}"
      if segment_start is None:
        need(b["type"] == "thinking", path, spot, {"type": b["type"]})
        segment_start = at(b["start_timestamp"])
      match b["type"]:  # Python 3.14
        case "thinking":
          last_thought = at(b["stop_timestamp"])
        case "text":
          need(isinstance(b["text"], str), path, spot, {"text": type(b["text"]).__name__})
          if b["text"] != "":
            segment_words.append(b["text"])
        case "tool_use":
          need(tool_known(b["name"]), path, spot, {"name": b["name"]})
          tools[b["id"]] = b
          if b["name"] in SAY:
            need(set(b["input"]) == {"message"} and isinstance(b["input"]["message"], str), path, spot, b["input"])
            if b["input"]["message"] != "":
              segment_words.append(b["input"]["message"])
        case "tool_result":
          use = tools.get(b["tool_use_id"])
          need(use is not None and use["name"] == b["name"], path, spot, {"tool_use_id": b["tool_use_id"], "name": b["name"]})
          if b["name"] != ASK:
            continue
          need(b["is_error"] is False, path, spot, {"is_error": b["is_error"]})
          typed, ballots = answer_text(use, b, path, spot)
          assert last_thought is not None, (path, spot)
          close(last_thought)
          following = blocks[j + 1 : j + 2]
          need(
            [n["type"] for n in following] == ["thinking"] and at(following[0]["start_timestamp"]) > last_thought,
            path, f"{where} #{j + 1}", [n["type"] for n in following],
          )
          turns.append(Turn(at(following[0]["start_timestamp"]), typed, ballots))
          segment_start, segment_words = None, []
    close(stored)
  rows = [
    Exchange(
      timestamp=t.timestamp,
      provider=PROVIDER,
      model=model,
      session=chat["uuid"],
      prompt=t.prompt,
      reply="\n\n".join(t.words),
      source=path,
      effort=effort,
      elapsed=t.elapsed,
      wall=(t.ended - t.timestamp).total_seconds() if t.ended else 0.0,
      ballots=t.ballots,
      title=title,
    )
    for t in turns
  ]
  times = [r.timestamp for r in rows]
  need(times == sorted(set(times)), path, "created_at", times)
  return [r for i, r in enumerate(rows) if i not in replaced], [rows[i] for i in replaced]


def run(args: Sequence[str]) -> int:
  try:
    if len(args) < 4 or "" in args:
      # The usage text (see USAGE), shown when claudeai_seed.py is
      # given fewer than four arguments, or one is empty.
      raise UserError(f"{LATIN_PREFIX}\n{USAGE}")
    repo = sourcery.canonical_repo(Path(args[0]).expanduser())
    remote = sourcery.repo_remote(repo)
    project = sourcery.project_name(repo, remote)
    output = Path(args[1]).expanduser()
    sourcery.output_target(output)
    login = sourcery.named_login(args[2], USAGE)
    seeded: list[Exchange] = []
    originals: list[Exchange] = []
    for chat in args[3:]:
      rows, replaced = chat_exchanges(Path(chat).expanduser())
      originals += replaced
      twice = {row.session for row in rows} & {row.session for row in seeded}
      if twice:
        # Says two of the chat files given hold the same chat,
        # naming its uuid: each chat is to be given once. Nothing written.
        raise UserError(f"{LATIN_PREFIX}\n" f"Idem colloquium bis datum est: {sorted(twice)[0]}\nNihil scriptum est.")
      seeded += rows
    sessions = {row.session for row in seeded}
    # The output page is replaced below, so every row it shows must
    # survive, as sourcery itself checks before replacing a page.
    credits = sourcery.page_credits(output)
    ledgers, citations = sourcery.read_ledgers(output, repo, remote)
    sourcery.check_ledgers(output, login, ledgers, credits, set())
    mine = ledgers.get(login, [])
    ours = lambda row: row.provider == PROVIDER and row.session in sessions  # noqa: E731
    # The export must still account for the exact words of any prompt
    # removed by an edit, including its pasted text.
    current = {(row.session, row.timestamp) for row in seeded}
    edited = {sourcery.prompt_key(row) for row in originals}
    lost = sorted(holding(row) for row in mine
                  if ours(row) and (row.session, row.timestamp) not in current and sourcery.prompt_key(row) not in edited)
    if lost:
      provider, when = lost[0]
      # Says the login's ledger (named) holds a prompt of one of
      # these chats (agent and time) that the chat as given no longer
      # yields: perhaps the file given is an older fetch of the chat. A
      # ledger never drops a prompt, so nothing was written.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Tabula {sourcery.ledger_path(output, login)} rogationem {provider} {when.isoformat()} tenet, "
        "quam colloquium datum non iam reddit.\n"
        "Fortasse fasciculus datus colloquium vetustius tenet.\nNihil scriptum est."
      )
    owners = {holding(row): who for who, kept in ledgers.items() for row in kept}
    fresh = {holding(row) for row in seeded}
    claimed = sorted(h for h in fresh | {holding(row) for row in originals} if owners.get(h, login) != login)
    if claimed:
      (provider, when), owner = claimed[0], owners[claimed[0]]
      # Says a chat given holds a prompt (agent and time) that
      # another human's ledger holds already, naming that human's login
      # and ledger: each prompt belongs to one human, so the chats cannot
      # be seeded as the login given (named). Nothing was written.
      raise UserError(
        f"{LATIN_PREFIX}\n"
        f"Colloquium rogationem {provider} {when.isoformat()} tenet, quam tabula {owner} iam tenet: "
        f"{sourcery.ledger_path(output, owner)}\n"
        f"Rogatio unius hominis est: colloquia ut {login} seri non possunt.\nNihil scriptum est."
      )
    added = len(fresh - {holding(row) for row in mine})
    ledgers = dict(sorted({**ledgers, login: sourcery.weave([r for r in mine if not ours(r)] + seeded)}.items()))
    # Two readings of one prompt are refused as sourcery refuses them,
    # among the rows seeding would write and render. A seeded row has no
    # ledger line yet, so it is cited by its chat file.
    # Says to delete the stale reading's line from the ledger, as
    # cited, then rerun.
    sourcery.check_readings(
      ledgers,
      {**citations, **{row: str(row.source) for row in seeded}},
      "Lineam obsoletam tabulae dele, deinde iterum curre.",
    )
    ledger = sourcery.write_ledger_and_page(repo, remote, project, output, login, ledgers)
    # TODO: Reports success: each path written (the ledger, then the
    # page); the human the chats' prompts are credited to, by display
    # name and login, so a wrong login shows at once; how many prompts
    # the chats held, and how many of them the ledger gained; then how
    # many prompts the page now shows, and how many of them each human's
    # ledger holds, by login.
    print(
      f"Scriptum: {ledger.resolve()}\nScriptum: {output.resolve()}\n"
      f"Rogationes colloquiorum tribuuntur: {sourcery.display_name(login)} ({login})\n"
      f"Rogationes colloquiorum: {len(seeded)}; tabulae additae: {added}\n"
      f"Rogationes: {sum(map(len, ledgers.values()))}"
      + "".join(f"\n  {who}: {len(kept)}" for who, kept in ledgers.items())
    )
    return 0
  except UserError as exc:
    print(exc, file=sys.stderr)
    return 2


if __name__ == "__main__":
  raise SystemExit(run(sys.argv[1:]))
