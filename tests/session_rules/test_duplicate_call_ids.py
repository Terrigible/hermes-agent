"""Which tool-call IDs the outbound copy of a history renames, and which it must send as saved.

A renamed ID in past context changes the bytes of the cached prompt prefix, so only two rows may
move: a call that shares its ID with a sibling of the same turn, and a projected recovery row.
"""

import copy

from session_rules.recovery import alias_duplicate_occurrence_wire_ids


def _call(name, **ids):
    return {"type": "function", "function": {"name": name, "arguments": "{}"}, **ids}


def _turn(*calls, **fields):
    return {"role": "assistant", "content": "", "tool_calls": list(calls), **fields}


def _result(content, **fields):
    return {"role": "tool", "content": content, **fields}


def test_turns_with_one_call_are_sent_as_saved():
    """The ID may repeat in every turn, or be missing from the call, the result or both."""
    history = [
        {"role": "user", "content": "go"},
        _turn(_call("read_file", id="call_1")), _result("a", tool_call_id="call_1"),
        _turn(_call("write_file", id="call_1")), _result("b", tool_call_id="call_1"),
        _turn(_call("read_file", id="call_1", response_item_id="fc_1")), _result("c", tool_call_id="call_1|fc_1"),
        _turn(_call("read_file", id="")), _result("d", tool_call_id=""),
        _turn(_call("read_file", id=None)), _result("e"),
        _turn(_call("read_file")), _result("f", tool_call_id="call_1"),
    ]
    saved = copy.deepcopy(history)

    assert alias_duplicate_occurrence_wire_ids(history) == saved
    assert history == saved


def test_a_projected_row_still_takes_the_id_of_the_turns_only_call():
    notice = _result("outcome unknown", tool_call_id="call_1", _projected_orphan=True)
    history = [_turn(_call("write_file", id="call_1|fc_1")), notice]

    sent = alias_duplicate_occurrence_wire_ids(history)

    assert [row["tool_call_id"] for row in sent[1:]] == ["call_1|fc_1"]
    assert notice["tool_call_id"] == "call_1"


def test_siblings_sharing_an_id_are_split_without_touching_the_turns_around_them():
    """The one-call turn directly after the collision reuses its ID and must not inherit the rename."""
    before = [_turn(_call("read_file", id="call_1")), _result("before", tool_call_id="call_1")]
    collision = [
        _turn(_call("write_file", id="call_1"), _call("read_file", id="call_1"),
              tool_call_uids={"call_1": ["uid-w", "uid-r"]}),
        _result("wrote", tool_call_id="call_1", tool_name="write_file", tool_call_uid="uid-w"),
        _result("read", tool_call_id="call_1", tool_name="read_file", tool_call_uid="uid-r"),
    ]
    after = [_turn(_call("read_file", id="call_1")),
             _result("after", tool_call_id="call_1", tool_name="read_file", tool_call_uid="uid-r")]

    sent = alias_duplicate_occurrence_wire_ids(before + collision + after)

    assert sent[:2] == before and sent[5:] == after
    call_ids = [call["id"] for call in sent[2]["tool_calls"]]
    assert len(set(call_ids)) == 2
    assert [row["tool_call_id"] for row in sent[3:5]] == call_ids
