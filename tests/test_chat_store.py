from graphrag.chat_store import ChatStore


def test_sessions_and_messages(tmp_path):
    s = ChatStore(str(tmp_path / "chat.db"))
    a = s.create_session("SUCI question")
    b = s.create_session("Auth question", mode="vector")
    s.add_message(a, "user", "How is the SUCI built?", "graph")
    mid = s.add_message(a, "assistant", "It is ... [23.003 #2.2B]", "graph", "How is the SUCI built?",
                        {"chains": ["33.501 #6.12.2 -[NORMATIVE]-> 23.003 #2.2B"]})
    assert [x["session_id"] for x in s.list_sessions()][0] == a          # most recently updated first
    msgs = s.messages(a)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert msgs[1]["meta"]["chains"][0].endswith("23.003 #2.2B")
    s.rate(mid, 1)
    assert s.messages(a)[1]["rating"] == 1
    s.rename_session(b, "  Renamed  ")
    assert s.get_session(b)["title"] == "Renamed"
    s.delete_session(a)
    assert s.messages(a) == [] and s.get_session(a) is None               # cascade delete
    assert s.export_session(b)["session"]["mode"] == "vector"
