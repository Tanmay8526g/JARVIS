"""Offline brain tests."""
from unittest.mock import patch
from jarvis import brain
from jarvis.brain import answer

def history():
    """Return a minimal test history."""
    return [{"role":"system","content":"test"}]


def teardown_pending():
    """Reset shared clarification state between tests."""
    brain.clear_pending()

def test_direct_time_answer_does_not_depend_on_model():
    """A successful time tool produces the answer directly."""
    with patch("jarvis.brain._call") as model, patch("jarvis.brain.run_tool", return_value="Wednesday, 11 November 2026, 06:25:00 PM (IST)"):
        assert "It is 06:25:00 PM" in answer("what time is it?", history())
    model.assert_not_called()


def test_direct_date_answer_does_not_depend_on_model():
    """An explicit date request still uses the direct datetime path."""
    with patch("jarvis.brain._call") as model, patch("jarvis.brain.run_tool", return_value="Wednesday, 11 November 2026, 06:25:00 PM (IST)"):
        assert "Today is Wednesday, 11 November 2026." in answer("What is today's date?", history())
    model.assert_not_called()


def test_datetime_intent_is_explicit_and_word_bounded():
    """Current factual subjects must not be treated as time requests."""
    assert brain._datetime_request("What time is it?")
    assert brain._datetime_request("What is today's date?")
    assert brain._datetime_request("What day is it today?")
    assert not brain._datetime_request("Who is our current president and prime minister?")
    assert not brain._datetime_request("Who is the current Prime Minister of India?")


def test_officeholder_voice_wording_plans_both_roles_without_guessing_country():
    """The possessive voice wording creates bounded searches without inventing a country."""
    plan = brain._plan_query("Who is our current president and prime minister?")
    assert plan is not None
    assert [task.query for task in plan.tasks] == ["Current president", "Current prime minister"]
    assert "India" not in plan.original_request


def test_typed_and_transcribed_officeholder_questions_use_factual_routing():
    """Typed and voice-transcribed officeholder wording both avoid datetime routing."""
    questions = [
        "Who is the current Prime Minister and President of India?",
        "Who is our current president and prime minister?",
    ]
    for question in questions:
        assert brain.fallback(question)[0] == "web_search"
        assert not brain._datetime_request(question)
        assert "get_current_datetime" not in {tool.__name__ for tool in brain._tools_for_turn(question)}


def test_datetime_and_factual_intents_do_not_share_state():
    """Intent classification is recomputed independently for consecutive turns."""
    assert brain.fallback("What time is it?")[0] == "get_current_datetime"
    assert brain.fallback("Who is our current president and prime minister?")[0] == "web_search"


def test_datetime_tool_is_not_available_for_officeholder_questions():
    """A current officeholder question cannot expose the datetime tool to the model."""
    names = {tool.__name__ for tool in brain._tools_for_turn("Who is our current president and prime minister?")}
    assert "web_search" in names
    assert "get_current_datetime" not in names


def test_model_datetime_call_is_rejected_for_factual_question():
    """A hallucinated datetime call is rejected and the factual fallback continues."""
    datetime_call = {"function": {"name": "get_current_datetime", "arguments": {}}}
    responses = [
        {"message": {"tool_calls": [datetime_call], "content": ""}},
        {"message": {"tool_calls": [], "content": ""}},
    ]
    with patch("jarvis.brain._call", side_effect=responses) as model, patch(
        "jarvis.brain.run_tool", return_value=_search_rows({"title": "Officeholders", "url": "https://example.test/officeholders"})
    ) as run:
        result = answer("Who is our current president and prime minister?", history())
    assert "officeholders" in result.lower()
    assert all(call.args[0] != "get_current_datetime" for call in run.call_args_list)
    assert model.call_count <= brain.MAX_TOOL_ROUNDS

def test_duplicate_tool_call_runs_once():
    """Identical calls in one turn reuse the first result."""
    call = {"function":{"name":"web_search","arguments":{"query":"x","max_results":5}}}
    with patch("jarvis.brain._call", side_effect=[{"message":{"tool_calls":[call],"content":""}}, {"message":{"tool_calls":[call],"content":""}}, {"message":{"tool_calls":[],"content":"Here are results."}}]), patch("jarvis.brain.run_tool", return_value='[{"url":"https://example.com"}]') as run:
        answer("current price", history())
        assert run.call_count == 1


def test_provider_fallback_reuses_tool_result_without_rerunning():
    """A model/provider fallback does not execute an already completed tool twice."""
    call = {"function": {"name": "web_search", "arguments": {"query": "current price", "max_results": 5}}}
    responses = [
        {"message": {"tool_calls": [call], "content": ""}},
        RuntimeError("Gemini unavailable"),
    ]
    with patch("jarvis.brain._call", side_effect=responses), patch(
        "jarvis.brain.run_tool", return_value='[{"title":"Result","url":"https://example.com"}]'
    ) as run:
        result = answer("current price", history())
    assert "example.com" in result
    run.assert_called_once_with("web_search", {"query": "current price", "max_results": 5})

def test_refusal_after_tool_result_uses_result():
    """A refusal is replaced by a tool-result answer."""
    call = {"function":{"name":"web_search","arguments":{"query":"x","max_results":5}}}
    with patch("jarvis.brain._call", side_effect=[{"message":{"tool_calls":[call],"content":""}}, {"message":{"tool_calls":[],"content":"I'm not aware of real-time information."}}]), patch("jarvis.brain.run_tool", return_value='[{"url":"https://example.com"}]'):
        assert "https://example.com" in answer("current price", history())


def test_answer_source_reports_actual_fallback_provider(monkeypatch, capsys):
    """A fallback response is reported as Ollama, not as the failed Gemini choice."""
    monkeypatch.setattr(brain.config, "ROUTING_MODE", "gemini_first")
    with patch.object(brain.PROVIDER_MANAGER, "availability", return_value={"gemini": True, "ollama": True}), patch.object(
        brain.PROVIDER_MANAGER,
        "chat",
        return_value=brain.NormalizedResponse(text="local answer", provider="ollama"),
    ):
        answer("hello", history())
    assert "answer_source=model only provider=ollama" in capsys.readouterr().out


def _search_call(query):
    """Build a deterministic web-search tool call for aggregation tests."""
    return {"function": {"name": "web_search", "arguments": {"query": query, "max_results": 5}}}


def _search_rows(*rows):
    """Build a deterministic web-search JSON payload."""
    import json
    return json.dumps(list(rows))


def test_multi_part_search_results_are_aggregated():
    """Every successful search contributes to a multi-part fallback answer."""
    queries = ["Prime Minister India", "President India"]
    responses = [
        {"message": {"tool_calls": [], "content": "I'm not aware of real-time information."}},
    ]
    def fake_tool(name, args):
        if "prime minister" in args["query"].casefold():
            return _search_rows({"title": "Prime Minister of India", "url": "https://example.test/pm"})
        return _search_rows({"title": "President of India", "url": "https://example.test/president"})
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", side_effect=fake_tool):
        result = answer("Who is the Prime Minister of India currently and who is the President of India currently?", history())
    assert "Prime Minister of India" in result
    assert "President of India" in result


def test_multi_part_search_examples_keep_both_topics():
    """The common two-topic question shapes retain both search topics."""
    cases = [
        ("What is the capital of France and the capital of Germany?", "Capital of France", "Capital of Germany"),
        ("Who is the current President and Prime Minister of India?", "President of India", "Prime Minister of India"),
        ("Explain Python and Java differences.", "Python differences", "Java differences"),
        ("Compare Excel and Google Sheets.", "Excel", "Google Sheets"),
    ]
    for question, first_title, second_title in cases:
        responses = [
            {"message": {"tool_calls": [], "content": "I don't have access to real-time information."}},
        ]
        calls = {"count": 0}
        def fake_tool(name, args):
            title = first_title if calls["count"] == 0 else second_title
            calls["count"] += 1
            return _search_rows({"title": title, "url": f"https://example.test/{title}"})
        with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", side_effect=fake_tool):
            result = answer(question, history())
        assert first_title in result and second_title in result


def test_planner_keeps_single_subject_as_one_task_and_skips_casual_text():
    """Planning is bounded and does not turn ordinary text into searches."""
    single = brain._plan_query("Who is the current Prime Minister of India?")
    assert single is not None and len(single.tasks) == 1
    assert brain._plan_query("hello there") is None
    assert brain._plan_query("2 + 2") is None


def test_research_impact_is_one_synthesis_task():
    """Related research and impact wording is not split into unrelated tasks."""
    plan = brain._plan_query("Research the latest AI developments and explain their impact on education.")
    assert plan is not None and plan.synthesis_required is True
    assert len(plan.tasks) == 1
    assert plan.tasks[0].intent == "research_synthesis"


def test_planner_deduplicates_and_bounds_tasks():
    """Equivalent planned queries are removed and task count is capped."""
    candidates = [(f"Subject {index}", "fact", "same query" if index < 2 else f"query {index}") for index in range(8)]
    plan = brain._make_query_plan("request", candidates)
    assert plan is not None
    assert len(plan.tasks) == 4
    assert [task.query for task in plan.tasks].count("same query") == 1


def test_invalid_tool_and_empty_query_are_rejected():
    """Provider-generated invalid tool requests never execute tools."""
    responses = [
        {"message": {"tool_calls": [
            {"function": {"name": "unknown_tool", "arguments": {}}},
            _search_call(""),
        ], "content": ""}},
        {"message": {"tool_calls": [], "content": "No usable research was completed."}},
    ]
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool") as run:
        result = answer("Investigate this", history())
    run.assert_not_called()
    assert "query rejected" in result.lower()


def test_missing_plan_evidence_gets_at_most_one_repair():
    """Planner repair is bounded to one attempt after initial failures."""
    plan = brain._plan_query("What are the capitals of France and Germany?")
    assert plan is not None
    with patch("jarvis.brain._tool_result", return_value="Web search failed. Please try again.") as run:
        successful, evidence, coverage, _, calls = brain._execute_query_plan(plan, "question", {})
    assert not successful
    assert len(evidence) == 3
    assert calls == 3
    assert not any(coverage.values())
    assert run.call_count == 3


def test_planned_evidence_reaches_final_synthesis_with_original_request():
    """The final provider call receives every planned result and the user request."""
    captured = []
    responses = [{"message": {"tool_calls": [], "content": "France and Germany each have evidence above."}}]
    def fake_call(messages, tools):
        captured.append(messages)
        return responses[0]
    def fake_tool(name, args):
        return _search_rows({"title": args["query"], "url": f"https://example.test/{args['query']}"})
    question = "What are the capitals of France and Germany?"
    with patch("jarvis.brain._call", side_effect=fake_call), patch("jarvis.brain.run_tool", side_effect=fake_tool):
        result = answer(question, history())
    contents = "\n".join(str(message.get("content", "")) for message in captured[0])
    assert result == "France and Germany each have evidence above."
    assert question.rstrip("?") in contents
    assert "Capital of France" in contents and "Capital of Germany" in contents


def test_planned_query_uses_existing_local_only_guard():
    """Private mode does not execute the planner's internet tasks."""
    question = "What are the capitals of France and Germany?"
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [], "content": "local-only answer"}}), patch("jarvis.brain.run_tool") as run:
        result = answer(question, history(), private_mode=True)
    run.assert_not_called()
    assert result == "local-only answer"


def test_sequential_search_rounds_are_aggregated():
    """Searches issued in separate model rounds are merged in order."""
    responses = [
        {"message": {"tool_calls": [_search_call("first")], "content": ""}},
        {"message": {"tool_calls": [_search_call("second")], "content": ""}},
        {"message": {"tool_calls": [], "content": "I am not aware of real-time information."}},
    ]
    payloads = {"first": _search_rows({"title": "First result", "url": "https://example.test/first"}), "second": _search_rows({"title": "Second result", "url": "https://example.test/second"})}
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", side_effect=lambda name, args: payloads[args["query"]]):
        result = answer("Investigate first and second", history())
    assert result.index("First result") < result.index("Second result")


def test_search_aggregation_deduplicates_urls_and_missing_url_titles():
    """URL duplicates and URL-less duplicate titles are removed stably."""
    result = brain._merge_web_search_results([
        _search_rows(
            {"title": "Same URL", "url": "https://example.test/same"},
            {"title": "No URL duplicate"},
        ),
        _search_rows(
            {"title": "Same URL", "url": "https://example.test/same"},
            {"title": "  No   URL duplicate  "},
            {"title": "Distinct", "url": "https://example.test/distinct"},
        ),
    ])
    assert result.count("https://example.test/same") == 1
    assert result.count("No URL duplicate") == 1
    assert result.index("Same URL") < result.index("Distinct")


def test_failed_search_does_not_discard_successful_search():
    """A failed search after a success leaves the successful result available."""
    responses = [{"message": {"tool_calls": [_search_call("good"), _search_call("bad")], "content": ""}}, {"message": {"tool_calls": [], "content": "I cannot access real-time information."}}]
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", side_effect=[_search_rows({"title": "Good result", "url": "https://example.test/good"}), "Web search failed. Please try again."]):
        result = answer("Find good and bad", history())
    assert "Good result" in result
    assert "Web search failed" not in result


def test_failed_search_before_successful_search_is_recoverable():
    """A failed search before a success does not abort the tool batch."""
    responses = [{"message": {"tool_calls": [_search_call("bad"), _search_call("good")], "content": ""}}, {"message": {"tool_calls": [], "content": "I cannot access real-time information."}}]
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", side_effect=["Web search failed. Please try again.", _search_rows({"title": "Good result", "url": "https://example.test/good"})]):
        result = answer("Find bad and good", history())
    assert "Good result" in result
    assert "Web search failed" not in result


def test_malformed_search_payload_does_not_crash_aggregation():
    """Malformed payloads are ignored when another search has valid rows."""
    responses = [{"message": {"tool_calls": [_search_call("bad"), _search_call("good")], "content": ""}}, {"message": {"tool_calls": [], "content": "I cannot access real-time information."}}]
    payloads = ["not json", _search_rows({"title": "Valid result", "url": "https://example.test/valid"})]
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", side_effect=payloads):
        result = answer("Find bad and good", history())
    assert "Valid result" in result


def test_substantive_model_answer_is_preserved_after_searches():
    """A substantive model answer is not replaced by raw search rows."""
    responses = [
        {"message": {"tool_calls": [], "content": "Python emphasizes readability; Java uses a more explicit class-based model."}},
    ]
    with patch("jarvis.brain._call", side_effect=responses), patch("jarvis.brain.run_tool", return_value=_search_rows({"title": "Raw result", "url": "https://example.test/raw"})):
        result = answer("Explain Python and Java", history())
    assert result == "Python emphasizes readability; Java uses a more explicit class-based model."

def test_declined_confirmation_ends_turn_without_more_calls():
    """A declined action stops the model loop immediately."""
    call = {"function": {"name": "take_screenshot", "arguments": {}}}
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [call], "content": ""}}) as model, patch("jarvis.brain.run_tool", return_value="The user declined to take a screenshot.") as run:
        assert answer("take a screenshot", history()) == "OK, cancelled."
    assert model.call_count == 1 and run.call_count == 1

def test_two_system_actions_are_refused():
    """Only one system action can run in a turn."""
    calls = [
        {"function": {"name": "open_website", "arguments": {"url": "https://example.com"}}},
        {"function": {"name": "take_screenshot", "arguments": {}}},
    ]
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": calls, "content": ""}}), patch("jarvis.brain.run_tool", return_value="Opened https://example.com in the default browser.") as run:
        assert answer("visit example.com and take a screenshot", history()) == "OK, cancelled."
    assert run.call_count == 0

def test_screenshot_request_cannot_trigger_website():
    """A screenshot request rejects an unrequested website target."""
    call = {"function": {"name": "open_website", "arguments": {"url": "https://www.google.com"}}}
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [call], "content": ""}}), patch("jarvis.brain.run_tool") as run:
        assert answer("take a screenshot", history()) == "OK, cancelled."
    run.assert_not_called()

def test_non_action_turn_does_not_offer_system_tools():
    """Informational turns omit system tools from the model request."""
    seen = []
    def fake_call(messages, tools):
        """Record tools offered to the model."""
        seen.extend(tool.__name__ for tool in tools)
        return {"message": {"tool_calls": [], "content": "Hello."}}
    with patch("jarvis.brain._call", side_effect=fake_call):
        assert answer("tell me a fact", history()) == "Hello."
    assert "open_website" not in seen and "open_application" not in seen and "take_screenshot" not in seen

def test_untyped_url_target_is_refused():
    """A website not named by the user cannot be opened."""
    call = {"function": {"name": "open_website", "arguments": {"url": "https://example.com"}}}
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [call], "content": ""}}), patch("jarvis.brain.run_tool") as run:
        assert answer("open a website", history()) == "OK, cancelled."
    run.assert_not_called()

def test_weather_answer_is_not_raw_json():
    """Weather output is a short Python-built sentence."""
    with patch("jarvis.brain._call", side_effect=RuntimeError("offline")) as model, patch("jarvis.brain.run_tool", return_value='{"location":"Jaipur, India","conditions":"clear sky","temperature_c":21.8,"feels_like_c":22.0,"humidity_percent":54,"wind_kmh":2.6,"source":"Open-Meteo"}'):
        result = answer("what is the weather in Jaipur", history())
    model.assert_not_called()
    assert "{" not in result and "Jaipur" in result and "Source: Open-Meteo" in result

def test_search_retries_then_uses_wikipedia():
    """Failed searches retry simply, then use Wikipedia when available."""
    def fake_tool(name, arguments):
        """Return failures for search and a result for Wikipedia."""
        if name == "wikipedia_summary":
            return '{"title":"Narendra Modi","summary":"Prime Minister","url":"https://en.wikipedia.org/wiki/Narendra_Modi"}'
        return "Web search failed: No results found"
    with patch("jarvis.brain._call", side_effect=RuntimeError("offline")), patch("jarvis.brain.run_tool", side_effect=fake_tool) as run:
        result = answer("who is the current prime minister of India?", history())
    assert "Narendra Modi" in result
    assert [call.args[0] for call in run.call_args_list] == ["web_search", "web_search", "wikipedia_summary"]


def test_search_attempt_logs_do_not_contain_query(caplog):
    """Search fallback logs contain attempt metadata but no query text."""
    secret = "private search query https://example.test/user"
    with patch("jarvis.brain.run_tool", return_value="Web search failed: No results found"):
        with caplog.at_level("INFO", logger="jarvis"):
            brain._search_with_fallback(secret, {"query": secret, "max_results": 5}, {})
    assert secret not in caplog.text
    assert "search_attempt=1" in caplog.text
    assert "search_attempt=wikipedia" in caplog.text


def test_news_links_are_only_at_end_and_preserved():
    """News prose has source names while complete URLs stay in Links."""
    long_link = "https://news.google.com/rss/articles/" + "a" * 240
    result = '[{"headline":"India update","source":"Example Outlet","link":"' + long_link + '"}]'
    call = {"function": {"name": "get_news", "arguments": {"topic": "India", "max_items": 5}}}
    with patch("jarvis.brain._call", side_effect=[
        {"message": {"tool_calls": [call], "content": ""}},
        {"message": {"tool_calls": [], "content": "A model rewrite with " + long_link}},
    ]), patch("jarvis.brain.run_tool", return_value=result):
        reply = answer("latest news about India", history())
    sentence_part, links_part = reply.split("\n\nLinks:\n", 1)
    assert long_link not in sentence_part
    assert "Source: Example Outlet" in sentence_part
    assert links_part == "1. " + long_link

def test_private_mode_never_calls_gemini_or_web_tools():
    """Private mode uses local model tools only and removes web tools."""
    seen = []
    def fake_call(messages, tools):
        """Record private-mode tools."""
        seen.extend(tool.__name__ for tool in tools)
        return {"message": {"tool_calls": [], "content": "local"}}
    with patch("jarvis.brain._call", side_effect=fake_call) as model:
        assert answer("hello", history(), True) == "local"
    model.assert_called_once()
    assert brain.PROVIDER_MANAGER.active_name == "ollama"
    assert "web_search" not in seen and "get_weather" not in seen and "get_news" not in seen

def test_private_history_is_excluded_from_gemini_messages(monkeypatch):
    """Private history entries are not sent when Gemini is selected."""
    captured = []
    class FakeProvider:
        """Capture messages passed to the provider."""
        model = "fake"
        def chat(self, messages, tools):
            """Capture provider messages without making a network call."""
            captured.extend(messages)
            return brain.NormalizedResponse(text="answer")
    monkeypatch.setattr(brain.config, "ROUTING_MODE", "gemini_first")
    with patch.object(brain.PROVIDER_MANAGER, "availability", return_value={"gemini": True, "ollama": True}), patch.object(brain.PROVIDER_MANAGER, "_provider", return_value=FakeProvider()):
        answer("hello", [{"role": "system", "content": "test"}, {"role": "user", "content": "secret", "private": True}], False)
    assert all(message.get("content") != "secret" for message in captured)


def test_private_failed_search_history_entry_is_marked_private(monkeypatch):
    """A private failed-search result is marked before it enters history."""
    private_tools = set(brain.WEB_TOOLS)
    private_tools.discard("web_search")
    monkeypatch.setattr(brain, "WEB_TOOLS", private_tools)
    history_data = history()
    call = {"function": {"name": "web_search", "arguments": {"query": "secret"}}}
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [call], "content": ""}}), patch(
        "jarvis.brain.run_tool", return_value="Web search failed: unavailable"
    ):
        answer("hello", history_data, True)
    assert history_data[-1]["private"] is True


def test_private_tool_result_history_entry_is_marked_private(monkeypatch):
    """A private tool result retained after the round limit is marked private."""
    history_data = history()
    call = {"function": {"name": "take_screenshot", "arguments": {}}}
    monkeypatch.setattr(brain, "MAX_TOOL_ROUNDS", 1)
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [call], "content": ""}}), patch(
        "jarvis.brain.run_tool", return_value="Screenshot saved to workspace/screenshot.png"
    ):
        answer("take a screenshot", history_data, True)
    assert history_data[-1]["private"] is True


def test_normal_history_entries_remain_available_to_gemini(monkeypatch):
    """Normal history entries continue to reach Gemini."""
    captured = []

    class FakeProvider:
        """Capture messages passed to the provider."""
        model = "fake"

        def chat(self, messages, tools):
            """Capture normal messages without making a network call."""
            captured.extend(messages)
            return brain.NormalizedResponse(text="answer")

    monkeypatch.setattr(brain.config, "ROUTING_MODE", "gemini_first")
    with patch.object(brain.PROVIDER_MANAGER, "availability", return_value={"gemini": True, "ollama": True}), patch.object(
        brain.PROVIDER_MANAGER, "_provider", return_value=FakeProvider()
    ):
        answer("hello", [{"role": "system", "content": "test"}, {"role": "user", "content": "normal"}], False)
    assert any(message.get("content") == "normal" for message in captured)


def test_short_followup_reuses_pending_weather_tool():
    """A short city follow-up runs the pending weather tool directly."""
    teardown_pending()
    weather = '{"location":"Jaipur, India","conditions":"clear sky","temperature_c":21.8,"feels_like_c":22.0,"humidity_percent":54,"wind_kmh":2.6}'
    with patch("jarvis.brain.run_tool", side_effect=["I couldn't find that place. Which city did you mean?", weather]) as run, patch("jarvis.brain._call") as model:
        assert "Which city" in answer("what is the weather in jaiput", history())
        result = answer("jaipur", history())
    assert "Jaipur" in result
    assert run.call_args_list[1].args[0] == "get_weather"
    model.assert_not_called()
    teardown_pending()


def test_pending_question_expires_after_two_turns():
    """A pending clarification is cleared after two unrelated turns."""
    teardown_pending()
    with patch("jarvis.brain.run_tool", return_value="I couldn't find that place. Which city did you mean?"), patch("jarvis.brain._call", return_value={"message": {"tool_calls": [], "content": "okay"}}):
        answer("weather in jaiput", history())
        answer("hello", history())
        answer("hello", history())
    assert brain.PENDING_QUESTION is None


def test_consent_reply_is_replaced_without_pending_action():
    """Model-written consent requests are replaced by Python text."""
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [], "content": "May I have your consent to search?"}}):
        result = answer("tell me something", history())
    assert "consent" not in result.lower()
    assert "program" in result.lower()


def test_bare_yes_without_pending_gets_clarifying_reply():
    """A bare confirmation answer has a safe response when nothing is pending."""
    teardown_pending()
    with patch("jarvis.brain._call") as model:
        result = answer("yes", history())
    assert result == "I'm not sure what you're confirming. What would you like me to do?"
    model.assert_not_called()


def test_debug_answer_source_includes_provider_and_model(capsys):
    """Debug answer-source output identifies the answering brain."""
    with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [], "content": "hello"}}):
        answer("hello", history())
    output = capsys.readouterr().out
    assert "answer_source=model only provider=" in output and "model=" in output


def test_deli_asks_before_answering_and_yes_uses_delhi():
    """A close geocoding choice is confirmed before the final answer."""
    teardown_pending()
    suggestion = '{"location":"Deli, Haryana, India","conditions":"clear sky","temperature_c":25.6,"feels_like_c":25.6,"humidity_percent":54,"wind_kmh":2.6,"suggested_city":"Delhi","suggested_location":"Delhi, India","needs_confirmation":true}'
    delhi = '{"location":"Delhi, Delhi, India","conditions":"clear sky","temperature_c":25.6,"feels_like_c":25.6,"humidity_percent":54,"wind_kmh":2.6}'
    with patch("jarvis.brain.run_tool", side_effect=[suggestion, delhi]):
        assert answer("weather in deli", history()) == "Did you mean Delhi, India? (y/n)"
        result = answer("y", history())
    assert "Delhi, Delhi, India" in result
    teardown_pending()


def test_deli_no_uses_geocoding_result_with_country():
    """A declined city suggestion keeps the original full place."""
    teardown_pending()
    original = '{"location":"Deli, Haryana, India","conditions":"clear sky","temperature_c":25.6,"feels_like_c":25.6,"humidity_percent":54,"wind_kmh":2.6,"suggested_city":"Delhi","suggested_location":"Delhi, India","needs_confirmation":true}'
    with patch("jarvis.brain.run_tool", return_value=original):
        assert answer("weather in deli", history()) == "Did you mean Delhi, India? (y/n)"
        result = answer("n", history())
    assert "Deli, Haryana, India" in result and "India" in result
    teardown_pending()


def test_private_mode_refuses_every_internet_tool():
    """Private mode blocks every internet tool before execution."""
    for name in brain.WEB_TOOLS:
        call = {"function": {"name": name, "arguments": {"city": "Jaipur", "query": "x", "topic": "x", "url": "https://example.com"}}}
        with patch("jarvis.brain._call", return_value={"message": {"tool_calls": [call], "content": ""}}), patch("jarvis.brain.run_tool") as run:
            result = answer("hello", history(), True)
        assert "Private mode is on" in result
        run.assert_not_called()


def test_time_still_works_in_private_mode():
    """Time remains a local direct answer in private mode."""
    with patch("jarvis.brain.run_tool", return_value="Wednesday, 11 November 2026, 06:25:00 PM (IST)"), patch("jarvis.brain._call") as model:
        assert "06:25:00 PM" in answer("what time is it", history(), True)
    model.assert_not_called()
