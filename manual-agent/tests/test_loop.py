from agent.loop import run_agent


def scripted(decisions):
    queue = iter(decisions)

    def decide(goal, observations, step, max_steps):
        return next(queue)

    return decide


def test_lookup_then_finish():
    decide = scripted([
        {
            "action": "lookup_stride_category",
            "arguments": {"category": "Spoofing"},
            "decision_summary": "Need description"
        },
        {
            "action": "finish",
            "arguments": {"answer": "Підміна особи"},
            "decision_summary": "Information received"
        }
    ])

    state = run_agent("Що таке Spoofing?", decide=decide)

    assert state.stop_reason == "finish"
    assert state.llm_calls == 2
    assert state.tool_calls == 1
    assert state.observations[0].startswith("spoofing:")


def endless(goal, observations, step, max_steps):
    return {
        "action": "lookup_stride_category",
        "arguments": {"category": "Spoofing"},
        "decision_summary": "Need description"
    }


def test_stops_at_max_steps():
    state = run_agent(
        "Test",
        decide=endless,
        max_steps=3
    )

    assert state.stop_reason == "max_steps"
    assert state.step == 3
    assert state.finished


def test_stops_at_max_llm_calls():
    state = run_agent(
        "Test",
        decide=endless,
        max_steps=8,
        max_llm_calls=2
    )

    assert state.stop_reason == "max_llm_calls"
    assert state.llm_calls == 2
    assert state.finished


def test_invalid_action_becomes_observation():
    decide = scripted([
        {
            "action": "unknown",
            "arguments": {},
            "decision_summary": "Invalid action"
        },
        {
            "action": "finish",
            "arguments": {"answer": "OK"},
            "decision_summary": "Finish"
        }
    ])

    state = run_agent("Test", decide=decide)

    assert state.observations[0].startswith("ERROR:")
    assert state.stop_reason == "finish"
    assert state.tool_calls == 0


def test_both_tools():
    decide = scripted([
        {
            "action": "lookup_stride_category",
            "arguments": {"category": "Tampering"},
            "decision_summary": "Need description"
        },
        {
            "action": "get_violated_property",
            "arguments": {"category": "Tampering"},
            "decision_summary": "Need security property"
        },
        {
            "action": "finish",
            "arguments": {"answer": "Tampering порушує цілісність."},
            "decision_summary": "Information received"
        }
    ])

    state = run_agent("Test", decide=decide)

    assert state.stop_reason == "finish"
    assert state.tool_calls == 2
    assert state.llm_calls == 3
    assert "Цілісність" in state.observations[1]