"""Tests for chatbot answers based on loaded simulation results."""

from types import SimpleNamespace

import numpy as np
import pytest

from frontEnd.Chatbot import ChatbotGUI


@pytest.fixture
def chatbot_with_results():
    """Create a lightweight chatbot with mocked, loaded simulation data."""
    chatbot = ChatbotGUI.__new__(ChatbotGUI)

    data = SimpleNamespace(
        NBList=["v(in)", "v(out)", "vin"],
        y=[
            np.array([1.0, 2.0, 3.0]),
            np.array([-1.0, 0.0, 3.0]),
            np.array([4.0, 5.0, 6.0]),
        ],
    )
    plot_widget = SimpleNamespace(obj_dataext=data)
    dock = SimpleNamespace(_tool_widget=plot_widget)
    project = {"ProjectName": "/tmp/test_project"}
    dock_area = SimpleNamespace(
        obj_appconfig=SimpleNamespace(current_project=project),
        _live_tool_dock=lambda tool, path: dock,
    )
    chatbot.dock_area = dock_area

    return chatbot


def test_lists_loaded_signal_names(chatbot_with_results):
    answer = chatbot_with_results._handle_simulation_results_question(
        "What signals are available?"
    )

    assert "v(in)" in answer
    assert "v(out)" in answer
    assert "vin" in answer


def test_returns_statistics_from_loaded_data(chatbot_with_results):
    answer = chatbot_with_results._handle_simulation_results_question(
        "What is the maximum of v(out)?"
    )

    assert "Simulation results for v(out):" in answer
    assert "Maximum: 3" in answer
    assert "Minimum:" not in answer


def test_returns_all_statistics_when_only_signal_is_requested(
    chatbot_with_results,
):
    answer = chatbot_with_results._handle_simulation_results_question(
        "Tell me the statistics for v(out)"
    )

    assert "Minimum: -1" in answer
    assert "Maximum: 3" in answer
    assert "Mean: 0.666667" in answer
    assert "RMS:" in answer
    assert "Peak-to-peak: 4" in answer


def test_returns_none_for_unrelated_question(chatbot_with_results):
    answer = chatbot_with_results._handle_simulation_results_question(
        "Explain how a capacitor works."
    )

    assert answer is None


def test_overlapping_signal_names_prefer_longest_match(
    chatbot_with_results,
):
    answer = chatbot_with_results._handle_simulation_results_question(
        "What is the maximum of vin?"
    )

    assert "Simulation results for vin:" in answer
    assert "Maximum: 6" in answer


def test_missing_signal_lists_available_signals(chatbot_with_results):
    answer = chatbot_with_results._handle_simulation_results_question(
        "What is the maximum of v(unknown)?"
    )

    assert "Please include the exact signal name" in answer
    assert "v(in)" in answer
    assert "v(out)" in answer


def test_returns_none_for_unrecognized_statistic_word(
    chatbot_with_results,
):
    answer = chatbot_with_results._handle_simulation_results_question(
        "The minimum circuit requirements are unclear."
    )

    assert answer is None


def test_resolves_current_probe_reference_from_loaded_signal(
    chatbot_with_results,
):
    data = chatbot_with_results.dock_area._live_tool_dock(
        "plotting", "/tmp/test_project"
    )._tool_widget.obj_dataext

    data.NBList.append("i(v_u1)")
    data.y.append(np.array([0.001, 0.002, 0.003]))

    answer = chatbot_with_results._handle_simulation_results_question(
        "What is the maximum current measured by U1?"
    )

    assert "Simulation results for i(v_u1):" in answer
    assert "Maximum: 0.003" in answer


def test_probe_reference_returns_all_current_statistics(
    chatbot_with_results,
):
    data = chatbot_with_results.dock_area._live_tool_dock(
        "plotting", "/tmp/test_project"
    )._tool_widget.obj_dataext

    data.NBList.append("i(v_u1)")
    data.y.append(np.array([0.001, 0.002, 0.003]))

    answer = chatbot_with_results._handle_simulation_results_question(
        "Tell me the average current through probe U1"
    )

    assert "Simulation results for i(v_u1):" in answer
    assert "Mean: 0.002" in answer


def test_does_not_invent_current_for_unavailable_probe(
    chatbot_with_results,
):
    answer = chatbot_with_results._handle_simulation_results_question(
        "What is the maximum current measured by U1?"
    )

    assert "Please include the exact signal name" in answer
    assert "i(v_u1)" not in answer


def test_loaded_results_are_answered_without_an_ollama_model(
    chatbot_with_results,
):
    chatbot = chatbot_with_results
    replies = []
    worker_calls = []
    status_messages = []

    chatbot.user_input = SimpleNamespace(
        text=lambda: "What is the maximum of v(out)?",
        add_to_history=lambda text: None,
        clear=lambda: None,
    )
    chatbot._staged_images = []
    chatbot._is_generating = False
    chatbot.model_combo = SimpleNamespace(
        currentText=lambda: "No models found"
    )
    chatbot.status_label = SimpleNamespace(
        setText=status_messages.append
    )
    chatbot._viewing_past_session = False
    chatbot._editing_prompt_text = None
    chatbot._last_image_paths = []
    chatbot._current_session_kind = None
    chatbot.chat_history = []
    chatbot.chat_display = SimpleNamespace(append=lambda item: None)

    chatbot._check_topic_switch = lambda text: None
    chatbot._switch_to_text_model = lambda: None
    chatbot._scroll_to_bottom = lambda: None
    chatbot._start_thinking = lambda: None
    chatbot.display_response = lambda response: (replies.append(response), chatbot.chat_history.append(f"Bot: {response}"))
    chatbot._launch_text_worker = lambda history: worker_calls.append(history)

    chatbot.ask_ollama()

    assert len(replies) == 1
    assert "Simulation results for v(out):" in replies[0]
    assert "Maximum: 3" in replies[0]
    assert worker_calls == []
    assert status_messages == []
    assert chatbot.chat_history[-1] == f"Bot: {replies[0]}"


def test_ordinary_question_still_requires_an_ollama_model(
    chatbot_with_results,
):
    chatbot = chatbot_with_results
    status_messages = []
    populate_calls = []
    worker_calls = []

    chatbot.user_input = SimpleNamespace(
        text=lambda: "Explain how a capacitor works.",
        add_to_history=lambda text: None,
        clear=lambda: None,
    )
    chatbot._staged_images = []
    chatbot._is_generating = False
    chatbot.model_combo = SimpleNamespace(
        currentText=lambda: "No models found"
    )
    chatbot.status_label = SimpleNamespace(
        setText=status_messages.append
    )
    chatbot._populate_models = lambda: populate_calls.append(True)
    chatbot._launch_text_worker = lambda history: worker_calls.append(history)

    chatbot.ask_ollama()

    assert len(status_messages) == 1
    assert "No model available" in status_messages[0]
    assert populate_calls == [True]
    assert worker_calls == []


def test_reports_when_no_simulation_results_are_loaded(chatbot_with_results):
    chatbot = chatbot_with_results
    dock = chatbot.dock_area._live_tool_dock("plotting", "/tmp/test_project")
    dock._tool_widget.obj_dataext.NBList = []
    dock._tool_widget.obj_dataext.y = []
    answer = chatbot._handle_simulation_results_question("What is the maximum of v(out)?")
    assert "couldn't find loaded simulation results" in answer.lower()


def test_asks_for_exact_signal_when_matches_are_ambiguous(chatbot_with_results):
    chatbot = chatbot_with_results
    data = chatbot.dock_area._live_tool_dock("plotting", "/tmp/test_project")._tool_widget.obj_dataext
    data.NBList = ["net_a", "net_b"]
    data.y = [np.array([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
    answer = chatbot._handle_simulation_results_question("What is the maximum of net_a and net_b?")
    assert "multiple signal names" in answer.lower()
    assert "specify one exact signal name" in answer.lower()
